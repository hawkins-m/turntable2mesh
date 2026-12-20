"""Stage results, manifests and on-disk caching (DESIGN.md §4, §6).

A stage unit (a whole stage, or one ring of a per-ring stage) is skipped when its manifest
exists, the cache key matches and every recorded output still exists unchanged. The key is a
hash of {stage, version, params, tool versions, input digests}.

Crash safety: the old manifest is deleted before a unit runs and the new one is written last,
so an interrupted unit is always stale, never half-done.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from turntable2mesh.core.hashing import atomic_write_text, digest, sha256_file
from turntable2mesh.core.project import Project

log = logging.getLogger(__name__)


class StageError(RuntimeError):
    """A stage failed; the message is meant for the user."""


class NeedsInput(RuntimeError):
    """A stage can't run until the user provides something (grouping, prompts)."""


class MissingStage(NeedsInput):
    """An upstream stage has never run. The message (core/pipeline.py: every missing step in
    order, who must act, what to run next) is built when first read."""


class FileRecord(BaseModel):
    sha256: str
    size: int
    mtime_ns: int


class Manifest(BaseModel):
    stage: str
    unit: str | None = None
    stage_version: int
    key: str
    params: dict[str, Any]
    inputs: dict[str, str]
    tools: dict[str, str]
    outputs: dict[str, FileRecord]
    output_digest: str
    started: str
    finished: str
    duration_s: float
    warnings: list[str] = []
    summary: dict[str, Any] = {}
    # the data fingerprint downstream units record (data_digest_of; "" in manifests written
    # before 2026-11-20), and earlier fingerprints of the same data (a re-run that produced
    # the same data records the previous run's, so units built on it stay done)
    data_digest: str = ""
    same_data_as: list[str] = []
    # fingerprints of earlier runs this unit's data strictly extends (photos added to the
    # project): every earlier output file is unchanged, files were only added (index
    # files such as frames.json keep every earlier entry unchanged). Only consumers that read
    # their own frames' slice (`upstream_digest(local=True)`) accept these; [] otherwise
    extends: list[str] = []


# --- data fingerprints -----------------------------------------------------------------------
# What a downstream unit records as its input is a fingerprint of the upstream unit's *data*:
# the sha256 of every output file, except run-variable data that would change on every run of
# identical code on identical inputs. Left out:
#   whole files: the exports' provenance reports (no stage reads them; the data files they
#     describe are in the fingerprint), and tool logs (a timing or timestamp on every line);
#   fields of JSON outputs: run timings.
# The manifest's own run fields (started, finished, duration_s, warnings, summary) never were in
# it; key, params and stage_version stay out too, so a code-only change upstream doesn't make
# units downstream stale when the data it produced is the same.
DATA_FORMAT = 2  # kept at 2 on 2026-11-22: bumping it re-fingerprints every manifest written
# before stored fingerprints (status recomputes those), which made whole projects read stale; the
# mask-QA exclusion below changes only mask units, and the formula before it stays accepted
REPORT_FILES = (
    "60_exports/fullres/manifest.json",
    "60_exports/colmap/manifest.json",
    "60_exports/photocatch/manifest.json",  # its summary holds wall_clock_s
    "60_exports/realityscan/manifest.json",  # likewise
)
LOG_SUFFIXES = (".log",)
# the mask stage's per-ring QA folder: the sheets are pictures for people (no stage reads them;
# the flagged sheet tags frames outside the propagation window, which depends on how the ring was
# last written), and qa.csv's window columns are filled by a plain SAM 2 run but empty after a
# correction save. The rest of qa.csv (read by flags) and frame_cuts.csv (read by the full-res
# export) stay in the fingerprint.
MASK_QA = "50_reports/masks/"
MASK_QA_SHEETS = ("contact_sheet.jpg", "flagged_sheet.jpg")
VOLATILE_COLUMNS: dict[str, tuple[str, ...]] = {"qa.csv": ("window_px", "flag_w")}
VOLATILE_FIELDS: dict[str, tuple[str, ...]] = {  # file name -> dotted JSON paths
    "result.json": ("wall_clock_s", "training.train_s"),  # splat-brush/<variant>/result.json
    "autofix.json": ("times_s", "wall_clock_s"),  # 50_reports/autofix/autofix.json
}


def excluded_file(rel: str) -> bool:
    if rel.startswith(MASK_QA) and rel.rsplit("/", 1)[-1] in MASK_QA_SHEETS:
        return True
    return rel in REPORT_FILES or rel.endswith(LOG_SUFFIXES)


def _stable_csv_sha(path: Path, columns: tuple[str, ...]) -> str | None:
    import csv
    import hashlib
    import json

    try:
        with open(path, newline="") as fh:
            rows = list(csv.reader(fh))
    except (OSError, ValueError, csv.Error):
        return None
    if not rows:
        return None
    drop = {k for k, name in enumerate(rows[0]) if name in columns}
    kept = [[v for k, v in enumerate(r) if k not in drop] for r in rows]
    return hashlib.sha256(json.dumps(kept).encode()).hexdigest()


def _stable_json_sha(path: Path, fields: tuple[str, ...]) -> str | None:
    import hashlib
    import json

    try:
        obj = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    for dotted in fields:
        *parents, last = dotted.split(".")
        d = obj
        for k in parents:
            d = d.get(k) if isinstance(d, dict) else None
        if isinstance(d, dict):
            d.pop(last, None)
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def data_digest_of(project: Project, outputs: dict[str, FileRecord], before_mask_qa: bool = False
                   ) -> str:  # fmt: skip
    """The data fingerprint of a unit's outputs (see above). JSON files with volatile fields
    are read from disk (and so must be read before a re-run overwrites them). `before_mask_qa`:
    the formula before 2026-11-22 (mask QA files counted whole), still accepted."""
    files = {}
    for rel, rec in outputs.items():
        if before_mask_qa and rel.startswith(MASK_QA):
            files[rel] = rec.sha256
            continue
        if excluded_file(rel):
            continue
        name = rel.rsplit("/", 1)[-1]
        fields = VOLATILE_FIELDS.get(name)
        sha = _stable_json_sha(project.root / rel, fields) if fields else None
        cols = VOLATILE_COLUMNS.get(name) if rel.startswith(MASK_QA) else None
        if cols:
            sha = _stable_csv_sha(project.root / rel, cols)
        files[rel] = sha or rec.sha256
    return digest({"format": DATA_FORMAT, "files": files})


class Digest(str):
    """An input digest that also knows the other values meaning the same data: the upstream
    unit's old-formula output digest and its earlier fingerprints (`same_data_as`). A stored
    input matching any of them is current (manifests from before 2026-11-20 keep working;
    each unit records the new form on its next run)."""

    accepted: frozenset[str]
    old: str
    extended: frozenset[str]  # earlier fingerprints this data strictly extends (photos added)

    def __new__(cls, value: str, accepted=(), old: str = "", extended=()) -> Digest:
        d = super().__new__(cls, value)
        d.accepted = frozenset({value, *accepted}) - {""}
        d.old = old or value
        d.extended = frozenset(extended) - {""}
        return d


def accepted_digests(project: Project, m: Manifest) -> frozenset[str]:
    data = m.data_digest or data_digest_of(project, m.outputs)
    out = {m.output_digest, data, *m.same_data_as}
    if not m.data_digest and any(r.startswith(MASK_QA) for r in m.outputs):
        out.add(data_digest_of(project, m.outputs, before_mask_qa=True))  # recorded downstream
    return frozenset(out) - {""}


def data_digest(project: Project, m: Manifest, local: bool = False) -> Digest:
    """What a downstream unit records for upstream manifest `m`. `local`: the consumer reads
    only its own frames' slice of `m`, so a value from before photos were added (`m.extends`)
    still means the current data for it."""
    data = m.data_digest or data_digest_of(project, m.outputs)
    accepted = accepted_digests(project, m)
    if local:
        accepted |= frozenset(m.extends)
    return Digest(data, accepted, old=m.output_digest, extended=m.extends)


def digest_set(parts: dict[str, Digest]) -> Digest:
    """One input made of several upstream units (e.g. the solved rings' masks): the new form,
    accepting the all-old form too."""
    new = digest({k: str(v) for k, v in parts.items()})
    old = digest({k: getattr(v, "old", str(v)) for k, v in parts.items()})
    return Digest(new, {old}, old=old)


def same_input(stored: str | None, current: str | None) -> bool:
    """A stored input value still means the current one (equal, or accepted by a Digest)."""
    if stored == current:
        return True
    return isinstance(current, Digest) and stored is not None and stored in current.accepted


def changed_inputs(m: Manifest, spec: CacheSpec) -> list[str]:
    names = sorted(set(spec.inputs) | set(m.inputs))
    return [n for n in names if not same_input(m.inputs.get(n), spec.inputs.get(n))]


def key_matches(m: Manifest, spec: CacheSpec) -> bool:
    """The stored key is current: equal, or equal once each input the spec gives as a Digest
    is replaced by the stored value it accepts (an old-formula or earlier fingerprint)."""
    if m.key == spec.key:
        return True
    alt, changed = dict(spec.inputs), False
    for name, v in spec.inputs.items():
        stored = m.inputs.get(name)
        if isinstance(v, Digest) and stored is not None and stored != v and stored in v.accepted:
            alt[name], changed = stored, True
    if not changed:
        return False
    return CacheSpec(spec.stage, spec.version, spec.params, alt, spec.tools, spec.unit).key == m.key


class StageResult(BaseModel):
    stage: str
    unit: str | None = None
    status: Literal["done", "cached", "skipped"]  # skipped: code-only staleness, Process
    key: str
    output_digest: str
    warnings: list[str] = []
    summary: dict[str, Any] = {}
    duration_s: float = 0.0


@dataclass
class UnitOutput:
    """What a stage body returns: the files and folders it wrote, plus notes."""

    paths: list[Path]
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    extends: Extends | None = None  # photos added: the outputs strictly extend an earlier run's


@dataclass
class CacheSpec:
    stage: str
    version: int
    params: BaseModel
    inputs: dict[str, str]
    tools: dict[str, str]
    unit: str | None = None

    @property
    def key(self) -> str:
        return digest(
            {
                "stage": self.stage,
                "version": self.version,
                "unit": self.unit,
                "params": self.params.model_dump(mode="json"),
                "inputs": self.inputs,
                "tools": self.tools,
            }
        )


def manifest_path(project: Project, stage: str, unit: str | None = None) -> Path:
    name = stage if unit is None else f"{stage}.{unit}"
    return project.manifests_dir / f"{name}.json"


def load_manifest(project: Project, stage: str, unit: str | None = None) -> Manifest | None:
    p = manifest_path(project, stage, unit)
    if not p.exists():
        return None
    try:
        return Manifest.model_validate_json(p.read_text())
    except ValueError:
        log.warning("unreadable manifest %s; treating the stage as stale", p)
        return None


def _expand(project: Project, paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith("."))
        elif p.is_file():
            files.append(p)
        else:
            raise StageError(f"stage output missing after run: {project.rel(p)}")
    return files


def outputs_unchanged(project: Project, m: Manifest, verify: bool = False) -> bool:
    for rel, rec in m.outputs.items():
        p = project.root / rel
        try:
            st = p.stat()
        except FileNotFoundError:
            return False
        if st.st_size != rec.size:
            return False
        if verify or st.st_mtime_ns != rec.mtime_ns:
            if sha256_file(p) != rec.sha256:
                return False
    return True


# --- code-only staleness in Process (core/effects.py) -------------------------------------------
CODE_CHANGES_ENV = "TURNTABLE2MESH_CODE_CHANGES"  # "skip" or "run"; children inherit it
INCLUDE_ENV = "TURNTABLE2MESH_INCLUDE"  # units to run anyway, comma-separated labels


def set_code_changes(mode: str | None, include: list[str] | None = None) -> None:
    """The CLI's --code-changes / --include. None leaves the environment as it is."""
    import os

    if mode is not None:
        if mode not in ("run", "skip"):
            raise ValueError(f"--code-changes must be run or skip, not {mode!r}")
        os.environ[CODE_CHANGES_ENV] = mode
    if include:
        os.environ[INCLUDE_ENV] = ",".join(include)


def default_code_changes(mode: str) -> None:
    """A command's default (Process: skip) unless --code-changes was given."""
    import os

    os.environ.setdefault(CODE_CHANGES_ENV, mode)


def code_changes() -> tuple[str, frozenset[str]]:
    import os

    inc = os.environ.get(INCLUDE_ENV, "")
    return (os.environ.get(CODE_CHANGES_ENV, "run"),
            frozenset(x.strip() for x in inc.split(",") if x.strip()))  # fmt: skip


def needs_run(project: Project, spec: CacheSpec) -> bool:
    """For stages that decide themselves which units to run: stale, and not a code-only
    change that Process skips."""
    if freshness(project, spec) == "done":
        return False
    from turntable2mesh.core.effects import skip_reason

    why = skip_reason(project, load_manifest(project, spec.stage, spec.unit), spec)
    if why:
        label = spec.stage if spec.unit is None else f"{spec.stage}[{spec.unit}]"
        log.info("%s: skipped (%s)", label, why)
    return why is None


def freshness(project: Project, spec: CacheSpec, verify: bool = False) -> str:
    """'done' (cached and valid), 'stale' (inputs, params or outputs changed) or 'missing'."""
    m = load_manifest(project, spec.stage, spec.unit)
    if m is None:
        return "missing"
    if not key_matches(m, spec) or not outputs_unchanged(project, m, verify):
        return "stale"
    return "done"


def upstream_digest(project: Project, stage: str, unit: str | None = None,
                    local: bool = False) -> Digest:  # fmt: skip
    """The data fingerprint of a finished upstream unit, used as an input of the next stage.
    `local`: see data_digest (per-ring and per-frame consumers)."""
    m = load_manifest(project, stage, unit)
    if m is None:
        from turntable2mesh.core.pipeline import _MissingStageText

        raise MissingStage(_MissingStageText(project, stage, unit))
    return data_digest(project, m, local=local)


def extended_from(project: Project, spec: CacheSpec, prev: Manifest | None) -> bool:
    """True when `prev` (this unit's last manifest) is valid and differs from `spec` only by
    inputs whose upstream data has since been extended (photos added): a per-frame stage then
    needs to run only on the new frames, keeping every earlier output as it is."""
    if prev is None or not outputs_unchanged(project, prev):
        return False
    alt, changed = dict(spec.inputs), False
    for name, v in spec.inputs.items():
        stored = prev.inputs.get(name)
        if stored is None or same_input(stored, v):
            continue
        if not (isinstance(v, Digest) and stored in v.extended):
            return False
        alt[name], changed = stored, True
    if set(prev.inputs) != set(spec.inputs):
        return False
    alt_spec = CacheSpec(spec.stage, spec.version, spec.params, alt, spec.tools, spec.unit)
    return changed and (alt_spec.key == prev.key or key_matches(prev, alt_spec))


@dataclass
class Extends:
    """A body's claim that its outputs strictly extend `prev`'s (photos added): checked when
    the manifest is written. `index_files`: project-relative outputs that may change because
    they list every frame (frames.json); the stage itself checks they keep every old entry."""

    prev: Manifest
    accepted: frozenset[str]  # accepted_digests(prev), read before the run
    index_files: frozenset[str] = frozenset()
    # outputs of added frames decoded again (ingest: their gain source changed when their ring
    # became, or stopped being, a free shot): they may change; consumers judge them by hash
    redone: frozenset[str] = frozenset()


def extends_for(project: Project, prev: Manifest,
                index_files: tuple[str, ...] = ()) -> Extends:  # fmt: skip
    return Extends(prev, accepted_digests(project, prev) | frozenset(prev.extends),
                   frozenset(index_files))  # fmt: skip


def run_cached(
    project: Project,
    spec: CacheSpec,
    body: Callable[[], UnitOutput],
    force: bool = False,
    verify: bool = False,
    record: bool = True,
) -> StageResult:
    """Run `body` unless the unit is cached; record a manifest when it succeeds. While `body`
    runs, a running record (core/running.py) says so; `record=False` for stages that write their
    own (the mesh stages)."""
    from turntable2mesh.core import events
    from turntable2mesh.core.cancel import Cancelled

    label = spec.stage if spec.unit is None else f"{spec.stage}[{spec.unit}]"
    key = spec.key
    if not force:
        m = load_manifest(project, spec.stage, spec.unit)
        if m is not None and key_matches(m, spec) and outputs_unchanged(project, m, verify):
            log.info("%s: up to date, skipped", label)
            events.emit("finish", spec.stage, spec.unit, status="cached", duration_s=0.0,
                        warnings=len(m.warnings))  # fmt: skip
            return StageResult(
                stage=spec.stage,
                unit=spec.unit,
                status="cached",
                key=key,
                output_digest=m.output_digest,
                warnings=m.warnings,
                summary=m.summary,
            )
        if m is not None and outputs_unchanged(project, m, verify):
            from turntable2mesh.core.effects import skip_reason

            why = skip_reason(project, m, spec)
            if why:
                log.info("%s: skipped (%s)", label, why)
                events.emit("finish", spec.stage, spec.unit, status="skipped", duration_s=0.0,
                            warnings=len(m.warnings), reason=why)  # fmt: skip
                return StageResult(stage=spec.stage, unit=spec.unit, status="skipped",
                                   key=m.key, output_digest=m.output_digest,
                                   warnings=m.warnings, summary=m.summary)  # fmt: skip
    prev = load_manifest(project, spec.stage, spec.unit)
    prev_data: frozenset[str] = frozenset()
    if prev is not None and outputs_unchanged(project, prev):  # read before they're overwritten
        prev_data = accepted_digests(project, prev)
        # the previous run's fingerprint under today's formula: a re-run with the same data
        # then records the stored one in same_data_as, whatever formula wrote it
        prev_fp = data_digest_of(project, prev.outputs)
    manifest_path(project, spec.stage, spec.unit).unlink(missing_ok=True)  # interrupted = stale
    started = datetime.now()
    t0 = time.monotonic()
    log.info("%s: running", label)
    events.emit("start", spec.stage, spec.unit, key=key)
    from contextlib import nullcontext

    from turntable2mesh.core.resources import ResourceSampler
    from turntable2mesh.core.running import UnitRecord

    try:
        with UnitRecord(project, spec.stage, spec.unit) if record else nullcontext():
            with ResourceSampler() as rs:
                out = body()
            used = rs.result()
            if used is not None and "resources" not in out.summary:
                out.summary = {**out.summary, "resources": used}
            res = write_manifest(project, spec, out, started, time.monotonic() - t0,
                                 same_data=(prev_fp, prev_data) if prev_data else None)  # fmt: skip
    except BaseException as e:
        # no finished manifest: the unit reads as missing/stale; output files already on disk
        # are left as they are (a re-run rebuilds them)
        dur = round(time.monotonic() - t0, 1)
        if isinstance(e, Cancelled | KeyboardInterrupt):
            events.emit("cancelled", spec.stage, spec.unit, duration_s=dur)
        elif isinstance(e, Exception):
            events.emit("error", spec.stage, spec.unit, kind=type(e).__name__, msg=str(e)[:2000],
                        duration_s=dur)  # fmt: skip
        raise
    events.emit("finish", spec.stage, spec.unit, status="done", duration_s=round(res.duration_s, 1),
                warnings=len(res.warnings))  # fmt: skip
    return res


def write_manifest(
    project: Project,
    spec: CacheSpec,
    out: UnitOutput,
    started: datetime,
    duration_s: float,
    same_data: tuple[str, frozenset[str]] | None = None,
) -> StageResult:
    """Record a finished unit. Normally called by run_cached; a stage whose inputs it changes
    itself (autofix) calls it with the spec of its final state."""
    label = spec.stage if spec.unit is None else f"{spec.stage}[{spec.unit}]"
    key = spec.key
    files = _expand(project, out.paths)
    records = {}
    for f in files:
        st = f.stat()
        records[project.rel(f)] = FileRecord(
            sha256=sha256_file(f), size=st.st_size, mtime_ns=st.st_mtime_ns
        )
    dur = duration_s
    out_digest = digest({k: v.sha256 for k, v in records.items()})
    data = data_digest_of(project, records)
    same: list[str] = []
    if same_data is not None and same_data[0] == data:  # the previous run's data, again
        same = sorted(same_data[1] - {data, out_digest})
    extends: list[str] = []
    if out.extends is not None:
        lost = [
            rel
            for rel, rec in out.extends.prev.outputs.items()
            if rel not in records
            or (
                rel not in out.extends.index_files | out.extends.redone
                and records[rel].sha256 != rec.sha256
            )
        ]
        if lost:  # fmt: skip
            raise StageError(
                f"{label}: claimed to extend its last run, but {len(lost)} earlier output(s) "
                f"changed or went missing (e.g. {lost[0]}); nothing recorded"
            )
        extends = sorted(out.extends.accepted - {data, out_digest})
    m = Manifest(
        stage=spec.stage,
        unit=spec.unit,
        stage_version=spec.version,
        key=key,
        params=spec.params.model_dump(mode="json"),
        inputs=spec.inputs,
        tools=spec.tools,
        outputs=records,
        output_digest=out_digest,
        started=started.isoformat(timespec="seconds"),
        finished=datetime.now().isoformat(timespec="seconds"),
        duration_s=round(dur, 2),
        warnings=out.warnings,
        summary=out.summary,
        data_digest=data,
        same_data_as=same,
        extends=extends,
    )
    atomic_write_text(
        manifest_path(project, spec.stage, spec.unit),
        m.model_dump_json(indent=1, exclude=None if extends else {"extends"}) + "\n",
    )
    from turntable2mesh.core.durations import fmt_duration

    log.info("%s: done in %s (%d outputs)", label, fmt_duration(dur), len(records))
    return StageResult(
        stage=spec.stage,
        unit=spec.unit,
        status="done",
        key=key,
        output_digest=out_digest,
        warnings=out.warnings,
        summary=out.summary,
        duration_s=round(dur, 2),
    )
