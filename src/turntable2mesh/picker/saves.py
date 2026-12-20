"""Safe saves for both pickers: preview, snapshot, undo.

1. **Preview before writing.** A save re-masks the ring in a *staging* copy of the project
   (`70_corrections/staging-<id>/`): small files and the ring's prompts are copied, inputs that
   the mask stage only reads (proxies, backdrop masks) are symlinked, and every folder the mask
   stage writes is a real, empty folder, so nothing in the project changes. The picker shows
   the before / after; Accept commits, Cancel throws the staging copy away.
2. **Refusal.** In correction mode, a preview in which a frame outside the edit's propagation
   window changes by more than `REVIEW_PX` can't be accepted; the Fix page then offers the same
   edit as a frame-only fix ("This frame"), whose preview may change no other frame at all.
   Anchor saves have no window: an anchor conditions the whole ring.
3. **Snapshot.** Before anything is overwritten, every file the commit touches (the ring's
   object / final / COLMAP masks, its report folder and mask manifest, the prompts file, its
   per-frame cuts file and `review.json`) is copied to `70_corrections/<save id>/before/`,
   with SHA-256 hashes of the before and after states in `snapshot.json`.
4. **Undo.** `undo(project, save_id)` restores the snapshot and verifies every file by hash. It
   refuses when a file changed since the save (a later save or run touched the ring): undo the
   newest save first.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from turntable2mesh.core import frame_cuts as FC
from turntable2mesh.core import prompts as P
from turntable2mesh.core.hashing import atomic_write_json, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.stages import backdrop, mask

log = logging.getLogger(__name__)

ROOT = "70_corrections"
COPY_FILES = ("project.toml", "frames.json", "grouping.toml", "sources.json")


def root(project: Project) -> Path:
    return project.root / ROOT


# --- staging ---------------------------------------------------------------------------------


def ring_write_paths(project: Project, ring: str, stems: list[str]) -> list[Path]:
    """Paths (files or folders, relative to the project) the mask stage writes for `ring`."""
    rd = mask.ring_dir(project, ring)
    rep = project.reports_dir / "masks" / ring
    colmap = [mask.colmap_mask(project, s) for s in stems]
    man = project.root / "manifests" / f"mask.{ring}.json"
    return [rd / "object", rd / "final", rep, man, *colmap]


def ring_uncut_paths(project: Project, ring: str, stems: list[str]) -> list[Path]:
    """The ring's uncut masks and their index (frames with applied per-frame cuts).
    Always mirrored as one group: a run that writes none of them (no cut left) removes them."""
    return [mask.uncut_index(project, ring), *(mask.uncut_mask(project, s) for s in stems)]


def make_staging(project: Project, ring: str, prompts: P.RingPrompts, tag: str) -> Project:
    """A staging project for re-masking `ring` with `prompts`; the project is never written."""
    st = root(project) / f"staging-{tag}"
    if st.exists():
        shutil.rmtree(st)
    st.mkdir(parents=True)
    for name in COPY_FILES:
        if (project.root / name).exists():
            shutil.copy2(project.root / name, st / name)
    shutil.copytree(project.root / "manifests", st / "manifests")
    (st / "prompts").mkdir()
    for p in project.prompts_dir.glob("*.json"):
        shutil.copy2(p, st / "prompts" / p.name)
    # read-only inputs: symlinks (the mask stage never writes them)
    for rel in {project.rel(project.ml_dir).split("/")[0], project.rel(backdrop.fg_dir(project))}:
        src = project.root / rel
        dst = st / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            os.symlink(src.resolve(), dst)
    staged = Project.open(st)
    # every folder the mask stage writes: real and empty
    mask.colmap_mask(staged, "x").parent.mkdir(parents=True, exist_ok=True)
    (staged.reports_dir / "masks").mkdir(parents=True, exist_ok=True)
    P.save(staged, prompts)
    return staged


# --- preview ---------------------------------------------------------------------------------


@dataclass
class Preview:
    ring: str
    frame: int | None  # the edited frame (None: an anchor save, no window)
    action: str  # "save", "accept", "reject", "anchors"
    prompts: P.RingPrompts  # what Accept writes
    staging: Project | None  # None when the prompts didn't change (nothing to re-mask)
    rows: list[dict] = field(default_factory=list)
    dropped: list[int] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    sheet: Path | None = None
    decision: bool | None = None
    review: list[int] = field(default_factory=list)
    anchor_frames: list[int] = field(default_factory=list)  # anchor save: the edited anchors
    only: bool = False  # a frame-only fix ("This frame"): only the edited frame may change

    @property
    def outside_changed(self) -> list[int]:
        return [r["frame"] for r in self.rows if not r["in_window"] and r["changed_px"]]

    def discard(self) -> None:
        if self.staging is not None and self.staging.root.exists():
            shutil.rmtree(self.staging.root)


# --- snapshot, commit, undo ------------------------------------------------------------------


def _hash(p: Path) -> str | None:
    return sha256_file(p) if p.is_file() else None


def _files_under(base: Path, rels: list[Path]) -> list[str]:
    """Relative file paths under `rels` (files or folders) in `base`."""
    out = []
    for r in rels:
        p = base / r
        if p.is_dir():
            out += [str(f.relative_to(base)) for f in sorted(p.rglob("*")) if f.is_file()]
        elif p.is_file():
            out.append(str(r))
    return out


def commit(project: Project, pv: Preview, save_id: str, stems: list[str]) -> dict:
    """Snapshot the touched files, then write the preview's prompts and staged outputs into the
    project. Returns the snapshot record. Raises ValueError for a refused preview."""
    if pv.refused:
        raise ValueError("; ".join(pv.refused))
    snap = root(project) / save_id
    if snap.exists():
        raise ValueError(f"snapshot {save_id} exists already")
    prompts_rel = str(Path(project.rel(P.prompts_path(project, pv.ring))))
    cuts_rel = str(Path(project.rel(FC.cuts_path(project, pv.ring))))
    touched = {prompts_rel, "review.json", cuts_rel}
    mirrored: set[str] = set()  # output files the commit overwrites or removes
    if pv.staging is not None:
        for p in ring_write_paths(project, pv.ring, stems):
            group = [Path(project.rel(p))]
            staged = _files_under(pv.staging.root, group)
            if not staged:  # the stage didn't produce this group: leave the project's alone
                continue
            mirrored |= set(staged) | set(_files_under(project.root, group))
        group = [Path(project.rel(p)) for p in ring_uncut_paths(project, pv.ring, stems)]
        mirrored |= set(_files_under(pv.staging.root, group))
        mirrored |= set(_files_under(project.root, group))
    touched = sorted(touched | mirrored)
    before = {}
    for rel in touched:
        src = project.root / rel
        before[rel] = _hash(src)
        if src.is_file():
            dst = snap / "before" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    for rel, h in before.items():  # the snapshot must be exact before anything is overwritten
        if h is not None and _hash(snap / "before" / rel) != h:
            raise RuntimeError(f"snapshot copy of {rel} doesn't match the original")
    # write: staged outputs mirror the ring's output folders; prompts from the preview
    if pv.staging is not None:
        for rel in sorted(mirrored):
            src, dst = pv.staging.root / rel, project.root / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".tmp")
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
                if _hash(dst) != _hash(src):
                    raise RuntimeError(f"copy of {rel} doesn't match the staged file")
            elif dst.is_file():
                dst.unlink()  # the stage didn't write it this time (e.g. no flagged sheet)
    P.save(project, pv.prompts)
    staged_cuts = pv.staging.root / cuts_rel if pv.staging is not None else None
    if staged_cuts is not None and staged_cuts.is_file():  # per-frame cuts (a frame-cut save)
        dst = project.root / cuts_rel
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copy2(staged_cuts, tmp)
        os.replace(tmp, dst)
    record = {
        "seq": max([r.get("seq", 0) for r in list_saves(project)], default=0) + 1,
        "save_id": save_id,
        "ring": pv.ring,
        "frame": pv.frame,
        "anchor_frames": pv.anchor_frames,
        "action": pv.action,
        "time": datetime.now().isoformat(timespec="seconds"),
        "before": before,
        "after": {},  # filled by finish() once review.json is final too
    }
    atomic_write_json(snap / "snapshot.json", record)
    pv.discard()
    return record


def finish(project: Project, record: dict) -> None:
    """Record the after-state hashes (after edits / review records are written)."""
    snap = root(project) / record["save_id"]
    record["after"] = {rel: _hash(project.root / rel) for rel in record["before"]}
    atomic_write_json(snap / "snapshot.json", record)


def list_saves(project: Project) -> list[dict]:
    out = []
    for f in sorted(root(project).glob("*/snapshot.json")):
        out.append(json.loads(f.read_text()))
    return sorted(out, key=lambda r: (r.get("seq", 0), r["time"]))


def undo(project: Project, save_id: str | None = None) -> dict:
    """Restore a save's snapshot (default: the newest not yet undone) and verify by hash."""
    saves = [s for s in list_saves(project) if not s.get("undone")]
    if not saves:
        raise ValueError("no save to undo")
    rec = (
        saves[-1]
        if save_id in (None, "latest")
        else next((s for s in saves if s["save_id"] == save_id), None)
    )
    if rec is None:
        raise ValueError(f"no save {save_id!r} to undo (saves: {[s['save_id'] for s in saves]})")
    later = [s["save_id"] for s in saves[saves.index(rec) + 1 :] if s["ring"] == rec["ring"]]
    if later:
        raise ValueError(f"undo the newer saves of {rec['ring']} first: {later}")
    changed = [rel for rel, h in rec["after"].items() if _hash(project.root / rel) != h]
    if changed:
        raise ValueError(
            f"files changed since save {rec['save_id']} (a later run or edit): {changed[:5]}"
            + (" …" if len(changed) > 5 else "")
        )
    snap = root(project) / rec["save_id"] / "before"
    for rel, h in rec["before"].items():
        dst = project.root / rel
        if h is None:
            dst.unlink(missing_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copy2(snap / rel, tmp)
        os.replace(tmp, dst)
    bad = [rel for rel, h in rec["before"].items() if _hash(project.root / rel) != h]
    if bad:
        raise RuntimeError(f"undo of {rec['save_id']}: restored files don't match: {bad[:5]}")
    rec["undone"] = datetime.now().isoformat(timespec="seconds")
    atomic_write_json(root(project) / rec["save_id"] / "snapshot.json", rec)
    log.info("undid save %s: %d files restored and verified", rec["save_id"], len(rec["before"]))
    return rec
