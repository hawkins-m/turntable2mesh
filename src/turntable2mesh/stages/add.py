"""Add photos to a solved project (`turntable2mesh add`; DESIGN.md §4.1, §4.6).

New photos (another session's rings, from another folder) join the project without touching
what is there: the original photos' proxies, masks, poses, clicks and cuts stay byte for byte.

  1. the folder is hashed into sources.json (`added`);
  2. ingest decodes only the new frames, with the set's white balance and exposure scale, and a
     gain measured on the backdrop for a group shot at another exposure (stages/ingest.py);
     backdrop and aids run on the new frames only; every earlier output is kept and the
     manifests record that their data extends the earlier data (core/stage.py `extends`), so
     the earlier rings stay up to date;
  3. the new frames' rings are appended to grouping.toml (the file's text above stays as it
     is): taken from another project's grouping.toml (`--rings-from`, e.g. a scratch project
     where they were checked, with its anchors and cuts, stored by photo), or proposed from the
     new frames alone and appended with --yes;
  4. the new rings are masked (anchors needed first, like any ring);
  5. the solve registers the new frames into the existing model, old frames and the camera held
     (stages/solve.py, colmap/register.py); a frame that doesn't register is listed (and in the
     flag list, class R) and changes nothing else;
  6. validate (the gate), then this report: the before/after checks (old proxies, masks, poses,
     clicks and cuts unchanged; grouping.toml only appended), per new ring registered frames,
     reprojection and circularity, and the brightness check between sessions.

The brightness check: on 3D points both sessions saw, the new ring's brightness against the old
rings' (proxies, 5 x 5 px around each observation, mean of the channels, sRGB values), median
per new ring. Report only: no correction is made from the object (rule 5). Above about 1.15x
(or below 1/1.15) it warns, with capture advice.

Interrupted or stopped for input (rings to check, anchors to click): run the same command
again; finished steps are cached.
"""

from __future__ import annotations

import json
import logging
import shutil
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from turntable2mesh.core import prompts as P
from turntable2mesh.core.hashing import atomic_write_json, atomic_write_text, sha256_file
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import NeedsInput, StageError, freshness, load_manifest

log = logging.getLogger(__name__)

BRIGHT_WARN = 1.15  # new/old on shared points
BRIGHT_ADVICE = (
    "Shoot added rings with the same lights in the same places as the first session, and the "
    "same surroundings near the object (anything new beside or under it changes the light on it)."
)


class AddError(StageError):
    """Photos can't be added as asked; the message says why."""


@dataclass
class AddResult:
    report: dict[str, Any]
    needs_input: str = ""  # set when the user must act before the add can go on
    lines: list[str] = field(default_factory=list)  # what the CLI prints


def report_dir(project: Project) -> Path:
    return project.reports_dir / "add"


# --- the state that must not change ---------------------------------------------------------


def _hash_tree(root: Path, base: Path, skip_dirs: set[str] = frozenset()) -> dict[str, str]:
    out = {}
    if not base.exists():
        return out
    for p in sorted(base.rglob("*")):
        if p.is_symlink() or not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(root).as_posix()
        if any(rel.startswith(d + "/") for d in skip_dirs):
            continue
        out[rel] = sha256_file(p)
    return out


def snapshot(project: Project, old_stems: list[str], old_rings: list[str], model: str) -> dict:
    """Hashes of what an add must leave alone: the original frames' proxies and ML copies, the
    masks folder (backdrop, COLMAP and the old rings' masks; base_fit.json is reported on its
    own), clicks and cuts (prompts/), grouping.toml, and the model's poses and cameras."""
    from turntable2mesh.colmap import model as M

    root = project.root
    proxies = {}
    for s in old_stems:
        for p in (project.proxy_dir / f"{s}.jpg", project.ml_dir / f"{s}.jpg"):
            proxies[project.rel(p)] = sha256_file(p)
    masks = {}
    for sub in ["fg", "colmap", *old_rings]:
        masks |= _hash_tree(root, project.masks_dir / sub)
    mdir = project.colmap_dir / "sparse" / model
    return {
        "format": 1,
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "proxies": proxies,
        "masks": masks,
        "prompts": _hash_tree(root, project.prompts_dir),
        "grouping_toml": project.grouping_toml.read_text(),
        "poses": {n: [list(q), list(t), c] for n, (q, t, c) in M.read_poses_bin(mdir).items()},
        "cameras": {
            str(k): [v[0], v[1], v[2], list(v[3])] for k, v in M.read_cameras_bin(mdir).items()
        },
    }


def compare(project: Project, before: dict) -> dict:
    """The after-add checks against `snapshot`."""
    from turntable2mesh.colmap import model as M

    def changed(files: dict[str, str]) -> list[str]:
        out = []
        for rel, sha in files.items():
            p = project.root / rel
            if not p.exists() or sha256_file(p) != sha:
                out.append(rel)
        return out

    mdir = project.colmap_dir / "sparse" / before["model"]
    poses = M.read_poses_bin(mdir)
    cams = M.read_cameras_bin(mdir)
    moved = [
        n
        for n, (q, t, c) in before["poses"].items()
        if n not in poses or (list(poses[n][0]), list(poses[n][1]), poses[n][2]) != (q, t, c)
    ]
    cam_changed = [
        k
        for k, v in before["cameras"].items()
        if int(k) not in cams
        or [cams[int(k)][0], cams[int(k)][1], cams[int(k)][2], list(cams[int(k)][3])] != v
    ]
    now = project.grouping_toml.read_text()
    res = {
        "proxies_changed": changed(before["proxies"]),
        "masks_changed": changed(before["masks"]),
        "prompts_changed": changed(before["prompts"]),
        "grouping_appended_only": now.startswith(before["grouping_toml"]),
        "poses_moved": moved,
        "cameras_changed": cam_changed,
        "counts": {k: len(before[k]) for k in ("proxies", "masks", "prompts", "poses")},
    }
    res["ok"] = (
        not res["proxies_changed"]
        and not res["masks_changed"]
        and not res["prompts_changed"]
        and res["grouping_appended_only"]
        and not moved
        and not cam_changed
    )
    return res


# --- rings for the added frames --------------------------------------------------------------

_HEADERS = ("[[ring]]", "[[excluded]]", "[[aid]]")


def toml_blocks(text: str) -> tuple[str, list[str]]:
    """(preamble, blocks): each `[[ring]]` / `[[excluded]]` / `[[aid]]` table with the comment
    lines right above it (no blank line between), up to the next block."""
    lines = text.splitlines()
    heads = [i for i, ln in enumerate(lines) if ln.strip() in _HEADERS]
    starts = []
    for h in heads:
        s = h
        while s > 0 and lines[s - 1].lstrip().startswith("#"):
            s -= 1
        starts.append(s)
    pre = "\n".join(lines[: starts[0]] if starts else lines)
    blocks = []
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        body = lines[s:end]
        while body and not body[-1].strip():
            body.pop()
        blocks.append("\n".join(body))
    return pre, blocks


def _block_frames(block: str, frames: list[str]) -> tuple[str, dict, list[str]]:
    """(kind, table, stems) of one block, ranges expanded against `frames` (capture order)."""
    from turntable2mesh.stages.group import GroupError

    data = tomllib.loads(block)
    kind = next(iter(data))
    table = data[kind][0]
    order = {s: k for k, s in enumerate(frames)}
    out: list[str] = []
    for it in table.get("frames", []):
        a, _, b = it.partition("-") if it.count("-") == 1 and it not in order else (it, "", "")
        if a not in order or (b or a) not in order:
            raise GroupError(f"unknown frame in {it!r}")
        out += frames[order[a] : order[b or a] + 1]
    return kind, table, out


def take_rings(project: Project, source: Path, added: list[str]) -> dict:
    """Append to grouping.toml the rings (and exclusions, aids) of another project's
    grouping.toml (or a grouping file) whose frames are all added photos; copy that project's
    prompts and cuts for those rings (stored by photo). `source` is the project folder or its
    grouping.toml: both bring the clicks. A grouping file outside a project (e.g. an edited
    proposed.toml) brings the rings only. Every taken ring must expand to the same photos here.
    Returns what was taken; `no_clicks` lists taken rings that still have no clicks here."""
    from turntable2mesh.stages.group import load_grouping, parse_grouping
    from turntable2mesh.stages.ingest import load_frames

    if source.is_dir():
        src_proj, gfile = source, source / "grouping.toml"
    else:  # a project's own grouping.toml brings its clicks too (as the folder does)
        gfile = source
        src_proj = source.parent if (source.parent / "project.toml").exists() else None
    if not gfile.exists():
        raise AddError(f"no grouping.toml in {source}")
    text = gfile.read_text()
    if src_proj is not None and (src_proj / "frames.json").exists():
        src_frames = [f.stem for f in load_frames(Project.open(src_proj)).frames]
    else:
        src_frames = [f.stem for f in load_frames(project).frames]
    addset = set(added)
    _, blocks = toml_blocks(text)
    taken, ring_frames, ids = [], {}, []
    for b in blocks:
        kind, table, stems = _block_frames(b, src_frames)
        if not stems or not set(stems) <= addset:
            continue
        taken.append(b)
        if kind == "ring":
            ring_frames[table["id"]] = stems
            ids.append(table["id"])
    if not ring_frames:
        raise AddError(f"{gfile} has no ring made only of the added photos")
    g_now = load_grouping(project)
    clash = sorted(set(ids) & {r.id for r in g_now.rings})
    if clash:
        raise AddError(f"ring id(s) {', '.join(clash)} already in this project's grouping.toml")
    head = (
        f"# --- photos added {datetime.now():%Y-%m-%d} from {_folder_label(project)}: "
        f"rings taken from {gfile.name} of {source.name} (turntable2mesh add) ---"
    )
    old = project.grouping_toml.read_text()
    new = old.rstrip("\n") + "\n\n" + head + "\n" + "\n\n".join(taken) + "\n"
    g_new = parse_grouping(new, load_frames(project).frames)
    by = {r.id: r.frames for r in g_new.rings}
    wrong = [r for r, fr in ring_frames.items() if by.get(r) != fr]
    if wrong:
        raise AddError(
            f"ring {wrong[0]} doesn't cover the same photos here as in {source.name} (a range "
            "crosses photos of the original set); list its frames without ranges and try again"
        )
    copied = []
    if src_proj is not None:
        for rid in ring_frames:
            for name in (f"{rid}.json", f"{rid}.cuts.json"):
                src, dst = src_proj / "prompts" / name, project.prompts_dir / name
                if src.exists() and not dst.exists():
                    project.prompts_dir.mkdir(exist_ok=True)
                    shutil.copy2(src, dst)
                    copied.append(name)
        for rid in ring_frames:  # anchors stored by photo: they must be this ring's photos
            rp = P.load(project, rid)
            if rp is not None:
                bad = [a.stem for a in rp.anchors if a.stem and a.stem not in by[rid]]
                if bad:
                    raise AddError(f"{rid}: anchor on {bad[0]}, which isn't in the ring here")
    atomic_write_text(project.grouping_toml, new)
    no_clicks = [rid for rid in ids if not P.prompts_path(project, rid).exists()]
    return {"from": str(gfile), "project": str(src_proj) if src_proj else None, "rings": ids,
            "blocks": len(taken), "prompts_copied": copied, "no_clicks": no_clicks}  # fmt: skip


def _folder_label(project: Project) -> str:
    from turntable2mesh.core.sources import has_added_photos, load_sources

    if not has_added_photos(project):
        return "another folder"
    return Path(load_sources(project).added[-1].folder).name


def propose_rings(project: Project, added: list[str]) -> str:
    """Rings for the added frames alone (the group stage's proposal on those frames), sides
    lettered after the project's own; returns the TOML blocks (50_reports/add/proposed.toml)."""
    from string import ascii_uppercase

    from turntable2mesh.stages import group as G
    from turntable2mesh.stages.ingest import load_frames

    ff = load_frames(project)
    frames = [f for f in ff.frames if f.stem in set(added)]
    sigs = [G.signature(project.root / f.ml) for f in frames]
    pos = [G.position_signature(project.root / f.ml) for f in frames]
    fgs, charts, discs = G._aid_inputs(project, frames)
    prop = G.propose_with_aids(frames, sigs, G.params_for(project), pos, fgs, charts, discs)
    g = G.load_grouping(project)
    used_sides = {r.side for r in g.rings} | {r.id.split("_")[0] for r in g.rings}
    free = [c for c in ascii_uppercase if c not in used_sides]
    remap: dict[str, str] = {}
    ids = {r.id for r in g.rings}
    for r in prop.rings:
        if r.side not in remap:
            remap[r.side] = free.pop(0) if free else f"S{len(remap) + 1}"
        r.side = remap[r.side]
        base_id = f"{r.side}_{r.height or 'ring'}"
        rid, k = base_id, 2
        while rid in ids:
            rid, k = f"{base_id}{k}", k + 1
        ids.add(rid)
        r.id = rid
    text = G.render_toml(prop, frames, datetime.now().isoformat(timespec="seconds"))
    _, blocks = toml_blocks(text)
    return "\n\n".join(blocks) + "\n"


def append_proposal(project: Project, blocks: str) -> None:
    head = (
        f"# --- photos added {datetime.now():%Y-%m-%d} from {_folder_label(project)}: "
        "rings proposed from the added photos alone (turntable2mesh add --yes) ---"
    )
    old = project.grouping_toml.read_text()
    atomic_write_text(project.grouping_toml, old.rstrip("\n") + "\n\n" + head + "\n" + blocks)


# --- round base, masks ------------------------------------------------------------------------


def keep_base_fit(project: Project) -> dict | None:
    """The round-base decision is the original set's: re-stamp its record for the grouping and
    backdrop after the add (noted in the record), so the earlier rings' masks don't follow a
    refit on the extended model."""
    from turntable2mesh.stages import base_fit, mask
    from turntable2mesh.stages.group import load_grouping

    rec = base_fit.load(project)
    if rec is None or mask.params_for(project).base_fit != "auto":
        return None
    basis = mask.base_basis(project, load_grouping(project).rings)
    if rec.get("basis") == basis:
        return {"status": rec.get("status"), "restamped": False}
    rec["kept_by_add"] = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "previous_basis": rec.get("basis"),
    }
    rec["basis"] = basis
    atomic_write_json(base_fit.record_path(project), rec)
    return {"status": rec.get("status"), "restamped": True}


def masks_current(project: Project, rings: list[str]) -> dict[str, str]:
    """Each named ring's masks: "done" (up to date), "code" (same inputs, params and outputs,
    made by an older mask version: the masks the solve used, so they can be held, but `run`
    would re-mask the ring when that version's effect is "may") or "stale"."""
    from turntable2mesh.core import frame_cuts as FC
    from turntable2mesh.core.stage import changed_inputs, outputs_unchanged
    from turntable2mesh.stages import base_fit, geometry, mask
    from turntable2mesh.stages.group import load_grouping

    g = load_grouping(project)
    todo = [r for r in g.rings if r.id in rings]
    params = mask.params_for(project)
    geo = geometry.run(project, todo)
    rec = None
    if params.base_fit == "auto" and base_fit.main_model(project) is not None:
        rec = mask.base_record(project, g.rings, mask.frame_index(project), write=False)
    out = {}
    for r in todo:
        spec = mask.cache_spec(
            project,
            r,
            params,
            P.load(project, r.id),
            geo.get(r.id),
            FC.load(project, r.id),
            base_fit.feet_digest(rec, r.frames) if rec and r.mode == "video" else None,
        )
        st = freshness(project, spec)
        if st == "stale":
            m = load_manifest(project, mask.NAME, r.id)
            same = m is not None and not changed_inputs(m, spec)
            if (
                same
                and outputs_unchanged(project, m)
                and m.params == spec.params.model_dump(mode="json")
            ):
                st = "code"
        out[r.id] = st
    return out


# --- brightness between sessions --------------------------------------------------------------


def brightness(
    project: Project,
    model_txt: Path,
    new_rings: list[str],
    old_rings: list[str],
    per_ring: int = 12,
) -> dict:
    """Per new ring: median over shared 3D points of (the new ring's brightness) / (an old
    ring's), on the proxies. Report only."""
    from PIL import Image

    from turntable2mesh.colmap import model as M
    from turntable2mesh.stages.group import load_grouping
    from turntable2mesh.stages.ingest import load_frames

    model = M.read_txt(model_txt)
    by_name = model.by_name()
    g = load_grouping(project)
    fi = {f.stem: f for f in load_frames(project).frames}
    pick: dict[str, str] = {}
    for r in g.rings:
        if r.id not in set(new_rings) | set(old_rings):
            continue
        fs = [s for s in r.frames if f"{s}.jpg" in by_name]
        for k in (
            np.unique(np.linspace(0, len(fs) - 1, min(per_ring, len(fs))).round().astype(int))
            if fs
            else []
        ):
            pick[fs[k]] = r.id
    col: dict[int, dict[str, float]] = {}
    for s, _ring in pick.items():
        im = np.asarray(Image.open(project.root / fi[s].proxy).convert("RGB"), np.float32)
        img = by_name[f"{s}.jpg"]
        ok = img.p3d >= 0
        xy = np.round(img.xy[ok]).astype(int)
        ids = img.p3d[ok]
        h, w = im.shape[:2]
        inb = (xy[:, 0] >= 2) & (xy[:, 1] >= 2) & (xy[:, 0] < w - 2) & (xy[:, 1] < h - 2)
        for (x, y), pid in zip(xy[inb], ids[inb], strict=True):
            col.setdefault(int(pid), {})[s] = float(im[y - 2 : y + 3, x - 2 : x + 3].mean())
    out: dict[str, Any] = {"rings": {}, "warn_above": BRIGHT_WARN, "warnings": []}
    for r in new_rings:
        allr: list[float] = []
        by_old: dict[str, list[float]] = {}
        for _pid, d in col.items():
            a = [v for s, v in d.items() if pick[s] == r]
            if not a:
                continue
            am = float(np.mean(a))
            for s, v in d.items():
                ro = pick[s]
                if ro in old_rings and v > 15 and am > 15:
                    by_old.setdefault(ro, []).append(am / v)
                    allr.append(am / v)
        med = round(float(np.median(allr)), 3) if allr else None
        out["rings"][r] = {
            "ratio": med,
            "points": len(allr),
            "by_old_ring": {k: round(float(np.median(v)), 3) for k, v in sorted(by_old.items())},
        }
        if med is not None and (med > BRIGHT_WARN or med < 1 / BRIGHT_WARN):
            out["warnings"].append(
                f"{r}: the object reads {med:.2f}x as bright as in the earlier rings on the same "
                f"points ({len(allr)} comparisons); the lighting differed between sessions. "
                + BRIGHT_ADVICE
            )
    return out


# --- the command ----------------------------------------------------------------------------


def preconditions(project: Project) -> tuple[str, list[str], list[str]]:
    """(main model, the rings, their frames): the project must be solved, the gate
    passed, and the solve, validate and masks up to date before photos can be added."""
    from turntable2mesh.colmap import tool
    from turntable2mesh.stages import solve, validate
    from turntable2mesh.stages.group import load_grouping

    g = load_grouping(project)
    if not g.confirmed:
        raise AddError("confirm the project's grouping first")
    vm = load_manifest(project, validate.NAME)
    if load_manifest(project, solve.NAME) is None or vm is None:
        raise AddError("the project has no solve yet: run `turntable2mesh run` first")
    colmap = tool.colmap_binary(project.config)
    sp = solve.cache_spec(project, solve.params_for(project), tool.version(colmap))
    if freshness(project, sp) != "done":
        raise AddError(
            "the project's solve isn't up to date: run `turntable2mesh run` first, "
            "so the photos are added to the model its outputs come from"
        )
    vs = validate.cache_spec(project, validate.params_for(project))
    if freshness(project, vs) != "done":
        raise AddError("validate isn't up to date: run `turntable2mesh run` first")
    if not (vm.summary.get("gate") or {}).get("pass"):
        raise AddError("the project's gate failed; photos are added only to a passed solve")
    old_rings = [r.id for r in g.rings]
    cur = masks_current(project, old_rings)
    stale = [r for r, st in cur.items() if st not in ("done", "code")]
    if stale:
        raise AddError(f"masks not up to date for {', '.join(stale)}: run `turntable2mesh run`")
    old_frames = [s for r in g.rings for s in r.frames]
    return str(vm.summary["main_model"]), old_rings, old_frames


def run_add(
    project: Project,
    folder: Path,
    gpu: int,
    rings_from: Path | None = None,
    yes: bool = False,
    copy: bool = False,
    workers: int | None = None,
) -> AddResult:
    from turntable2mesh.core import sources as S
    from turntable2mesh.stages import aids, backdrop, ingest, mask, previews, solve, validate
    from turntable2mesh.stages.group import load_grouping
    from turntable2mesh.stages.ingest import load_frames

    folder = folder.expanduser().resolve()
    out = report_dir(project)
    out.mkdir(parents=True, exist_ok=True)
    src = S.load_sources(project)
    resume = any(Path(a.folder) == folder for a in src.added)
    state_path = out / f"add-{_folder_id(folder)}.state.json"
    lines: list[str] = []
    if not resume:
        model, old_rings, old_frames = preconditions(project)
        before = snapshot(project, [f.stem for f in load_frames(project).frames], old_rings, model)
        atomic_write_json(
            state_path, {"folder": str(folder), "old_rings": old_rings, "before": before}
        )
        src, rec = S.add_folder(project, folder, copy=copy)
        lines.append(f"added {len(rec.files)} files from {folder}")
    elif not state_path.exists():
        raise AddError(f"{folder} was added before, but its add record is missing ({state_path})")
    state = json.loads(state_path.read_text())
    before, old_rings = state["before"], state["old_rings"]
    rec = next(a for a in src.added if Path(a.folder) == folder)
    rels = {f.rel for f in rec.files}

    times: dict[str, Any] = {}
    t = datetime.now()
    pending = rings_from.expanduser().resolve() if rings_from is not None else None
    r_ing = ingest.run(project, workers=workers, pending=pending)
    times["ingest"] = r_ing.summary.get("rendered")
    added = [f.stem for f in load_frames(project).frames if (f.raw or f.image) in rels]
    backdrop.run(project, gpu=gpu)
    aids.run(project)
    g = load_grouping(project)
    in_rings = (
        {s for r in g.rings for s in r.frames}
        | set(g.excluded)
        | {s for a in g.aids for s in a.frames}
    )
    taken: dict[str, Any] = {}
    if not set(added) <= in_rings:
        if rings_from is not None:
            taken = take_rings(project, rings_from.expanduser().resolve(), added)
            lines.append(
                f"rings taken from {taken['from']}: {', '.join(taken['rings'])}"
                + (
                    f"; prompts copied: {', '.join(taken['prompts_copied'])}"
                    if taken["prompts_copied"]
                    else ""
                )
            )
            if taken["no_clicks"]:
                where = (f"{taken['project']} has none for them" if taken["project"] else
                         f"{taken['from']} isn't in a project folder, so only its rings were "
                         "taken")  # fmt: skip
                lines.append(f"  no anchor clicks copied for {', '.join(taken['no_clicks'])}: "
                             f"{where}")  # fmt: skip
        else:
            blocks = propose_rings(project, added)
            atomic_write_text(out / "proposed.toml", blocks)
            if not yes:
                return AddResult(
                    report={},
                    lines=lines,
                    needs_input=(
                        f"rings proposed for the {len(added)} added photos: "
                        f"{out / 'proposed.toml'}\nCheck them; then run the same command again "
                        "with --yes to append them as they are, or with --rings-from "
                        f"{out / 'proposed.toml'} after editing that file"
                    ),
                )
            append_proposal(project, blocks)
            lines.append("proposed rings appended to grouping.toml")
        g = load_grouping(project)
        # free shots (image-mode rings) in rings proposed and appended here: their gain comes
        # from EXIF, so they decode again now that their rings are known (cached otherwise)
        r2 = ingest.run(project, workers=workers)
        if r2.status != "cached":
            r_ing = r2
            backdrop.run(project, gpu=gpu)
            aids.run(project)
    new_rings = [r.id for r in g.rings if r.id not in set(old_rings)]
    left = sorted(
        set(added)
        - {s for r in g.rings for s in r.frames}
        - set(g.excluded)
        - {s for a in g.aids for s in a.frames}
    )
    if left:
        raise AddError(
            f"{len(left)} added photo(s) are in no ring or exclusion of "
            f"grouping.toml (e.g. {left[0]})"
        )
    previews.run(project, gpu)
    miss = P.missing(project, new_rings)
    if miss:
        return AddResult(
            report={},
            lines=lines,
            needs_input=(
                f"anchor clicks needed for {', '.join(miss)}: turntable2mesh prompt {project.root}"
                "\nthen run the same add command again"
            ),
        )
    base = keep_base_fit(project)
    old_ok = masks_current(project, old_rings)
    bad = [r for r, st in old_ok.items() if st not in ("done", "code")]
    if bad:
        raise AddError(f"adding the photos changed earlier rings' mask inputs ({', '.join(bad)})")
    mres = mask.run(project, gpu, rings=new_rings)
    times["mask"] = {r.unit: r.status for r in mres}
    sres = solve.run(project)
    vres = validate.run(project)
    times["wall_s"] = round((datetime.now() - t).total_seconds(), 1)
    reg = sres.summary.get("register", {})
    checks = compare(project, before)
    gate = vres.summary.get("gate", {})
    model = str(vres.summary.get("main_model", before["model"]))
    bright = brightness(project, project.colmap_dir / "txt" / model, new_rings, old_rings)
    per_ring = _per_ring(project, model, new_rings)
    rep = {
        "folder": str(folder),
        "time": datetime.now().isoformat(timespec="seconds"),
        "added_photos": len(added),
        "new_rings": new_rings,
        "rings_taken": taken,
        "decode": {
            "white_balance": r_ing.summary.get("white_balance"),
            "exposure_scale": r_ing.summary.get("exposure_scale"),
            "added_gain_range": r_ing.summary.get("added_gain_range"),
            "exposure_groups": [
                x for x in r_ing.summary.get("exposure_groups", []) if x.get("added")
            ],
        },
        "round_base": base,
        "register": reg,
        "per_ring": per_ring,
        "not_registered": reg.get("not_registered", []),
        "checks": checks,
        "old_masks_current": masks_current(project, old_rings),
        "gate": gate,
        "mean_reproj_px": vres.summary.get("mean_reproj_px"),
        "brightness": bright,
        "times": times,
    }
    name = f"add-{_folder_id(folder)}"
    atomic_write_json(out / f"{name}.json", rep)
    text = describe(rep)
    atomic_write_text(out / f"{name}.txt", text + "\n")
    lines += text.splitlines()
    if not checks["ok"]:
        raise AddError(
            "after the add, earlier outputs changed (see "
            + str(out / f"{name}.txt")
            + "); this is a bug: report it before using the project"
        )
    return AddResult(report=rep, lines=lines)


def _folder_id(folder: Path) -> str:
    from turntable2mesh.core.hashing import digest

    return f"{folder.name}-{digest(str(folder))[:6]}"


def _per_ring(project: Project, model: str, rings: list[str]) -> dict:
    from turntable2mesh.colmap import model as M
    from turntable2mesh.colmap.geometry import project as cam_project
    from turntable2mesh.stages import validate
    from turntable2mesh.stages.group import load_grouping

    m = M.read_txt(project.colmap_dir / "txt" / model)
    by = m.by_name()
    row = {int(pid): k for k, pid in enumerate(m.point_ids.tolist())}
    g = {r.id: r for r in load_grouping(project).rings}
    gp = validate.gate_path(project)
    circ = json.loads(gp.read_text()).get("circularity", {}) if gp.exists() else {}
    out = {}
    for rid in rings:
        fr = g[rid].frames
        ims = [by[f"{s}.jpg"] for s in fr if f"{s}.jpg" in by]
        obs = [int(i.n_obs) for i in ims]
        errs: list[np.ndarray] = []  # reprojection error of every observation (px)
        for i in ims:
            ok = i.p3d >= 0
            X = m.xyz[[row[int(q)] for q in i.p3d[ok]]]
            x, y, _ = cam_project(m.cameras[i.camera], i.R, i.t, X)
            errs.append(np.hypot(x - i.xy[ok, 0], y - i.xy[ok, 1]))
        e = np.concatenate(errs) if errs else np.zeros(0)
        out[rid] = {
            "registered": len(ims),
            "frames": len(fr),
            "obs_per_frame": round(float(np.mean(obs)), 1) if obs else 0,
            "reproj_px": round(float(e.mean()), 3) if len(e) else None,
            "circularity": {
                k: (circ.get(rid) or {}).get(k) for k in ("radial_rel", "off_plane_rel")
            },
        }
    return out


def describe(rep: dict) -> str:
    c = rep["checks"]
    reg = rep["register"]
    yesno = {True: "yes", False: "NO"}
    lines = [
        f"added {rep['added_photos']} photos from {rep['folder']}; new rings: "
        + ", ".join(rep["new_rings"]),
        f"decode: set-wide WB and exposure scale kept ({rep['decode']['exposure_scale']}); "
        f"added gain {rep['decode']['added_gain_range']}",
        f"registered {reg.get('registered')} of {reg.get('new_frames')} new frames in "
        f"{len(reg.get('rounds', []))} round(s) ("
        + ", ".join(str(r["new_registered"]) for r in reg.get("rounds", []))
        + f"); {reg.get('held_frames')} frames held",
    ]
    for rid, r in rep["per_ring"].items():
        lines.append(
            f"  {rid}: {r['registered']}/{r['frames']} registered, "
            f"{r['obs_per_frame']} obs/frame, reprojection {r['reproj_px']} px"
            + (
                f", circle radial {r['circularity']['radial_rel']} off-plane "
                f"{r['circularity']['off_plane_rel']}"
                if (r.get("circularity") or {}).get("radial_rel") is not None
                else ", judged as an arc (turn = part)"
            )
        )
    nr = rep["not_registered"]
    lines.append(
        "not registered (in the flag list, class R; nothing else changes): "
        + (", ".join(nr) if nr else "none")
    )
    g = rep["gate"]
    lines.append(f"gate: {'PASS' if g.get('pass') else 'FAIL'} ({rep['mean_reproj_px']} px)")
    lines += [
        "checks against the state before the add:",
        "  old poses and camera bit-equal: "
        f"{yesno[not c['poses_moved'] and not c['cameras_changed']]}"
        f" ({c['counts']['poses']} frames)",
        f"  old proxies and ML copies byte-identical: {yesno[not c['proxies_changed']]} "
        f"({c['counts']['proxies']} files)",
        f"  old masks byte-identical: {yesno[not c['masks_changed']]} "
        f"({c['counts']['masks']} files)",
        f"  clicks and cuts (prompts/) untouched: {yesno[not c['prompts_changed']]} "
        f"({c['counts']['prompts']} files)",
        f"  grouping.toml only appended (comments kept): {yesno[c['grouping_appended_only']]}",
        "  earlier rings' masks still current (inputs unchanged): "
        f"{yesno[all(v in ('done', 'code') for v in rep['old_masks_current'].values())]}",
    ]
    code = [r for r, v in rep["old_masks_current"].items() if v == "code"]
    if code:
        lines.append(
            f"  note: {', '.join(code)}: masks made by an older mask version (inputs unchanged; "
            "held as they are); make the outputs with the stage commands below, which never "
            "re-mask"
        )
    b = rep["brightness"]
    lines.append(
        "brightness, new against earlier rings on shared points (report only): "
        + ", ".join(f"{r}: {v['ratio']}x ({v['points']})" for r, v in b["rings"].items())
    )
    lines += [f"  warning: {w}" for w in b["warnings"]]
    return "\n".join(lines)


def next_steps(project: Project, rep: dict) -> list[str]:
    """The closing lines of `add`. When earlier rings carry masks built with older code, the
    stage commands, not `run`: they make the outputs and never re-mask."""
    code = [r for r, v in (rep.get("old_masks_current") or {}).items() if v == "code"]
    root = project.root
    if not code:
        return [f"photos added. next: turntable2mesh run {root} --targets ..."]
    return [
        f"photos added. {', '.join(code)} keep masks built with older code (held as they are);",
        "next, the outputs with the stage commands (they never re-mask):",
        *(f"  turntable2mesh {c}" for c in (
            f"audit {root}", f"export {root} --target colmap", f"fullres {root}",
            f"flags {root}", f"splat {root} --variant rgba --gpu 0")),
    ]  # fmt: skip


def needs(text: str) -> NeedsInput:
    return NeedsInput(text)
