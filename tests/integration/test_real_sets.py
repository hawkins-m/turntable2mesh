"""Opt-in checks on the owner's private sample sets (pytest -m integration).

Needs projects already prepared under [paths] projects_root (`turntable2mesh prepare <set>`), named
after the photo folders. No images from these sets are stored in the repo; the fixtures below
are the owner's ground truth for the two shoots (2026-11-08): every ring's first frame, frame
count, side (placement) and per-side camera level, which rings share a camera position, and where
the object was flipped without moving the camera. The ring ids and height names are the current
proposal's (a camera height change alone starts a new side, `continues`
names the ring it carries on from, and heights are named by level). The tests never write into
a project folder: `group` runs on a copy in tmp_path.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from turntable2mesh.core.config import load_config

pytestmark = pytest.mark.integration

# proposal id -> (first frame, frames, owner's side, level)
FIGURE = {
    "A_low": ("IMG_3289", 29, "A", "low"),  # Av ring, incomplete; restarted as A_low_2
    "A_low_2": ("IMG_3319", 33, "A", "low"),
    "B_mid": ("IMG_3352", 40, "A", "mid"),
    "C_high": ("IMG_3392", 32, "A", "high"),
    "D_high": ("IMG_3424", 29, "B", "high"),
    "E_mid": ("IMG_3453", 28, "B", "mid"),
    "F_low": ("IMG_3481", 28, "B", "low"),
    "G_low": ("IMG_3510", 28, "C", "low"),
    "H_mid": ("IMG_3538", 24, "C", "mid"),
    "I_high": ("IMG_3563", 27, "C", "high"),
}
FIGURE_SHARED = [{"A_low", "A_low_2"}, {"C_high", "D_high"}, {"F_low", "G_low"}]
FIGURE_EXCLUDED = ["IMG_3318", "IMG_3509"]  # black frame, finger over the lens

GPU = {
    "A_high": ("IMG_3590", 38, "A", "high"),
    "O1": ("IMG_3631", 1, "", "single"),
    "O2": ("IMG_3634", 1, "", "single"),
    "B_mid": ("IMG_3635", 41, "A", "mid"),
    "C_low": ("IMG_3676", 41, "A", "low"),
    "D_low": ("IMG_3717", 51, "B", "low"),  # IMG_3717: flipped, camera not yet moved
    "E_mid": ("IMG_3768", 42, "B", "mid"),
    "F_high": ("IMG_3810", 41, "B", "high"),
}
GPU_SHARED = [{"C_low", "D_low"}]

# what `group` reads: copied (small files) or linked read-only (proxies, backdrop masks)
COPY = ["project.toml", "frames.json", "sources.json", "grouping.toml"]
COPY_MANIFESTS = ["ingest.json", "backdrop.json", "aids.json", "grouping.installed"]
LINK = ["10_proxy", "20_masks"]


def _project(name: str):
    from turntable2mesh.core.project import Project

    root = Path(load_config().get("paths", {}).get("projects_root", "~/scans")).expanduser()
    if not (root / name / "project.toml").exists():
        pytest.skip(f"project {name} not prepared under {root}")
    return Project.open(root / name)


def _copy_for_group(name: str, tmp: Path):
    """A throwaway project in tmp holding what `group` reads, so the run writes nothing into
    the real project (its manifests, reports and grouping.toml stay as they are)."""
    from turntable2mesh.core.project import Project

    src = _project(name).root
    dst = tmp / name
    (dst / "manifests").mkdir(parents=True)
    for f in COPY:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    for f in COPY_MANIFESTS:
        if (src / "manifests" / f).exists():
            shutil.copy2(src / "manifests" / f, dst / "manifests" / f)
    for d in LINK:
        if (src / d).exists():
            (dst / d).symlink_to(src / d)
    return Project.open(dst)


def _proposal(name: str, tmp: Path):
    from turntable2mesh.stages import group
    from turntable2mesh.stages.ingest import load_frames

    proj = _copy_for_group(name, tmp)
    group.run(proj, force=True)
    text = (group.report_dir(proj) / "proposed.toml").read_text()
    return group.parse_grouping(text, load_frames(proj).frames)


def _check(g, truth: dict, shared: list[set[str]]) -> None:
    by_id = {r.id: r for r in g.rings}
    assert list(by_id) == list(truth)
    for rid, (first, n, _side, level) in truth.items():
        r = by_id[rid]
        assert (r.frames[0], len(r.frames), r.level) == (first, n, level), rid
    video = [r for r in g.rings if r.mode == "video"]
    rank = {"low": 1, "mid": 2, "high": 3}
    for r in video:
        assert r.height == r.level, r.id  # heights are named by level
        # levels rank by camera height within the proposal's side (1 = lowest)
        side = sorted({rank[x.level] for x in video if x.side == r.side})
        assert r.level_rank == side.index(rank[r.level]) + 1, r.id
    for i, a in enumerate(video):
        for b in video[i + 1 :]:
            # never wrongly merged: rings on different owner sides get different sides
            if truth[a.id][2] != truth[b.id][2]:
                assert a.side != b.side, (a.id, b.id)
            # rings the owner says share a camera position share its height
            if any({a.id, b.id} <= s for s in shared):
                assert a.height == b.height, (a.id, b.id)
    # a split inside one owner side happens only at a height change, and names the ring before
    for prev, r in zip(video, video[1:], strict=False):
        same_owner_side = truth[prev.id][2] == truth[r.id][2]
        if same_owner_side and r.side != prev.side:
            assert r.level != prev.level and r.continues == prev.id, r.id
        else:
            assert r.continues == "", r.id


def test_figure_matches_owner_ground_truth(tmp_path):
    g = _proposal("binchoutan", tmp_path)
    _check(g, FIGURE, FIGURE_SHARED)
    by_id = {r.id: r for r in g.rings}
    assert by_id["A_low"].solve is False  # Av ring: kept for the Phase 2 exposure test
    assert all(r.solve for r in g.rings if r.id != "A_low")
    assert sorted(g.excluded) == FIGURE_EXCLUDED


def test_gpu_matches_owner_ground_truth(tmp_path):
    g = _proposal("msigeforcegtx1060", tmp_path)
    _check(g, GPU, GPU_SHARED)
    assert all(r.solve for r in g.rings)
    assert {r.mode for r in g.rings if r.id.startswith("O")} == {"image"}


# --- capture-aids fallback: a set without aids runs as before ---

CP7C = ["binchoutan-cp7b", "msigeforcegtx1060-cp7b"]  # the CP7c re-runs (mask VERSION 5)
# mid-ring frames that pass the plate foreground test (GPU: IMG_3688, IMG_3729, IMG_3730) are
# noted only in sets with a classified plate (option B), so bare proposals have none
SUSPECTS: dict[str, set[str]] = {"binchoutan-cp7b": set(), "msigeforcegtx1060-cp7b": set()}


@pytest.mark.parametrize("name", CP7C)
def test_phase1_set_falls_back_unchanged(name):
    """Read-only: the CP1 classifier finds no aids, the proposal equals Phase 1's, and every
    mask unit is still up to date under the CP1 cache keys (no re-mask)."""
    import numpy as np
    from PIL import Image

    from turntable2mesh.aids import chart
    from turntable2mesh.core import frame_cuts as FC
    from turntable2mesh.core import prompts as P
    from turntable2mesh.core.stage import freshness
    from turntable2mesh.stages import backdrop, group, mask
    from turntable2mesh.stages.ingest import load_frames

    proj = _project(name)
    frames = load_frames(proj).frames
    sigs = [group.signature(proj.root / f.ml) for f in frames]
    pos = [group.position_signature(proj.root / f.ml) for f in frames]
    fgs = [group.fg_signature(backdrop.fg_dir(proj) / f"{f.stem}.png") for f in frames]
    charts = {
        k: "chart"
        for k, f in enumerate(frames)
        if chart.detect(np.asarray(Image.open(proj.root / f.ml).convert("RGB"))).found
    }
    p = group.params_for(proj)
    assert charts == {}
    a = group.propose_with_aids(frames, sigs, p, pos, fgs, charts)
    assert a.aids == []
    b = group.propose(frames, sigs, p, pos)
    # a bare set's proposal is exactly Phase 1's
    assert group.render_toml(a, frames, "x") == group.render_toml(b, frames, "x")
    assert {frames[x.frames[0]].stem for x in a.suspects} == SUSPECTS[name]
    assert all(not x.evidence["boundary"] for x in a.suspects)
    g = group.load_grouping(proj)
    assert g.aids == []
    mp = mask.params_for(proj)
    for r in g.rings:  # per-frame cuts join the key when a ring has some (GPU A_high: 9)
        spec = mask.cache_spec(proj, r, mp, P.load(proj, r.id), cuts=FC.load(proj, r.id))
        assert freshness(proj, spec) == "done", r.id
