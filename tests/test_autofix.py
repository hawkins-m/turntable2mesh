"""Autofix loop (DESIGN.md §4.7) with a fake segmenter, solve, gate and audit.

The fake world: one ring of 12 frames (64 x 48). The object is a square; frames in `drop`
lose a part of it unless an automatic correction on that frame exists. A correction on a frame
in `pull` keeps turntable in every frame of its window (check (b) flags them). The audit flags
frames whose mask misses the part, with a 30-hit cluster there (`worse` frames: 60 hits once
corrected).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pytest
from PIL import Image

from turntable2mesh.core import prompts as P
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, UnitOutput, run_cached
from turntable2mesh.stages import autofix, backdrop, ingest, mask, solve
from turntable2mesh.stages.autofix import AutofixParams, Steps

N, W, H = 12, 64, 48
PART = (40, 10, 50, 20)  # x0, y0, x1, y1


@dataclass
class World:
    drop: set[int]
    pull: set[int] = field(default_factory=set)
    worse: set[int] = field(default_factory=set)
    gate_fails_with_auto: bool = False
    turntable: list[float] | None = None  # fit in the mask summary (cx, cy, a, b, t, roll)
    b_unchanged: set[int] = field(default_factory=set)  # (b)-flagged once corrected, not changed
    fix_limit: int | None = None  # fix at most this many corrections per round (lowest frames)
    calls: dict = field(default_factory=lambda: {"mask": 0, "solve": 0})
    masked_from: str | None = None  # digest of the prompts the masks were last made from


def stems() -> list[str]:
    return [f"IMG_{k:04d}" for k in range(N)]


@pytest.fixture
def project(tmp_path, isolated_config):
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    frames = []
    for k, s in enumerate(stems()):
        ml = proj.ml_dir / f"{s}.jpg"
        ml.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (W, H), (90, 90, 200)).save(ml)
        fg = backdrop.fg_dir(proj) / f"{s}.png"
        fg.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (W, H), 255).save(fg)
        frames.append(
            ingest.Frame(
                stem=s,
                kind="image",
                exif=ingest.ExifInfo(time=k * 6.0),
                proxy=proj.rel(ml),
                ml=proj.rel(ml),
                proxy_size=(W, H),
            )
        )
    ff = ingest.FramesFile(
        white_balance=[1, 1, 1, 1],
        white_balance_spread=0,
        exposure_scale=1,
        exposure_stat=0,
        lens_groups={},
        warning_counts={},
        frames=frames,
    )
    proj.frames_json.write_text(ff.model_dump_json())
    run_cached(
        proj,
        CacheSpec("ingest", 1, ingest.IngestParams(), {}, {}),
        lambda: UnitOutput([proj.frames_json]),
    )
    proj.grouping_toml.write_text(
        f'confirmed = true\n[[ring]]\nid = "R"\nside = "A"\nframes = ["IMG_0000-IMG_{N - 1:04d}"]\n'
    )
    P.save(
        proj,
        P.RingPrompts(
            ring="R",
            anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)], neg=[(0.05, 0.95)])],
        ),
    )
    proj.meta["params"]["mask"] = {"window_frames": 2}
    proj.save_meta()
    return proj


def fake_steps(world: World) -> Steps:
    def run_mask(project: Project, rings: list[str]) -> None:
        world.calls["mask"] += 1
        rp = P.load(project, "R")
        world.masked_from = rp.digest
        auto = [c for c in rp.corrections if c.source.startswith("auto")]
        fixed = set()
        for src in {c.source for c in auto}:
            fr = sorted(c.frame for c in auto if c.source == src)
            fixed |= set(fr[: world.fix_limit] if world.fix_limit else fr)
        pulled = set()
        for c in auto:
            if c.frame in world.pull:
                pulled |= {(c.frame + d) % N for d in range(-2, 3)}
        rd = mask.ring_dir(project, "R") / "final"
        rd.mkdir(parents=True, exist_ok=True)
        outs = []
        for k, s in enumerate(stems()):
            m = np.zeros((H, W), bool)
            m[8:40, 10:50] = True
            if k in world.drop and k not in fixed:
                m[PART[1] : PART[3], PART[0] : PART[2]] = False
            if k in pulled:
                m[40:, :] = True
            Image.fromarray(m.astype(np.uint8) * 255).save(rd / f"{s}.png")
            outs.append(rd / f"{s}.png")
        b = sorted(pulled | (world.b_unchanged if auto else set()))
        summary = {"flag_a": [], "flag_b": [f"{k}:dip" for k in b], "flag_w": []}
        summary["turntable"] = world.turntable
        run_cached(
            project,
            CacheSpec("mask", 3, mask.MaskParams(), {"prompts": rp.digest}, {}, unit="R"),
            lambda: UnitOutput(outs, summary=summary),
            force=True,
        )

    def run_solve(project: Project) -> None:
        world.calls["solve"] += 1
        # regression (CP7b): the re-solve must use masks made from the current prompts; a
        # rejected correction must not survive in a mask
        assert world.masked_from == P.load(project, "R").digest, "masks out of step with prompts"
        d = project.colmap_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.txt").write_text(P.load(project, "R").digest)
        run_cached(
            project,
            CacheSpec("solve", 2, solve.SolveParams(), {"p": P.load(project, "R").digest}, {}),
            lambda: UnitOutput([d / "model.txt"]),
            force=True,
        )

    def run_validate(project: Project) -> dict:
        auto = any(c.source.startswith("auto") for c in P.load(project, "R").corrections)
        ok = not (world.gate_fails_with_auto and auto)
        return {"main_model": "0", "gate": {"pass": ok}, "well_registered": N}

    def run_audit(project: Project) -> dict:
        rp = P.load(project, "R")
        corrected = {c.frame for c in rp.corrections if c.source.startswith("auto")}
        rows = []
        for k, s in enumerate(stems()):
            f = np.asarray(Image.open(mask.ring_dir(project, "R") / "final" / f"{s}.png")) > 127
            dropped = not f[PART[1] : PART[3], PART[0] : PART[2]].any()
            hits = (60 if k in world.worse and k in corrected else 30) if dropped else 0
            if k in world.worse and k in corrected:
                dropped, hits = True, 60
            pts = [[PART[0] + i % 10, PART[1] + i // 10] for i in range(hits)]
            cl = [{"hits": hits, "bbox": list(PART), "points": pts}] if hits else []
            rows.append(
                {
                    "ring": "R",
                    "frame": k,
                    "stem": s,
                    "pose_unreliable": False,
                    "red_hits": hits,
                    "flag": bool(cl),
                    "clusters": cl,
                }
            )
        return {"frames": rows}

    return Steps(run_mask, run_solve, run_validate, run_audit)


def prepare(project: Project, steps: Steps) -> None:
    steps.mask(project, ["R"])
    steps.solve(project)


def auto_frames(project: Project, source: str | None = None) -> list[int]:
    return sorted(
        c.frame
        for c in P.load(project, "R").corrections
        if c.source.startswith("auto") and (source is None or c.source == source)
    )


def test_corrections_fix_drops_and_land_in_the_prompts_file(project):
    world = World(drop={3, 4, 5})
    steps = fake_steps(world)
    prepare(project, steps)
    res = autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert [r.get("n_flagged") for r in rep["rounds"]] == [3, 0]
    assert rep["stop"] == "nothing to correct"
    assert auto_frames(project, "auto:1") == [3, 4, 5]
    c = P.load(project, "R").corrections[0]
    assert c.pos and all(0 <= x <= 1 and 0 <= y <= 1 for x, y in c.pos)
    assert (project.reports_dir / "autofix" / "round1_sheet.jpg").exists()
    assert not (project.root / "70_autofix").exists()  # snapshots cleaned up
    # the next run finds the stage up to date
    assert autofix.run(project, 0, steps=steps).status == "cached"
    assert res.summary["n_flagged"] == [3, 0]
    # automatic corrections can be removed by hand: the file stays valid
    raw = json.loads(P.prompts_path(project, "R").read_text())
    raw["corrections"] = [c for c in raw["corrections"] if c["frame"] != 4]
    P.prompts_path(project, "R").write_text(json.dumps(raw))
    assert auto_frames(project) == [3, 5]


def test_round_limit(project):
    world = World(drop={1, 2, 3, 4, 5, 6}, fix_limit=2)
    steps = fake_steps(world)
    prepare(project, steps)
    # half the frames, one place: a systematic pattern (test_autofix_pattern); run the rounds
    autofix.run(project, 0, params=AutofixParams(stop_on_pattern=False), steps=steps)
    rep = autofix.load_report(project)
    assert [r["round"] for r in rep["rounds"]] == [0, 1, 2]
    assert [r["n_flagged"] for r in rep["rounds"]] == [6, 4, 2]
    assert rep["stop"] == "round limit (2)"
    assert world.calls["solve"] == 1 + 2


def test_correction_that_pulls_in_turntable_is_rejected(project):
    world = World(drop={4, 9}, pull={9})
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert [(x["frame"], x["new_flags"]["b"]) for x in rep["rejected"]] == [(9, [7, 8, 9, 10, 11])]
    assert auto_frames(project) == [4]  # 9 rejected, and not retried in round 2
    assert rep["final"]["flagged"] == {"R": [9]}
    assert (project.reports_dir / "autofix" / "rejected_sheet.jpg").exists()


def test_failed_gate_restores_pre_correction_masks(project):
    world = World(drop={3}, gate_fails_with_auto=True)
    steps = fake_steps(world)
    prepare(project, steps)
    final = mask.ring_dir(project, "R") / "final" / "IMG_0003.png"
    before = final.read_bytes()
    autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert rep["stop"] == "round 1 failed the gate"
    assert auto_frames(project) == []
    assert final.read_bytes() == before
    assert (project.colmap_dir / "model.txt").read_text() == P.load(project, "R").digest


def test_worse_frame_is_rolled_back(project):
    world = World(drop={3, 8}, worse={3})
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert rep["rounds"][1]["worse"] == {"R": [3]}
    assert [(x["frame"], x["round"]) for x in rep["rollbacks"]] == [(3, 2)]
    assert auto_frames(project) == [8]
    assert rep["final"]["flagged"] == {"R": [3]}


def test_no_main_model_skips(project):
    world = World(drop={3})
    steps = fake_steps(world)
    prepare(project, steps)
    steps.validate = lambda p: {"main_model": None, "gate": {"pass": False}}
    autofix.run(project, 0, steps=steps)
    assert autofix.load_report(project)["stop"] == "no main model"
    assert auto_frames(project) == []


def test_new_flag_on_an_unchanged_frame_is_ignored(project):
    """(b) compares a frame with its neighbours: an anchor next to corrected frames can look
    like a dip without changing. That isn't the correction's doing."""
    world = World(drop={4, 5}, b_unchanged={6})
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert rep["rejected"] == []
    assert rep["ignored_flags"][0]["ignored"]["b"] == [6]
    assert auto_frames(project) == [4, 5]


TT = [32.0, 44.0, 30.0, 3.0, 2.0, 0.0]  # a flat ellipse along the bottom rows (y ~41-48)


def test_no_clicks_in_the_rim_band():
    """2a: clicks that would land in the turntable rim band aren't placed; the frame goes to
    review, and its other clicks stay."""
    from turntable2mesh.stages.autofix import corrections_from_audit, rim_band

    band = rim_band(TT, (H, W), 1.0, AutofixParams(rim_inside_px=3, rim_outside_px=2))
    assert band[46, 32] and not band[20, 32]
    rp = P.RingPrompts(ring="R", anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)])])
    on_rim = [[30 + i % 5, 44 + i // 5] for i in range(20)]  # 20 hits on the rim
    off_rim = [[40 + i % 10, 10 + i // 10] for i in range(30)]
    rows = [
        {"ring": "R", "frame": 3, "flag": True, "clusters": [{"hits": 20, "points": on_rim}]},
        {
            "ring": "R",
            "frame": 5,
            "flag": True,
            "clusters": [{"hits": 30, "points": off_rim}, {"hits": 20, "points": on_rim}],
        },
    ]
    final = np.zeros((H, W), bool)
    corr, _, review = corrections_from_audit(
        rows, {"R": rp}, {"R": (W, H)}, lambda r, k: final, 1, AutofixParams(),
        band={"R": band},
    )  # fmt: skip
    assert [c.frame for c in corr["R"]] == [5]  # frame 3 had only rim clicks
    assert all(not band[int(y * H), int(x * W)] for x, y in corr["R"][0].pos)
    assert [(r["frame"], r["kind"]) for r in review] == [
        (3, "clicks near turntable"),
        (5, "clicks near turntable"),
    ]


def test_rim_gain_rolls_back_and_keeps_a_candidate(project):
    """2b: a correction that adds kept pixels in the rim band is rolled back; the frame's
    candidate mask is stored, and accepting it puts the correction back."""
    project.meta["params"]["autofix"] = {"rim_inside_px": 3, "rim_outside_px": 2, "rim_gain_px": 50}
    project.save_meta()
    world = World(drop={4, 9}, pull={9}, turntable=TT)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert [x["frame"] for x in rep["rejected"]] == [9]
    assert auto_frames(project) == [4]
    items = autofix.review_items(project)
    cands = [r for r in items if r["kind"] == "possible turntable"]
    assert sorted(r["frame"] for r in cands) == [7, 8, 9, 10, 11]
    assert all((project.root / r["candidate"]).exists() for r in cands)
    assert all([c["frame"] for c in r["corrections"]] == [9] for r in cands)
    assert any(
        p.name.startswith("review_sheet") for p in (project.reports_dir / "autofix").iterdir()
    )
    # one click: accept frame 9's candidate -> its correction is back in the prompts file
    autofix.decide(project, "R", 9, accept=True)
    srcs = [c.source for c in P.load(project, "R").corrections if c.frame == 9]
    assert srcs == ["accepted:auto:1"]
    autofix.decide(project, "R", 7, accept=False)
    st = {r["frame"]: r["status"] for r in autofix.review_items(project)}
    assert st[9] == "accepted" and st[7] == "rejected" and st[8] == "pending"
    with pytest.raises(ValueError):
        autofix.decide(project, "R", 9, accept=True)
    # decisions live in review.json, not in the stage's outputs: autofix stays up to date
    # (the accepted correction reaches the masks through the mask stage's prompts digest)
    assert autofix.run(project, 0, steps=steps).status == "cached"


def test_unsettled_guard_drops_the_rounds_corrections_and_remasks(project):
    """When the reject passes run out, the masks must still match the prompts file: the
    round's remaining corrections in that ring are dropped and the ring re-masked."""
    project.meta["params"]["autofix"] = {"max_reject_passes": 1}
    project.save_meta()
    world = World(drop={4, 9}, pull={9})
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert sorted(x["frame"] for x in rep["rejected"]) == [4, 9]
    assert auto_frames(project) == []
    final = np.asarray(Image.open(mask.ring_dir(project, "R") / "final" / "IMG_0004.png")) > 127
    assert not final[PART[1] : PART[3], PART[0] : PART[2]].any()  # mask matches: no correction


def test_candidate_links_every_rejected_correction_that_made_it(project):
    """Two neighbouring corrections pulled the rim in together: the candidate of a frame
    both cover needs both back when accepted."""
    project.meta["params"]["autofix"] = {"rim_inside_px": 3, "rim_outside_px": 2, "rim_gain_px": 50}
    project.save_meta()
    world = World(drop={4, 5}, pull={4, 5}, turntable=TT)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    cands = {
        r["frame"]: r for r in autofix.review_items(project) if r["kind"] == "possible turntable"
    }
    assert sorted(c["frame"] for c in cands[4]["corrections"]) == [4, 5]
    assert [c["frame"] for c in cands[2]["corrections"]] == [4]
    stored = cands[4]["corrections"]
    autofix.decide(project, "R", 4, accept=True)
    restored = [c for c in P.load(project, "R").corrections if c.source.startswith("accepted")]
    assert auto_frames(project) == []
    # exactly the set that made the candidate: same frames and clicks, nothing else
    key = lambda c: (c["frame"], c["pos"], c["neg"])  # noqa: E731
    want = sorted(key(c) for c in stored)
    got = sorted(key(c.model_dump(mode="json")) for c in restored)
    assert got == want
    assert all(c.source == "accepted:auto:1" for c in restored)


@pytest.mark.parametrize(
    "world_kw, params",
    [
        ({"drop": {4, 9}, "pull": {9}}, {}),  # one (b) rejection
        ({"drop": {2, 5, 9}, "pull": {2, 9}}, {}),  # rejections in two rings of windows
        ({"drop": {4, 9}, "pull": {9}}, {"max_reject_passes": 1}),  # guard doesn't settle
        (
            {"drop": {4, 5, 9}, "pull": {4, 5}, "turntable": TT},
            {"rim_inside_px": 3, "rim_outside_px": 2, "rim_gain_px": 50},
        ),  # rim candidates from several corrections
    ],
)
def test_resolve_never_sees_a_rejected_correction(project, world_kw, params):
    """Regression (CP7b): after any reject pass, the masks the re-solve uses match the
    current prompts files (the fake solve asserts it), and no rejected correction is left."""
    if params:
        project.meta["params"]["autofix"] = params
        project.save_meta()
    world = World(**world_kw)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    rep = autofix.load_report(project)
    assert rep["rejected"]
    left = {(c.frame, c.source) for c in P.load(project, "R").corrections}
    assert not left & {(x["frame"], f"auto:{x['round']}") for x in rep["rejected"]}


def _with_auto(project, frames):
    rp = P.load(project, "R")
    rp.corrections = [P.Correction(frame=k, pos=[(0.7, 0.3)], source="auto:1") for k in frames] + [
        P.Correction(frame=7, pos=[(0.6, 0.3)], source="user")
    ]
    P.save(project, rp)
    return rp


def test_owner_edit_drops_auto_corrections_within_the_window(project):
    """Decision 2026-11-09 (rejects excluded since 2026-11-10): an owner edit (picker save,
    review accept) drops the
    automatic corrections within the window (+/-2 in the test project) of the edited frame,
    wrapping around the ring; the others stay."""
    _with_auto(project, [1, 3, 6, 11])
    rp = P.load(project, "R")
    rp.anchors[0].pos.append((0.4, 0.4))  # owner edits frame 0 (the anchor)
    dropped = autofix.save_owner_edit(project, rp)
    assert sorted(c.frame for c in dropped) == [1, 11]  # 11 is 1 frame from 0 around the ring
    assert auto_frames(project) == [3, 6]
    assert [c.frame for c in P.load(project, "R").corrections if c.source == "user"] == [7]
    # an unchanged save drops nothing
    assert autofix.save_owner_edit(project, P.load(project, "R")) == []
    # a new user cut on frame 5: auto corrections at 3 and 6 are within 2 frames
    rp = P.load(project, "R")
    rp.corrections.append(P.Correction(frame=5, cut=[[(0.1, 0.1), (0.2, 0.1), (0.2, 0.2)]]))
    autofix.save_owner_edit(project, rp)
    assert auto_frames(project) == []


def test_review_accept_is_an_owner_edit_reject_is_not(project):
    """Accepting a candidate changes the mask, so automatic corrections within the window
    (+/-2) of the frame are dropped and recomputed; "keep current" (a reject) changes nothing
    (decision 2026-11-10, superseding the reject part of 2026-11-09)."""
    project.meta["params"]["autofix"] = {"rim_inside_px": 3, "rim_outside_px": 2, "rim_gain_px": 50}
    project.save_meta()
    world = World(drop={4, 9}, pull={9}, turntable=TT)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    assert auto_frames(project) == [4]
    rp = P.load(project, "R")
    rp.corrections += [
        P.Correction(frame=1, pos=[(0.5, 0.5)], source="auto:1"),
        P.Correction(frame=10, pos=[(0.5, 0.5)], source="auto:1"),
    ]
    P.save(project, rp)
    autofix.decide(project, "R", 11, accept=False)  # 1 and 10 are within 2 frames: kept
    assert auto_frames(project) == [1, 4, 10]
    autofix.decide(project, "R", 9, accept=True)  # 10 is 1 frame away: dropped
    assert auto_frames(project) == [1, 4]


def test_report_logs_every_correction_exactly(project):
    """Owner, 2026-11-09: the report keeps the exact prompts of every correction it made,
    with its fate, so any of them can be restored after the snapshots are deleted (figure
    CP7b B_mid f9-f11 couldn't be)."""
    project.meta["params"]["autofix"] = {"rim_inside_px": 3, "rim_outside_px": 2, "rim_gain_px": 50}
    project.save_meta()
    world = World(drop={4, 9}, pull={9}, turntable=TT)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    log = autofix.load_report(project)["corrections_log"]
    assert sorted((e["frame"], e["round"], e["status"]) for e in log) == [
        (4, 1, "kept"),
        (9, 1, "rejected"),
    ]
    by = {e["frame"]: e for e in log}
    assert by[9]["why"]
    # exact: the kept one is the prompts file's correction, field for field
    [kept] = [c for c in P.load(project, "R").corrections if c.frame == 4]
    assert autofix.restore_correction(by[4]) == kept
    assert kept.pos  # real clicks, not just a frame number
    # the rejected one is exactly what its candidate would restore
    cand = next(r for r in autofix.load_report(project)["review"] if r.get("candidate"))
    assert autofix.restore_correction(by[9]).model_dump(mode="json") == cand["corrections"][0]


def test_corrections_log_statuses():
    rp = P.RingPrompts(
        ring="R",
        anchors=[P.FramePrompt(frame=0, pos=[(0.5, 0.5)])],
        corrections=[P.Correction(frame=1, pos=[(0.1, 0.1)], source="auto:1")],
    )

    def placed(frame, rnd, x=0.1):
        c = P.Correction(frame=frame, pos=[(x, x)], source=f"auto:{rnd}")
        return {"ring": "R", "round": rnd} | c.model_dump(mode="json")

    rounds = [
        {"round": 1, "outcome": "kept (5 -> 3 flagged)"},
        {"round": 2, "outcome": "no improvement (3 -> 3): round undone"},
        {"round": "final rollback", "outcome": "gate failed: restored the state before this pass"},
    ]
    log = autofix.corrections_log(
        [placed(1, 1), placed(2, 1), placed(3, 1), placed(5, 2), placed(1, 1, x=0.2)],
        rounds,
        [{"ring": "R", "frame": 2, "round": 1, "new_flags": {"b": [2]}}],
        [{"ring": "R", "frame": 3, "correction_round": 1, "round": "final"}],
        {"R": rp},
    )
    assert [(e["frame"], e["status"]) for e in log] == [
        (1, "kept"),
        (2, "rejected"),
        (3, "rolled back"),
        (5, "undone"),
        (1, "removed"),  # same frame and source, different clicks: not the kept one
    ]
    # a failed final rollback pass undoes only that pass, never the numbered rounds
    assert autofix.undone_rounds({"rounds": rounds}) == {2}


def test_keep_current_never_drops_corrections_and_does_not_loop(project):
    """Owner, 2026-11-10 (supersedes the reject part of 2026-11-09): "keep current" (a reject)
    is not a mask edit. Figure CP7c: four rejects dropped 27 automatic corrections from the
    prompts; the next run recomputed them, the guard blocked the same clicks and the same
    items came back, so rejecting them again looped."""
    project.meta["params"]["autofix"] = {"rim_inside_px": 3, "rim_outside_px": 2, "rim_gain_px": 50}
    project.meta["params"]["mask"] = {"window_frames": 3}
    project.save_meta()
    world = World(drop={4, 9}, pull={9}, turntable=TT)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    assert auto_frames(project) == [4]
    pending = [r for r in autofix.review_items(project) if r["status"] == "pending"]
    near = sorted({r["frame"] for r in pending})
    assert any(abs(f - 4) <= 3 for f in near), near  # an item within the window of f4's fix
    before = P.load(project, "R").digest
    for f in near:
        autofix.decide(project, "R", f, accept=False)
    assert P.load(project, "R").digest == before  # keep current changes nothing
    assert auto_frames(project) == [4]
    prepare(
        project, steps
    )  # the next `turntable2mesh run`: mask and solve from the prompts, then autofix
    autofix.run(project, 0, steps=steps)
    assert auto_frames(project) == [4]
    assert not [r for r in autofix.review_items(project) if r["status"] == "pending"]


def test_accept_matches_corrections_by_content_not_source(project):
    """Figure B_mid:17 (2026-11-10): the prompts already held an `accepted:auto:1` correction
    on the candidate's frame from an earlier run, with different clicks; the accept skipped the
    candidate's correction (matched on frame and source) while marking the item accepted."""
    project.meta["params"]["autofix"] = {"rim_inside_px": 3, "rim_outside_px": 2, "rim_gain_px": 50}
    project.save_meta()
    world = World(drop={4, 9}, pull={9}, turntable=TT)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    key = autofix.content_key
    cand = next(r for r in autofix.review_items(project) if r.get("corrections"))
    [want] = [P.Correction.model_validate(c) for c in cand["corrections"]]
    other = P.Correction(frame=want.frame, pos=[(0.11, 0.22)], source="accepted:auto:1")
    rp = P.load(project, "R")
    rp.corrections.append(other)  # same frame and source label, different clicks
    P.save(project, rp)
    autofix.decide(project, "R", cand["frame"], accept=True)
    acc = [c for c in P.load(project, "R").corrections if c.source == "accepted:auto:1"]
    assert sorted(key(c) for c in acc) == sorted([key(want), key(other)])
    # a neighbour whose candidate holds the same correction: accepting it adds nothing again
    nb = next(
        r
        for r in autofix.review_items(project)
        if r["status"] == "pending"
        and any(key(P.Correction.model_validate(c)) == key(want) for c in r.get("corrections", []))
    )
    autofix.decide(project, "R", nb["frame"], accept=True)
    assert len([c for c in P.load(project, "R").corrections if c.source.startswith("acc")]) == 2


# --- the gate's reason and cancel ---------------------------


def test_a_gate_failure_masks_cant_fix_skips_autofix_until_resolved(project):
    from turntable2mesh.core.stage import load_manifest

    world = World(drop={3})
    steps = fake_steps(world)
    prepare(project, steps)
    calls = dict(world.calls)
    fails = {"one_model": True, "registered_ok": True, "circularity_ok": False,
             "reproj_ok": True, "pass": False}  # fmt: skip
    steps.validate = lambda p: {"main_model": "0", "gate": fails, "bad_rings": ["H_mid"]}
    res = autofix.run(project, 0, steps=steps)
    assert res.status == "skipped"
    assert (
        "ring circularity (the camera path) (H_mid), which masks can't change"
        in (res.summary["skip_reason"])
    )
    assert res.warnings and "owner's to resolve" in res.warnings[0]
    assert world.calls == calls  # nothing re-masked or re-solved
    assert auto_frames(project) == [] and load_manifest(project, autofix.NAME) is None
    # the owner resolves it (a part-turn mark): the next run starts autofix
    steps.validate = fake_steps(world).validate
    assert autofix.run(project, 0, steps=steps).status == "done"
    assert auto_frames(project) == [3]


def test_masks_cant_fix_names_only_geometry_checks():
    def gate(**bad):
        g = {"one_model": True, "registered_ok": True, "circularity_ok": True, "reproj_ok": True}
        g |= bad
        return {"gate": g | {"pass": all(g.values())}}

    assert autofix.masks_cant_fix(gate()) == []
    assert autofix.masks_cant_fix(gate(reproj_ok=False)) == []  # masks may move it: autofix runs
    assert autofix.masks_cant_fix(gate(one_model=False, registered_ok=False)) == [
        "one_model",
        "registered_ok",
    ]
    assert autofix.masks_cant_fix({"gate": {"pass": False}}) == []  # no main model: its own stop


def test_cancel_mid_round_restores_the_snapshot(project):
    from turntable2mesh.core.cancel import Cancelled

    world = World(drop={3})
    steps = fake_steps(world)
    prepare(project, steps)
    final = mask.ring_dir(project, "R") / "final" / "IMG_0003.png"
    before, model = final.read_bytes(), (project.colmap_dir / "model.txt").read_text()
    real_solve = steps.solve

    def cancelled_solve(p):
        (p.colmap_dir / "model.txt").write_text("half written")
        raise Cancelled("SIGTERM")

    steps.solve = cancelled_solve
    with pytest.raises(Cancelled):
        autofix.run(project, 0, steps=steps)
    assert final.read_bytes() == before  # round 1's re-mask undone
    assert auto_frames(project) == []  # and its corrections
    assert (project.colmap_dir / "model.txt").read_text() == model
    steps.solve = real_solve  # the next run starts from the state before autofix
    assert autofix.run(project, 0, steps=steps).status == "done"


def _validate_gate(project: Project, gate: dict) -> None:
    from turntable2mesh.core.hashing import atomic_write_json
    from turntable2mesh.core.stage import load_manifest, manifest_path

    m = load_manifest(project, "autofix").model_copy(
        update={"stage": "validate", "summary": {"gate": gate}, "warnings": []}
    )
    atomic_write_json(manifest_path(project, "validate"), m.model_dump(mode="json"))


def test_cached_summary_says_what_is_true_after_the_gate_was_fixed_outside(project):
    """The Radeon: autofix stopped on a failed gate, then a part-turn mark made validate pass;
    the cached summary must not keep saying the gate fails (owner, 2026-11-22 night)."""
    from turntable2mesh.core.stage import load_manifest

    world = World(drop={3}, gate_fails_with_auto=True)
    steps = fake_steps(world)
    prepare(project, steps)
    autofix.run(project, 0, steps=steps)
    _validate_gate(project, {"pass": True})
    res = autofix.run(project, 0, steps=steps)
    assert res.status == "cached"
    assert res.summary["stop"].startswith("not run since it stopped (round 1 failed the gate")
    assert "the gate passes now, without autofix" in res.summary["stop"]
    assert res.summary["stop_then"] == "round 1 failed the gate"
    assert not any("pre-correction masks restored" in w for w in res.warnings)
    disk = load_manifest(project, "autofix")
    assert disk.summary == res.summary and disk.warnings == res.warnings  # status reads this
    again = autofix.run(project, 0, steps=steps)  # unchanged, not nested
    assert again.summary == res.summary and again.warnings == res.warnings
    _validate_gate(project, {"pass": False})  # failing as it did: the old stop is true again
    back = autofix.run(project, 0, steps=steps)
    assert back.summary["stop"] == "round 1 failed the gate" and "stop_then" not in back.summary
    assert back.warnings == ["autofix: round 1 failed the gate; pre-correction masks restored"]


def test_as_of_now_names_the_checks():
    then = {"one_model": True, "registered_ok": True, "circularity_ok": False, "pass": False}
    s = {"stop": "round 1 failed the gate", "final": {"gate": {"gate": then}}}
    w = ["autofix: round 1 failed the gate; pre-correction masks restored"]
    now = autofix.as_of_now(s, w, {**then, "circularity_ok": True, "pass": True})
    assert "on ring circularity (the camera path)" in now[0]["stop"]
    fails = autofix.as_of_now(s, w, {**then, "circularity_ok": True, "reproj_ok": False})
    assert "the gate now fails on reprojection error" in fails[0]["stop"]
    assert autofix.as_of_now(s, w, then) is None  # same failure: nothing to change
    assert autofix.as_of_now({"stop": "round limit (3)"}, [], {"pass": True}) is None
