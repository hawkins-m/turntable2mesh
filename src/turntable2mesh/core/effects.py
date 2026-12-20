"""Why a unit is stale, and what a code change can do to its outputs.

`classify()` sorts a unit whose recomputed key no longer matches into "inputs" or "code".
For "code", `bump_effect()` says what the change can do to this project's outputs, from the
declared effect of every stage-version bump in between:

- "none": proven not to change outputs;
- "may": the default for anything unproven (and for tool-version changes and settings added
  without a version bump);
- "may, when <condition>": a cheap test on the project decides (e.g. "only frames with cuts");
- "fix": the old output is wrong (a bug fix, not an improvement): a deliberate declaration with a
  reason string, optionally only when a condition holds.

Code-only staleness that isn't a fix reads "older code" in status ("built with older code"): the
unit's inputs and outputs are unchanged, so nothing downstream is stale because of it. Process
(the `run` orchestration from the terminal, and the app's Process screen) leaves such units as
they are unless chosen (`--include <unit>`, `--code-changes run`); explicit stage commands re-run
as before. A fix reads "stale" and Process re-runs it, with the declared reason shown.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, Manifest, changed_inputs, outputs_unchanged

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Effect:
    kind: Literal["none", "may", "may_when", "fix"]
    when: str = ""  # a key of CONDITIONS: for may_when; for fix, only when it holds
    evidence: str = ""
    reason: str = ""  # fix only (required): what was wrong, shown in status and the app

    def __post_init__(self) -> None:
        if self.kind == "fix" and not self.reason.strip():
            raise ValueError("a fix declaration needs a reason (what the old output got wrong)")
        if self.kind == "may_when" and not self.when:
            raise ValueError("may_when needs a condition")


# (stage, unit or "*", version) -> the effect of the bump from version - 1 to version.
# Anything not listed is "may" (unproven).
EFFECTS: dict[tuple[str, str, int], Effect] = {
    ("export", "fullres", 2): Effect(
        "may_when", "mask_upsample_not_nearest",
        "guided-filter upsampling and alpha/ apply only with mask_upsample guided or conservative; "
        "nearest is the export before guided edges, exactly. Byte test on "
        "binchoutan-cp7b (2026-11-20): 1,084 of 1,085 files identical, the other the provenance "
        "report"),
    ("export", "fullres", 3): Effect(
        "may_when", "has_cuts",
        "frames with per-frame cuts are re-cleared from the uncut mask; frames without cuts are "
        "written as before"),
    ("export", "fullres", 4): Effect(
        "fix", "has_exposure_gains",
        "frames with an exposure gain in frames.json (shot at a different exposure) are decoded "
        "with it, as their proxies always were; frames without one are written byte for byte as "
        "before (test_fullres: the scale is unchanged for them)",
        reason="version 3 dropped each frame's exposure gain, so frames shot at another "
        "exposure went out too bright or too dark (up to 3x on the Radeon)"),
    ("splat", "*", 2): Effect(
        "may", "", "masks from the export's soft alpha; not yet proven on a project"),
    # declared 2026-11-20 for the bumps merged before the declare-each-bump rule; no byte-level
    # evidence for any of them, so all "may"
    ("flags", "*", 2): Effect("may", "", "point-free drops (check (a)) stay B / C candidates"),
    ("flags", "*", 3): Effect("may", "", "class C is information only"),
    ("flags", "*", 4): Effect(
        "may_when", "round_base_detected",
        "frames with a large round-base addition are listed (information only); without a "
        "round base the list is unchanged"),
    ("flags", "*", 5): Effect(
        "fix",
        reason="version 4 flagged 273 of 473 MSI frames and 119 of 575 Radeon frames, nearly all "
        "of them not mask faults (cardboard prop, support box, a round shroud along the rim, "
        "points with bad depth), which buried the few real ones; version 5 flags a candidate "
        "only when the other frames' masks confirm it"),
    ("ingest", "*", 5): Effect(
        "may_when", "exposure_differs",
        "a set with frames shot at a different exposure (shutter, ISO, f-number) than its most "
        "common one: groups whose backdrop is brighter or darker by more than a quarter stop "
        "decode with a gain; frames that get none decode byte for byte as before, and sets shot "
        "at one exposure are untouched (tests; RadeonHD3870 scratch, 2026-11-22)"),
    ("ingest", "*", 6): Effect(
        "may_when", "original_free_shots",
        "image-mode frames of the original set shot at another exposure (EXIF) than the set's "
        "most common one take the EXIF ratio instead of a gain read on their own border (the "
        "turntable or the object in a top-down or handheld shot); every other frame decodes "
        "byte for byte as before, and sets with photos added keep their frozen decode "
        "(tests/test_ingest.py). Until a project is re-ingested its key is the old one, so this "
        "reads as older code, not as changed inputs"),
    ("mask", "*", 2): Effect("may", "", "check (d), cut prompts"),
    ("mask", "*", 3): Effect("may", "", "propagation window"),
    ("mask", "*", 4): Effect("may", "", "relative window flag"),
    ("mask", "*", 5): Effect("may", "", "a correction's lasso / cut builds on the frame's "
                             "current mask"),
    ("mask", "*", 6): Effect(
        "may_when", "round_base_detected",
        "the round-base rule adds pixels only when the solve shows a round base; sets without "
        "one keep their masks and qa.csv byte for byte (binchoutan-cp7b, "
        "msigeforcegtx1060-cp7b, HIS_iSilence5-r2 re-run in scratch, 2026-11-21); SAM 2's "
        "part of the key keeps version 5, so SAM 2 doesn't re-run"),
    ("mask", "*", 7): Effect(
        "may_when", "has_lassos",
        "a lasso is applied exactly on the frame where it is drawn, after SAM 2 and the "
        "clean-up; rings whose prompts have no lasso or cut keep their masks and qa.csv byte for "
        "byte (tests/test_exact_lasso.py); SAM 2's part of the key keeps version 5, so SAM 2 "
        "doesn't re-run"),
    ("mask", "*", 8): Effect(
        "may_when", "part_turn_ring",
        "check (b) compares a part-turn ring's first and last frames with their one neighbour "
        "instead of with each other; full-turn rings keep qa.csv byte for byte "
        "(tests/test_open_rings.py); SAM 2's part of the key keeps version 5, so SAM 2 doesn't "
        "re-run"),
    ("autofix", "*", 2): Effect("may", "", "rim-band guards (no clicks near the turntable rim; "
                                "rim gains go to review)"),
    ("autofix", "*", 3): Effect(
        "may_when", "autofix_pattern",
        "stops before round 1 only when the audit shows one systematic pattern; otherwise the "
        "rounds run as before (the earlier sets' audits don't trigger it, 2026-11-21)"),
    ("validate", "*", 2): Effect(
        "fix", "folded_ring",
        "turn coverage: the gate also fails a turning ring whose cameras jump back (a fold) or, on "
        "a full turn, step back or jump; projects without such a ring keep their gate result (the "
        "Radeon and Asuka pass, 2026-11-26), only gate.json gains the per-ring turn record",
        reason="version 1 passed a solve whose turning ring was folded into half a turn (the "
        "MSI's board-level rings, 2026-11-26): the gate said PASS for wrong poses"),
    ("solve", "*", 2): Effect("may", "", "SfM-only proxies by default, their files hashed in "
                              "the manifest"),
    ("solve", "*", 3): Effect(
        "may_when", "disconnected_parts",
        "silhouette join: only a main model whose parts share no 3D point changes (those parts are "
        "moved to fit each other's masks); a model in one part is written as before (the Radeon, "
        "Asuka, GTX, figure and HIS sets are one part each, 2026-11-26)"),
    ("solve", "*", 5): Effect(
        "may_when", "board_level_or_parts",
        "strategy auto maps every ring that isn't board level, then registers the rest ring by "
        "ring (board-level rings last, never in the seed; those it can't keep go to the turntable "
        "registration) and leaves out, named, rings that still fail; a set without board-level "
        "rings maps every ring at once as before, and the ring-by-ring step only runs for rings "
        "missing from the model. The silhouette join takes images sharing fewer than 10 points "
        "as unlinked (stray matches had linked the MSI's sides), applies a fit only when the "
        "parts misfit each other's masks beyond 5 %, and tries four more starts; only a model in "
        "such parts can change"),
    ("solve", "*", 6): Effect(
        "may", "",
        "image IDs are given in name order after feature extraction (COLMAP numbered them in "
        "the order its threads finished), and COLMAP's matcher, mapper, image_registrator and "
        "point_triangulator run with a fixed RANSAC seed (0) instead of a clock seed: verified "
        "matches repeat exactly, and with mapper_threads = 1 the poses too. Any solve can "
        "differ from one made before by about as much as two such runs differed from each "
        "other. The turntable registration is no longer applied when a ring ends with too few "
        "well registered frames to be judged"),
    ("solve", "*", 7): Effect(
        "may", "",
        "frames the turntable registration leaves above 3 % mask misfit or under-observed get "
        "one retry with their ring's other frames held, then are left out of the model and "
        "named (left_out_frames); only a solve that runs the turntable registration (a folded "
        "ring, or a board-level ring the staged step couldn't keep) can change"),
    ("solve", "*", 8): Effect(
        "may", "",
        "turning rings whose frames' median mask misfit passes 1 % go through the turntable "
        "registration together, kept only if fewer of their frames are then misfitting, "
        "under-observed or unregistered (with turntable_keep_fitted, frames that fitted before "
        "and end up off get their old pose back in the retry). Which projects change depends "
        "on each ring's mask fit, measured from the model and masks"),
    ("solve", "*", 9): Effect(
        "may", "",
        "the silhouette join also joins separate models of the mapper's (at least 10 frames, the "
        "same 5 % mask check), then the model gets new points and a joint bundle adjustment; when "
        "more than half the turning rings misfit their masks above 1 % at once, the rings are "
        "named as a block problem and the per-ring repair is skipped. A solve that "
        "came out as one model with at most half its rings misfitting is written as before"),
    ("solve", "*", 10): Effect(
        "may", "",
        "multi-start: the mapper runs with seeds 0, 1, ... in batches of 4 (one thread each) and "
        "the best start after its joins and staged registration is kept; the whole solve then "
        "runs with that seed and one thread, so a re-solve gives another model even where the "
        "old one was fine. Also: a join is applied only when the moved part's cameras end up "
        "0.5-2 times as far from the object as the fixed part's, and the weak staged attempt "
        "is gone (it never kept a ring). Not a fix: a solve of version 9 that passed the gate "
        "isn't wrong"),
    ("solve", "*", 11): Effect(
        "fix", "turntable_ran",
        "the turntable repair fills a run of bad frames the way the ring turns (it took the "
        "shorter way round, so a run spanning more than half a turn went in back to front), "
        "extrapolates runs at a ring's ends by the ring's step (they were stacked on the end "
        "frame's pose), and repairs a frame more than the turn check's turn_back_deg (10 "
        "degrees) out of order (was 20); the turntable check names why it rejects a ring "
        "(judge_why); a block problem is checked again on the final model, after the frame "
        "retry and the leave-out, and kept only if it still holds there (else "
        "block_problem_cleared). A solve whose turntable registration never ran is written as "
        "before (a block problem is only named after it ran)",
        reason="the repair and the turn check disagreed: frames 10-20 degrees out of order "
        "were left by the repair and rejected by the check (the MSI on seeds 3, 6, 10: "
        "F_level's last frames slipped, both level rings left out, gate failed); and on seed "
        "0 E_level's repaired run went in reversed (the ring folded); and a block problem "
        "named before the clean-up failed the gate on final models without it (seeds 3 and 6 "
        "after the turn fix: no ring over 1 %)"),
    ("solve", "*", 12): Effect(
        "fix", "model_join_then_staged",
        "the joint bundle adjustment after a join across models runs after the staged "
        "registration instead of before it, with each join's outside-mask figures recorded "
        "before and after and the points linking the parts; join_guard \"report\" (off by "
        "default) keeps the adjusted model even when the 5 % mask check fails. A solve whose "
        "joins were not followed by staged rings is adjusted on the same model as before",
        reason="the joint adjustment ran before the board-level rings were registered, so on "
        "the wallet it tied the two faces by 19 shared points instead of thousands, swung one "
        "block by 2.8 degrees, and was refused; the faces stayed where the mask fit put them, "
        "about 1.2 mm and 1.2 degrees apart, and the splat's spine came out doubled"),
    ("validate", "*", 7): Effect(
        "may_when", "no_analyzer_reproj",
        "without model_analyzer's number in the solve summary, the gate's reprojection is the "
        "plain mean over points (model_analyzer's measure) instead of the track-weighted mean, "
        "which reads higher; with the number (every solve of this app writes it) the gate is "
        "unchanged"),
    ("validate", "*", 6): Effect(
        "none", "",
        "evaluate is unchanged unless the solve's summary names a multi-start that found no "
        "usable start (multi_start.failed), which only a solve of version 10 writes; gate.json "
        "gains starts_failed and the gate starts_ok only then"),
    ("validate", "*", 5): Effect(
        "may_when", "solve_left_out",
        "the gate fails when the frames the solve left out (named frames and rings) pass 5 % of "
        "its frames, or when the solve names a block problem; gate.json gains "
        "the keys only for a solve that left something out or named one"),
    ("validate", "*", 4): Effect(
        "none", "",
        "evaluate is unchanged unless the solve's summary names left-out frames "
        "(left_out_frames), which only a solve of version 7 or later writes; gate.json and the "
        "summary gain the key only then"),
    ("flags", "*", 6): Effect(
        "none", "",
        "rows and counts are unchanged unless the solve's summary names left-out frames "
        "(left_out_frames, solve version 7 or later); only then are they added as P rows"),
    ("flags", "*", 7): Effect(
        "may_when", "part_turn_ring",
        "B runs, point-free (check (a)) runs and the hull's skip window don't wrap a part-turn "
        "ring's last frame to its first; full-turn rings give the same runs and windows "
        "(tests/test_open_rings.py)"),
    ("flags", "*", 8): Effect(
        "fix",
        reason="version 7 missed a mask that keeps the turntable when the kept edge isn't on the "
        "rim: a whole turntable kept 12 to 22 px inside it got no row (binchoutan B_mid 10, "
        "2026-12-11); version 8 adds A4, kept turntable that the ring's other frames remove"),
    ("validate", "*", 3): Effect(
        "none", "",
        "evaluate is unchanged unless the solve's summary names left-out rings (left_out_rings), "
        "which only a solve of version 5 or later writes; gate.json gains the key only then"),
    ("solve", "*", 4): Effect(
        "fix", "folded_ring",
        "turntable registration: a solve whose turning ring fails turn coverage has that ring "
        "registered again (near-in-order matches, turntable repair) and kept if it then passes; "
        "a solve with no such ring is written as before",
        reason="version 3 kept a solve whose board-level rings were folded into half a turn (the "
        "MSI, 2026-11-26): wrong poses for a sixth of the frames, smeared splat edges"),
    ("audit", "*", 2): Effect("may", "", "visibility: a point votes only in frames where it is "
                              "visible"),
    ("audit", "*", 3): Effect(
        "may", "",
        "rows gain the per-frame misfit and the summary the frames whose pose disagrees "
        "(pose_disagrees); hits, clusters and flagged frames are computed as before. Where "
        "pose_disagrees lists frames, the colmap export (and every profile built on it) leaves "
        "them out by default (core/leftout.py)"),
    ("mesh_scale", "*", 2): Effect("may", "", "not recorded"),
    # finish: each unit has its own version (stages/finish.py UNIT_VERSION); "finish" v2 is the
    # module's highest, for the bump test, and carries the same declaration as finish_uv v2
    **{
        (stage, "*", 2): Effect(
            "fix",
            reason="version 1 left folded, creased-needle and degenerate triangles in the "
            "simplified mesh, which the normal-map bake turned into sharp wedges (pale or dark "
            "flecks in a lit render), and wrote OBJs without vertex normals, so they imported flat "
            "while the normal map was baked for smooth shading",
        )
        for stage in ("finish", "finish_uv")
    },
    ("finish_bake", "*", 2): Effect(
        "may", "", "the atlas spots of the faces the fold repair removes (finish_uv v2) are "
        "coloured from those faces as they were, so the fill of the empty atlas stays as it is "
        "without the repair; with no repair (supplied mesh, nothing removed) the bake is unchanged "
        "(tests/test_finish_reproduce.py)"),
    ("finish_normal", "*", 2): Effect(
        "may", "", "the bake follows the OBJ's vertex normals when it has them (finish_uv v2 "
        "writes them) and a wedge scan joins the summary; Blender's bake is not byte-repeatable "
        "(a few texels by up to 2 levels), so no byte test"),
    **{("ingest", "*", v): Effect("may", "", "not recorded") for v in (2, 3, 4)},
    **{("cull", "*", v): Effect("may", "", "not recorded") for v in (2, 3)},
    ("cull", "*", 4): Effect("may", "", "cut off: edge pixels and runs replace the outline "
                             "share; findings and proposed drops change"),
    **{("group", "*", v): Effect("may", "", "not recorded") for v in range(2, 12)},
    ("group", "*", 12): Effect("may", "", "capture aids (chart frames, clean plates) and marker "
                               "angle notes"),
    ("group", "*", 13): Effect("may", "", "plates only at ring boundaries with a margin, "
                               '"plate?" suspects kept in their ring'),
    ("group", "*", 14): Effect("may", "", 'mid-ring "plate?" only in sets with a classified '
                               "plate"),
    ("group", "*", 15): Effect("may", "", "end closure, disc plates, plates split sides, heights "
                               "by elevation"),
    ("group", "*", 16): Effect("may", "", "a camera height change alone starts a new side"),
    ("group", "*", 17): Effect(
        "may", "",
        "camera heights named by where the camera was (level / mid / high; pos<k> when not "
        "measurable), never by shooting order; only new proposals: an edited or confirmed "
        "grouping.toml is kept as it is"),
}  # fmt: skip


def is_declared(stage: str, unit: str | None, version: int) -> bool:
    return (stage, unit or "*", version) in EFFECTS or (stage, "*", version) in EFFECTS


def _part_turn_ring(project: Project) -> bool:
    """The grouping has a ring with turn = "part" (an arc that doesn't close its turn)."""
    from turntable2mesh.stages.group import load_grouping

    return any(r.turn == "part" for r in load_grouping(project).rings)


def _original_free_shots(project: Project) -> bool:
    """Image-mode frames of the original set shot at another exposure (reads frames.json)."""
    from turntable2mesh.core.sources import load_sources
    from turntable2mesh.stages.ingest import original_exif_stems

    return bool(original_exif_stems(project, load_sources(project)))


def _mask_upsample_not_nearest(project: Project) -> bool:
    from turntable2mesh.exporters import fullres

    return fullres.params_for(project).mask_upsample != "nearest"


def _has_cuts(project: Project) -> bool:
    from turntable2mesh.core import frame_cuts as FC
    from turntable2mesh.stages.group import load_grouping

    for r in load_grouping(project).rings:
        rc = FC.load(project, r.id)
        if rc is not None and rc.cuts:
            return True
    return False


def _autofix_pattern(project: Project) -> bool:
    """The current audit shows autofix's systematic pattern (reads audit.json and the flagged
    frames' masks: a few seconds)."""
    from turntable2mesh.stages import audit, autofix

    res = audit.load(project)
    if res is None:
        return True  # no audit to judge by: may
    p = autofix.params_for(project)
    pat = autofix.systematic_pattern(res, lambda ring, k: autofix._final(project, ring, k), p)
    return bool(pat["trigger"] and p.stop_on_pattern)


def _exposure_differs(project: Project) -> bool:
    """Some frames were shot at a different exposure than the set's most common one (EXIF)."""
    from turntable2mesh.stages.ingest import exposure_gains, load_frames

    return bool(exposure_gains(load_frames(project).frames))


def _has_exposure_gains(project: Project) -> bool:
    """Some frames decode with an exposure gain (frames.json exposure_gains)."""
    from turntable2mesh.stages.ingest import load_frames

    return bool(load_frames(project).exposure_gains)


def _has_lassos(project: Project) -> bool:
    """Some ring's prompts have a lasso or cut (an anchor's or a correction's)."""
    from turntable2mesh.core import prompts as P
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    for r in load_grouping(project).rings:
        try:
            rp = P.load(project, r.id)
        except ValueError:
            continue
        if mask.has_lassos(rp):
            return True
    return False


def _folded_ring(project: Project) -> bool:
    """The current solve has a turning ring that fails turn coverage (reads the model: seconds)."""
    from turntable2mesh.stages import validate

    return bool(validate.folded_rings(project))


def _board_level_rings(project: Project) -> bool:
    """A solved turning ring is named board level (the grouping's height name)."""
    from turntable2mesh.stages.group import load_grouping

    return any(r.solve and r.mode == "video" and (r.level or r.height).startswith("level")
               for r in load_grouping(project).rings)  # fmt: skip


def _disconnected_parts(project: Project, min_shared: int = 1) -> bool:
    """The current solve's main model has parts that share no 3D point (with `min_shared`: no
    two images sharing that many) (reads the model)."""
    from turntable2mesh.colmap import join as J
    from turntable2mesh.colmap import model as M

    txt = project.colmap_dir / "txt"
    dirs = [d for d in txt.iterdir() if d.is_dir() and not d.name.startswith(".")]
    main = max(dirs, key=lambda d: len((d / "images.txt").read_text().splitlines()))
    return len(J.parts(M.read_txt(main), min_shared=min_shared)) > 1


def _board_level_or_parts(project: Project) -> bool:
    from turntable2mesh.stages import solve

    k = solve.params_for(project).join_min_shared
    return _board_level_rings(project) or _disconnected_parts(project, min_shared=k)


def _solve_left_out(project: Project) -> bool:
    """The current solve left frames or rings out, or named a block problem (its summary)."""
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import solve

    m = load_manifest(project, solve.NAME)
    s = (m.summary or {}) if m else {}
    return bool(s.get("left_out_frames") or s.get("left_out_rings")
                or (s.get("block_problem") or {}).get("rings"))  # fmt: skip


def _no_analyzer_reproj(project: Project) -> bool:
    """The current solve's summary has no model_analyzer reprojection for its main model, so the
    gate falls back to the model's own points (validate version 7 changed that measure)."""
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import solve

    m = load_manifest(project, solve.NAME)
    s = (m.summary or {}) if m else {}
    main = solve._main(s)
    rec = next((x for x in s.get("models") or [] if x.get("model") == main), {})
    return m is not None and rec.get("mean_reproj_error_px") is None


def _turntable_ran(project: Project) -> bool:
    """The current solve's summary records a turntable registration that ran (the main step,
    the misfit rings' or the frame retry): the turntable repair of solve version 11 may differ
    there; a solve without one is written as before."""
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import solve

    m = load_manifest(project, solve.NAME)
    s = (m.summary or {}) if m else {}
    recs = [s.get("turntable") or {}, s.get("turntable_misfit") or {},
            (s.get("turntable_frames") or {}).get("retry") or {}]  # fmt: skip
    return any("registered" in r or "repair_passes" in r for r in recs)


def _model_join_then_staged(project: Project) -> bool:
    """The current solve applied a join across models and its staged registration then added
    rings: solve version 12 adjusts the joins after those rings, so the model can differ."""
    from turntable2mesh.core.stage import load_manifest
    from turntable2mesh.stages import solve

    m = load_manifest(project, solve.NAME)
    s = (m.summary or {}) if m else {}
    staged = s.get("staged") or {}
    added = set(staged.get("registered_rings") or []) - set(staged.get("seed_rings") or [])
    return bool((s.get("model_join") or {}).get("applied") and added)


def _round_base_detected(project: Project) -> bool:
    """The round-base rule is on and finds a round base (a stored record for the current SAM 2
    outputs, else a fit from the current model without writing it: about a second)."""
    from turntable2mesh.stages import mask
    from turntable2mesh.stages.group import load_grouping

    if mask.params_for(project).base_fit != "auto":
        return False
    rec = mask.base_record(project, load_grouping(project).rings, mask.frame_index(project),
                           write=False)  # fmt: skip
    return rec.get("status") == "detected"


CONDITIONS: dict[str, tuple[Callable[[Project], bool], str]] = {
    "mask_upsample_not_nearest": (_mask_upsample_not_nearest,
                                  "guided or conservative mask upsampling"),
    "has_cuts": (_has_cuts, "per-frame cuts"),
    "autofix_pattern": (_autofix_pattern, "a systematic pattern in the audit"),
    "round_base_detected": (_round_base_detected, "a round base found in the solve"),
    "exposure_differs": (_exposure_differs, "frames shot at a different exposure"),
    "has_exposure_gains": (_has_exposure_gains, "frames decoded with an exposure gain"),
    "has_lassos": (_has_lassos, "lassos in the prompts"),
    "original_free_shots": (_original_free_shots,
                            "image-mode frames shot at another exposure than the set"),
    "part_turn_ring": (_part_turn_ring, "a part-turn ring (turn = \"part\")"),
    "folded_ring": (_folded_ring, "a turning ring folded or out of order in the solve"),
    "board_level_rings": (_board_level_rings, "board-level rings in the grouping"),
    "disconnected_parts": (_disconnected_parts, "solve parts that share no 3D point"),
    "solve_left_out": (_solve_left_out, "frames or rings the solve left out"),
    "turntable_ran": (_turntable_ran, "a turntable registration in the solve"),
    "model_join_then_staged": (_model_join_then_staged,
                               "a join across models followed by staged rings in the solve"),
    "no_analyzer_reproj": (_no_analyzer_reproj,
                           "a solve summary without model_analyzer's reprojection"),
    "board_level_or_parts": (_board_level_or_parts,
                             "board-level rings in the grouping, or solve parts that no two "
                             "images sharing 10 points link"),
}  # fmt: skip


def declared(stage: str, unit: str | None, version: int) -> Effect:
    return (EFFECTS.get((stage, unit or "*", version)) or EFFECTS.get((stage, "*", version))
            or Effect("may", "", "not declared"))  # fmt: skip


def bump_effect(project: Project, stage: str, unit: str | None, old: int,
                new: int) -> tuple[str, list[str]]:  # fmt: skip
    """("none" | "may" | "fix", notes per version) for the bumps old -> new. A fix that applies
    outranks "may"."""
    if new <= old:
        return "may", [f"stage version went from {old} to {new}"]
    kind, notes = "none", []

    def hits(e: Effect, v: int) -> tuple[bool, str]:
        test, words = CONDITIONS[e.when]
        try:
            return bool(test(project)), words
        except Exception as err:  # noqa: BLE001 - can't tell: assume it holds
            log.debug("%s v%d condition %s: %s", stage, v, e.when, err)
            return True, words

    for v in range(old + 1, new + 1):
        e = declared(stage, unit, v)
        if e.kind == "none":
            notes.append(f"v{v} no output change")
        elif e.kind == "fix":
            hit, words = hits(e, v) if e.when else (True, "")
            if hit:
                kind = "fix"
                notes.append(f"v{v} fixes: {e.reason}")
            else:
                notes.append(f"v{v} fix only with {words}")
        elif e.kind == "may_when":
            hit, words = hits(e, v)
            if hit:
                kind = "fix" if kind == "fix" else "may"
                notes.append(f"v{v} changes output with {words}, which this project has")
            else:
                notes.append(f"v{v} only with {words}")
        else:
            kind = "fix" if kind == "fix" else "may"
            notes.append(f"v{v} not yet proven" if e.evidence != "not declared"
                         else f"v{v} effect not declared")  # fmt: skip
    return kind, notes


def classify(project: Project, m: Manifest, spec: CacheSpec) -> tuple[str, str, str]:
    """(kind, effect, plain words) for a unit whose recomputed key no longer matches its
    manifest. kind: "inputs" or "code"; effect ("none", "may" or "fix") only for "code"."""
    if not outputs_unchanged(project, m, False):
        return "inputs", "", "its output files changed on disk"
    changed = changed_inputs(m, spec)
    if changed:
        return "inputs", "", "inputs changed: " + ", ".join(changed)
    prm = spec.params
    now = prm.model_dump(mode="json") if hasattr(prm, "model_dump") else dict(prm)
    try:
        defaults = type(prm)().model_dump(mode="json")
    except Exception:  # noqa: BLE001 - a params model with required fields
        defaults = {}
    _absent = object()
    settings = sorted(k for k in now.keys() & m.params.keys() if now[k] != m.params[k])
    settings += sorted(k for k in now.keys() - m.params.keys()
                       if defaults.get(k, _absent) != now[k])  # fmt: skip
    # a key entry that joins the key only when set (WHEN_SET on the params' class), gone: the
    # setting went back to its default, not a code change (last-fixes 2026-12-15: Frames back on
    # All read "settings removed: frames", older code, and Make outputs skipped the finish)
    when_set = getattr(type(prm), "WHEN_SET", frozenset())
    settings += sorted(k for k in m.params.keys() - now.keys() if k in when_set)
    if settings:
        return "inputs", "", "settings changed: " + ", ".join(settings)
    parts, notes, effect = [], [], "none"
    if spec.version != m.stage_version:
        parts.append(f"stage version {m.stage_version} → {spec.version}")
        effect, notes = bump_effect(project, spec.stage, spec.unit, m.stage_version, spec.version)
    tools = sorted(t for t in set(spec.tools) | set(m.tools) if spec.tools.get(t) != m.tools.get(t))
    if tools:
        parts.append("tool versions: " + ", ".join(tools))
        effect = "fix" if effect == "fix" else "may"
    new, gone = sorted(now.keys() - m.params.keys()), sorted(m.params.keys() - now.keys())
    if new:
        parts.append("new settings at their defaults: " + ", ".join(new))
    if gone:
        parts.append("settings removed: " + ", ".join(gone))
    if spec.version == m.stage_version and not tools:  # new settings or key make-up, no bump
        effect = "may"
    head = {"none": "built with older code, no output change expected",
            "may": "built with older code, output may change",
            "fix": "code fix, re-runs"}[effect]  # fmt: skip
    detail = "; ".join(parts) or "the cache key's make-up"
    if notes:
        detail += " (" + "; ".join(notes) + ")"
    return "code", effect, f"{head}: {detail}"


def older_code(kind: str, effect: str) -> bool:
    """Code-only staleness that waits for an explicit choice ("built with older code"): every
    code change except a declared fix."""
    return kind == "code" and effect != "fix"


def skip_reason(project: Project, m: Manifest | None, spec: CacheSpec) -> str | None:
    """Why Process may skip this unit (built with older code: inputs, settings and outputs
    unchanged, not a declared fix), or None when it must run."""
    from turntable2mesh.core.stage import code_changes, key_matches

    mode, include = code_changes()
    label = spec.stage if spec.unit is None else f"{spec.stage}[{spec.unit}]"
    if mode != "skip" or m is None or key_matches(m, spec):
        return None
    if label in include or spec.stage in include:  # a unit, or every unit of a stage
        return None
    kind, effect, words = classify(project, m, spec)
    return words if older_code(kind, effect) else None
