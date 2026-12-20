"""Resume after a crash (stages/solve.py, owner 2026-11-29): every setting is classified, and
the code a kept database or a kept seed output depends on can't change without a decision."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from turntable2mesh.colmap import commands, join, model, register, staged
from turntable2mesh.core.hashing import digest
from turntable2mesh.stages import sfm_proxy, solve

LOCK = Path(__file__).with_name("resume_code.json")


def test_every_solve_setting_is_classified_for_resume():
    """A new SolveParams field must be put in one set: extraction/matching (the database's key),
    a start's (each seed's key), the repair's, or the seed selection's."""
    sets = [solve.PREPARE_PARAMS, solve.START_PARAMS, solve.REPAIR_PARAMS, solve.SELECTION_PARAMS]
    assert set().union(*sets) == set(solve.SolveParams.model_fields)
    assert sum(len(s) for s in sets) == len(solve.SolveParams.model_fields)  # no field twice


def _code(objs) -> str:
    return digest([inspect.getsource(o) for o in objs])


PREPARE_CODE = [solve.prepare_folder, solve.low_texture_threshold, solve._median_keypoints,
                register.renumber_images, sfm_proxy, commands]  # fmt: skip
START_CODE = [solve.map_folder, solve.after_mapping, solve.join_sides, solve.join_models,
              solve._set_main, solve._joint_adjust, solve.adjust_joins, solve.staged_rings,
              solve.start_score,
              solve.classify_start, solve.run_start, solve.ring_misfit, solve._mask_loader,
              join, staged, model, commands]  # fmt: skip


def test_resume_code_is_unchanged_or_its_version_decided():
    """The code that makes a kept database (PREPARE_CODE) or a kept seed output (START_CODE).
    When it changes: if the change can change what it makes, bump solve.PREPARE_VERSION /
    START_VERSION (a resume then redoes it); either way, record the new digest below."""
    now = {"prepare": {"version": solve.PREPARE_VERSION, "digest": _code(PREPARE_CODE)},
           "start": {"version": solve.START_VERSION, "digest": _code(START_CODE)}}  # fmt: skip
    lock = json.loads(LOCK.read_text())
    assert now == lock, (
        f"resume code changed: decide whether solve.PREPARE_VERSION / START_VERSION needs a bump "
        f"(it does if a kept database or seed output could differ), then write {LOCK.name} as "
        f"{json.dumps(now)}"
    )
