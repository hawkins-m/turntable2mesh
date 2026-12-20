"""Backdrop stage with the GPU task faked: outputs, caching, refusing bad weights."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import UnitOutput, run_cached
from turntable2mesh.ml import registry
from turntable2mesh.stages import backdrop, ingest


@pytest.fixture
def project(tmp_path, isolated_config, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    proj = Project.create(tmp_path / "proj", photos)
    proj.config.setdefault("paths", {})["model_cache"] = str(tmp_path / "models")  # empty
    frames = []
    for i in range(3):
        stem = f"IMG_{i}"
        ml = proj.ml_dir / f"{stem}.jpg"
        ml.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((40, 60, 3), 120, np.uint8)).save(ml)
        frames.append(
            ingest.Frame(stem=stem, kind="image", exif=ingest.ExifInfo(), ml=proj.rel(ml))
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
    spec_in = ingest.CacheSpec("ingest", 1, ingest.IngestParams(), {}, {})
    run_cached(proj, spec_in, lambda: UnitOutput([proj.frames_json]))
    return proj


def fake_gpu(calls, value=200, empty_stems=()):
    def run(task, args, gpu):
        calls.append((task, gpu, len(args["items"]), args["dtype"]))
        for _src, dst in args["items"]:
            v = 0 if any(dst.endswith(f"/{s}.png") for s in empty_stems) else value
            Image.fromarray(np.full((40, 60), v, np.uint8)).save(dst)
        return {
            "frames": len(args["items"]),
            "s_per_frame_median": 0.2,
            "peak_vram_gib": 3.4,
            "device": "fake",
            "load_s": 1.0,
            "s_total": 0.6,
        }

    return run


def test_backdrop_writes_one_mask_per_frame_and_caches(project, monkeypatch):
    calls = []
    monkeypatch.setattr(backdrop, "run_gpu_task", fake_gpu(calls))
    monkeypatch.setattr(registry, "verify", lambda path, mf: None)
    res = backdrop.run(project, gpu=1)
    assert res.status == "done" and calls == [("birefnet", 1, 3, "float16")]
    assert sorted(p.name for p in backdrop.fg_dir(project).glob("*.png")) == [
        "IMG_0.png",
        "IMG_1.png",
        "IMG_2.png",
    ]
    assert backdrop.run(project, gpu=0).status == "cached" and len(calls) == 1


def test_backdrop_refuses_unverified_weights(project, monkeypatch):
    calls = []
    monkeypatch.setattr(backdrop, "run_gpu_task", fake_gpu(calls))
    with pytest.raises(registry.WeightsError, match="weights missing"):
        backdrop.run(project, gpu=1)
    assert calls == []


def test_backdrop_stops_when_most_masks_are_empty(project, monkeypatch):
    """Empty masks for most photos (a wrong fp16 kernel did it once, silently): the stage
    stops with one short line, and stops again while the cached masks stay empty."""
    from turntable2mesh.core.stage import StageError

    calls = []
    monkeypatch.setattr(backdrop, "run_gpu_task", fake_gpu(calls, empty_stems=("IMG_0", "IMG_1")))
    monkeypatch.setattr(registry, "verify", lambda path, mf: None)
    with pytest.raises(StageError) as e:
        backdrop.run(project, gpu=1)
    assert str(e.value) == "Backdrop masks empty on 2 of 3 photos."
    assert len(str(e.value).split()) <= 10
    with pytest.raises(StageError):
        backdrop.run(project, gpu=1)
    assert len(calls) == 1  # cached, still refused


def test_backdrop_allows_a_few_empty_masks(project, monkeypatch):
    calls = []
    monkeypatch.setattr(backdrop, "run_gpu_task", fake_gpu(calls, empty_stems=("IMG_2",)))
    monkeypatch.setattr(registry, "verify", lambda path, mf: None)
    assert backdrop.run(project, gpu=1).status == "done"
    assert backdrop.empty_masks(project) == (1, 3)


def test_nearly_empty_counts_as_empty(project, monkeypatch):
    out = backdrop.fg_dir(project)
    out.mkdir(parents=True)
    a = np.zeros((100, 100), np.uint8)
    a[:9, :9] = 255  # 0.81 % kept
    Image.fromarray(a).save(out / "IMG_0.png")
    a[:20, :20] = 255  # 4 %
    Image.fromarray(a).save(out / "IMG_1.png")
    assert backdrop.empty_masks(project) == (1, 2)
