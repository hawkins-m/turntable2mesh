"""Mask stage end to end on a synthetic ring, with SAM 2 faked (ground truth + a drop)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fixtures.synth import render_ring
from PIL import Image

from turntable2mesh.core import prompts as P
from turntable2mesh.core.project import Project
from turntable2mesh.core.stage import CacheSpec, NeedsInput, UnitOutput, run_cached
from turntable2mesh.ml import registry
from turntable2mesh.stages import backdrop, ingest, mask

N = 12


@pytest.fixture
def setup(tmp_path, isolated_config, monkeypatch):
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    ring = render_ring(N, 1.8, (480, 320), drop={3: 0.3})
    frames = []
    for k, fr in enumerate(ring.frames):
        stem = f"IMG_{k:04d}"
        ml = proj.ml_dir / f"{stem}.jpg"
        ml.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fr.rgb).save(ml, quality=95)
        fgp = backdrop.fg_dir(proj) / f"{stem}.png"
        fgp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(fr.fg.astype(np.uint8) * 255).save(fgp)
        frames.append(
            ingest.Frame(
                stem=stem,
                kind="image",
                exif=ingest.ExifInfo(time=k * 6.0),
                ml=proj.rel(ml),
                proxy_size=(960, 640),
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
    run_cached(
        proj,
        CacheSpec("backdrop", 1, backdrop.BackdropParams(), {}, {}),
        lambda: UnitOutput([backdrop.fg_dir(proj)]),
    )
    proj.grouping_toml.write_text(
        f'confirmed = true\n[[ring]]\nid = "A_mid"\nside = "A"\nmode = "video"\n'
        f'frames = ["IMG_0000-IMG_{N - 1:04d}"]\n'
    )
    calls = []

    def fake_gpu(task, args, gpu):
        """Writes the ground-truth object masks (frame 3 has its top 30 % dropped)."""
        calls.append(task)
        for r in args["rings"]:
            for k, out in enumerate(r["outs"]):
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(ring.frames[k].obj.astype(np.uint8) * 255).save(out)
        return {
            "load_s": 1.0,
            "device": "fake",
            "rings": {r["ring"]: {"frames": len(r["outs"])} for r in args["rings"]},
        }

    monkeypatch.setattr(mask, "run_gpu_task", fake_gpu)
    monkeypatch.setattr(registry, "verify", lambda path, mf: None)
    monkeypatch.setattr(mask, "camera_elevation", lambda sigs: None)  # 480 px synthetic
    return proj, calls


def test_mask_needs_prompts_then_runs_and_caches(setup):
    proj, calls = setup
    with pytest.raises(NeedsInput, match=r"anchor clicks: A_mid.*\[needs you\]"):
        mask.run(proj, gpu=1)
    P.save(
        proj,
        P.RingPrompts(
            ring="A_mid",
            anchors=[
                P.FramePrompt(frame=0, pos=[(0.5, 0.4)]),
                P.FramePrompt(frame=6, pos=[(0.5, 0.4)]),
            ],
        ),
    )
    (res,) = mask.run(proj, gpu=1)
    assert res.status == "done" and calls == ["sam2_rings"]
    s = res.summary
    assert s["turntable_ok"] and 3 in s["flag_a"] and len(s["flag_a"]) <= 2
    links = sorted((mask.ring_dir(proj, "A_mid") / "frames").iterdir())
    assert [p.name for p in links][:2] == ["00000.jpg", "00001.jpg"] and links[0].is_symlink()
    cm = Image.open(mask.colmap_mask(proj, "IMG_0003"))
    assert cm.size == (960, 640) and set(np.unique(np.asarray(cm))) <= {0, 255}
    assert (mask.report_dir(proj, "A_mid") / "contact_sheet.jpg").exists()
    assert (mask.report_dir(proj, "A_mid") / "flagged_sheet.jpg").exists()
    (again,) = mask.run(proj, gpu=1)
    assert again.status == "cached" and calls == ["sam2_rings"]
    # editing the prompts re-runs the ring
    rp = P.load(proj, "A_mid")
    rp.anchors[0].pos.append((0.45, 0.45))
    P.save(proj, rp)
    (third,) = mask.run(proj, gpu=1)
    assert third.status == "done" and calls == ["sam2_rings", "sam2_rings"]


def test_propagation_window_wraps_around_the_ring():
    from turntable2mesh.ml.sam2 import in_window, ring_distance

    assert ring_distance(1, 39, 40) == 2
    assert in_window(38, [2], 40, 6) and not in_window(9, [2], 40, 6)
    assert in_window(20, [2], 40, None)  # no window: every frame
    assert in_window(20, [2, 25], 40, 6)


def test_window_flag_is_relative_to_the_ring():
    from turntable2mesh.stages.mask import MaskParams, window_limit

    p = MaskParams()
    assert window_limit([], p) == (0.0, 2500)
    assert window_limit([400, 500, 600], p)[1] == 2500  # quiet ring: the absolute floor
    med, lim = window_limit([1800, 2000, 2200, 3600], p)
    assert med == 2100 and lim == 4200  # jittery ring: 2 x its median
