"""SfM-only proxies: fixed set-wide filter, used only for feature extraction (CP6b)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from fixtures.synth import render_ring
from PIL import Image

from turntable2mesh.colmap import tool
from turntable2mesh.stages import sfm_proxy, solve


def test_filter_is_deterministic_and_keeps_colour(tmp_path):
    frames = render_ring(3, 1.5, (320, 240), coarse_texture=True).frames
    pairs = []
    for k, fr in enumerate(frames):
        src = tmp_path / f"{k}.jpg"
        Image.fromarray(fr.rgb).save(src, quality=95)
        pairs.append((src, tmp_path / f"{k}_sfm.jpg"))
    p = sfm_proxy.SfmProxyParams()
    sfm_proxy.make(pairs, p, workers=2)
    first = [hashlib.sha256(d.read_bytes()).hexdigest() for _, d in pairs]
    sfm_proxy.make(pairs, p, workers=1)  # same output whatever the worker count
    assert first == [hashlib.sha256(d.read_bytes()).hexdigest() for _, d in pairs]
    a = np.asarray(Image.open(pairs[0][0]), np.float32)
    b = np.asarray(Image.open(pairs[0][1]), np.float32)
    assert np.abs(a - b).mean() > 1  # it does something
    assert np.abs(a.mean((0, 1)) - b.mean((0, 1))).max() < 3  # unsharp keeps the mean colour
    assert p.local_contrast.radius == 40 and p.sharpen.radius == 1.5  # the CP6b settings


def test_features_from_sfm_proxies_mapper_from_proxies(tmp_path, monkeypatch):
    calls = []

    def fake_run(colmap, args, log_file):
        calls.append(args)
        if args[0] == "mapper":
            (Path(args[args.index("--output_path") + 1]) / "0").mkdir()
        if args[0] == "feature_extractor":
            from test_colmap import make_db

            make_db(Path(args[args.index("--database_path") + 1]), {"a.jpg": 5000})
        return 1.0

    monkeypatch.setattr(tool, "run", fake_run)
    monkeypatch.setattr(tool, "output", lambda c, a: "Registered images: 1\n")
    groups = [solve.LensGroup("g0", ["a"], 2800.0, (3200, 2134))]
    solve.solve_folder(
        "colmap", tmp_path, tmp_path / "proxies", tmp_path / "m", groups,
        solve.SolveParams(sfm_proxies=True), feature_dir=tmp_path / "sfm",
    )  # fmt: skip
    fe = next(a for a in calls if a[0] == "feature_extractor")
    mp = next(a for a in calls if a[0] == "mapper")
    assert fe[fe.index("--image_path") + 1] == str(tmp_path / "sfm")
    assert mp[mp.index("--image_path") + 1] == str(tmp_path / "proxies")


def test_nothing_but_the_solve_reads_sfm_proxies():
    """DESIGN.md §4.1: SfM-only proxies are for feature extraction and matching only. No mask,
    colour, preview or export code may refer to them."""
    import turntable2mesh

    root = Path(turntable2mesh.__file__).parent
    allowed = {root / "stages" / "solve.py", root / "stages" / "sfm_proxy.py"}
    for f in root.rglob("*.py"):
        if f in allowed:
            continue
        text = f.read_text()
        assert "sfm_proxy" not in text and "sfm_images" not in text, f.relative_to(root)
