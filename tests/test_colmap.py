"""COLMAP wrapper and solve logic without the binary: option names, readers, adaptive SIFT."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest

from turntable2mesh.colmap import commands as C
from turntable2mesh.colmap import memory, tool
from turntable2mesh.colmap import model as M
from turntable2mesh.stages import solve

NOTES = Path(__file__).parent / "fixtures" / "colmap-help"  # saved `colmap <command> -h` output


def _help_options(command: str) -> set[str]:
    text = (NOTES / f"colmap-{command}-h.txt").read_text()
    return set(re.findall(r"^\s+(--[\w.]+)", text, re.M))


@pytest.mark.parametrize(
    "args",
    [
        C.feature_extractor(
            Path("db"),
            Path("im"),
            Path("m"),
            Path("l"),
            "SIMPLE_RADIAL",
            "1,2,3,0",
            low_texture=True,
            num_threads=12,
        ),
        C.exhaustive_matcher(Path("db")),
        C.mapper(Path("db"), Path("im"), Path("out")),
        C.model_converter(Path("a"), Path("b")),
        C.model_analyzer(Path("a")),
    ],
    ids=lambda a: a[0],
)
def test_every_option_exists_in_colmap_help(args):
    """Every --option the code passes is listed by `colmap <command> -h` (COLMAP 4.1.1)."""
    known = _help_options(args[0])
    used = {a for a in args[1:] if a.startswith("--")}
    assert used and used <= known, used - known


def test_gpu_sift_is_always_explicit():
    fe = C.feature_extractor(Path("d"), Path("i"), Path("m"), Path("l"), "RADIAL", None)
    assert fe[fe.index("--FeatureExtraction.use_gpu") + 1] == "0"
    em = C.exhaustive_matcher(Path("d"))
    assert em[em.index("--FeatureMatching.use_gpu") + 1] == "0"
    assert "--ImageReader.camera_params" not in fe  # no focal prior: COLMAP's EXIF guess


def test_camera_params_per_model():
    assert C.camera_params("SIMPLE_RADIAL", 2800, (3200, 2134)) == "2800,1600,1067,0"
    assert C.camera_params("RADIAL", 2800, (3200, 2134)).count(",") == 4
    assert C.camera_params("OPENCV", 2800, (3200, 2134)).split(",")[:4] == [
        "2800",
        "2800",
        "1600",
        "1067",
    ]


def write_txt_model(folder: Path, images: list[tuple[str, list, list, int]], points=()) -> None:
    """images: (name, quat wxyz, t, n_obs); points: (x, y, z, err, track)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cameras.txt").write_text("# c\n1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n")
    lines = ["# images"]
    for i, (name, q, t, n_obs) in enumerate(images, 1):
        lines.append(" ".join(map(str, [i, *q, *t, 1, name])))
        lines.append(" ".join(f"{k}.0 {k}.0 {k if k < n_obs else -1}" for k in range(n_obs + 2)))
    (folder / "images.txt").write_text("\n".join(lines) + "\n")
    pts = ["# points"]
    for k, (x, y, z, err, track) in enumerate(points, 1):
        pts.append(" ".join(map(str, [k, x, y, z, 0, 0, 0, err] + [1, 0] * track)))
    (folder / "points3D.txt").write_text("\n".join(pts) + "\n")


def test_read_txt_model(tmp_path):
    write_txt_model(
        tmp_path,
        [("a.jpg", [1, 0, 0, 0], [0, 0, 5], 60), ("b.jpg", [0, 0, 1, 0], [1, 0, 0], 0)],
        [(0, 0, 0, 0.5, 2), (1, 1, 1, 1.0, 6)],
    )
    m = M.read_txt(tmp_path)
    by = m.by_name()
    assert by["a.jpg"].n_obs == 60 and by["b.jpg"].n_obs == 0  # empty 2D-points line kept
    assert by["a.jpg"].center.tolist() == [0, 0, -5]
    assert m.cameras[1][0] == "SIMPLE_RADIAL" and m.xyz.shape == (2, 3)
    assert m.mean_reproj() == pytest.approx((0.5 * 2 + 1.0 * 6) / 8)
    assert m.mean_point_error() == pytest.approx(0.75)  # model_analyzer's measure


def test_parse_analyzer_and_keypoints(tmp_path):
    text = (
        "I... Cameras: 1\nI... Registered images: 254\nI... Points: 81234\n"
        "I... Mean track length: 4.1\nI... Mean reprojection error: 0.495px\n"
    )
    a = M.parse_analyzer(text)
    assert a["images"] == 254 and a["mean_reproj_error_px"] == 0.495 and a["observations"] is None
    db = tmp_path / "database.db"
    make_db(db, {"a.jpg": 700, "b.jpg": 900, "c.jpg": None})
    assert M.keypoint_counts(db) == {"a.jpg": 700, "b.jpg": 900, "c.jpg": 0}


def make_db(path: Path, counts: dict[str, int | None]) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
    con.execute("CREATE TABLE keypoints (image_id INTEGER, rows INTEGER)")
    for i, (name, n) in enumerate(counts.items(), 1):
        con.execute("INSERT INTO images VALUES (?, ?)", (i, name))
        if n is not None:
            con.execute("INSERT INTO keypoints VALUES (?, ?)", (i, n))
    con.commit()
    con.close()


@pytest.mark.parametrize(
    ("first", "mode", "expect_low", "extractions"),
    [
        (500, "auto", True, 2),
        (4000, "auto", False, 1),
        (4000, "on", True, 1),
        (500, "off", False, 1),
    ],
)
def test_adaptive_low_texture_sift(tmp_path, monkeypatch, first, mode, expect_low, extractions):
    """Re-extract with low-texture SIFT only when the median keypoints is below the limit."""
    calls: list[list[str]] = []

    def fake_run(colmap, args, log_file):
        calls.append(args)
        if args[0] == "feature_extractor":
            low = "--SiftExtraction.domain_size_pooling" in args
            db = Path(args[args.index("--database_path") + 1])
            make_db(db, {f"{k}.jpg": (first * 3 if low else first) for k in range(5)})
        elif args[0] == "mapper":
            (Path(args[args.index("--output_path") + 1]) / "0").mkdir()
        return 1.0

    monkeypatch.setattr(tool, "run", fake_run)
    monkeypatch.setattr(tool, "output", lambda c, a: "Registered images: 5\n")
    groups = [solve.LensGroup("g0", [str(k) for k in range(5)], 2800.0, (3200, 2134))]
    p = solve.SolveParams(low_texture=mode)
    s = solve.solve_folder("colmap", tmp_path, tmp_path / "im", tmp_path / "m", groups, p)
    assert (s["sift"] == "low_texture") == expect_low
    assert sum(a[0] == "feature_extractor" for a in calls) == extractions
    assert s["median_keypoints_first"] == (3 * first if mode == "on" else first)
    assert [a[0] for a in calls][extractions:] == [
        "exhaustive_matcher",
        "mapper",
        "model_converter",
    ]
    assert s["models"] == [{"model": "0", **M.parse_analyzer("Registered images: 5\n")}]
    fe = next(a for a in calls if a[0] == "feature_extractor")
    assert fe[fe.index("--ImageReader.camera_params") + 1] == "2800,1600,1067,0"
    assert (tmp_path / "lists" / "g0.txt").read_text().splitlines() == [
        f"{k}.jpg" for k in range(5)
    ]
    # the conftest's 1000 GiB free: every core, one plan per extraction pass, in the summary
    assert len(s["sift_memory"]) == extractions
    th = fe[fe.index("--FeatureExtraction.num_threads") + 1]
    assert int(th) == s["sift_memory"][0]["threads"] == s["sift_memory"][0]["cores"]


def test_low_texture_trigger_scales_with_proxy_size():
    """800 at the 1600 px proxies it was set on; ~3,200 at 3200 px, where the figure's RAW
    proxies have 952 keypoints (must trigger) and the GPU set's 4,125 (must not; CP6)."""
    per_mp = solve.SolveParams().low_texture_features_per_mp
    assert solve.low_texture_threshold(per_mp, [(1600, 1067)]) == pytest.approx(800, abs=5)
    t3200 = solve.low_texture_threshold(per_mp, [(3200, 2138)])
    assert 952 < t3200 < 4125 and t3200 == pytest.approx(3215, abs=10)
    # mixed lens groups: the largest proxies decide
    assert solve.low_texture_threshold(per_mp, [(1600, 1067), (3200, 2138)]) == t3200


def test_old_config_key_is_read_per_megapixel(tmp_path, isolated_config):
    from turntable2mesh.core.project import Project

    isolated_config.write_text(
        isolated_config.read_text() + "[colmap]\nlow_texture_median_features = 800\n"
    )
    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    per_mp = solve.params_for(proj).low_texture_features_per_mp
    assert solve.low_texture_threshold(per_mp, [(1600, 1067)]) == pytest.approx(800)


def test_sift_threads_fit_free_ram():
    """The two measured solves (3200 x 2132 proxies): 12 threads 23.1 GiB, 32 threads 53.9 GiB."""
    mp = 3200 * 2132 / 1e6
    assert memory.sift_peak_gib(12, mp) == pytest.approx(23.1, abs=0.2)
    assert memory.sift_peak_gib(32, mp) == pytest.approx(53.9, abs=0.2)
    assert memory.plan_sift(mp, 1000.0, cores=32).threads == 32
    p = memory.plan_sift(mp, 30.0, cores=32)  # 30 / 1.1 = 27.3 GiB for SIFT
    assert p.threads == 14 and p.predicted_peak_gib * memory.RAM_MARGIN <= 30.0
    assert "capped by free RAM" in p.describe() and "14 threads" in p.describe()
    with pytest.raises(memory.SolveMemoryShort, match=r"needs 11.9 GiB free for 4 threads"):
        memory.plan_sift(mp, 10.0, cores=32)
    assert issubclass(memory.SolveMemoryShort, tool.ColmapError)  # the run chain reports it


def test_solve_refuses_when_ram_is_short(tmp_path, monkeypatch):
    """Short of RAM, the solve stops before COLMAP starts."""
    calls: list[list[str]] = []
    monkeypatch.setattr(tool, "run", lambda c, a, f: calls.append(a) or 1.0)
    monkeypatch.setenv("T2M_FAKE_FREE_RAM_GB", "8")
    groups = [solve.LensGroup("g0", ["0"], 2800.0, (3200, 2132))]
    with pytest.raises(memory.SolveMemoryShort):
        solve.solve_folder("colmap", tmp_path, tmp_path / "im", tmp_path / "m", groups,
                           solve.SolveParams())  # fmt: skip
    assert calls == []
