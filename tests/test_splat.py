"""Splat stage (DESIGN.md §4.9): PLY reading, the review renderer, Vulkan GPU pinning, the two
dataset variants, scoring and the turntable views (Brush itself is replaced by a fake)."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image
from test_fullres import project as fullres_project  # noqa: F401 (fixture)

from turntable2mesh.gpu.devices import GpuError, parse_bdf, vulkan_env
from turntable2mesh.splat.render import SH_C0, Renderer, read_ply, slerp_pose
from turntable2mesh.stages import splat


def write_ply(path, means, colors, scale=0.02, opacity=8.0):
    """A degree-0 3DGS PLY in Brush's layout (properties in name order)."""
    n = len(means)
    names = ["f_dc_0", "f_dc_1", "f_dc_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
             "scale_0", "scale_1", "scale_2", "x", "y", "z"]  # fmt: skip
    cols = {
        **{f"f_dc_{c}": (np.asarray(colors)[:, c] - 0.5) / SH_C0 for c in range(3)},
        "opacity": np.full(n, opacity), "rot_0": np.ones(n), "rot_1": np.zeros(n),
        "rot_2": np.zeros(n), "rot_3": np.zeros(n),
        **{f"scale_{i}": np.log(np.broadcast_to(np.asarray(scale, float), (n,))) for i in range(3)},
        "x": means[:, 0], "y": means[:, 1], "z": means[:, 2],
    }  # fmt: skip
    head = "ply\nformat binary_little_endian 1.0\ncomment Exported from Brush\n"
    head += f"element vertex {n}\n" + "".join(f"property float {k}\n" for k in names)
    head += "end_header\n"
    arr = np.stack([cols[k] for k in names], 1).astype("<f4")
    path.write_bytes(head.encode() + arr.tobytes())


def test_ply_and_renderer(tmp_path):
    p = tmp_path / "s.ply"
    # a red splat in front of a green one, both on the optical axis; a blue one off to the side
    write_ply(p, np.array([[0, 0, 3.0], [0, 0, 5.0], [0.8, 0, 4.0]]),
              [[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # fmt: skip
    s = read_ply(p)
    assert s.means.shape == (3, 3) and s.degree == 0
    r = Renderer(s, "cpu")
    img, alpha = r.render(np.eye(3), np.zeros(3), 400, 400, 100, 75, 200, 150)
    assert img[75, 100, 0] > 0.9 and img[75, 100, 1] < 0.05  # red occludes green
    bx = int(400 * 0.8 / 4.0 + 100)  # the blue splat's column
    assert img[75, bx, 2] > 0.9 and alpha[5, 5] < 1e-3  # empty corner: background (black)
    R, t = slerp_pose(np.eye(3), np.zeros(3), np.eye(3), np.array([0, 0, -2.0]), 0.5)
    assert np.allclose(R, np.eye(3)) and np.allclose(t, [0, 0, -1])


def test_per_splat_products_past_65536():
    """The renderer's per-splat matrix products (covariances, projection) are exact for every
    splat, including past batch index 65,535, where ROCm's batched matmul goes wrong."""
    import torch

    from turntable2mesh.splat.render import _bmm

    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(70000, 2, 3)), rng.normal(size=(70000, 3, 3))
    got = _bmm(torch.as_tensor(a), torch.as_tensor(b)).numpy()
    assert np.allclose(got, np.einsum("nij,njk->nik", a, b))


def splat_cloud(n: int, seed: int = 0):
    """n small random splats in front of an identity camera, with SH degree 1 colours."""
    from turntable2mesh.splat.render import Splats

    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    return Splats(
        means=np.c_[rng.uniform(-1, 1, (n, 2)), rng.uniform(3, 5, n)].astype(np.float32),
        log_scales=rng.uniform(-7, -4, (n, 3)).astype(np.float32),
        quats=q / np.linalg.norm(q, axis=1, keepdims=True),
        opacity_logit=rng.uniform(-2, 4, n).astype(np.float32),
        sh=rng.normal(0, 0.3, (n, 3, 4)).astype(np.float32),
    )


@pytest.mark.gpu
def test_renderer_gpu_matches_cpu_past_65536_splats():
    """Opt-in (-m gpu): the same view rendered on the GPU and on CPU agrees with more than
    65,536 splats (before `_bmm`, splats past index 65,535 had wrong covariances on
    ROCm)."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    s = splat_cloud(80000)
    args = (np.eye(3), np.zeros(3), 300, 300, 120, 90, 240, 180)
    a, _ = Renderer(s, "cpu").render(*args)
    b, _ = Renderer(s, "cuda").render(*args)
    assert np.abs(a - b).max() < 1e-3


@pytest.mark.gpu
def test_renderer_gpu_matches_cpu_past_524288_splats():
    """Opt-in (-m gpu): ROCm's 2-D GEMM is wrong past 524,288 rows, so `means @ R.T` broke the
    GPU render of a splat that large; the elementwise transform renders the same as on CPU."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    s = splat_cloud(600000, seed=1)
    R = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])  # a real rotation
    t = np.array([0.1, -0.2, 0.5])
    s.means = (s.means - t) @ R  # so that R @ x + t puts the cloud back in front of the camera
    args = (R, t, 300, 300, 120, 90, 240, 180)
    a, _ = Renderer(s, "cpu").render(*args)
    b, _ = Renderer(s, "cuda").render(*args)
    assert np.abs(a - b).max() < 1e-3


def test_vulkan_env_by_pci_address():
    text = "GPU: 0\n    BDF: 0000:03:00.0\n\nGPU: 1\n    BDF: 0000:0a:00.0\n"
    assert parse_bdf(text) == {0: "0000:03:00.0", 1: "0000:0a:00.0"}
    env = vulkan_env(1, lambda: text)
    assert env == {
        "DRI_PRIME": "pci-0000_0a_00_0",
        "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE": "1",
    }
    with pytest.raises(GpuError):
        vulkan_env(3, lambda: text)


def test_splat_stage_with_a_fake_brush(fullres_project, monkeypatch, tmp_path):  # noqa: F811
    from turntable2mesh.exporters import fullres

    proj = fullres_project
    fullres.run(proj, fullres.FullresParams(mask_upsample="guided"), workers=0)
    proj.grouping_toml.write_text(
        'confirmed = true\n[[ring]]\nid = "A_mid"\nside = "A"\nlevel = "mid"\n'
        'frames = ["IMG_0000-IMG_0001"]\n'
    )
    brush = tmp_path / "brush_app"
    brush.write_text("#!/bin/sh\n")
    brush.chmod(0o755)
    monkeypatch.setattr(
        "turntable2mesh.gpu.devices.vulkan_env", lambda gpu, query=None: {"DRI_PRIME": "x"}
    )
    monkeypatch.setattr("turntable2mesh.gpu.devices.list_gpus", lambda *a, **k: [])
    calls = []

    def fake_run(cmd, env=None, stdout=None, stderr=None, cwd=None):
        calls.append((cmd, env))
        ds = splat.Path(cmd[1])
        out = splat.Path(cmd[cmd.index("--export-path") + 1])
        model = (ds / "sparse/0/points3D.txt").read_text().split()
        assert model  # points3D written
        write_ply(out / "export_30000.ply", np.array([[0, 0, 0.0]]), [[0.5, 0.5, 0.5]], 0.3)
        ev = out / "eval_30000"
        ev.mkdir()
        first = sorted((ds / "images").glob("*.png"))[0]
        Image.open(first).convert("RGB").save(ev / first.name)  # a perfect render
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(splat.subprocess, "run", fake_run)
    p = splat.SplatParams(train_long_edge=320, turntable_views=2, render_width=160, min_obs=1)
    assert p.mask_source == "nearest" and p.rgba_alpha == "binary" and p.seed == 42
    und = fullres.export_dir(proj) / "undistorted"
    near = np.asarray(Image.open(und / "masks_nearest/IMG_0000.jpg.png").resize((320, 214), 0))
    for v in splat.VARIANTS:  # default: nearest masks, binary
        splat.run(proj, v, gpu=1, brush=str(brush), params=p)
        od = splat.out_dir(proj, v)
        img = Image.open(od / "dataset/images/IMG_0000.png")
        m = img.getchannel("A") if v == "rgba" else Image.open(od / "dataset/masks/IMG_0000.png")
        assert (np.asarray(m) == near).all()
    cmd = calls[-1][0]
    assert cmd[cmd.index("--seed") + 1] == "42"
    p = p.model_copy(update={"mask_source": "guided", "rgba_alpha": "soft", "seed": 7})
    for v in splat.VARIANTS:
        res = splat.run(proj, v, gpu=1, brush=str(brush), params=p)
        od = splat.out_dir(proj, v)
        img = Image.open(od / "dataset/images/IMG_0000.png")
        assert img.size == (320, 214) and img.mode == ("RGBA" if v == "rgba" else "RGB")
        assert (od / "dataset/masks/IMG_0000.png").exists() == (v == "masks")
        # guided mask edges: the export's soft alpha, area-averaged; rgba keeps it soft, masks > 0.5
        soft = np.asarray(
            Image.open(fullres.export_dir(proj) / "undistorted/alpha/IMG_0000.png").resize(
                (320, 214), Image.BOX
            )
        )
        if v == "rgba":
            a = np.asarray(img.getchannel("A"))
            assert (a == soft).all() and ((a > 0) & (a < 255)).any()
        else:
            m = np.asarray(Image.open(od / "dataset/masks/IMG_0000.png"))
            assert set(np.unique(m)) <= {0, 255} and ((m > 127) == (soft > 127)).all()
        assert res.summary["frames"] == 2 and res.summary["psnr_mask_mean"] > 60
        assert len(list((od / "turntable").glob("*.jpg"))) == 2
        cam = (od / "dataset/sparse/0/cameras.txt").read_text().split()
        assert cam[1] == "PINHOLE" and float(cam[4]) == pytest.approx(300.0, rel=1e-3)
    assert "--max-resolution" in calls[0][0] and calls[0][1]["DRI_PRIME"] == "x"
    assert calls[-1][0][calls[-1][0].index("--seed") + 1] == "7"
    out = splat.compare(proj, p)
    assert out["turntable_sheets"] and out["heldout_sheets"]
    summary = json.loads((splat.report_dir(proj) / "summary.json").read_text())
    assert set(summary) == {"masks", "rgba", "turntable_views"}
    assert summary["rgba"]["training"]["gpu"] == 1 and summary["turntable_views"]["shared"] == 2
    shutil.rmtree(splat.out_dir(proj, "rgba") / "turntable")
    with pytest.raises(RuntimeError, match="no Brush binary"):
        splat.brush_binary(proj)


def test_default_variant_from_project_toml(fullres_project):  # noqa: F811
    proj = fullres_project
    assert splat.default_variant(proj) == "both"
    before = splat.params_for(proj).model_dump()
    proj.meta.setdefault("params", {})["splat"] = {"variant": "rgba"}
    assert splat.default_variant(proj) == "rgba"
    # recording the pick leaves the stage's params (and so its cache) as they were
    assert splat.params_for(proj).model_dump() == before
    proj.meta["params"]["splat"] = {"variant": "alpha"}
    with pytest.raises(ValueError):
        splat.default_variant(proj)


def test_rgba_alpha_binary_option(tmp_path):
    """Guided mask edges: with mask_source = "guided", rgba_alpha = "binary" writes the RGBA
    alpha as the soft alpha > 0.5."""
    soft = np.tile(np.linspace(0, 255, 64).astype(np.uint8), (32, 1))
    Image.fromarray(soft).save(tmp_path / "a.png")
    Image.fromarray(np.full((32, 64, 3), 90, np.uint8)).save(tmp_path / "i.jpg")
    for mode in ("soft", "binary"):
        out = tmp_path / f"{mode}.png"
        splat._dataset_job({"variant": "rgba", "mask_source": "guided", "rgba_alpha": mode,
                            "src": str(tmp_path / "i.jpg"),
                            "mask": "", "alpha": str(tmp_path / "a.png"), "size": (64, 32),
                            "img": str(out), "mask_out": ""})  # fmt: skip
        a = np.asarray(Image.open(out).getchannel("A"))
        if mode == "soft":
            assert (a == soft).all()
        else:
            assert set(np.unique(a)) == {0, 255} and ((a > 127) == (soft > 127)).all()


def test_mask_paths_by_source(tmp_path):
    """nearest reads masks_nearest/ (masks/ on an older export without alpha/); guided
    needs alpha/; a guided-era export without masks_nearest/ must be re-exported, not read as
    nearest."""
    (tmp_path / "masks").mkdir()
    assert splat.mask_paths(tmp_path, "a.jpg", "a", "nearest") == {
        "mask": str(tmp_path / "masks/a.jpg.png")
    }
    with pytest.raises(RuntimeError, match="re-run"):
        splat.mask_paths(tmp_path, "a.jpg", "a", "guided")
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha/a.png").write_bytes(b"")
    assert splat.mask_paths(tmp_path, "a.jpg", "a", "guided")["alpha"].endswith("alpha/a.png")
    with pytest.raises(RuntimeError, match="re-run"):
        splat.mask_paths(tmp_path, "a.jpg", "a", "nearest")
    (tmp_path / "masks_nearest").mkdir()
    (tmp_path / "masks_nearest/a.jpg.png").write_bytes(b"")
    assert splat.mask_paths(tmp_path, "a.jpg", "a", "nearest")["mask"].endswith(
        "masks_nearest/a.jpg.png"
    )
    with pytest.raises(ValueError):
        splat.SplatParams(mask_source="bilinear")


def test_score_counts_dark_floaters(tmp_path, monkeypatch):
    """SCORE_VERSION 2: a dark opaque Gaussian over the background counts as a floater (and one
    just outside the object as a ghost in the band); the old brightness score can't see either,
    since Brush renders the held-out views over black."""
    od = tmp_path / "rgba"
    sp = od / "dataset" / "sparse" / "0"
    sp.mkdir(parents=True)
    w, h = 200, 150
    sp.joinpath("cameras.txt").write_text(f"1 PINHOLE {w} {h} 400 400 100 75\n")
    sp.joinpath("images.txt").write_text("1 1 0 0 0 0 0 0 1 v.png\n\n")
    sp.joinpath("points3D.txt").write_text("")
    img = np.zeros((h, w, 4), np.uint8)
    img[55:95, 80:120] = (200, 200, 200, 255)  # the object: a grey square in the middle
    (od / "dataset" / "images").mkdir()
    Image.fromarray(img, "RGBA").save(od / "dataset" / "images" / "v.png")
    (od / "eval").mkdir()
    ev = np.zeros((h, w, 3), np.uint8)
    ev[55:95, 80:120] = 200  # Brush's render: the object right, the floaters black on black
    Image.fromarray(ev).save(od / "eval" / "v.png")
    # the object, a black Gaussian far out in the corner, one black one hugging the object
    write_ply(od / "splat.ply", np.array([[0, 0, 4.0], [-0.8, -0.55, 4.0], [0.33, 0, 4.0]]),
              [[0.78, 0.78, 0.78], [0, 0, 0], [0, 0, 0]], scale=[0.03, 0.04, 0.05])  # fmt: skip
    monkeypatch.setattr(splat, "out_dir", lambda project, variant: od)
    sc = splat.score(None, "rgba")
    v = sc["per_view"][0]
    assert sc["score_version"] == 2
    assert v["floater_bright_frac"] == 0.0  # the old score: blind
    assert v["floater_frac"] > 0.001 and v["ghost_band_frac"] > 0.005
    assert sc["floater_frac_max"] == v["floater_frac"]


def test_brush_build_record(tmp_path, monkeypatch):
    """Which Brush ran: the stock release by its sha256 (keys as before), a patched build by the
    sidecar tools/brush_build.sh writes (only when it names this binary), else unknown."""
    import hashlib

    b = tmp_path / "brush_app"
    b.write_bytes(b"stock")
    sha = hashlib.sha256(b"stock").hexdigest()
    monkeypatch.setattr(splat, "STOCK_BRUSH", {sha: "stock 0.3.0 release"})
    rec = splat.brush_build(str(b))
    assert rec["brush_build"] == "stock 0.3.0 release" and rec["brush_commit"]
    assert splat.brush_key(rec) == {}  # stock: the key every existing splat already has

    b.write_bytes(b"patched")
    sha = hashlib.sha256(b"patched").hexdigest()
    patch = (splat.PATCH_DIR / "randbg.patch").read_bytes()
    side = {"commit": splat.BRUSH_V030_COMMIT, "patch": "randbg", "rustc": "rustc 1.100.0",
            "patch_sha256": hashlib.sha256(patch).hexdigest(), "binary_sha256": sha}  # fmt: skip
    (tmp_path / "brush_build.json").write_text(json.dumps(side))
    rec = splat.brush_build(str(b))
    assert rec["brush_build"] == "patched: randbg" and rec["brush_patch"] == "randbg"
    assert rec["rustc"] == "rustc 1.100.0" and rec["brush_patch_sha256"] == side["patch_sha256"]
    assert splat.brush_key(rec) == {"brush": sha[:16]}

    (tmp_path / "brush_build.json").write_text(json.dumps(side | {"binary_sha256": "0" * 64}))
    rec = splat.brush_build(str(b))  # a sidecar for another binary is ignored
    assert rec["brush_build"] == "unknown" and rec["brush_patch"] is None
    assert splat.brush_key(rec) == {"brush": sha[:16]}


def test_compare_pairs_views_by_ring_and_photo_and_never_crashes(tmp_path, isolated_config):
    """The owner's Radeon splat (2026-11-24): the masks splat predated the level rings (64
    turntable views), the new rgba one had 88, and strict zip() failed the command after the
    rgba splat was written. Views are now paired by ring and photo; extra ones are listed."""
    from turntable2mesh.core.project import Project

    (tmp_path / "ph").mkdir()
    proj = Project.create(tmp_path / "p", tmp_path / "ph")
    views = {"masks": ["00_A_mid_DSC1", "01_A_mid_DSC5"],  # made before J_level was added
             "rgba": ["00_A_mid_DSC1", "01_A_mid_DSC5", "02_J_level_DSC9"]}  # fmt: skip
    for v, names in views.items():
        d = splat.out_dir(proj, v) / "turntable"
        d.mkdir(parents=True)
        for n in names:
            Image.new("RGB", (40, 30), (90, 90, 90)).save(d / f"{n}.jpg")
        (splat.out_dir(proj, v) / "result.json").write_text(json.dumps({"variant": v}))
    out = splat.compare(proj, splat.SplatParams())
    assert out["shared_views"] == 2 and out["only"] == {"masks": [], "rgba": ["J_level_DSC9"]}
    assert len(out["turntable_sheets"]) == 1
    summary = json.loads((splat.report_dir(proj) / "summary.json").read_text())
    assert summary["turntable_views"]["only_rgba"] == ["J_level_DSC9"]
    shutil.rmtree(splat.out_dir(proj, "masks") / "turntable")  # nothing shared: still no error
    out = splat.compare(proj, splat.SplatParams())
    assert out["shared_views"] == 0 and out["turntable_sheets"] == []


def test_stock_brush_warns_when_a_patched_build_exists(tmp_path, monkeypatch):
    """Doctor and the splat log warn when the config names the stock release while a patched
    build with a valid brush_build.json sits at the build script's prefix (2026-11-25: the
    owner's config still named the stock build after the randbg build was made)."""
    import hashlib

    from turntable2mesh import doctor

    stock = tmp_path / "stock" / "brush_app"
    stock.parent.mkdir()
    stock.write_bytes(b"stock")
    monkeypatch.setattr(
        splat, "STOCK_BRUSH", {hashlib.sha256(b"stock").hexdigest(): "stock 0.3.0 release"}
    )
    monkeypatch.setenv("BRUSH_PREFIX", str(tmp_path / "patched"))
    cfg = {"binaries": {"brush": str(stock)}}
    assert splat.stock_brush_warning(splat.brush_build(str(stock))) is None  # no patched build
    assert doctor.check_brush(cfg)[0].ok

    app = tmp_path / "patched" / "app"
    app.mkdir(parents=True)
    (app / "brush_app").write_bytes(b"patched")
    patch = (splat.PATCH_DIR / "randbg.patch").read_bytes()
    side = {"patch": "randbg", "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "binary_sha256": "0" * 64}  # fmt: skip
    (app / "brush_build.json").write_text(json.dumps(side))
    assert splat.patched_brush_found() is None  # a record for another binary doesn't count

    side["binary_sha256"] = hashlib.sha256(b"patched").hexdigest()
    (app / "brush_build.json").write_text(json.dumps(side))
    warn = splat.stock_brush_warning(splat.brush_build(str(stock)))
    assert warn and "patched build (randbg)" in warn and str(app / "brush_app") in warn
    c = doctor.check_brush(cfg)[0]
    assert not c.ok and not c.affects_exit and "stock 0.3.0 release" in c.detail
    c = doctor.check_brush({"binaries": {"brush": str(app / "brush_app")}})[0]
    assert c.ok and c.detail.startswith("patched: randbg")
    assert doctor.check_brush({"binaries": {"brush": str(tmp_path / "nope")}})[0].ok is False


def test_dataset_keeps_each_frames_camera(fullres_project):  # noqa: F811
    """A second camera (HIS run 3 stage (c): close-ups with their own) gets its own PINHOLE line,
    scaled like the first, and its frames point at it; one camera writes the dataset as before."""
    from turntable2mesh.exporters import fullres

    proj = fullres_project
    fullres.run(proj, workers=0)
    p = splat.SplatParams(train_long_edge=320, min_obs=1)
    splat.write_dataset(proj, "rgba", p)
    ds = splat.out_dir(proj, "rgba") / "dataset" / "sparse" / "0"
    one = (ds / "cameras.txt").read_text()
    assert len(one.splitlines()) == 1 and one.startswith("1 PINHOLE ")
    sp = fullres.export_dir(proj) / "undistorted" / "sparse" / "0"
    for f in sp.glob("*.bin"):
        f.unlink()  # the text model is what the stage reads
    cams = (sp / "cameras.txt").read_text().splitlines()
    c1 = [ln for ln in cams if ln and ln[0] != "#"][0].split()
    c2 = ["7"] + c1[1:4] + [f"{float(c1[4]) * 1.05:.10g}", f"{float(c1[5]) * 1.05:.10g}"] + c1[6:]
    (sp / "cameras.txt").write_text("\n".join(cams + [" ".join(c2)]) + "\n")
    lines = (sp / "images.txt").read_text().splitlines()
    heads = [i for i, ln in enumerate(lines) if ln and ln[0] != "#"][0::2]
    h = lines[heads[-1]].split()
    h[8] = "7"
    lines[heads[-1]] = " ".join(h)
    (sp / "images.txt").write_text("\n".join(lines) + "\n")
    splat.write_dataset(proj, "rgba", p)
    two = (ds / "cameras.txt").read_text().splitlines()
    assert two[0] + "\n" == one and two[1].split()[0] == "2"
    assert float(two[1].split()[4]) == pytest.approx(1.05 * float(two[0].split()[4]), rel=1e-5)
    ims = [ln.split() for ln in (ds / "images.txt").read_text().splitlines() if ln]
    assert ims[-1][8] == "2" and h[9].replace(".jpg", ".png") == ims[-1][9]
    assert all(r[8] == "1" for r in ims[:-1])
