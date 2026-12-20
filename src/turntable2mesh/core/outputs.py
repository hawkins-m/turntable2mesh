"""What a project made: one entry per output folder under 60_exports/ (a finished asset per mask
mode), with plain titles, a few key numbers, previews and the mesh to open. Qt-free, so `status
--json` reports it and the app reads the same entries.

It only reads: the export folders, their manifest/summary files, 50_reports/previews/ and the
stage manifests (for when each output was made)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# folder name -> (plain name, what it is for); unknown folders get their own name
KNOWN = {
    "colmap": ("COLMAP project", "Camera positions with the photos and masks, for splat "
               "trainers and other COLMAP tools."),
    "finish": ("Finished asset", "A light mesh with a clean texture layout, for Blender or a "
               "game engine."),
    "mesh-openmvs": ("Detailed mesh", "The full mesh before it was made light, with its own "
                     "texture."),
    "fullres": ("Full-size photos", "The photos at full size with their masks and camera "
                "positions, for other tools."),
    "realityscan": ("RealityScan pack", "Photos, masks and camera positions in RealityScan's "
                    "format."),
    "photocatch": ("PhotoCatch pack", "Photos and masks for PhotoCatch."),
    "splat-brush": ("Gaussian splat", "A splat trained with Brush."),
    "supersplat": ("Splat for SuperSplat", "The splat ready to open in SuperSplat."),
}  # fmt: skip
ORDER = ["finish", "colmap", "mesh-openmvs", "fullres", "realityscan", "photocatch",
         "splat-brush", "supersplat"]  # fmt: skip
# folder -> stage manifests (glob under manifests/) whose latest "finished" is when it was made
MADE_FROM = {
    "colmap": ("export.colmap.json",),
    "fullres": ("export.fullres.json",),
    "photocatch": ("export.photocatch.json",),
    "realityscan": ("export.realityscan.json",),
    "mesh-openmvs": ("mesh_texture.*.json", "mesh_scale.*.json"),
    "splat-brush": ("splat.*.json",),
}
FINISH_STAGES = ("finish_mesh", "finish_uv", "finish_texture", "finish_bake", "finish_normal")


def _json(p: Path) -> dict[str, Any]:
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _size(folder: Path) -> tuple[int, int]:
    n = total = 0
    for f in folder.rglob("*"):
        if f.is_file():
            n += 1
            total += f.stat().st_size
    return n, total


def _bytes(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def _latest(root: Path, patterns: tuple[str, ...]) -> str | None:
    """The latest "finished" time among the stage manifests matching `patterns`."""
    md = root / "manifests"
    times = [
        str(t)
        for pat in patterns
        for p in (md.glob(pat) if md.is_dir() else [])
        if (t := _json(p).get("finished"))
    ]
    return max(times) if times else None


def _entry(key: str, title: str, what_for: str, folder: Path) -> dict[str, Any]:
    return {"key": key, "title": title, "what_for": what_for, "folder": str(folder),
            "exists": folder.is_dir(), "made": None, "numbers": [], "previews": [],
            "mesh": None, "problem": "", "facts": {}}  # fmt: skip


def _colmap(root: Path, folder: Path) -> dict[str, Any]:
    m = _json(folder / "manifest.json")
    o = _entry("colmap", *KNOWN["colmap"], folder)
    if m.get("images"):
        o["numbers"].append(f"{m.get('registered', 0)} of {m['images']} photos placed")
    if m.get("mean_reproj_px") is not None:
        o["numbers"].append(f"average error {m['mean_reproj_px']:.2f} px")
    rings = m.get("not_solved_rings") or {}
    if rings:
        o["numbers"].append(f"rings left out: {', '.join(sorted(rings))}")
    o["facts"] = {k: m[k] for k in ("images", "registered", "mean_reproj_px") if k in m}
    o["facts"]["not_solved_rings"] = sorted(rings)
    o["previews"] = [str(p) for p in sorted((root / "50_reports" / "previews").glob("*.jpg"))[:4]]
    o["made"] = m.get("exported") or _latest(root, MADE_FROM["colmap"])
    return o


_FACES: dict[tuple[str, int, int], int] = {}  # (path, size, mtime) -> faces


def obj_faces(path: Path) -> int | None:
    """Faces ("f" lines) in an OBJ, read once per file version; None when unreadable."""
    try:
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
        if key not in _FACES:
            data = path.read_bytes()
            _FACES[key] = data.count(b"\nf ") + data.startswith(b"f ")
        return _FACES[key]
    except OSError:
        return None


def _finish(root: Path, folder: Path, mode: str, several: bool) -> dict[str, Any]:
    title, what_for = KNOWN["finish"]
    o = _entry(f"finish/{mode}", title + (f" ({mode})" if several else ""), what_for, folder)
    s = _json(folder / "summary.json")
    if not s:
        o["problem"] = "Not finished: some of its parts haven't been made yet."
    wm = s.get("working_mesh") or {}
    mesh = next((folder / n for n in ("asset_mm.obj", "asset.obj") if (folder / n).exists()), None)
    # the saved OBJ's own count: working_mesh's is from before the fold repair, which removes
    # faces (release check 2026-12-15: the card said 99,875, the OBJ held 99,437)
    faces = obj_faces(mesh) if mesh is not None and s else None
    faces = faces if faces else wm.get("faces")
    if faces:
        o["numbers"].append(f"{faces:,} faces")
    if wm:
        o["numbers"].append("watertight" if wm.get("watertight") else "not watertight")
    atlas = (s.get("uv") or {}).get("atlas")
    if atlas:
        o["numbers"].append(f"texture {atlas} × {atlas}")
    level = (s.get("texture") or {}).get("level")
    if level is not None:
        o["numbers"].append("texture from full-size photos" if level == 0
                            else f"texture from photos at 1/{2**int(level)} size")  # fmt: skip
    if s:
        o["numbers"].append("normal map" if s.get("normal") else "no normal map")
        o["numbers"].append("in millimetres" if s.get("units") == "mm" else "no real-world scale")
        o["facts"] = {"faces": faces, "watertight": wm.get("watertight") if wm else None,
                      "atlas": atlas, "texture_level": level, "normal_map": bool(s.get("normal")),
                      "millimetres": s.get("units") == "mm"}  # fmt: skip
        o["made"] = _latest(root, tuple(f"{st}.{mode}.json" for st in FINISH_STAGES))
    o["previews"] = [str(p) for p in (folder / "colour.png", folder / "uv_layout.png")
                     if p.exists()]  # fmt: skip
    if mesh is not None:
        o["mesh"] = str(mesh)
    return o


def _other(root: Path, key: str, folder: Path) -> dict[str, Any]:
    title, what_for = KNOWN.get(key, (key, ""))
    o = _entry(key, title, what_for, folder)
    n, total = _size(folder)
    o["numbers"].append(f"{n} files · {_bytes(total)}")
    o["facts"] = {"files": n, "bytes": total}
    for pat in ("*.glb", "*.obj", "*.ply"):
        hits = sorted(folder.glob(pat))
        if hits and key != "splat-brush":
            o["mesh"] = str(hits[0])
            break
    if key in MADE_FROM:
        o["made"] = _latest(root, MADE_FROM[key])
    return o


def outputs(root: Path) -> list[dict[str, Any]]:
    """Every output folder under 60_exports/, finished asset first. Each entry: key, title,
    what_for, folder (absolute), exists, made (finished time when known, else None), numbers,
    previews (absolute paths), mesh (what Open in Blender opens, or None), problem, and facts:
    the numbers as values (colmap: images, registered, mean_reproj_px, not_solved_rings; finish:
    faces, watertight, atlas, texture_level, normal_map, millimetres; others: files, bytes), so a
    reader can word them its own way."""
    root = Path(root).resolve()
    ex = root / "60_exports"
    if not ex.is_dir():
        return []

    def rank(d: Path) -> tuple[int, str]:
        return (ORDER.index(d.name) if d.name in ORDER else 99, d.name)

    dirs = sorted((d for d in ex.iterdir() if d.is_dir()), key=rank)
    out: list[dict[str, Any]] = []
    for d in dirs:
        if d.name == "colmap":
            out.append(_colmap(root, d))
        elif d.name == "finish":
            modes = sorted(m for m in d.iterdir() if m.is_dir())
            out += [_finish(root, m, m.name, len(modes) > 1) for m in modes]
        else:
            out.append(_other(root, d.name, d))
    return out


# --- what a finished asset was made with -----------------------------------------------------
# The Process screen's finish settings against the asset on disk (release check 2026-12-15: an
# asset made with Frames set to a list read "Up to date" once Frames was back on All, since no
# setting was then passed and the finish stages' records are not key-checked by `status`).


_JSON: dict[tuple[str, int, int], dict[str, Any]] = {}


def _json_cached(p: Path) -> dict[str, Any]:
    """_json, read once per file version (the Process screen asks on every repaint)."""
    try:
        st = p.stat()
    except OSError:
        return {}
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _JSON:
        _JSON[key] = _json(p)
    return _JSON[key]


def _frames_wanted(root: Path, value: str) -> list[str] | None:
    """The frame names a Frames setting asks for (stems), None for every frame; raises OSError
    when the list can't be read."""
    if not value:
        return None
    from turntable2mesh.stages.finish import read_frames

    f = Path(value).expanduser()
    f = f if f.is_absolute() else root / f
    return sorted({Path(n).stem for n in read_frames(f)[0]})


def finish_differs(root: Path, mode: str, settings: dict[str, Any]) -> list[str]:
    """The finish settings ({key: value}, as a run would use them) that the finished asset of
    `mode` was not made with, by key; [] when it matches or there is no finished asset. Only
    settings that change the asset are compared; an Auto texture level matches any level."""
    root = Path(root)
    folder = root / "60_exports" / "finish" / mode
    s = _json_cached(folder / "summary.json")
    if not s:
        return []
    out: list[str] = []
    if "texture_frames" in settings:
        made = (s.get("frames") or {}).get("frames")
        try:
            want = _frames_wanted(root, str(settings["texture_frames"] or ""))
        except OSError:
            want = ["unreadable"]
        if (sorted(made) if made else None) != want:
            out.append("texture_frames")
    if "sharpness_weight" in settings:
        sh = s.get("sharpening") or {}
        made_w = sh.get("sharpness_weight") if sh.get("set") else -1
        want_w = float(settings["sharpness_weight"])
        if made_w is None or float(made_w) != (want_w if want_w >= 0 else -1):
            out.append("sharpness_weight")
    wm = s.get("working_mesh") or {}
    if "watertight" in settings and bool(settings["watertight"]) != bool(wm.get("watertight")):
        out.append("watertight")
    if "normal_map" in settings and bool(settings["normal_map"]) != bool(s.get("normal")):
        out.append("normal_map")
    level = (s.get("texture") or {}).get("level")
    want_level = int(settings.get("texture_level", -1))
    if want_level >= 0 and level is not None and int(level) != want_level:
        out.append("texture_level")
    if "target_faces" in settings and not wm.get("supplied"):
        m = _json_cached(root / "manifests" / f"finish_mesh.{mode}.json")
        made_faces = (m.get("params") or {}).get("target_faces")
        if made_faces is not None and int(made_faces) != int(settings["target_faces"]):
            out.append("target_faces")
    return out
