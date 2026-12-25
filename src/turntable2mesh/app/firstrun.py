"""First run (ui-batch-1, stage 6): what this machine is missing, in plain words, and where new
projects go. No Qt here.

- **Quick check** (`quick_missing`): cheap, in this process, at every start: COLMAP and ExifTool
  found, the masking models downloaded (file present and of the right size; the full check hashes
  them), PyTorch and SAM 2 installed (found, never imported: GPU libraries don't load in the app,
  project rule: GPU work runs in a subprocess). Anything missing puts a banner on the Import
  screen.
- **Full check** (`plain_checks`): `turntable2mesh doctor`'s checks (run in a subprocess by
  app/doctor_probe.py) turned into plain words: what each thing is for and how to get it.
- **Projects folder** (`projects_folder`, `remember_projects_folder`): asked once and kept in the
  app's own settings file in the user state folder (never the user's config file, which the app
  only reads); `[paths] projects_root` in the config, when set, wins.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

OK, WARN, MISSING = "ok", "warning", "missing"
GUIDE, FETCH, NONE = "guide", "fetch", ""  # what the item's button does


@dataclass
class Item:
    """One thing the tool needs, in plain words."""

    name: str  # what it is ("COLMAP")
    state: str  # ok / warning / missing
    what_for: str  # why the tool needs it
    detail: str = ""  # what was found
    how: str = ""  # how to get it, in a few words (empty when ok)
    action: str = NONE  # GUIDE: the install guide; FETCH: download the models
    required: bool = True
    more: str = ""  # how to get it in full: the row's tooltip


# --- what each thing is for and how to get it (plain words) ----------------------------------

# the row shows the short how; the full one is its tooltip
COLMAP_HOW = "Install it: install guide, section 3."
EXIFTOOL_HOW = "Install libimage-exiftool-perl (install guide, section 1)."
WEIGHTS_HOW = "Press Fetch models (1.3 GB)."
ML_HOW = "Reinstall the tool: install guide, section 4."
GPU_HOW = "Check driver and ROCm: install guide, section 2."
OPENMVS_HOW = "Meshes only: install guide, section 3b."
FINISH_HOW = "Finished asset only: install guide, section 3d."
NOTHING_HOW = "Nothing to do."
PYCOLMAP_HOW = "Reinstall the tool (install guide, section 4)."
MORE = {
    COLMAP_HOW: "Install COLMAP as the install guide describes (section 3, \"COLMAP\"). If it is "
    "installed in an unusual place, write that place into the settings file under [binaries] "
    "colmap.",
    EXIFTOOL_HOW: "Install ExifTool from Ubuntu's software centre or package manager: the "
    "package is called \"libimage-exiftool-perl\" (install guide, section 1).",
    WEIGHTS_HOW: "Press Fetch models. It downloads the masking models (about 1.3 GB) and checks "
    "them; it needs an internet connection.",
    ML_HOW: "The masking software isn't installed in this copy of the tool. Install the tool "
    "again as the install guide describes (section 4).",
    GPU_HOW: "Check the graphics driver and ROCm as the install guide describes (section 2). "
    "Masks need a supported AMD graphics card.",
    OPENMVS_HOW: "Only needed for meshes: build it as the install guide describes (section 3b).",
    FINISH_HOW: "Only needed for the finished asset: add the finishing extra (Open3D and xatlas) "
    "as the install guide describes (section 3d). Or untick Finished asset on Process.",
    PYCOLMAP_HOW: "Install the tool again as the install guide describes (section 4).",
    NOTHING_HOW: "Nothing to do: the tool works around these faults.",
}  # fmt: skip

KNOWN: list[tuple[str, str, str, str, bool]] = [
    # (doctor check name prefix, plain name, what for, how to get it, required)
    ("COLMAP", "COLMAP", "finds camera positions", COLMAP_HOW, True),
    ("ExifTool", "ExifTool", "reads camera and lens", EXIFTOOL_HOW, True),
    ("weights", "Masking models", "cut out the object", WEIGHTS_HOW, True),
    ("SAM 2", "Masking software", "cuts out the object", ML_HOW, True),
    ("PyTorch", "PyTorch", "runs the masking models", ML_HOW, True),
    ("AMD GPUs", "Graphics card", "runs the masking models", GPU_HOW, True),
    ("ROCm", "ROCm", "runs the masking models", GPU_HOW, True),
    ("OpenMVS", "OpenMVS", "textured meshes (optional)", OPENMVS_HOW, False),
    ("Finish extra", "Finishing extra", "makes finished assets (optional)", FINISH_HOW, False),
    ("pycolmap", "pycolmap", "adds photos later (optional)", PYCOLMAP_HOW, False),
    ("GPU visible", "Graphics card seen", "runs the masking models", GPU_HOW, True),
    ("GPU", "GPU self-test", "known GPU faults (info)", NOTHING_HOW, False),
    ("config", "Settings file", "your settings (optional)", "", False),
    ("model cache", "Model folder", "where models are kept", "", False),
]  # fmt: skip


def _known(name: str) -> tuple[str, str, str, bool]:
    """(plain name, what for, how to get it, required) of a doctor check name. Checks with one
    line per model or per card keep the model or card number in the name; the check's own
    wording goes to its detail line (`plain_checks`)."""
    for prefix, plain, what_for, how, required in KNOWN:
        if name.startswith(prefix):
            if prefix == "weights":  # "weights sam2.1_hiera_large" -> one line per model
                plain = f"{plain} ({name.split(' ', 1)[1]})" if " " in name else plain
            elif prefix == "GPU":  # "GPU1 2-D past 524,288 rows (rocblas)" -> card 1
                n = name[3:].split(" ", 1)[0]
                plain = f"GPU {n} self-test" if n.isdigit() else plain
            return plain, what_for, how, required
    return name, "", "", False


# not shown: Brush (splats) is out of the first release (owner, 2026-12-11)
HIDDEN = ("Brush",)


def plain_checks(checks: list[dict[str, Any]]) -> list[Item]:
    """doctor's checks ({name, ok, detail, hint, affects_exit}) in plain words, missing first."""
    out = []
    for c in checks:
        if str(c.get("name", "")).startswith(HIDDEN):
            continue
        plain, what_for, how, required = _known(str(c.get("name", "")))
        ok, fails = bool(c.get("ok")), bool(c.get("affects_exit", True))
        state = OK if ok else (MISSING if fails else WARN)
        name = str(c.get("name", ""))
        action = NONE if ok else (FETCH if name.startswith("weights") else GUIDE if how else NONE)
        detail = str(c.get("detail", "")).split("; run `")[0]  # no terminal commands on screen
        if plain != name and name.startswith(("GPU", "COLMAP ")):  # which test it was
            detail = f"{name}: {detail}"
        out.append(Item(plain, state, what_for, detail, "" if ok else how, action,
                        required and fails, "" if ok else MORE.get(how, "")))  # fmt: skip
    order = {MISSING: 0, WARN: 1, OK: 2}
    return sorted(out, key=lambda i: order[i.state])


# --- the quick check (every start) -----------------------------------------------------------


def _found(program: str) -> bool:
    if "/" in program:
        return os.access(program, os.X_OK)
    return shutil.which(program) is not None


def quick_missing(cfg: dict | None = None) -> list[Item]:
    """The required things this machine lacks, found without starting any program."""
    from turntable2mesh.core.config import binary, load_config

    cfg = cfg if cfg is not None else load_config()
    out: list[Item] = []
    for name, key, how in (("COLMAP", "colmap", COLMAP_HOW), ("ExifTool", "exiftool",
                                                                EXIFTOOL_HOW)):  # fmt: skip
        prog = binary(cfg, key)
        if not _found(prog):
            _, what_for, _, _ = _known(name)
            out.append(Item(name, MISSING, what_for, f"Not found: {prog}", how, GUIDE,
                            more=MORE[how]))  # fmt: skip
    for mod, name in (("torch", "PyTorch"), ("sam2", "SAM 2")):
        try:
            present = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError):
            present = False
        if not present:
            plain, what_for, how, _ = _known(name)
            out.append(Item(plain, MISSING, what_for, "Not installed", how, GUIDE, more=MORE[how]))
    try:
        from turntable2mesh.ml import registry

        gone = []
        for model, mf in registry.MODELS.items():
            p = registry.weights_path(cfg, model)
            if not p.is_file() or p.stat().st_size != mf.size:
                gone.append(model)
        if gone:
            why = "Not downloaded: " + ", ".join(gone)
            out.append(Item("Masking models", MISSING, "cut out the object", why, WEIGHTS_HOW,
                            FETCH, more=MORE[WEIGHTS_HOW]))  # fmt: skip
    except Exception as e:  # noqa: BLE001 - a broken registry is the full check's to report
        log.debug("weights quick check: %s", e)
    return out


def banner_text(missing: list[Item]) -> str:
    """One line for the Import screen's banner: what is missing, then the fix. It names what is
    missing while that fits the wording rule (six words), else counts it; the tooltip
    (`banner_tip`) always names every one."""
    from turntable2mesh.app.wording import LABEL, words

    text = ", ".join(i.name for i in missing) + " missing. Press Check setup."
    if words(text) <= LABEL:
        return text
    return f"{len(missing)} things missing. Press Check setup."


def banner_tip(missing: list[Item]) -> str:
    """The banner's tooltip: the same in full."""
    names = ", ".join(i.name for i in missing)
    one = len(missing) == 1
    return (f"This tool can't process photos yet: {names} {'is' if one else 'are'} missing. "
            f"Press Check setup to see how to get {'it' if one else 'them'}.")  # fmt: skip


def install_guide() -> Path | None:
    """docs/INSTALL.md of this checkout, when it is there."""
    p = Path(__file__).resolve().parents[3] / "docs" / "INSTALL.md"
    return p if p.is_file() else None


# --- where new projects go (asked once) ------------------------------------------------------


def settings_path() -> Path:
    from turntable2mesh.core.desktop import state_home

    return state_home() / "app-settings.json"


def _read() -> dict[str, Any]:
    try:
        d = json.loads(settings_path().read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        log.warning("app settings unreadable (%s): starting new ones", e)
        return {}
    return d if isinstance(d, dict) else {}


def projects_folder(cfg: dict | None = None) -> Path | None:
    """Where new projects go: [paths] projects_root in the config, else the folder chosen once in
    the app, else None (the app asks)."""
    from turntable2mesh.core.config import load_config

    cfg = cfg if cfg is not None else load_config()
    base = cfg.get("paths", {}).get("projects_root")
    if base:
        return Path(base).expanduser()
    chosen = _read().get("projects_folder")
    return Path(chosen) if isinstance(chosen, str) and chosen else None


def remember_projects_folder(folder: Path) -> None:
    """Keep the chosen folder for every later new project (written atomically)."""
    d = _read()
    d["format"] = 1
    d["projects_folder"] = str(Path(folder).expanduser().resolve())
    p = settings_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1) + "\n")
        os.replace(tmp, p)
    except OSError as e:
        log.warning("projects folder not remembered (%s)", e)


def config_with_projects_folder(cfg: dict | None = None) -> dict[str, Any]:
    """The user config with the remembered projects folder filled in when the config has none
    (for app/importer.plan)."""
    from turntable2mesh.core.config import load_config

    cfg = dict(cfg if cfg is not None else load_config())
    folder = projects_folder(cfg)
    if folder is not None and not cfg.get("paths", {}).get("projects_root"):
        cfg["paths"] = dict(cfg.get("paths", {})) | {"projects_root": str(folder)}
    return cfg
