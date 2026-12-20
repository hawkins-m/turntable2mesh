"""The desktop launcher: a freedesktop `.desktop` entry and an icon under the user's data folder
(`install-desktop` / `uninstall-desktop`), and the user state folder the app logs to.

Exec points at the program that is running the install (the `.venv` binary in a checkout), so the
menu starts the same install the command came from. An entry already there under our name (the
owner's hand-written one, 2026-11-26) is replaced; its text is kept in the state folder first.
Uninstall removes only files this module wrote (they carry `X-Turntable2mesh-Installed`) unless
forced."""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path

log = logging.getLogger(__name__)

APP_ID = "turntable2mesh"
MARKER = "X-Turntable2mesh-Installed"


def data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or "~/.local/share").expanduser()


def state_home() -> Path:
    """The user state folder: the app's log and its recent-projects list."""
    return Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser() / APP_ID


def entry_path() -> Path:
    return data_home() / "applications" / f"{APP_ID}.desktop"


def icon_path() -> Path:
    return data_home() / "icons" / "hicolor" / "scalable" / "apps" / f"{APP_ID}.svg"


PNG_SIZE = 256


def png_path() -> Path:
    """The raster copy of the icon (docks and menus that don't draw SVG icons)."""
    return data_home() / "icons" / "hicolor" / f"{PNG_SIZE}x{PNG_SIZE}" / "apps" / f"{APP_ID}.png"


_QT_RENDER = """
import sys
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
app = QGuiApplication(sys.argv[:1])
size = int(sys.argv[3])
img = QImage(size, size, QImage.Format.Format_ARGB32)
img.fill(Qt.GlobalColor.transparent)
p = QPainter(img)
QSvgRenderer(sys.argv[1]).render(p)
p.end()
sys.exit(0 if img.save(sys.argv[2], "PNG") else 1)
"""


def render_png(svg: Path, png: Path, size: int = PNG_SIZE) -> str | None:
    """Draw the SVG icon as a size x size PNG: Qt's SVG renderer (the app's PySide6, in a child
    process on the offscreen platform, so no Qt application is left in this one), else
    rsvg-convert. Returns what drew it, or None when neither could (the SVG still serves)."""
    png.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen"}
    cmd = [sys.executable, "-c", _QT_RENDER, str(svg), str(png), str(size)]
    if subprocess.run(cmd, capture_output=True, env=env, check=False).returncode == 0:
        return "Qt"
    if shutil.which("rsvg-convert"):
        cmd = ["rsvg-convert", "-w", str(size), "-h", str(size), "-o", str(png), str(svg)]
        if subprocess.run(cmd, capture_output=True, check=False).returncode == 0:
            return "rsvg-convert"
    return None


def icon_source() -> Path:
    """The icon shipped in the package (src/turntable2mesh/assets/)."""
    return Path(str(resources.files("turntable2mesh") / "assets" / f"{APP_ID}.svg"))


def running_program() -> list[str]:
    """The command that starts this install: the console script that is running (absolute, symlinks
    kept so a venv stays a venv), else this Python with `-m turntable2mesh.cli`."""
    a0 = Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
    if a0 is not None and a0.name in (APP_ID, "t2m") and os.access(a0, os.X_OK):
        return [os.path.abspath(a0)]
    return [os.path.abspath(sys.executable), "-m", "turntable2mesh.cli"]


def _exec_quote(arg: str) -> str:
    """Quote one Exec argument per the Desktop Entry spec (double quotes; \\ " ` $ escaped)."""
    if arg and not any(c in arg for c in " \t\n\"'\\><~|&;$*?#()`"):
        return arg
    out = arg
    for c in ("\\", '"', "`", "$"):
        out = out.replace(c, "\\" + c)
    return f'"{out}"'


def entry_text(program: list[str]) -> str:
    exec_ = " ".join(_exec_quote(a) for a in [*program, "app"])
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.5",
        f"Name={APP_ID}",
        "GenericName=Turntable photos to 3D",
        "Comment=Turntable photo sets to masked, solved 3D projects",
        f"Exec={exec_}",
        f"TryExec={program[0]}",
        f"Icon={APP_ID}",
        "Terminal=false",
        "Categories=Graphics;3DGraphics;",
        f"StartupWMClass={APP_ID}",
        "StartupNotify=true",
        f"{MARKER}=true",
        "",
    ])  # fmt: skip


def is_ours(text: str) -> bool:
    return any(ln.strip() == f"{MARKER}=true" for ln in text.splitlines())


def exec_line(text: str) -> str | None:
    for ln in text.splitlines():
        if ln.startswith("Exec="):
            return ln[5:]
    return None


@dataclass
class Result:
    entry: Path
    icon: Path
    exec_: str
    png: Path | None = None  # the 256 px raster copy, when it could be drawn
    replaced: str | None = None  # "ours" | "hand-written" | None
    kept_copy: Path | None = None
    removed: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _refresh_caches(notes: list[str]) -> None:
    """Best effort: menus pick the entry up without a re-login on most desktops anyway."""
    icons = str(data_home() / "icons" / "hicolor")
    for cmd in (["update-desktop-database", str(entry_path().parent)],
                ["gtk-update-icon-cache", "-q", "-t", icons]):  # fmt: skip
        if shutil.which(cmd[0]):
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode == 0:
                continue
            why = r.stderr.strip()[:200]
            cache = data_home() / "icons" / "hicolor" / "icon-theme.cache"
            if cmd[0] == "gtk-update-icon-cache" and cache.exists():
                # an icon cache that can't be rebuilt (e.g. another app's icon with a space in
                # its name) still lists only the icons it had: desktops then miss ours and show
                # a generic one. Without it they read the folders directly.
                cache.unlink()
                notes.append(
                    f"{cmd[0]} couldn't rebuild {cache} ({why}); removed the old cache, which "
                    "didn't list this icon (desktops read the folder instead)"
                )
            else:
                notes.append(f"{cmd[0]} exited {r.returncode} (harmless): {why}")


def install(program: list[str] | None = None) -> Result:
    prog = program or running_program()
    entry, icon = entry_path(), icon_path()
    text = entry_text(prog)
    res = Result(entry, icon, exec_line(text) or "")
    if entry.exists():
        old = entry.read_text(errors="replace")
        res.replaced = "ours" if is_ours(old) else "hand-written"
        if not is_ours(old):
            st = state_home()
            st.mkdir(parents=True, exist_ok=True)
            res.kept_copy = st / f"{APP_ID}.desktop.replaced-{datetime.now():%Y%m%d-%H%M%S}"
            res.kept_copy.write_text(old)
    entry.parent.mkdir(parents=True, exist_ok=True)
    icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(icon_source(), icon)
    if render_png(icon, png_path()):
        res.png = png_path()
    else:
        res.notes.append("no PNG icon (neither PySide6's QtSvg nor rsvg-convert): menus that "
                         "need a raster icon show a generic one")  # fmt: skip
    tmp = entry.with_suffix(".desktop.tmp")
    tmp.write_text(text)
    tmp.chmod(0o755)  # some desktops only trust executable entries in the user folder
    os.replace(tmp, entry)
    if not os.access(prog[0], os.X_OK):
        res.notes.append(f"{prog[0]} isn't executable: the menu entry won't start")
    _refresh_caches(res.notes)
    log.info("desktop entry %s (Exec=%s)", entry, res.exec_)
    return res


def uninstall(force: bool = False) -> Result:
    entry, icon = entry_path(), icon_path()
    res = Result(entry, icon, "")
    if entry.exists():
        text = entry.read_text(errors="replace")
        res.exec_ = exec_line(text) or ""
        if is_ours(text) or force:
            entry.unlink()
            res.removed.append(entry)
        else:
            res.notes.append(f"{entry} wasn't written by install-desktop (no {MARKER}); kept. "
                             "--force removes it")  # fmt: skip
    if res.removed or not entry.exists():
        for f in (icon, png_path()):
            if f.exists():
                f.unlink()
                res.removed.append(f)
    _refresh_caches(res.notes)
    return res


def shell_command(program: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in program)


def app_log_path() -> Path:
    return state_home() / "app.log"


def start_app_log() -> Path | None:
    """Log the `turntable2mesh` logger (INFO and up) to app.log in the state folder, rotated at
    2 MB with 3 old copies: started from the menu there is no terminal to read. None when the
    folder can't be written (the app still starts)."""
    from logging.handlers import RotatingFileHandler

    p = app_log_path()
    lg = logging.getLogger("turntable2mesh")
    if any(getattr(h, "_t2m_app_log", False) for h in lg.handlers):
        return p
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(p, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    except OSError:
        return None
    h._t2m_app_log = True  # type: ignore[attr-defined]
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    h.setLevel(logging.INFO)
    lg.addHandler(h)
    if lg.getEffectiveLevel() > logging.INFO:
        lg.setLevel(logging.INFO)
    lg.info("app start: %s (pid %d, python %s)", " ".join(sys.argv), os.getpid(),
            sys.version.split()[0])  # fmt: skip
    return p


def notify_without_qt(title: str, text: str) -> bool:
    """A message for a failure before Qt is available (PySide6 missing): zenity, kdialog or
    notify-send, whichever exists. False when none does (the log file still has it)."""
    for cmd in (["zenity", "--error", "--no-wrap", f"--title={title}", f"--text={text}"],
                ["kdialog", "--title", title, "--error", text],
                ["notify-send", "-u", "critical", title, text]):  # fmt: skip
        if shutil.which(cmd[0]):
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
    return False
