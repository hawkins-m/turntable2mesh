"""Start a job so it outlives the app: `python -m turntable2mesh.app.launch LOG -- PROGRAM ARGS…`.

The app starts this with `QProcess.startDetached` (which returns the PID but can't redirect
output). Here stdout and stderr go to LOG (appended), stdin to /dev/null, the process gets its
own session (a closed terminal or app doesn't take it down), and then PROGRAM replaces this
process: same PID, so the app follows and cancels the job by the PID it was given."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    a = sys.argv[1:] if argv is None else argv
    if len(a) < 3 or a[1] != "--":
        sys.exit("usage: python -m turntable2mesh.app.launch LOG -- PROGRAM [ARGS…]")
    log, cmd = a[0], a[2:]
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.close(nul)
    try:
        os.setsid()
    except OSError:  # already a session leader
        pass
    # the job runs the same package as the app, writes its log as it goes, and reports only to
    # the events file given on its command line
    pkg_parent = str(Path(__file__).resolve().parents[2])
    old = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = pkg_parent + (os.pathsep + old if old else "")
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.pop("TURNTABLE2MESH_EVENTS", None)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
