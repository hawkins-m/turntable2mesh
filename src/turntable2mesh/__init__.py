"""turntable2mesh: turntable photo sets in, masked and solved COLMAP projects out.

Package layout (see docs/DESIGN.md §6):
    core/       project model, manifests and stage cache, config, settings, events
    stages/     ingest, group, aids, backdrop, mask, cull, solve, validate, audit, ...
    exporters/  one module per export target
    gpu/        device discovery, subprocess runner, GPU workers
    app/        the PySide6 desktop window
    cli.py      command-line entry point
"""

__version__ = "0.0.1"

from pathlib import Path as _Path

PACKAGE_SRC = _Path(__file__).resolve().parent.parent  # the src/ dir this copy was imported from


def require_checkout(checkout: str | _Path) -> None:
    """Fail unless this package was imported from `checkout`/src.

    A shared virtual environment's editable install points at one checkout; code run from
    another worktree silently imports that one instead of its own. Tests, scratch
    scripts and GPU workers call this with the checkout they mean to run."""
    want = (_Path(checkout).expanduser().resolve() / "src").resolve()
    if PACKAGE_SRC != want:
        raise RuntimeError(
            f"turntable2mesh imported from {PACKAGE_SRC}, not from {want}: "
            "run with PYTHONPATH=src from the checkout (or its own venv)"
        )
