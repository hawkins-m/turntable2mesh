"""Shared fixtures; auto-skip tests whose external binary is missing."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # `from fixtures.synth import ...`

CHECKOUT = Path(__file__).resolve().parent.parent


def pytest_configure(config):
    """Fail the run if the package comes from another checkout (a shared venv's editable
    install shadowing a worktree: CP7c found branch tests running main's code)."""
    import turntable2mesh as T

    got = Path(T.__file__).resolve().parent.parent  # by path: works with any version of T
    if got != CHECKOUT / "src":
        pytest.exit(
            f"turntable2mesh imported from {got}, not this checkout ({CHECKOUT / 'src'})",
            returncode=4,
        )


def pytest_collection_modifyitems(config, items):
    if not config.pluginmanager.hasplugin("pytest-qt"):  # an install without the dev group
        skip = pytest.mark.skip(reason="window test: needs pytest-qt (`uv sync`, dev group)")
        for item in items:
            if "qtbot" in getattr(item, "fixturenames", ()):
                item.add_marker(skip)
    for marker, binary in (("exiftool", "exiftool"), ("colmap", "colmap")):
        if shutil.which(binary):
            continue
        skip = pytest.mark.skip(reason=f"{binary} not on PATH")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """Point the user config at an empty temp file so tests never read the real one."""
    from turntable2mesh.core import config

    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[paths]\nprojects_root = "{tmp_path / "projects"}"\n')
    monkeypatch.setattr(config, "CONFIG_PATH", cfg)
    return cfg


@pytest.fixture(autouse=True)
def _no_machine_state(tmp_path_factory, monkeypatch):
    """Tests never see this machine's real job records or its real free RAM (2026-11-21: three
    tests failed while the owner's mesh ran). Environment variables, so the CLI jobs and pickers
    the tests start inherit them; a test that needs a RAM figure sets its own."""
    monkeypatch.setenv("T2M_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
    monkeypatch.setenv("T2M_FAKE_FREE_RAM_GB", "1000")
    monkeypatch.setenv("T2M_NO_LIVE_PREVIEW", "1")  # no real SAM 2 server from the Fix page
    # no fallback to this machine's install locations (~/Applications/openMVS, ~/bin/colmap...)
    # when a test leaves a binary unset
    monkeypatch.setenv("T2M_NO_INSTALL_DEFAULTS", "1")
    # the user state and data folders (app log, recent projects, the desktop entry): never the
    # real ones under ~/.local
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("data")))


@pytest.fixture(autouse=True)
def _no_pipeline_target():
    """The CLI sets the running command for "missing stage" texts (core/pipeline.py); in-process
    CLI tests must not leak it into later tests."""
    from turntable2mesh.core import pipeline

    pipeline.set_target(None)
    yield
    pipeline.set_target(None)


@pytest.fixture(autouse=True)
def _no_code_changes_policy(monkeypatch):
    """--code-changes / --include and `run`'s default live in the environment (so detached
    jobs inherit them); in-process CLI tests must not leak them into later tests."""
    from turntable2mesh.core.stage import CODE_CHANGES_ENV, INCLUDE_ENV

    monkeypatch.delenv(CODE_CHANGES_ENV, raising=False)
    monkeypatch.delenv(INCLUDE_ENV, raising=False)


@pytest.fixture(autouse=True)
def _reset_cancel():
    """A test that sends this process a real SIGTERM leaves core/cancel's flag set (a real process
    exits after a cancel); colmap/tool.run refuses to start programs while it is set."""
    yield
    from turntable2mesh.core import cancel

    cancel._cancelling = False
    cancel._pending = False
