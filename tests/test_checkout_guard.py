"""The package under test is this checkout's (CP7c: worktree tests ran main's code)."""

from __future__ import annotations

from pathlib import Path

import pytest

import turntable2mesh as T
from turntable2mesh.gpu.runner import gpu_env

CHECKOUT = Path(__file__).resolve().parent.parent


def test_package_comes_from_this_checkout():
    T.require_checkout(CHECKOUT)
    assert T.PACKAGE_SRC == CHECKOUT / "src"


def test_require_checkout_refuses_another_checkout(tmp_path):
    with pytest.raises(RuntimeError, match="imported from"):
        T.require_checkout(tmp_path)


def test_gpu_worker_imports_the_same_copy():
    env = gpu_env(1, {"PYTHONPATH": "/elsewhere/src"})
    parts = env["PYTHONPATH"].split(":")
    assert parts[0] == str(T.PACKAGE_SRC) and "/elsewhere/src" in parts
    assert env["HIP_VISIBLE_DEVICES"] == "1"
