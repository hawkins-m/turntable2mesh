"""Library versions in the GPU stages' manifest summaries, read without importing torch."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import types

from turntable2mesh.ml import versions


def test_reads_version_files_without_importing(tmp_path, monkeypatch):
    for pkg, body in {
        "torch": (
            "__version__ = '9.9.9+rocm1.2'\ngit_version = 'abc'\nhip: Optional[str] = '1.2.345'\n"
        ),
        "torchvision": "__version__ = '0.99.0+rocm1.2'\n",
    }.items():
        (tmp_path / pkg).mkdir()
        (tmp_path / pkg / "__init__.py").write_text("raise RuntimeError('imported')\n")
        (tmp_path / pkg / "version.py").write_text(body)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("torch", "torchvision"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(versions, "sam2_rev", lambda: "deadbeef")
    assert versions.ml_versions() == {
        "torch": "9.9.9+rocm1.2",
        "torchvision": "0.99.0+rocm1.2",
        "hip": "1.2.345",
    }
    assert versions.ml_versions(sam2=True)["sam2_rev"] == "deadbeef"


def test_missing_packages_give_none(monkeypatch):
    monkeypatch.setattr(versions.importlib.util, "find_spec", lambda name: None)

    def missing(name):
        raise versions.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(versions.metadata, "distribution", missing)
    assert versions.ml_versions(sam2=True) == {
        "torch": None,
        "torchvision": None,
        "hip": None,
        "sam2_rev": None,
    }


def test_sam2_rev_from_the_pep610_record(monkeypatch):
    rec = {"url": "https://example.invalid/sam2.git", "vcs_info": {"commit_id": "0123abc"}}
    text = json.dumps(rec)
    dist = types.SimpleNamespace(read_text=lambda f: text if f == "direct_url.json" else None)
    monkeypatch.setattr(versions.metadata, "distribution", lambda name: dist)
    assert versions.sam2_rev() == "0123abc"


def test_this_venv_and_no_torch_import():
    """In the real venv (when torch is installed): same answer as torch itself, and reading
    the versions doesn't import torch."""
    code = textwrap.dedent(
        """
        import json, sys
        from turntable2mesh.ml.versions import ml_versions
        v = ml_versions(sam2=True)
        print(json.dumps({"v": v, "imported": "torch" in sys.modules}))
        """
    )
    out = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                    check=True).stdout)  # fmt: skip
    assert out["imported"] is False
    if out["v"]["torch"] is None:
        return
    import torch

    assert out["v"]["torch"] == torch.__version__
    assert out["v"]["hip"] == torch.version.hip
