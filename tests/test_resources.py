"""summary.resources: peak RSS of the stage's process tree and wall time."""

from __future__ import annotations

import subprocess
import sys

import pytest

from turntable2mesh.core import resources as R

pytestmark = pytest.mark.skipif(not R.PROC.is_dir(), reason="needs /proc (Linux)")

HOG = (
    "b = bytearray(300 * 1024 * 1024); b[::4096] = b'x' * len(b[::4096]); "
    "import time; time.sleep(1.5)"
)


def test_a_child_process_counts_in_the_peak():
    with R.ResourceSampler(interval=0.1) as rs:
        subprocess.run([sys.executable, "-c", HOG], check=True)
    r = rs.result()
    assert r["peak_rss_child_mib"] > 250 and r["peak_child"].startswith("python")
    assert r["peak_rss_total_mib"] >= r["peak_rss_child_mib"] + r["peak_rss_self_mib"] * 0.5
    assert r["wall_s"] >= 1.5 and r["samples"] >= 5


def test_run_cached_records_resources(tmp_path, isolated_config):
    from pydantic import BaseModel

    from turntable2mesh.core.project import Project
    from turntable2mesh.core.stage import CacheSpec, UnitOutput, load_manifest, run_cached

    class P(BaseModel):
        x: int = 1

    (tmp_path / "photos").mkdir()
    proj = Project.create(tmp_path / "proj", tmp_path / "photos")
    out = proj.root / "o.txt"

    def body():
        out.write_text("x")
        return UnitOutput([out], summary={"n": 1})

    run_cached(proj, CacheSpec("demo", 1, P(), {}, {}), body)
    s = load_manifest(proj, "demo").summary
    assert s["n"] == 1 and set(s["resources"]) == {
        "peak_rss_total_mib", "peak_rss_self_mib", "peak_rss_child_mib", "peak_child", "wall_s",
        "samples", "interval_s",
    }  # fmt: skip
    assert s["resources"]["peak_rss_self_mib"] > 10
