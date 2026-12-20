"""Originals referenced in place: hashing, change detection, copies, removable media."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from turntable2mesh.core.hashing import sha256_file
from turntable2mesh.core.project import Project, ProjectError
from turntable2mesh.core.sources import (
    SourceChanged,
    build_sources,
    is_removable,
    load_sources,
    verify_sources,
)


@pytest.fixture
def photos(tmp_path):
    d = tmp_path / "photos"
    d.mkdir()
    for i in range(3):
        (d / f"IMG_{i}.CR3").write_bytes(os.urandom(2048))
        (d / f"IMG_{i}.JPG").write_bytes(os.urandom(1024))
    (d / "notes.txt").write_text("not an image")
    return d


def snapshot(folder):
    return {
        p.name: (sha256_file(p), p.stat().st_mtime_ns, p.stat().st_mode) for p in folder.iterdir()
    }


def test_reference_in_place_and_verify(tmp_path, photos, isolated_config):
    before = snapshot(photos)
    proj = Project.create(tmp_path / "proj", photos)
    src = build_sources(proj)
    assert not src.copied and not proj.source_copy_dir.exists()
    assert sorted(f.rel for f in src.files) == sorted(
        n for n in before if n.endswith((".CR3", ".JPG"))
    )
    verify_sources(proj)
    verify_sources(proj, full=True)
    assert snapshot(photos) == before  # the photo folder is only read


def test_changed_original_refuses(tmp_path, photos, isolated_config):
    proj = Project.create(tmp_path / "proj", photos)
    build_sources(proj)
    p = photos / "IMG_1.CR3"
    data = bytearray(p.read_bytes())
    data[100] ^= 0xFF
    st = p.stat()
    p.write_bytes(bytes(data))
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))  # same size and mtime: needs full verify
    verify_sources(proj)  # quick check trusts size + mtime
    with pytest.raises(SourceChanged, match="changed since ingest"):
        verify_sources(proj, full=True)
    os.utime(p, None)  # mtime moves -> the quick check re-hashes and catches it
    with pytest.raises(SourceChanged):
        verify_sources(proj)


def test_missing_and_added_files_refuse(tmp_path, photos, isolated_config):
    proj = Project.create(tmp_path / "proj", photos)
    build_sources(proj)
    (photos / "IMG_9.JPG").write_bytes(b"new")
    with pytest.raises(SourceChanged, match="new file"):
        verify_sources(proj)
    (photos / "IMG_9.JPG").unlink()
    (photos / "IMG_0.JPG").unlink()
    with pytest.raises(SourceChanged, match="missing"):
        verify_sources(proj)


def test_copy_makes_read_only_copies(tmp_path, photos, isolated_config):
    before = snapshot(photos)
    proj = Project.create(tmp_path / "proj", photos, copy=True)
    src = build_sources(proj, copy=True)
    assert src.copied
    for f in src.files:
        c = proj.source_copy_dir / f.rel
        assert sha256_file(c) == f.sha256
        assert not c.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
        assert c.stat().st_ino != (photos / f.rel).stat().st_ino  # never a hard link
    assert snapshot(photos) == before
    assert load_sources(proj).path(proj, "IMG_0.CR3") == proj.source_copy_dir / "IMG_0.CR3"


def test_project_inside_photo_folder_rejected(photos, isolated_config):
    with pytest.raises(ProjectError):
        Project.create(photos / "proj", photos)


MOUNTINFO = """\
22 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
40 22 8:17 / /mnt/card rw,relatime shared:5 - exfat /dev/sdb1 rw
41 22 8:33 / /run/media/user/SD rw,relatime shared:6 - vfat /dev/sdc1 rw
42 22 0:50 / /mnt/net rw - nfs server:/x rw
"""


def test_removable_detection(tmp_path):
    sysfs = tmp_path / "sys"
    # nvme0n1p2 -> parent nvme0n1 (removable 0); sdb1 -> parent sdb (removable 1)
    for disk, flag in (("nvme0n1", "0"), ("sdb", "1")):
        (sysfs / "devices" / disk).mkdir(parents=True)
        (sysfs / "devices" / disk / "removable").write_text(flag + "\n")
    blk = sysfs / "class_block"
    blk.mkdir()
    for part, disk in (("nvme0n1p2", "nvme0n1"), ("sdb1", "sdb")):
        (sysfs / "devices" / disk / part).mkdir()
        (blk / part).symlink_to(sysfs / "devices" / disk / part)
    assert is_removable(Path("/mnt/card/DCIM"), MOUNTINFO, blk)
    assert is_removable(Path("/run/media/user/SD/x"), MOUNTINFO, blk)
    assert not is_removable(Path("/mnt/net/x"), MOUNTINFO, blk)
    assert not is_removable(Path("/home/x"), MOUNTINFO, blk)
