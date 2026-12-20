"""Originals: referenced in place by path + SHA-256 (DESIGN.md §4.1).

`sources.json` records every original's path (relative to the photo folder), SHA-256, size and
mtime. Photos added later from other folders (`turntable2mesh add`) are recorded per folder under
`added`, in the order they were added; a project without additions keeps its file and digest.
Every command re-checks them and refuses to run if a hash changed. Originals are copied
into `00_source/` (read-only copies) only with `--copy`, or automatically when the photo folder
is on removable media. The photo folder itself is only ever read.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
from pathlib import Path

from pydantic import BaseModel, PrivateAttr

from turntable2mesh.core.hashing import atomic_write_text, digest, sha256_files
from turntable2mesh.core.project import Project

log = logging.getLogger(__name__)

RAW_EXT = {".cr3", ".cr2", ".arw", ".dng", ".nef", ".raf"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SUPPORTED = RAW_EXT | IMG_EXT


class SourceChanged(RuntimeError):
    """An original changed or disappeared since ingest."""


class SourceFile(BaseModel):
    rel: str
    sha256: str
    size: int
    mtime_ns: int


class AddedFolder(BaseModel):
    """Photos added to the project later from another folder (`turntable2mesh add`)."""

    folder: str  # absolute, like Sources.folder
    copied: bool
    removable: bool
    added: str  # when (ISO time)
    files: list[SourceFile]

    @property
    def copy_dir_name(self) -> str:
        return f"added-{digest(self.folder)[:8]}"


class Sources(BaseModel):
    folder: str  # the photo folder (absolute; sources.json lives in the project, not the repo)
    copied: bool
    removable: bool
    files: list[SourceFile]
    added: list[AddedFolder] = []  # photos added later, oldest first (dumped only when any)

    _added_of: dict[str, AddedFolder] | None = PrivateAttr(default=None)

    def _where(self, rel: str) -> AddedFolder | None:
        if self._added_of is None:
            self._added_of = {f.rel: a for a in self.added for f in a.files}
        return self._added_of.get(rel)

    def path(self, project: Project, rel: str) -> Path:
        a = self._where(rel) if self.added else None
        if a is not None:
            return (project.source_copy_dir / a.copy_dir_name if a.copied else Path(a.folder)) / rel
        return (project.source_copy_dir if self.copied else Path(self.folder)) / rel

    def all_files(self) -> list[SourceFile]:
        """The original folder's files, then each added folder's."""
        return [*self.files, *(f for a in self.added for f in a.files)]

    def added_rels(self) -> set[str]:
        return {f.rel for a in self.added for f in a.files}

    @property
    def digest(self) -> str:
        base = [(f.rel, f.sha256) for f in self.files]
        if not self.added:
            return digest(base)  # projects without additions keep their digest
        return digest(
            {"files": base, "added": [[(f.rel, f.sha256) for f in a.files] for a in self.added]}
        )

    def dump(self) -> str:
        return self.model_dump_json(indent=1, exclude=None if self.added else {"added"}) + "\n"


def scan_folder(folder: Path) -> list[Path]:
    """Supported image files directly in `folder`, sorted by name. Sub-folders are not
    scanned (a warning names any that hold images)."""
    if not folder.is_dir():
        raise FileNotFoundError(f"photo folder not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        if any(f.suffix.lower() in SUPPORTED for f in sub.rglob("*") if f.is_file()):
            log.warning("sub-folder %s holds images; it is not scanned", sub.name)
    if not files:
        raise FileNotFoundError(f"no supported images in {folder}")
    return files


def _mounts(mountinfo: str) -> list[tuple[str, str]]:
    """(mount point, device) from /proc/self/mountinfo text."""
    out = []
    for line in mountinfo.splitlines():
        parts = line.split()
        if " - " not in line or len(parts) < 5:
            continue
        mnt = parts[4].replace("\\040", " ")
        dev = line.split(" - ", 1)[1].split()[1]
        out.append((mnt, dev))
    return out


def is_removable(
    path: Path, mountinfo: str | None = None, sys_block: Path = Path("/sys/class/block")
) -> bool:
    """True when `path` lives on removable media: a mount under /media or /run/media, or a
    block device whose sysfs `removable` flag (or its parent disk's) is 1."""
    path = path.resolve()
    if mountinfo is None:
        try:
            mountinfo = Path("/proc/self/mountinfo").read_text()
        except OSError:
            return False
    best = ("", "")
    for mnt, dev in _mounts(mountinfo):
        if (path == Path(mnt) or Path(mnt) in path.parents) and len(mnt) > len(best[0]):
            best = (mnt, dev)
    mnt, dev = best
    if mnt.startswith(("/media/", "/run/media/")):
        return True
    if not dev.startswith("/dev/"):
        return False
    name = Path(dev).name
    node = sys_block / name
    for cand in (node, node.resolve().parent if node.exists() else None):
        if cand is None:
            continue
        flag = cand / "removable"
        try:
            if flag.read_text().strip() == "1":
                return True
        except OSError:
            continue
    return False


def build_sources(project: Project, copy: bool | None = None, workers: int = 8) -> Sources:
    """Hash the photo folder's images, copy them if needed, write sources.json."""
    folder = project.source_folder
    files = scan_folder(folder)
    removable = is_removable(folder)
    do_copy = bool(copy) or removable or bool(project.meta["source"].get("copy"))
    if removable and not copy:
        log.warning("%s is on removable media: copying originals into 00_source/", folder)
    stats = [f.stat() for f in files]
    log.info("hashing %d originals", len(files))
    hashes = sha256_files(files, workers)
    if do_copy:
        dst_dir = project.source_copy_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            dst = dst_dir / f.name
            if dst.exists() and dst.stat().st_size == f.stat().st_size:
                continue
            tmp = dst.with_name(f".{dst.name}.tmp")
            shutil.copy2(f, tmp)
            os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            os.replace(tmp, dst)
        log.info("copied %d originals into %s (read-only)", len(files), project.rel(dst_dir))
    src = Sources(
        folder=str(folder),
        copied=do_copy,
        removable=removable,
        files=[
            SourceFile(rel=f.name, sha256=h, size=s.st_size, mtime_ns=s.st_mtime_ns)
            for f, h, s in zip(files, hashes, stats, strict=True)
        ],
    )
    atomic_write_text(project.sources_json, src.dump())
    return src


class AddRefused(ValueError):
    """Photos can't be added as asked; the message says why."""


def add_folder(project: Project, folder: Path, copy: bool | None = None,
               workers: int = 8) -> tuple[Sources, AddedFolder]:  # fmt: skip
    """Hash an added photo folder's images and record them in sources.json under `added`
    (copied into 00_source/added-<id>/ when asked or on removable media). Refuses a folder
    already in the project and photos whose names (stems) the project already has. Adding the
    same folder again with the same files is a no-op that returns the existing record."""
    from datetime import datetime

    folder = folder.expanduser().resolve()
    src = load_sources(project)
    if folder == project.root or project.root in folder.parents:
        raise AddRefused("the photo folder can't be inside the project folder")
    for a in src.added:
        if Path(a.folder) == folder:
            return src, a
    if folder == Path(src.folder):
        raise AddRefused(f"{folder} is the project's own photo folder")
    files = scan_folder(folder)
    have = {Path(f.rel).stem.lower() for f in src.all_files()}
    clash = sorted({p.name for p in files if p.stem.lower() in have})
    if clash:
        raise AddRefused(
            f"{len(clash)} photo(s) in {folder} have the name of a photo already in the project "
            f"(e.g. {clash[0]}); frames are known by name, so they can't be added"
        )
    removable = is_removable(folder)
    do_copy = bool(copy) or removable
    stats = [f.stat() for f in files]
    log.info("hashing %d added originals", len(files))
    hashes = sha256_files(files, workers)
    rec = AddedFolder(
        folder=str(folder), copied=do_copy, removable=removable,
        added=datetime.now().isoformat(timespec="seconds"),
        files=[SourceFile(rel=f.name, sha256=h, size=s.st_size, mtime_ns=s.st_mtime_ns)
               for f, h, s in zip(files, hashes, stats, strict=True)],
    )  # fmt: skip
    if do_copy:
        dst_dir = project.source_copy_dir / rec.copy_dir_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            dst = dst_dir / f.name
            if dst.exists() and dst.stat().st_size == f.stat().st_size:
                continue
            tmp = dst.with_name(f".{dst.name}.tmp")
            shutil.copy2(f, tmp)
            os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            os.replace(tmp, dst)
    src = src.model_copy(update={"added": [*src.added, rec]})
    atomic_write_text(project.sources_json, src.dump())
    return load_sources(project), rec


def load_sources(project: Project) -> Sources:
    if not project.sources_json.exists():
        raise SourceChanged(
            "sources.json missing: run `turntable2mesh prepare` (or `ingest`) first"
        )
    return Sources.model_validate_json(project.sources_json.read_text())


def verify_sources(project: Project, full: bool = False, workers: int = 8) -> Sources:
    """Refuse (SourceChanged) if any original is missing or its hash changed. Files whose size
    and mtime are unchanged are trusted unless `full`; the rest are re-hashed."""
    src = load_sources(project)
    problems, recheck = [], []
    for f in src.all_files():
        p = src.path(project, f.rel)
        try:
            st = p.stat()
        except FileNotFoundError:
            problems.append(f"missing: {p}")
            continue
        if full or st.st_size != f.size or st.st_mtime_ns != f.mtime_ns:
            recheck.append((f, p))
    folders = [(src.folder, src.copied, src.files)] + [(a.folder, a.copied, a.files)
                                                        for a in src.added]  # fmt: skip
    for folder, copied, files in folders:
        if copied or not Path(folder).is_dir():
            continue
        known = {f.rel for f in files}
        new = [p.name for p in scan_folder(Path(folder)) if p.name not in known]
        if new:
            problems.append(
                f"{len(new)} new file(s) in the photo folder {folder} since ingest "
                f"(e.g. {new[0]}); add photos from a new folder (`turntable2mesh add`) "
                "or start a new project"
            )
    if recheck:
        log.info("re-hashing %d originals", len(recheck))
        hashes = sha256_files([p for _, p in recheck], workers)
        for (f, p), h in zip(recheck, hashes, strict=True):
            if h != f.sha256:
                problems.append(f"changed since ingest: {p}")
    if problems:
        shown = "\n  ".join(problems[:10])
        more = f"\n  ... and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise SourceChanged(
            f"{len(problems)} original(s) changed or missing; refusing to run:\n  {shown}{more}"
        )
    return src


def has_added_photos(project: Project) -> bool:
    """Photos were added to the project after its first ingest (`turntable2mesh add`)."""
    if not project.sources_json.exists():
        return False
    try:
        return bool(load_sources(project).added)
    except (OSError, ValueError):
        return False
