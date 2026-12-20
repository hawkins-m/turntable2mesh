"""Model weights: pinned sources and hashes, fetched once into the model cache.

Weights never live in the repo (project rule: no model weights in git). Each entry pins a
source revision and the
file's SHA-256; a file whose hash doesn't match is refused, so nothing unreviewed loads.
BiRefNet ships safetensors; the SAM 2 checkpoint is a PyTorch file, which SAM 2 itself loads
with `torch.load(weights_only=True)` (tensors only, no code), and it is hash-pinned as well.
"""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str
    size: int
    license: str
    source: str

    @property
    def filename(self) -> str:
        ext = Path(self.url).suffix or ".bin"
        return f"{self.name}-{self.sha256[:12]}{ext}"


MODELS: dict[str, ModelFile] = {
    "birefnet-general": ModelFile(
        name="birefnet-general",
        url=(
            "https://huggingface.co/ZhengPeng7/BiRefNet/resolve/"
            "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4/model.safetensors"
        ),
        sha256="9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154",
        size=444_473_596,
        license="MIT",
        source="ZhengPeng7/BiRefNet@e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
    ),
    "sam2.1-hiera-large": ModelFile(
        name="sam2.1-hiera-large",
        url=(
            "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/"
            "665f8e2ad61cf5f53d65644ff27c8ee525124610/sam2.1_hiera_large.pt"
        ),
        sha256="2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
        size=898_083_611,
        license="Apache-2.0",
        source="facebook/sam2.1-hiera-large@665f8e2ad61cf5f53d65644ff27c8ee525124610",
    ),
}

HF_CACHE = Path("~/.cache/huggingface/hub").expanduser()


class WeightsError(RuntimeError):
    pass


MODEL_CACHE = Path("~/.cache/turntable2mesh/models").expanduser()


def model_cache(cfg: dict) -> Path:
    """[paths] model_cache, else the default folder."""
    p = cfg.get("paths", {}).get("model_cache")
    if p:
        return Path(p).expanduser()
    return MODEL_CACHE


def weights_path(cfg: dict, name: str) -> Path:
    return model_cache(cfg) / MODELS[name].filename


def verify(path: Path, mf: ModelFile) -> None:
    if not path.exists():
        raise WeightsError(
            f"{mf.name}: weights missing ({path}); run `turntable2mesh models fetch`"
        )
    if path.stat().st_size != mf.size:
        raise WeightsError(f"{mf.name}: {path} has the wrong size; delete it and fetch again")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    if h.hexdigest() != mf.sha256:
        raise WeightsError(f"{mf.name}: SHA-256 mismatch for {path}; refusing to load it")


def fetch(cfg: dict, name: str, opener=urllib.request.urlopen) -> Path:
    """Download (if needed) and verify. Writes to a temp file, renames only after the hash
    matches."""
    mf = MODELS[name]
    dst = weights_path(cfg, name)
    if dst.exists():
        verify(dst, mf)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    repo = mf.source.split("@")[0].replace("/", "--")
    blob = HF_CACHE / f"models--{repo}" / "blobs" / mf.sha256  # HF names blobs by SHA-256
    if blob.exists() and blob.stat().st_size == mf.size:
        import shutil

        log.info("%s: copying the identical file from the Hugging Face cache", name)
        shutil.copyfile(blob, tmp)
        try:
            verify(tmp, mf)
        except WeightsError:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, dst)
        return dst
    log.info("downloading %s (%.0f MB) from %s", name, mf.size / 1e6, mf.source)
    h = hashlib.sha256()
    req = urllib.request.Request(mf.url, headers={"User-Agent": "turntable2mesh"})
    with opener(req) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1 << 22):
            h.update(chunk)
            out.write(chunk)
    if h.hexdigest() != mf.sha256:
        tmp.unlink(missing_ok=True)
        raise WeightsError(f"{name}: downloaded file's SHA-256 doesn't match the pinned hash")
    os.replace(tmp, dst)
    log.info("%s verified and saved to %s", name, dst)
    return dst
