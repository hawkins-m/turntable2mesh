"""COLMAP 4.x command lines (option names checked by tests against saved `-h` output).

GPU SIFT is never left to COLMAP's default: `FeatureExtraction.use_gpu` and
`FeatureMatching.use_gpu` both default to 1 in 4.1, which would pick OpenGL SIFT (DESIGN.md §4.6).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

LOG = ["--log_target", "stderr"]  # into our log file; COLMAP's own file target is elsewhere

# SIFT for low-texture objects (the figure set: 453 -> 1,358 features per frame). Domain
# size pooling and affine shape are CPU-only in COLMAP.
LOW_TEXTURE_SIFT = {
    "SiftExtraction.domain_size_pooling": "1",
    "SiftExtraction.estimate_affine_shape": "1",
    "SiftExtraction.max_num_features": "16384",
}

# camera model -> parameter list from a focal prior (f, principal point at the centre)
_PARAMS = {
    "SIMPLE_RADIAL": lambda f, cx, cy: [f, cx, cy, 0.0],
    "RADIAL": lambda f, cx, cy: [f, cx, cy, 0.0, 0.0],
    "OPENCV": lambda f, cx, cy: [f, f, cx, cy, 0.0, 0.0, 0.0, 0.0],
}
CAMERA_MODELS = tuple(_PARAMS)


def camera_params(model: str, focal_px: float, size: tuple[int, int]) -> str:
    w, h = size
    return ",".join(f"{v:.6g}" for v in _PARAMS[model](focal_px, w / 2, h / 2))


def _opts(d: dict[str, str]) -> list[str]:
    out: list[str] = []
    for k, v in d.items():
        out += [f"--{k}", v]
    return out


def feature_extractor(
    database: Path,
    images: Path,
    masks: Path,
    image_list: Path,
    camera_model: str,
    camera_params: str | None,
    use_gpu: bool = False,
    low_texture: bool = False,
    num_threads: int | None = None,
    existing_camera_id: int | None = None,
) -> list[str]:
    """One lens group (image list) -> one shared camera, focal prior as the start.
    `num_threads` caps the SIFT workers (None: COLMAP's default, one per core).
    `existing_camera_id`: photos added to a solved project join that camera (its intrinsics
    stay the solved ones; no new camera, no focal prior)."""
    args = [
        "feature_extractor",
        "--database_path", str(database),
        "--image_path", str(images),
        "--image_list_path", str(image_list),
        "--ImageReader.mask_path", str(masks),
    ]  # fmt: skip
    if existing_camera_id is not None:
        args += ["--ImageReader.existing_camera_id", str(existing_camera_id)]
        camera_params = None
    else:
        args += ["--ImageReader.single_camera", "1"]
    args += [
        "--ImageReader.camera_model", camera_model,
        "--FeatureExtraction.type", "SIFT",
        "--FeatureExtraction.use_gpu", "1" if use_gpu else "0",
        "--FeatureExtraction.max_image_size", "-1",
    ]  # fmt: skip
    if camera_params:
        args += ["--ImageReader.camera_params", camera_params]
    if low_texture:
        args += _opts(LOW_TEXTURE_SIFT)
    if num_threads is not None:
        args += ["--FeatureExtraction.num_threads", str(num_threads)]
    return args + LOG


# RANSAC seeds: COLMAP's default (-1) seeds from the clock, so
# geometric verification and registration differed run to run on the same input, more under
# CPU load (a synthetic test failed 1 in 3). A fixed seed makes each step repeatable.
SEED = "0"
# multi-start: each start maps with its own seed in its own thread, and
# that seed also runs its registration steps; set per thread with using_seed()
_seed: ContextVar[str | None] = ContextVar("colmap_seed", default=None)


def seed() -> str:
    """The RANSAC / mapper seed for commands built now: this thread's (using_seed), else SEED."""
    return _seed.get() or SEED


@contextmanager
def using_seed(value: int | str) -> Iterator[None]:
    tok = _seed.set(str(value))
    try:
        yield
    finally:
        _seed.reset(tok)


def _threads(n: int) -> list[str]:
    """Mapper threads: -1 = COLMAP's default (every core); 1 = repeatable under load (with a
    fixed seed, the multi-threaded mapper still differed in 3 of 6 runs under CPU load)."""
    return [] if n == -1 else ["--Mapper.num_threads", str(n)]


def exhaustive_matcher(database: Path, use_gpu: bool = False) -> list[str]:
    return [
        "exhaustive_matcher",
        "--database_path", str(database),
        "--FeatureMatching.type", "SIFT_BRUTEFORCE",
        "--FeatureMatching.use_gpu", "1" if use_gpu else "0",
        "--TwoViewGeometry.random_seed", seed(),
    ] + LOG  # fmt: skip


def mapper(database: Path, images: Path, out: Path, threads: int = -1) -> list[str]:
    """Defaults, including multiple_models (fragments are judged by the validate stage)."""
    return [
        "mapper",
        "--database_path", str(database),
        "--image_path", str(images),
        "--output_path", str(out),
        "--Mapper.random_seed", seed(),
    ] + _threads(threads) + LOG  # fmt: skip


# held: the frames already in the model and the shared camera stay as solved (adding photos)
HOLD_EXISTING = {
    "Mapper.fix_existing_frames": "1",
    "Mapper.ba_refine_focal_length": "0",
    "Mapper.ba_refine_principal_point": "0",
    "Mapper.ba_refine_extra_params": "0",
}


def image_registrator(database: Path, model: Path, out: Path, threads: int = -1) -> list[str]:
    """Register the database's images that aren't in `model` into it, existing frames and
    intrinsics held (local adjustments only)."""
    return [
        "image_registrator",
        "--database_path", str(database),
        "--input_path", str(model),
        "--output_path", str(out),
        "--Mapper.random_seed", seed(),
    ] + _opts(HOLD_EXISTING) + _threads(threads) + LOG  # fmt: skip


def point_triangulator(database: Path, images: Path, model: Path, out: Path,
                       threads: int = -1) -> list[str]:  # fmt: skip
    """New points from the registered frames; existing points kept, poses and intrinsics held."""
    return [
        "point_triangulator",
        "--database_path", str(database),
        "--image_path", str(images),
        "--input_path", str(model),
        "--output_path", str(out),
        "--clear_points", "0",
        "--refine_intrinsics", "0",
        "--Mapper.random_seed", seed(),
    ] + _opts(HOLD_EXISTING) + _threads(threads) + LOG  # fmt: skip


def image_deleter(model: Path, out: Path, names: Path) -> list[str]:
    """Delete the images named in `names` (one name per line) from a model."""
    return [
        "image_deleter",
        "--input_path", str(model),
        "--output_path", str(out),
        "--image_names_path", str(names),
    ] + LOG  # fmt: skip


def model_converter(model: Path, out: Path, output_type: str = "TXT") -> list[str]:
    return [
        "model_converter",
        "--input_path", str(model),
        "--output_path", str(out),
        "--output_type", output_type,
    ] + LOG  # fmt: skip


def model_analyzer(model: Path) -> list[str]:
    return ["model_analyzer", "--path", str(model)] + LOG
