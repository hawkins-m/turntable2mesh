# turntable2mesh

**Turntable photos in, clean 3D out. Linux, no NVIDIA required.**

turntable2mesh takes an unedited photo set of an object on a turntable (RAW or JPEG) and turns it
into a masked, colour-consistent, solved COLMAP project with the turntable and backdrop removed.
From there it makes Gaussian splats (Brush), a textured mesh (OpenMVS), an optional finished asset
with clean UVs, and export packages for other tools.

Along the way it produces:

- masks that cut out the backdrop **and** the turntable (BiRefNet + SAM 2, a few clicks per ring)
- one consistent colour treatment across the whole set (no per-frame auto adjustments)
- a list of the few frames that need user intervention, and tools to fix them
- a solved COLMAP sparse model, checked against quality gates
- exports for Brush, OpenMVS, PhotoCatch, RealityScan and archival

**Examples:** the [walkthrough](docs/WALKTHROUGH.md) follows one photo set from import to a finished asset, with screenshots.

## What runs where

What needs a GPU: the masking models (SAM 2 and BiRefNet, through PyTorch) and splat training
(Brush, through Vulkan). An AMD GPU with ROCm does both; that is what it is built and tested on.
Everything else runs on the CPU: RAW decoding and colour, the COLMAP solve, OpenMVS meshing and the
exports. "No NVIDIA required" does not mean "no GPU needed".

## Requirements

- Linux (tested: Ubuntu 26.04), Python 3.12 via `uv`
- An AMD GPU with ROCm for the masking models (tested on RDNA4). NVIDIA and CPU-only are untested;
  see [docs/HARDWARE.md](docs/HARDWARE.md).
- COLMAP 4.x built from source (`tools/colmap_install.sh`) and ExifTool
- For splats: [Brush](https://github.com/ArthurBrussee/brush) 0.3.0 (`tools/brush_build.sh` builds it
  with this repo's random-background patch)
- For meshes: [OpenMVS](https://github.com/cdcseacave/openMVS), built from source
  (`tools/openmvs_build.sh`). 64 GB of RAM is recommended for meshes at the default settings.
- For the finished asset: the `finish` extra and Blender

## Install

**See [docs/INSTALL.md](docs/INSTALL.md)**: step by step from a fresh machine, ending with
`uv run turntable2mesh doctor`, which checks every dependency and prints a fix for anything missing.
The first run needs internet (model files download on first use). Known issues are listed in
[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

## Quick start

From the checkout:

```bash
uv run turntable2mesh prepare /path/to/photos        # ingest, group into rings, previews; stops for review
uv run turntable2mesh prompt <project>               # place the anchor clicks for each ring
uv run turntable2mesh run <project> --targets colmap,splat,mesh
uv run turntable2mesh status <project>
```

Or do the same in the desktop window: `uv run turntable2mesh app` (needs `uv sync --group app`).
`uv run turntable2mesh install-desktop` adds it to the desktop's application menu. A screen-by-screen
walkthrough is in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Docs

- [docs/INSTALL.md](docs/INSTALL.md): installation, `doctor`, and known issues
- [docs/USER_GUIDE.md](docs/USER_GUIDE.md): starting the app
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): one photo set to a finished asset, screen by screen
- [docs/FINISH.md](docs/FINISH.md): the `finish` command's options
- [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md): known issues and what to do
- [docs/DESIGN.md](docs/DESIGN.md): how it works and why

## Licence

Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), except the OpenMVS patches in
`patches/openmvs/`, which are AGPL-3.0 like OpenMVS itself (see `patches/openmvs/LICENSE`).
Copyright 2026 Mason Hawkins.
