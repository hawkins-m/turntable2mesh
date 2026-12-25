# Installing turntable2mesh

From a fresh Linux machine to a passing `turntable2mesh doctor`.

**Tested:** Ubuntu 26.04.1, AMD Radeon AI PRO R9700 (RDNA4, gfx1201) ×2, ROCm 7.2,
PyTorch 2.9.1+rocm7.2.1, COLMAP 4.1.1 built without CUDA, ExifTool 13.50, Python 3.12 via
uv 0.13. Also followed from start to finish in a Debian 13 container on that machine (GPUs passed in;
the differences are noted in steps 2, 3b and 3d). **Untested:** NVIDIA GPUs, CPU-only machines,
other distributions. They may work, but nothing here has been tried on them. [HARDWARE.md](HARDWARE.md) says what was tested and
what the tool sets for its own GPU jobs.

**The first run needs internet.** Model files download on first use: COLMAP's
ALIKED/LightGlue ONNX models (from COLMAP's GitHub releases, checked by SHA256), the SAM 2
weights (Hugging Face) and the BiRefNet backdrop model (via `rembg`, from GitHub). After that
everything runs offline.

## 1. System packages

```bash
sudo apt update
sudo apt install -y git curl build-essential libimage-exiftool-perl
```

`libimage-exiftool-perl` provides `exiftool`, which reads CR3/ARW/DNG metadata.

Then get the code (every later step runs from this folder):

```bash
git clone https://github.com/hawkins-m/turntable2mesh.git
cd turntable2mesh
```

Run every command below in one terminal, from this folder.

## 2. GPU driver and ROCm (AMD)

Follow AMD's ROCm install guide for your distribution:
<https://rocm.docs.amd.com/projects/install-on-linux/en/latest/>

On Debian 13, AMD's quick start for Debian 13 (ROCm 7.2.4, `sudo apt install rocm`) worked with
the cards above, although AMD lists Radeon cards as supported only on Ubuntu and RHEL.

Then:

```bash
sudo usermod -aG render,video "$USER"   # log out and back in afterwards
amd-smi metric -m                        # should list every GPU and its VRAM
```

## 3. COLMAP (built from source, with ONNX for ALIKED/LightGlue)

The distribution package is COLMAP 3.x and lacks the 4.x features the app uses, so build it:

```bash
bash tools/colmap_install.sh
```

- Builds COLMAP 4.1.1 (override with `COLMAP_VERSION=...`) without CUDA and with ONNX,
  installs it to `~/Applications/colmap` and puts a launcher at `~/bin/colmap`.
- Asks for `sudo` once, for `apt`. Needs internet during the build (ONNX Runtime is
  downloaded by COLMAP's CMake, pinned by SHA256). Takes 15–40 minutes.
- On anything other than Ubuntu 26.04 it tells you what was tested and asks before going on.
- It stops early if ONNX or download support got switched off, and at the end checks that
  `colmap feature_extractor -h` lists the ALIKED options.

turntable2mesh finds COLMAP on your `PATH` or, failing that, at `~/bin/colmap`, so nothing
else needs setting. COLMAP prints its help to **stderr**, so to check by hand:

```bash
~/bin/colmap feature_extractor -h 2>&1 | grep -c AlikedExtraction    # > 0
```

Dense MVS (`patch_match_stereo`) needs CUDA and does not work in this build; the app never
uses it.

## 3b. OpenMVS (optional, for meshes; CPU only, no CUDA)

Meshes come from [OpenMVS](https://github.com/cdcseacave/openMVS), run as separate programs
(`turntable2mesh mesh <project>`, `--detach` to run it in the background; `turntable2mesh status`
follows it).
It is AGPL-3.0, so turntable2mesh never links, bundles or ships it: you build it yourself, outside
this repo, and tell turntable2mesh where it is: `[binaries] openmvs_dir` in the config (step 6)
or the `TURNTABLE2MESH_OPENMVS` environment variable, set to the folder holding the programs
(`~/Applications/openMVS/install/bin/OpenMVS` below). `turntable2mesh doctor` shows the version it
finds. Tested: OpenMVS **v2.4.0 with one upstream commit reverted** (step 3) **and a local fusion fix**
(step 5) on Ubuntu 26.04
(GCC 15, Boost 1.90, OpenCV 4.10, CGAL 6.1), about 80 s to build with 16 threads.

One script does all of it: it installs any missing build packages (asking for `sudo` only then),
clones v2.4.0 and vcglib into `~/Applications/openMVS`, adds the local commits below, builds and
installs (about 80 s of compiling with 16 threads, plus the downloads):

```bash
bash tools/openmvs_build.sh
```

turntable2mesh finds the result in `~/Applications/openMVS/install/bin/OpenMVS` when
`[binaries] openmvs_dir` is unset. The local commits, all AGPL-3.0 like OpenMVS
(`patches/openmvs/README.md`):

1. **Revert of upstream commit `b9f03be`** (2025-12-04, "viewer: improve file type associations").
   Besides viewer changes it changed the image sampler so that sampling an 8-bit image into a
   float colour reads the pixels as floats, with the wrong stride and past the end of the rows.
   Texturing's seam levelling samples images that way, so with it v2.4.0 writes black for most
   faces. Upstream fixed the same line after v2.4.0 (`eeedab7`). The two viewer files that
   conflict keep v2.4.0's version (the viewer isn't built).
2. **Three build edits for Ubuntu 26.04** (`patches/openmvs/ubuntu-26.04-build.patch`; none affects
   meshing): Boost.System is header-only in Boost 1.90; libjxl (JPEG XL) is optional; the JPEG XL
   writer option needs OpenCV 4.11 and Ubuntu ships 4.10.
3. **The fusion memory fix** (`patches/openmvs/fusion-memory.patch`). Without it, DensifyPointCloud
   can crash with a segmentation fault during fusion on large sets (seen on a 582-view set, twice).
4. **TextureMesh at full resolution** (`patches/openmvs/on-demand-images.patch`): `--on-demand-images`
   keeps only the pixels the texture uses, so the finishing stage can texture at full resolution
   (the wallet at level 0 in 17 GiB instead of about 151). Leave it out with
   `OPENMVS_ON_DEMAND=0 bash tools/openmvs_build.sh`; the finishing stage then textures as before.

Built elsewhere, or a stock OpenMVS: set `[binaries] openmvs_dir` in the config (step 6) or the
`TURNTABLE2MESH_OPENMVS` environment variable to the folder holding the programs.
An unmodified v2.4.0 doesn't build with the system libraries on Ubuntu 26.04 or Debian 13: it
needs `libjxl-dev`, and then stops on `IMWRITE_JPEGXL_QUALITY` because both ship OpenCV 4.10. The
build edits of item 2 (`git apply patches/openmvs/ubuntu-26.04-build.patch` in the OpenMVS source)
are enough to build it; they don't change meshing.

**Seam levelling is on by default** (`[params.mesh] seam_leveling = true`) and needs the revert
in step 3. An unmodified v2.4.0 (from any source, vcpkg included) writes black for most faces with
it on. The app tests each TextureMesh once (a three-second synthetic scene; the result is kept in
the user cache as `openmvs_probe.json`) and, with such a build, textures with seam levelling off and
says so in the log and the stage summary (`seam_leveling_off`): the colours are then right, with
visible seams and patchy colour between patches. Rebuild with the revert to get seam levelling.

**Mesh defaults** (`[params.mesh]`): densify at up to 3600 px (`max_resolution`), `refine = true` at
`refine_resolution_level = 2`, and `texture_max_image_px = 4096`. TextureMesh has no maximum-resolution
option and holds every view's image at its file size (a 61 MP camera's set came within a few GB of
64 GB), so the texture stage runs in `texture/` on copies of the images capped at that many pixels
on the long side. `0` textures from the full-resolution images, as before; sharper textures, more RAM.

**Memory guard:** each OpenMVS stage starts only when free RAM is at least its predicted peak x
`[params.mesh] ram_margin` (default 1.10). `turntable2mesh mesh --ram-margin 1.0` starts on the
prediction alone, for one run (see Known issues below).

**RAM:** with the defaults no stage passed 33 GB (densify 18-23 GB, refine 15-33, texture 7-9) on
the three test sets. Refine at level 1 (about 55 GB on a 267-frame 24 MP set) and texturing from the
full-res images (55 GB with 61 MP images) need far more. Run one OpenMVS job at a time on a 64 GB
machine. The stage guard predicts each stage's peak from its input size (`RAM_MODEL` in `stages/mesh.py`,
fitted to measured runs): a 300-view 61 MP set's refine needs about 57 GiB free.

Alternatives, if the edits above stop applying: upstream's own route builds every dependency
with [vcpkg](https://github.com/microsoft/vcpkg) and needs none of the three build edits for v2.4.0 (still the revert in step 3; it compiles
OpenCV, Boost and CGAL from source, so the first build is long; upstream's list of build packages
includes `xorg-dev`). The current development branch already contains the first two fixes but
also needs TinyEXIF, which Ubuntu doesn't package, and still needs the third.

## 3c. Brush (for splats)

Splats come from [Brush](https://github.com/ArthurBrussee/brush) 0.3.0, run as a separate program
from `[binaries] brush` in the config. Two builds work:

- **The release binary** (`brush-app-x86_64-unknown-linux-gnu.tar.xz` from the v0.3.0 release):
  unpack it anywhere and point the config at `brush_app`.
- **The patched build (recommended for the rgba variant):** stock Brush trains over a black
  background, so dark ghosts over the background cost almost nothing; the patch trains rgba
  views over a random background colour instead (`patches/brush/README.md`, Apache-2.0 like
  Brush). Install Rust user-level with [rustup](https://rustup.rs) (no sudo), then build:

  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh
  sh /tmp/rustup-init.sh -y --no-modify-path --profile minimal
  bash tools/brush_build.sh     # ~/Applications/brush-randbg/app/brush_app, about 2 min
  ```

  It clones upstream commit `3edecbb` (tag v0.3.0), applies the patch and writes
  `brush_build.json` beside the binary. The tool finds the binary there without a config
  change; with `BRUSH_PREFIX` set elsewhere, set `[binaries] brush` to it.

Each splat records which build trained it (`brush_build` in the variant's `summary.versions`,
with the binary's sha256, the upstream commit, the patch's sha256 and the rustc version) and the
run log names it. Switching between builds re-runs the splat (the stock release keys as before).

## 3d. Blender and the `finish` extra (optional, for the finished asset)

`turntable2mesh finish` turns the OpenMVS mesh into a light asset with its own UVs, a baked colour
texture and a normal map. On top of OpenMVS (3b) it needs:

- **Blender**, run as a separate program to bake the normal map (GPL; never linked or bundled).
  Tested: Blender 5.3 from the Snap Store, and Debian 13's own `blender` package (4.3.2).

  ```bash
  sudo snap install blender --classic
  blender --version
  ```

  Without snap (Debian has none by default, and snap doesn't run in containers), use the
  distribution's package instead:

  ```bash
  sudo apt install -y blender
  blender --version
  ```

  turntable2mesh finds `blender` on your `PATH`; set `[binaries] blender` in the config (step 6) if it
  is elsewhere. Without Blender, set `[params.finish] normal_map = false` and the stage skips the
  normal map.
- **The `finish` extra** (Open3D and xatlas, both MIT) for the working mesh, UVs and colour bake.
  Install it in step 4 with `uv sync --extra finish` (add `--group app` too if you use the app:
  `uv sync --group app --extra finish`). `turntable2mesh doctor` shows whether it is there. Without
  it, a run that includes the finished asset stops before it starts and says so.

## 4. uv, Python and the environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # see https://docs.astral.sh/uv/
source "$HOME/.local/bin/env"                       # uv on PATH in this terminal (new ones get it)
uv sync
uv run pre-commit install
```

Commands that run turntable2mesh or its tools go through `uv run` (as below), which uses the
project's environment in `.venv`; or activate it once per terminal with `source .venv/bin/activate`
and drop the `uv run`.

`uv sync` creates `.venv` with a uv-managed Python 3.12 (`.python-version`) and installs
everything from `uv.lock`, including the default dependency groups:

- **ml**: PyTorch, torchvision and triton for ROCm 7.2.1 (AMD's wheels from
  `repo.radeon.com`, exact builds), SAM 2 at the tested commit (built against that torch
  with `SAM2_BUILD_CUDA=0`, so without its CUDA extension), safetensors, matplotlib,
  huggingface_hub.
- **picker**: Qt (PySide6-Essentials), so `turntable2mesh prompt` can open a window.
- **dev**: pytest, pytest-qt (so the window tests run), ruff, pre-commit.

Optional extra, not installed by default:

- **finish**: Open3D and xatlas for `turntable2mesh finish` (step 3d). Install with
  `uv sync --extra finish`.

Optional group, not installed by default:

- **app**: the desktop window (`turntable2mesh app`): PySide6-Essentials and pytest-qt. Install with
  `uv sync --group app` (it keeps the default groups). **Licence:** Qt for Python (PySide6) is
  LGPL-3.0. The app links it dynamically from the venv and doesn't modify it, so the LGPL lets the
  app keep its own licence; a packaged release must let users swap in their own Qt / PySide6 build
  and must ship the LGPL text with it.

**pycolmap** (a core dependency, pinned to 4.1.1, the COLMAP version the CLI runs) does one job: the bundle
adjustment with the old frames held when photos are added to a solved project (`turntable2mesh add`); every other
COLMAP step runs the `colmap` binary. **Licence:** BSD-3-Clause (part of COLMAP); its wheel bundles Ceres and the other
libraries COLMAP links, under their own permissive licences.

A plain `uv run …` keeps that environment as it is. If `.venv` is ever rebuilt, it comes
back complete from the lock (from uv's cache, without downloading again).

Why a uv-managed Python: when the OS upgrades a system Python (e.g. apt 3.12.15 → 3.12.16),
uv deletes `.venv` and creates it again on the next `uv run`. A uv-managed Python takes
patch upgrades (`uv python upgrade 3.12`) in place.

Use this project's own venv. Don't share one with ComfyUI or other ML tools: their pinned
dependencies collide. The ROCm wheels are for Linux x86_64 only; for another ROCm version,
change the `rocm` index URL and the three pins in `pyproject.toml`, then `uv lock`.

Check PyTorch:

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.device_count())"
```

On ROCm the device is still called `cuda` in PyTorch; `torch.version.hip` must not be `None`.
SAM 2 warns once that it can't import `_C` and skips a hole-filling post-process. That's
expected and harmless here.

## 5. Model weights and the rest

Model weights (BiRefNet ~0.4 GB, SAM 2.1 large ~0.9 GB), pinned by revision and SHA-256,
into `[paths] model_cache`:

```bash
uv run turntable2mesh models fetch
```

A file whose hash doesn't match is refused. An identical SAM 2 checkpoint already in the
Hugging Face cache is copied instead of downloaded.

## 6. Config

```bash
mkdir -p ~/.config/turntable2mesh
cp config.example.toml ~/.config/turntable2mesh/config.toml
```

Nothing in it needs changing for a first run: COLMAP, OpenMVS and Brush are found where the
scripts above put them. Edit `[paths]` (where projects go) and `[binaries]` for tools installed
elsewhere. Machine-specific values live only there, never in the repo.

## 7. Check everything

```bash
uv run turntable2mesh doctor
```

It checks COLMAP (version, ALIKED listed), ExifTool, the GPUs (`amd-smi`: count, free VRAM),
PyTorch (ROCm build, devices visible), SAM 2 (importable), and the pinned model weights
(present, hash matches), and OpenMVS and Brush (optional; a – line when not installed, which
stops nothing). Each other line is ✓, ✗ or ⚠:
every ✗ is a failure and comes with a fix hint, and the exit code is 1 if there is one. A ⚠ is a
warning that stops nothing: the GPU self-tests report known ROCm bugs that turntable2mesh's own
GPU code works around (docs/DESIGN.md §5), and a card that fails the
`repeat_interleave` test is kept away from the splat renderer. The last line counts both.

Example on the tested machine (two cards, OpenMVS and Brush built by the scripts above):

```
✓ config: ~/.config/turntable2mesh/config.toml
✓ model cache: ~/.cache/turntable2mesh/models
✓ COLMAP version: 4.1.1 (without CUDA)
✓ COLMAP ALIKED (ONNX): AlikedExtraction.* listed
✓ ExifTool: 13.50
✓ AMD GPUs: 2 GPU(s); free VRAM GPU0 30.1/31.9 GB, GPU1 31.8/31.9 GB
✓ PyTorch: 2.9.1+rocm7.2.1.gitff65f5bc, ROCm/HIP 7.2.53211-e1a6bc5663
✓ GPU visible to torch: AMD Radeon AI PRO R9700, AMD Radeon AI PRO R9700
✓ SAM 2: importable
✓ weights birefnet-general: birefnet-general-9ab37426bf4d.safetensors (ZhengPeng7/BiRefNet@e2bf8e4…)
✓ weights sam2.1-hiera-large: sam2.1-hiera-large-2647878d5dfa.pt (facebook/sam2.1-hiera-large@665f8e2…)
✓ OpenMVS: v2.4.0 (~/Applications/openMVS/install/bin/OpenMVS)
✓ Brush: patched: randbg (sha256 dc17adc1bc50ccff)
✓ pycolmap: 4.1.1 (COLMAP 4.1.1)
✓ GPU0 batched past 65,536 (rocblas): correct
⚠ GPU0 2-D past 524,288 rows (rocblas): 75,712 wrong rows (known ROCm bug; turntable2mesh's own GPU code avoids it)
✓ GPU0 repeat_interleave (tensor repeats): correct
✓ GPU1 batched past 65,536 (rocblas): correct
⚠ GPU1 2-D past 524,288 rows (rocblas): 75,712 wrong rows (known ROCm bug; turntable2mesh's own GPU code avoids it)
⚠ GPU1 repeat_interleave (tensor repeats): fails: HIP error: the operation cannot be performed in the present state (keep the GPU splat renderer off this GPU)
0 failures, 3 warnings (warnings don't stop anything; see docs/INSTALL.md 7)
```

The SAM 2 weights show up in the last `weights` line; there is no separate "SAM 2 weights cached" check.
The three warnings are this machine's: another card may show none, or other ones.

## 8. Menu entry for the app (optional)

Install the `app` group, then add the app to the desktop's application menu:

```bash
uv sync --group app
uv run turntable2mesh install-desktop
```

It writes `~/.local/share/applications/turntable2mesh.desktop` and the icon
`~/.local/share/icons/hicolor/scalable/apps/turntable2mesh.svg`, with a 256 px PNG copy beside it under
`256x256/apps/` for docks that don't draw SVG icons. If the icon cache there can't be rebuilt (another app's
icon with a space in its name stops `gtk-update-icon-cache`), the old cache is removed, so the desktop reads the
folder and finds the new icon. The entry starts the same install you ran
the command from (with a checkout, the `.venv/bin/turntable2mesh` binary). Run it from the install you
want the menu to start; run it again after moving the checkout. An entry already there under the same
name is replaced, and a copy of it is kept in `~/.local/state/turntable2mesh/`. `turntable2mesh
uninstall-desktop` removes the entry and the icon (only the ones `install-desktop` wrote, unless
`--force`); the app log and the recent-projects list stay.

## Notes

- **ComfyUI or other GPU apps running?** They hold VRAM. `doctor` shows free VRAM per GPU;
  pick the freer card with `HIP_VISIBLE_DEVICES=<n>`. (`amd-smi process` can list a job on
  every GPU; trust the per-device numbers instead.)
- **BiRefNet** runs on the GPU from vendored code (no code is downloaded or run from the model's source).
  The first half-precision run on a new machine spends ~30 s once on kernel tuning.

## Known issues

The install and memory ones are below; the full list, with the app's, is in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md).

- **Autofix time limit.** Autofix (part of `run`) starts a round of re-masking and re-solving only
  when it expects the round to finish within 90 minutes, and says what it stopped on. A project whose
  solve alone takes about that long gets no autofix round. To raise the limit, set it in the project's
  `project.toml` (0 means no limit):

  ```toml
  [params.autofix]
  time_limit_minutes = 180
  ```

  Autofix reads it on its next run.
- **Mesh runs near the total RAM are refused.** Each OpenMVS stage starts only when free RAM is at
  least its predicted peak × 1.10. A run whose peak is close to the machine's total RAM (for example
  about 55 GiB on a 60 GiB machine) is refused although it would fit. Run it with
  `uv run turntable2mesh mesh <project> --ram-margin 1.0` (or set `[params.mesh] ram_margin`). Densify on
  an OpenMVS build with the fusion fix sizes its memory use from the RAM that is free, so its peak
  can't be predicted exactly.
- **The finish stage with the standard OpenMVS build plans its texture step against all of the RAM.**
  With the on-demand loader (`patches/openmvs/on-demand-images.patch`, built by default by
  `tools/openmvs_build.sh`) it lowers the thread count until the predicted peak fits half the RAM
  (`[params.finish] ram_target_gib`, `finish --ram-target`). A build without that patch loads every
  view at once and has no threads to trade, so it plans against the whole RAM and can fill it. Use
  the patched build, or pick a coarser level with `[params.finish] texture_level`.
- **The normal map differs slightly between runs.** Blender's bake of `normal.png` is not repeatable:
  two runs on the same input differ in a few texels, by at most 2 levels out of 255. The colour
  texture, the meshes and the UV layout are byte-identical between runs. When comparing finish
  outputs byte for byte, leave out `normal.png` and `summary.json` (which holds timings).
