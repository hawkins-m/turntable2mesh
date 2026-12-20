# Hardware: what turntable2mesh has been tested on

## Tested

One machine, used for all development and testing:

- Ubuntu 26.04, AMD Ryzen 9 9950X3D (16 cores), 64 GB of RAM
- Two AMD Radeon AI PRO R9700 graphics cards (RDNA4, gfx1201, 32 GB each)
- ROCm 7.2 with PyTorch 2.9.1 for ROCm

Full versions of every tool are in [INSTALL.md](INSTALL.md).

## What needs the graphics card

The masking models (BiRefNet for the backdrop, SAM 2 for the object) run on the GPU through
PyTorch and ROCm, and so does splat training (Brush, through Vulkan). Everything else runs on the
processor: reading the photos, the camera solve (COLMAP), meshing (OpenMVS) and the exports.

## Settings the tool makes for its own GPU jobs

- **One half-precision routine is switched off.** AMD's MIOpen library has several ways of
  computing the same convolution and picks the fastest the first time it meets one. One of them, a
  half-precision routine for RDNA cards, gives wrong results on the very large layers of the
  backdrop model. On a new install MIOpen could pick it, and every backdrop mask came out empty. The
  tool now switches that one routine off for its own GPU jobs (the setting
  `MIOPEN_DEBUG_AMD_WINOGRAD_FURY_RXS_F2X3=0`). Other programs on the machine are not affected, and
  if you have set that variable yourself, your value is kept. MIOpen still uses its other routines
  for that convolution.
- **Very large matrix multiplications are written another way.** In ROCm 7.2, a matrix
  multiplication with more than 524,288 rows, or a batch of more than 65,536, can give wrong
  results. The tool's own GPU code avoids both. `turntable2mesh doctor` tests each card and shows
  any it finds as a warning, which stops nothing.

If Prepare still stops with "Backdrop masks empty on … photos", see
[Known issues](KNOWN_ISSUES.md#prepare-stops-backdrop-masks-empty-on--photos).

## Not tested

- **NVIDIA graphics cards.** The tool may work with PyTorch for CUDA, but we have not tried it.
- **Computers without a graphics card (CPU only).** Not tried either.
- **Other AMD cards and other ROCm versions.** They may work. `turntable2mesh doctor` is the place
  to start: it tests the card and reports what it finds.

If you run it on other hardware, a short report of what worked and what didn't is welcome.
