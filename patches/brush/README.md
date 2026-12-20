# Brush patch: train rgba views over a random background

`randbg.patch` changes one file of [Brush](https://github.com/ArthurBrussee/brush)
(`crates/brush-train/src/train.rs`) at upstream commit
`3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486` (tag v0.3.0). `tools/brush_build.sh` clones that commit,
applies the patch and builds `brush_app`.

## Licence

Brush is licensed under the Apache License 2.0. The patch is a modification of Brush's source and is
distributed under the same licence (Apache-2.0), separately from this repo's own code. The modified
lines carry a `randbg patch:` comment, which serves as the notice of change required by section 4(b).
Brush's full licence text is in its repository (`LICENSE`); a built binary is Brush, under
Apache-2.0, and is not part of this repo.

## What it does

Stock Brush 0.3.0 renders every training view over a black background (`background = Vec3::ZERO`).
For views with a real alpha channel (the splat stage's **rgba** variant), the target is the
premultiplied image, so its background is black too. A dark, opaque Gaussian over the background
then matches the target colour exactly and pays only the alpha term (`--match-alpha-weight`,
default 0.1 x its opacity). On a black turntable seen through gaps or clear parts, that is how dark
ghosts survive.

With the patch, each training step of an rgba view draws a random background colour (seeded
from the step number), renders the splat over it, and composites the target over the same
colour (`target + (1 - alpha) x background`). Any opacity where the target is transparent now
pays a full colour error. This is the standard remedy in 3DGS trainers for masked objects.

- **rgba variant:** changed as above. The alpha term is unchanged.
- **masks variant** (`masks/` folder, Brush's `alpha_is_mask`): unchanged; it keeps the black
  background. The loss there is multiplied by the mask, so a mask-0 pixel contributes nothing
  whatever the background colour; a random background would only touch pixels inside the mask
  (it would push the object to full opacity) and cannot remove ghosts over the background.
- **views without alpha:** unchanged (black).
- **eval renders** (`--eval-save-to-disk`) stay over black, as before.

Brush's own comment said a random background "so far" looked worse; that was for its general
training path, where most datasets have no alpha. Here it applies only to views with alpha.

## Provenance

`tools/brush_build.sh` writes `brush_build.json` beside the binary (upstream commit, the patch's
sha256, rustc version, the binary's sha256). The splat stage reads it and records, in each
variant's `summary.versions`: `brush_build` ("stock 0.3.0 release", "patched: randbg" or
"unknown"), `brush_sha256`, `brush_commit`, `brush_patch`, `brush_patch_sha256`, `rustc`, and logs
which Brush ran. A sidecar whose `binary_sha256` doesn't match the binary is ignored.
