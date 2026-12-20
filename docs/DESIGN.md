# turntable2mesh: design

How turntable2mesh works and why it is built the way it is. Read this before a non-trivial change.
Section numbers (§4.4 and so on) are what code comments refer to.

---

## 1. What it is for

You give it a folder of unedited photos of an object on a turntable (RAW or JPEG). It gives back a
solved, masked, colour-consistent COLMAP project, plus export packages for the next tool: Gaussian
splats (Brush), a textured mesh (OpenMVS), RealityScan, PhotoCatch and others.

The hard, repetitive middle step of photogrammetry is turning a few hundred photos into clean,
posed, consistent inputs. turntable2mesh automates it so that a shoot can be queued and processed
overnight, every set goes through the same colour pipeline and quality gates, and every output
records how it was made (camera, settings, tool versions, parameters).

**Not goals:** writing our own dense reconstruction (OpenMVS is run as an external program), mesh
retopology, de-lighting, Windows or macOS. The tool hands off to OpenMVS, Brush, Blender and others;
it doesn't replace them.

## 2. Core ideas

- **Two mask models, each doing what it is good at.** A general background-removal model keeps the
  turntable, because a turntable is part of "the thing on display". BiRefNet removes the backdrop
  with fine edges; SAM 2's video predictor separates the object from the turntable from a few clicks
  per ring and follows it round the ring as if the ring were a video. The final mask is BiRefNet's
  edge inside SAM 2's object (§4.4).
- **COLMAP needs masks on turntable sets.** Without them the static backdrop has features in every
  frame and tells the solver the camera never moved. Black (0) in a COLMAP mask means "ignore"; the
  mask for `images/x/012.jpg` is `masks/x/012.jpg.png`.
- **Consistency over pretty frames.** Splat training and texturing need neighbouring frames to agree.
  Colour and white balance are set once per set and applied identically to every frame; the only
  per-frame quantity allowed is an exposure gain measured on the backdrop, and it is logged (§4.3).
  No content-driven per-frame adjustment, ever.
- **Originals are never modified.** They are referenced in place and checked by hash; copies are
  made only when asked or when the source is on removable media.
- **Proxies.** Masking and solving run on downscaled copies (3200 px by default; masks at 1600 px).
  Full resolution is decoded again only for the exports that need it.
- **Every stage is cached on disk** with a manifest, so any stage can be re-run alone and unchanged
  stages are skipped (§6).
- **Command line first.** Every stage works headless from the CLI; the desktop app is a client of the
  same stages and holds no pipeline logic.

## 3. Capture model

```
Session            one object, one shoot
 └─ Side           the object's placement on the turntable (it is flipped between sides)
     └─ Ring       one camera height
         └─ Frame  one photo; the turntable turns a step between frames
```

- Rings and sides are found automatically from time gaps and from how the backdrop moves between
  groups (a camera move shifts the backdrop, a flip doesn't) and are confirmed by the user (§4.2).
- **Recommended capture:** camera in full manual (aperture, shutter, ISO, white balance in Kelvin);
  in-camera "help" off (Canon Auto Lighting Optimizer and Highlight Tone Priority, Sony DRO, auto
  picture styles), because these change each JPEG by its content; room lights off; the same number
  of frames per ring; an aperture short of the diffraction limit (around f/8 on high-resolution
  bodies).
- **Optional capture aids:** a colour chart frame, a clean plate (the empty turntable from a ring's
  camera position) and printed ArUco markers on the turntable top. A set without aids runs exactly
  the same; the aids only add information (§4.2, §4.8).

## 4. Pipeline stages

Each stage is a function `(project, params) -> result` that writes its outputs and a manifest
(input hashes, parameters, tool versions). `prepare` runs ingest, group and previews and stops for
review; `run` runs mask → solve → validate → audit → autofix → the chosen export targets.

### 4.1 Ingest

- Each original is recorded in `sources.json` (path, SHA-256, size, mtime); every command refuses to
  run if one changed. Copies go to `00_source/` only with `--copy` or from removable media, never as
  hard links (a read-only hard link would change the original too).
- A RAW and a JPEG with the same base name are one frame; the RAW is the source and the camera JPEG
  is a preview only (it carries per-frame processing and in-camera lens corrections the RAW doesn't
  have). JPEG-only sets work, with a warning.
- Metadata comes from ExifTool. In-camera processing settings and the exposure mode are recorded and
  warned about when they would make frames disagree.
- RAW decoding uses fixed scaling (`no_auto_bright=True` and `adjust_maximum_thr=0.0`; rawpy's
  default rescales each image by its own brightest pixel, a hidden per-frame auto-brightness),
  linear 16-bit, one white balance and one exposure scale for the whole set.
- Proxies: long edge 3200 px (sRGB JPEG, EXIF kept so COLMAP gets the focal length as a prior) and
  1600 px copies for the mask models.
- **SfM-only proxies:** a copy of the proxies with one fixed, set-wide local-contrast and sharpening
  filter, used only for feature extraction and matching. RAW proxies are flatter than camera JPEGs and
  SIFT can lose the matches that link sides on them. They are never exported or used for masks,
  colour, training or texturing.
- **Adding photos to a solved project** (`add`): the new frames are decoded with the original set's
  white balance and exposure scale, every earlier proxy is kept, and a group shot at its own exposure
  gets a gain measured on the backdrop. Per-frame stages run on the new frames only, and their
  manifests record that the new data extends the old, so earlier rings stay up to date.

### 4.2 Group, capture aids and ring geometry

- `group` proposes rings in its own file, `grouping.toml` (machine-written, editable, never
  overwritten once edited or confirmed): one entry per ring with its side, camera height, frames and
  options, plus excluded frames with a reason. `run` refuses until the grouping is confirmed and every
  ring has prompts.
- Time gaps give candidate cuts. Camera position is compared on the gradient of log brightness, which
  ignores lighting changes. Small groups join the neighbouring ring whose backdrop matches; a ring
  that starts over after an incomplete one is a restart (the incomplete one is masked but left out of
  the solve). A ring that returns to its first view has closed its turn, so a ring at the same camera
  position after it is a new side.
- Each ring gets a camera elevation (from the turntable's ellipse) and a level (low, mid, high).
- `aids` looks for colour chart frames, clean plates and ArUco markers; group classifies them before
  proposing rings. Aid frames are never in a ring. The `geometry` stage fits each ring's turntable
  angle per frame and measures the turntable region on its clean plate, which the mask checks use.

### 4.3 Colour

All colour work is in linear RAW space, before any tone curve.

- **Built:** one white balance (the median of the frames' as-shot multipliers) and one exposure scale
  for the whole set; a fixed tone curve, linear in the mid-tones with a soft highlight shoulder, then
  sRGB, the same for every frame. Added photos get a per-group gain measured on the backdrop.
- **Designed, not built yet:** a colour matrix fitted to a chart frame, applied to the whole set, and a
  per-frame, per-channel exposure gain measured on backdrop pixels (clamped to ±40 %, logged, flagged
  at the clamp). A change in light *direction* is flagged, never corrected.
- **Forbidden:** auto white balance, auto levels, per-frame tone curves, anything computed from the
  object's pixels. The SfM-only proxies (§4.1) are the one set-wide, content-independent exception,
  and they are used only for matching.

### 4.4 Mask

Per ring:

1. **BiRefNet** (vendored inference code, pinned weights, on the GPU in a worker process) gives a
   soft foreground mask: object plus turntable.
2. **SAM 2's video predictor** gets positive clicks on the object and negative clicks on the turntable
   on two anchor frames (frame 0 and the frame half a turn later, so parts hidden at frame 0 are
   prompted too) and propagates through the ring.
3. **Final mask** = (BiRefNet alpha > 0.5) ∩ dilated SAM 2 object, eroded by 1–2 px only along the
   contact line with the turntable. Small islands inside the turntable region are removed. No hole
   filling: gaps SAM 2 removes are usually real see-through gaps. Masks are made at 1600 px and scaled
   to the proxy with nearest neighbour.
4. **Checks, against the turntable region** (an ellipse swept down by the turntable's thickness,
   fitted over the whole ring or from the clean plate): (a) parts dropped outside the turntable region;
   (b) a sudden jump or dip in the kept area inside it compared with the neighbouring frames;
   (d) turntable kept inside the object's outline (recorded, not yet flagged). When the turntable fit
   is implausible (e.g. a nearly edge-on low ring) check (a) reports "unavailable" instead of flagging
   every frame.
5. **Prompting tools:** clicks; an add lasso (sends SAM 2 a mask prompt: the current mask plus the
   backdrop mask inside the lasso); a cut (removes the drawn region from the mask prompt). Box prompts
   don't work here: any box round the object contains the turntable it sits on. Corrections on any
   frame are added as SAM 2 conditioning frames (`add_all_frames_to_correct_as_cond=True`; otherwise
   the next propagation silently drops them).
6. **Propagation window:** a correction changes masks only within ±6 frames (wrapping round the ring).
   Frames outside the window whose mask *would* change a lot are flagged for review, never silently
   changed.
7. **Round-base rule:** a black round base on a black turntable loses its foot in SAM 2's mask. After a
   solve, a round contact circle fitted in 3-D gives each frame's foot region, and the BiRefNet pixels
   there that touch the mask are added back.

Overlays everywhere use three colours: green = kept, red = removed by SAM 2, blue = removed by the
backdrop model. Prompts live in `prompts/<ring>.json` in normalised coordinates, keyed by photo, with
each correction's source (user or automatic).

### 4.5 Sharpness and cull

`cull` scores sharpness inside the object mask, per tile, plus broken files (unreadable, truncated,
missing pair) and exposure outliers measured on the backdrop. It writes a ranked proposal with
full-resolution crops; `cull --apply` moves the accepted frames to the grouping's excluded list
(nothing is deleted). Culled image files go to a `soft/` folder beside the images, never inside it,
because COLMAP scans folders recursively.

### 4.6 Solve (COLMAP 4.x)

- CPU SIFT by default, one camera per lens group with the EXIF focal length as a prior, masks passed to
  feature extraction. `use_gpu` is always passed explicitly (it defaults to on in COLMAP 4.1).
  Camera model `SIMPLE_RADIAL` by default (RAW proxies carry no in-camera lens correction).
- **Low-texture mode** switches on when the median features per frame is below 470 per megapixel:
  re-extract with domain-size pooling, affine shape and more features.
- Exhaustive matching for typical set sizes. Incremental mapper.
- **Strategy `auto`:** the mapper seeds on the rings that aren't at board level; missing rings and then
  the board-level rings are registered one at a time into the held model, each checked by the gate.
- **Multi-start:** the mapper runs with several random seeds in parallel batches (as many as free RAM
  allows); each start is scored by how well its rings fit their masks, and the escalation stops at the
  first clean start. The whole solve then reruns with the kept seed, so results are repeatable.
- **Silhouette join:** model parts that share almost no points (the two faces of a flat object) are
  fitted to each other's masks with one similarity transform, kept only if both then fit their masks.
  Separate models from the mapper are joined the same way.
- **Turntable registration and repairs:** a ring that folds or misfits its masks is registered again on
  matches between near neighbours only, and frames that still disagree are left out and named
  ("pose disagrees with solve"). When more than half of the rings misfit at once, the solve names a
  block problem and the gate fails rather than hiding it.
- **Added photos** register into the existing model with every old pose and the camera held (pycolmap
  bundle adjustment), checked bit for bit afterwards. No full re-solve unless asked (`solve --resolve`).

### 4.7 Validate, audit, autofix and the flag list

- **Gates:** one model (fragments are ignored only if all their frames are also in the main model);
  ≥ 95 % of frames registered with ≥ 50 observed points; each ring's cameras on a flat circle (or an
  arc for a part turn); each ring going round its turn one way (catches folded rings); mean
  reprojection error under 1 px for SIFT; and not too many frames left out (≤ 5 %).
- **Audit (check c):** every sparse point lies on the object, so projected into every registered
  frame it must land inside that frame's silhouette. Points landing on removed pixels mark a dropped
  object part. Each frame is judged only with points triangulated without its own observations.
- **Autofix:** after a solve, flagged clusters become SAM 2 clicks on those frames; the ring is
  re-masked within the propagation window, re-solved and re-audited, at most 2 rounds. Clicks are never
  placed in the turntable rim band, and a correction that pulls in turntable is rejected and sent to
  review. A failed gate or a round that doesn't help is rolled back. Autofix doesn't start when the
  gate failed for a reason masks can't change, stops before round 1 when every frame shares one
  systematic pattern, and has a time limit (§8).
- **Flag list:** "needs a human" is defined by harm to the outputs: **A** turntable or background
  kept, **B** a coverage hole (the same region dropped on several consecutive frames), both flagged
  only when the other frames' masks confirm it by a ray test through a soft visual hull; **C** one-frame
  drops, information only; **P** frames whose pose disagrees with the solve (left out of the exports).

### 4.8 Scale

The `scale` stage gives the mesh real-world size from the first source the project has: ArUco
markers; the turntable diameter (`[turntable] diameter`) against the turntable rim measured in the
solve; or the object's measured size (`[object] dimensions`, one to three lengths) against the mesh's
bounding box. A second source is reported as a check. `scale.json` always records every source's
status and the factor it gave. Output: `textured_scaled.obj` in millimetres.

### 4.9 Exports

Each export target writes a folder under `60_exports/<target>/`:

| Target | Contents |
|---|---|
| `colmap` | `images/`, `masks/`, `sparse/0`, `database.db`; main model only, weak frames kept and listed |
| `fullres` | the originals re-decoded at full size with the set-wide colour, scaled intrinsics, and an undistorted PINHOLE copy; the source for mesh, splat and packages |
| `splat` | Brush datasets and splats in two variants (a `masks/` folder, and transparent RGBA), scored on views held out of training |
| `photocatch` | full-resolution photos with pure black outside the mask (Apple Object Capture reads black as background), no poses |
| `realityscan` | COLMAP text model + full-resolution images + per-image masks (built to the documentation, not yet tested in RealityScan) |

Frames whose pose disagrees with the solve are left out of every export and named in its manifest.

### 4.10 Mesh (OpenMVS)

OpenMVS (AGPL-3.0) is run as separate programs found through the config; it is never linked, bundled
or shipped. Stages, each with its own manifest: import → densify (masks honoured) → reconstruct →
refine (optional) → texture → scale, in `60_exports/mesh-openmvs/<mask mode>/`. Texturing runs on
image copies capped at `texture_max_image_px`, because TextureMesh holds every view in memory at
file size. Each stage starts only when free RAM covers its predicted peak times a margin, and only one
OpenMVS stage runs at a time on the machine. Long stages can run detached; a running record (PID and
start time) lets `status` follow them.

### 4.11 Finish

An optional stage after the mesh that makes a light asset with deliberate UVs: a decimated working
mesh (optionally made watertight with smooth patches), its own UV atlas, the OpenMVS texture made on the
full mesh from the full-resolution images and baked onto those UVs, and a tangent-space normal map
baked by Blender. The texture's image level and thread count are planned from a RAM model. Needs the
`finish` extra (Open3D, xatlas), OpenMVS and Blender.

After the unwrap, folded, creased-needle and degenerate triangles left by the decimation are
collapsed; faces keep their own UVs, so the atlas layout stays as it was outside the repaired spots.
The colour bake still fills the removed faces' atlas spots from those faces as they were (no face
uses those texels), so the fill of the empty atlas does not shift. The OBJs carry smooth vertex
normals (smooth by angle, 30 degrees), and the normal map is baked for those same normals; after
the bake, the map is scanned for sharp spots: one next to a remaining folded, needle or degenerate
face is a wedge and is warned of; any other is listed as "in the scan" (the full-detail surface has
it, a pit or a groove; whether the object does, the tool can't know) and is only listed. Neither is fixed. Options: a list of the frames to texture from (`--frames`; summary.json records the frames
and how they were chosen) and TextureMesh's sharpening weight (`--sharpness`; default unchanged).
summary.json lists every file of the export folder with its checksum.

## 5. Running the work: GPUs, processes and memory

- GPU work runs in a **subprocess** with `HIP_VISIBLE_DEVICES=<n>`; PyTorch on ROCm then sees that
  card as `cuda:0`. A crash can't take the main process down, and two jobs on two GPUs run truly in
  parallel. GPU 0 is the default; free VRAM never picks the card.
- COLMAP's SIFT runs on the CPU, so the GPUs stay free for masking and splat training.
- **Known ROCm bugs** (torch 2.9.1, ROCm 7.2, RDNA4): matrix products whose row count passes 524,288
  or whose batch passes 65,536 come back silently wrong. GPU code writes such products elementwise
  (as `splat/render.py` does) or runs them on the CPU. `doctor` tests both on each GPU.
- **Memory:** OpenMVS stages and multi-start mapping check free RAM against fitted peak estimates
  before starting; a splat can train beside a mesh only when both fit (`core/memguard.py`).
- **Cancelling:** a SIGTERM stops the whole process tree; stages that change several files restore a
  consistent snapshot first.
- `--events` writes JSON-lines progress events; the desktop app reads them and `status --json`.

## 6. Code and project layout

```
src/turntable2mesh/
  core/        project model, manifests and stage cache, config, settings, events, logging, EXIF
  stages/      ingest, group, aids, geometry, backdrop, mask, cull, solve, validate, audit,
               autofix, flags, scale, splat, mesh, finish, add
  exporters/   colmap, fullres, photocatch, realityscan
  colmap/      COLMAP CLI wrapper, model and database readers, joins, staged registration
  gpu/         device discovery, subprocess runner, GPU workers
  ml/          vendored BiRefNet, SAM 2 wrapper, model registry (pinned weights)
  qa/          turntable region, mask checks, overlays, visual hull, review pages
  splat/       a CPU/GPU splat renderer for scoring
  finish/      UVs, hole filling and baking for the finish stage
  app/         the PySide6 desktop window (a client of the stages)
  cli.py       the `turntable2mesh` command (short: `t2m`)
tests/         pytest, with small synthetic fixtures generated in code (no real photos)
tools/         install and build scripts (COLMAP, OpenMVS, Brush)
patches/       patches for OpenMVS (AGPL-3.0) and Brush (Apache-2.0)
theme/         the neutral default theme
```

**Stage cache.** A stage's cache key is built from its input hashes, parameters, tool versions and
stage version. `status` shows each unit as done, stale or missing. A unit whose inputs and outputs are
unchanged but whose stage version moved reads **"older code"**: it is left as it is by `run` unless
chosen (`--include`), and nothing downstream goes stale because of it. Every stage-version bump
declares its effect on outputs in `core/effects.py`: `none` (proven), `may`, `may` under a cheap
condition, or `fix` (the old output was wrong, with a reason). Only a `fix` makes `run` redo the unit.

**Settings** resolve in four layers, later winning: the repo's defaults, a preset
(`~/.config/turntable2mesh/presets/<name>.toml`), the project (`project.toml [params.*]`), then
`--set` on the command line. Machine-specific values (tool paths, folders) live only in
`~/.config/turntable2mesh/config.toml`.

**Project folder:**

```
<project>/
  project.toml  grouping.toml  sources.json  prompts/<ring>.json
  00_source/        copies of originals (only with --copy or from removable media)
  10_proxy/         3200 px proxies; ml/ = 1600 px copies
  20_masks/         fg/ (BiRefNet), <ring>/{object,final}/, colmap/ (COLMAP masks)
  40_colmap/        images/, database.db, sparse/, logs/
  50_reports/       gate, audit, autofix, flags, cull, mask changes, logs
  60_exports/<target>/
  manifests/        one manifest per stage unit; running/ for live long stages
  soft/             culled frames (beside the images, never inside)
```

## 7. Theme

The app uses Blender's default dark theme for surfaces, with a teal accent for interactive and
selected items and amber for running jobs and attention (`theme/default.toml`). A user theme at
`~/.config/turntable2mesh/theme.toml` overrides any of its keys.

## 8. Known limits

- **AMD and Linux.** Built and tested on AMD GPUs with ROCm (RDNA4) on Ubuntu 26.04. NVIDIA and
  CPU-only machines are untested, and the default install pulls ROCm builds of PyTorch.
- **Meshes need matte, textured objects.** Shiny, transparent, very dark or featureless surfaces give
  holes or noise; splats cope better.
- **Two-sided objects** can be joined wrongly by silhouette alone without the gate catching it.
- **Autofix time limit:** 90 minutes by default (`[params.autofix] time_limit_minutes`, 0 = no limit).
  A project whose solve alone takes about that long gets no autofix round until the limit is raised.
- **OpenMVS memory:** with the standard OpenMVS build, the finish stage plans its texture step against
  all of the machine's RAM (the on-demand build plans against half). Mesh stages whose predicted peak
  is close to total RAM are refused at the default margin; `mesh --ram-margin` overrides it for a run.
- **The normal-map bake** (Blender) differs by a few texels between runs on the same input.

INSTALL.md lists these with what to do about each.
