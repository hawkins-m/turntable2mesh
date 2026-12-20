# The `finish` command: options

`turntable2mesh finish` makes the finished asset from a project's OpenMVS mesh: a light mesh with
its own UVs, the colour texture baked onto it, and a normal map from the full-detail mesh. It
writes to `60_exports/finish/<mask mode>/` and leaves the mesh export as it is. It needs the
`finish` extra, OpenMVS and Blender ([INSTALL.md](INSTALL.md), step 3d).

In the app, ticking **Finished asset** on Process does the same as this command, with the options
below as its settings ([WALKTHROUGH.md](WALKTHROUGH.md), step 8). This page covers the command line.

```bash
uv run turntable2mesh finish <project> [options]
```

Each option can also be set for the project in `project.toml` under `[params.finish]`, so every
later run uses it; an option given on the command line wins for that run.

## Texture from a subset of frames: `--frames`

```bash
uv run turntable2mesh finish <project> --frames chosen.txt
```

Normally the texture is made from every photo. With `--frames`, it is made only from the photos
you list. Fewer, well-chosen photos (the sharpest, the ones that see each side best) can give a
sharper texture than all of them. Compare the two on your own object.

**The list file** is a plain text file you write yourself, in any text editor. Put one photo name
on each line: the photo's file name, with or without its ending (`IMG_0012` or `IMG_0012.JPG`).
Lines that start with `#` are notes to yourself about how you chose the photos; they are copied
into the finished asset's `summary.json`, so you can see later how it was made. For example:

```text
# Sharpest photos of the two middle rings, plus every second photo of the high ring.
# Chosen by eye, 13 December.
IMG_0012
IMG_0014
IMG_0016
IMG_0041
IMG_0043
```

- Save it anywhere. A name like `chosen.txt` without a folder is looked for in the project folder.
- Only photos the mesh was made from can be listed. If a name isn't one of them, the run stops and
  says which names it couldn't find (in the app: "N not in the mesh", and Make outputs waits).
- The tool never picks photos for you.

**In the app:** on Process, under the **Finished asset**'s **Advanced**, set **Frames** to **List
file…** and choose the file. Beside it the app shows how many of the mesh's photos the list holds,
for example "5 of 213"; the `#` notes show when you hold the pointer over it. **All** goes back to
every photo.

`summary.json` records the file, its checksum, how many photos were used out of how many, and the
list. Project setting: `texture_frames` (empty = every photo).

## Texture sharpening: `--sharpness`

```bash
uv run turntable2mesh finish <project> --sharpness 0
```

OpenMVS sharpens the texture as it builds it. `--sharpness` sets how strongly: `0` turns sharpening
off; leave it out to keep OpenMVS's own default (0.5). Sharpening off can look closer to the photos
on fine detail, where sharpening shows as speckle; compare both on your own object.

**In the app:** the **Sharpening** tick under the Finished asset's **Advanced**. Ticked (the default)
is OpenMVS's own sharpening; unticked is the same as `--sharpness 0`.

Project setting: `sharpness_weight` (`-1` = OpenMVS's default).

## Close every hole: `--watertight`

```bash
uv run turntable2mesh finish <project> --watertight
```

Closes every hole in the light mesh (the underside where the object stood, openings the cameras
couldn't see into) with a smooth patch, so the mesh is one closed piece. Use it for 3D printing or
for tools that need a closed mesh. The scanned surface isn't moved; only the patches are new, and
their texture is filled in from the surface around them. Off by default.

Project setting: `watertight = true`.

## The other options

| Option | What it does |
|---|---|
| `--mode <str>` | Which mask mode's mesh to finish (default: the mesh's own, `[params.mesh] mask_mode`). |
| `--level <int>` | The photo size the texture is made from: `0` full size, `1` half, and so on. Default: the finest the RAM allows. Project setting: `texture_level` (`-1` = automatic). |
| `--ram-target <float>` | GiB the texture step is planned to stay under (with this repo's OpenMVS build). Default: half the RAM. Project setting: `ram_target_gib`. |
| `--force` | Make it again even if nothing changed. |

## What you get

| File | What it is |
|---|---|
| `asset.obj` | the light mesh, with its own UVs and smooth vertex normals |
| `colour.png` | the colour texture |
| `normal.png` | a tangent-space normal map baked from the full-detail mesh |
| `uv_layout.png` | a picture of the UV layout |
| `summary.json` | settings, frames used, timings, and every file with its checksum |

The normal map can differ by a few pixels between two runs on the same input; see
[Known issues](KNOWN_ISSUES.md#the-normal-map-isnt-exactly-the-same-on-a-re-run).
