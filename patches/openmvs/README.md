# OpenMVS patch: depth-map fusion under memory pressure

`fusion-memory.patch` changes two files of [OpenMVS](https://github.com/cdcseacave/openMVS)
(`libs/MVS/SceneDensify.cpp`, `libs/Common/Util.cpp`). It applies on top of the build described in
`docs/INSTALL.md` §3b (upstream `5221549`, the v2.4.0 source, plus the revert and the three build
edits), as step 5 there. It is two local commits in the build checkout, so the archival master's
`made_by.openmvs_patches` lists them by subject:

- `MVS: protect the reference depth-map before loading it during fusion`
- `Common: count reclaimable memory as free on Linux (MemAvailable)`

## Licence

OpenMVS is licensed under the GNU Affero General Public License v3.0. The patch is a modification of
OpenMVS's source and is distributed under the same licence (AGPL-3.0), separately from this repo's
own code. turntable2mesh never links, bundles or ships OpenMVS; a binary built with the patch is
OpenMVS, under AGPL-3.0, and is not part of this repo.

## What it fixes

DensifyPointCloud crashed with a segmentation fault (a read from address 0) in the fusion of a
582-view set, twice, at different points of the fusion. Both crashes were at the same instruction,
inside `DenseFuseDepthMaps`, reading pixel (0,0) of a depth map that had already been released.

1. **The reference depth map could be released by its own load.** Fusion keeps depth maps in a
   cache with a memory limit. Loading a map ejects the least recently used ones until the cache fits.
   The map being fused (the reference) is protected from ejection, but the protection was set only
   *after* it was loaded. When the limit is smaller than one depth map, its own load ejects it. The
   limit is "free memory minus what fusion needs" and has no floor, so it can come out just above
   zero. Fusion then reads the released map. While the reference is unprotected, its neighbours can
   also eject each other while in use. The fix sets the protection before the load.
2. **Linux counted only completely unused RAM as free.** `Util::GetMemoryInfo()` returned
   `sysinfo().freeram` (MemFree). That leaves out the page cache, which the kernel gives back on
   demand. After tens of GB of depth maps have been read, the page cache holds most of the RAM,
   so MemFree sits near a few GB on an idle 64 GB machine. Fusion then shrinks its cache to a few
   maps, warns "not enough memory to cache depth-maps", and lands in the near-zero limits of point 1.
   The fix reads `MemAvailable` from `/proc/meminfo` (falling back to `freeram`), which is what the
   Windows branch already reports (`ullAvailPhys`).

Only fusion reads this figure, so nothing else in OpenMVS changes. Checked: the patched build ran
the 582-view fusion that had crashed, and a smaller set's dense cloud came out unchanged.

# OpenMVS patch: TextureMesh at full resolution (`--on-demand-images`)

`on-demand-images.patch` changes four files of OpenMVS (`libs/MVS/SceneTexture.cpp`,
`libs/MVS/RectsBinPack.cpp`, `libs/MVS/Scene.h`, `apps/TextureMesh/TextureMesh.cpp`). It applies on
top of `fusion-memory.patch` (INSTALL §3b step 5b) and is under the same licence (AGPL-3.0). Two local
commits:

- `TextureMesh: --on-demand-images: release each view after scoring, keep only patch crops`
- `TextureMesh on-demand: exact equality with a single-threaded run`

TextureMesh decodes every view at the chosen level and keeps all of them until the atlas is written,
because seam leveling and the atlas copy read pixels from any view. The wallet at level 0 (583 views of
58 MP) would need about 151 GiB. With `--on-demand-images 1`:

1. each view is decoded while its faces are scored and released after; each face's list of views is
   sorted by view index, the order one thread adds them;
2. once the patches are placed, each view is decoded once more and only the pixels its patches need
   are kept: one crop per group of overlapping patch areas, so every pixel is held once. A patch's area
   is its rectangle plus every position local seam leveling samples on it while drawing a neighbour's
   seam (it extrapolates along short seam edges past the rectangle), found with the same arithmetic;
3. global and local seam leveling and the atlas copy read the crops. Sample positions are found in
   view coordinates and moved by the crop's whole-pixel origin only at the read, so the samples are the
   same bits;
4. global leveling adjusts the patches of one crop in order; local leveling runs in dependency steps
   (a patch waits for every lower-numbered patch that writes a crop it reads or reads the crop it
   writes). The result is the same as a single-threaded run of the existing loader, whatever the
   thread count.

One change applies with or without the option: the atlas packer's threads now break equal scores by
the lowest index, as the serial loop does. Before, the atlas layout depended on thread timing. The
rest of the existing path is unchanged, so a run without the option is still not repeatable across
thread counts (the order in which threads add views to faces, and overlapping patch writes).

Checked on 2026-12-09 against the existing build at one thread (its only repeatable setting):
binchoutan level 0 OBJ and atlas byte for byte identical (32 threads; also at 1 thread). Wallet level 0,
583 views: 32 min at 8 threads, peak 17.3 GiB.
