# Known issues

Things that can go wrong, or look wrong, that are known and not caused by you. For each: what you
see, and what to do. The [walkthrough](WALKTHROUGH.md) links here where they come up.

## Memory and long runs

### A mesh run is refused although the machine has enough RAM

**You see:** the mesh step waits for RAM, or stops saying there isn't enough free memory, on a big
set where the expected peak is close to your total RAM (for example about 55 GiB on a 60 GiB
machine).
**Do:** close other programs, then run it with no safety margin for that one run:
`uv run turntable2mesh mesh <project> --ram-margin 1.0`. To keep it, set `ram_margin` under
`[params.mesh]` in the project's `project.toml`.

### The finished asset fills the RAM on an older OpenMVS build

**You see:** the texture step of the finished asset uses nearly all of the RAM, or runs out, on an
OpenMVS built without this repo's on-demand image patch (a stock or older build).
**Do:** rebuild OpenMVS with `bash tools/openmvs_build.sh` (it includes the patch; the finish step
then stays under half the RAM). Or pick a coarser **Texture level** (1 or 2) for the finished asset.

### Autofix stops at its 90-minute limit

**You see:** a banner "Mask fixing ran out of time" after Check. Autofix only starts a round it
expects to finish within 90 minutes, so big sets whose solve alone takes over an hour get none.
**Do:** click **More time** on the banner: it doubles the limit (at least 3 hours) and runs it
again. Or fix the flagged frames by hand. The setting is `time_limit_minutes` under
`[params.autofix]` in the project's `project.toml` (0 = no limit).

## Masks and flags

### Prepare stops: "Backdrop masks empty on … photos"

**You see:** Prepare stops after the backdrop step with the line "Backdrop masks empty on N of N
photos." (for example "Backdrop masks empty on 215 of 215 photos.").
**What it means:** the backdrop model is the step that tells the backdrop apart from the object
and the turntable. For more than half of the photos it kept almost nothing (under 1 % of the
frame). Every later step would have treated those photos as all backdrop, so Prepare stops rather
than go on with them.
**Do:** as a fallback, make the backdrop model work in full precision. Add these two lines at the
end of the project's `project.toml`, then click **Prepare** again:

```toml
[params.backdrop]
dtype = "float32"
```

Full precision is slower (about 3 minutes for 215 photos); in our tests it gave correct masks where
the faster mode had failed. The one cause found so far, on AMD Radeon cards with ROCm 7.2, is now avoided by
the tool itself (see [HARDWARE.md](HARDWARE.md)), so if you see this line, please report it with
your graphics card and ROCm version.

### A small piece of turntable kept on one frame isn't flagged

**You see:** on **Masks**, one frame's green covers part of the turntable, but the frame isn't in
**Flagged frames**. The flag needs the kept piece to be at least 10 % of the turntable's area.
**Do:** look over **All frames**, ring by ring, after Check. Open the frame on **Fix** and remove the
piece with **Per-frame cut** (**Shift+C**), then Save.

### "This frame" fixes only the frame you're on

**You see:** a lasso save is refused ("Can't save"), you save it with **This frame**, and the same
fault is still on the neighbouring frames.
**Do:** expected: This frame never changes another frame. Go to each neighbour (**←** / **→**) and
fix it the same way.

### Grouping asks for a check it didn't need

**You see:** Groups says the grouping isn't confirmed, or warns about a ring, although the rings
are right.
**Do:** look the rings over; if they are right, click **Confirm**. Nothing is wrong with the set.

## Solve

### Two sides joined by outline alone aren't flagged

**You see:** nothing on screen: the solve passes its checks. But on a flat or two-sided object the
two sides may be joined slightly turned or offset, and the mesh or splat shows a doubled edge or a
skewed side. The run's log has a line beginning `silhouette join:`.
**Do:** check the result from all round before finishing. If it's wrong, shoot a low ring with the
object on each side so the two sides share photos, add them with
`uv run turntable2mesh add <project> <new photo folder>`, and run Check again.

## Finished asset

### The normal map isn't exactly the same on a re-run

**You see:** run the finished asset twice on the same input and `normal.png` differs in a few
pixels, by at most 2 levels out of 255. Blender's bake isn't repeatable.
**Do:** nothing; the difference can't be seen. The colour texture, meshes and UVs are identical
between runs. When comparing outputs file by file, leave out `normal.png` and `summary.json`.

### Small pits from a rough shoot stay in the asset

**You see:** small dents or grooves in the finished asset's shading. The finish step's summary
(in its log, and on the job line's Log) lists them in its normal-map line as "… spot(s) in the
scan, not at a fold", for example `normal map wedge scan: none at folds; 58 spot(s) in the scan,
not at a fold` (the graphics card of the walkthrough). They are not counted as faults.
**Do:** they are in the scanned surface itself, so the tool leaves them. Smooth them by hand in
your 3D tool (on the full-detail mesh, then finish again, or on the normal map), or reshoot with
sharper, better-lit photos.

## The window and status

### The project is named after the photo subfolder

**You see:** the new project is called `100MSDCF`, `JPG` or similar, after the camera's folder
rather than the object.
**Do:** before **Prepare**, type a better name in **Project folder** on the New project panel. For
a project already made, it's only a name: leave it.

### The Project panel fills in a few seconds late

**You see:** on **Process**, the **Project** panel shows dashes for a few seconds (longer on large
sets) before the photo, ring, mask and anchor counts appear.
**Do:** wait. The counts are read in the background so the window stays responsive.

### "stale" on a project folder that only holds a mesh

**You see:** `status`, or **Details** on Import, shows stages as stale in a project folder used only
for a mesh, although the mesh is fine.
**Do:** nothing; the mesh files are good. Run **Make outputs** again only if you change something.

### A failed step still reads "running" elsewhere

**You see:** after a step failed or was stopped, a file for it stays in the project's
`manifests/running/`. The app and `status` say "failed" or "died", but your own scripts or file
watchers may take it as still running.
**Do:** start the step again (it replaces the file). In scripts, use `status --json` rather than
the file's presence.
