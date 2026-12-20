# Walkthrough: from a photo folder to a finished asset

This guide follows one photo set through the desktop app, screen by screen, from the folder of
photos to a finished, light asset with its own UVs. It assumes the app is installed and
`turntable2mesh doctor` passes ([INSTALL.md](INSTALL.md)). How to start the app is in the
[user guide](USER_GUIDE.md).

You don't need to know any programming. You do need a photo set shot on a turntable: the object
turned a step between photos, at two or more camera heights, ideally with the object also laid on
its other side for a second round.

**Plan for time.** A set of 300 photos takes hours, not minutes: most of it runs on its own, and
the app tells you when it needs you. Meshes need 64 GB of RAM at the default settings.

> The screenshots in this guide are copyright 2026 Mason Hawkins, all rights reserved, and are
> **not** covered by the Apache-2.0 licence of the code (see [NOTICE](../NOTICE)).

The screenshots follow one graphics card through the app. Steps 6 and 7 show a second card, whose
set had frames to fix; the first had none.

## A few words first

| Word | Meaning |
|---|---|
| **Ring** | All the photos taken at one camera height while the turntable goes round once. |
| **Side** (or placement) | How the object sits on the turntable. Flip it over and you start a new side. |
| **Mask** | For each photo, which pixels are the object. Everything else (backdrop, turntable) is ignored. |
| **Anchor clicks** | A few clicks on two frames of each ring: "this is the object", "this is the turntable". The masks for the whole ring are worked out from them. |
| **Flagged frame** | A photo whose mask the app thinks is wrong in a way that would harm the result. |
| **Solve** | Working out where the camera was for every photo (COLMAP). |
| **Output** | What you take away: a mesh, a splat, a finished asset, or a package for another tool. |

The overlay colours are the same everywhere: **green** = kept (the object), **red** = removed as
turntable, **blue** = removed as backdrop.

## The window

The step list on the left holds the six screens in order: **Import, Setup, Groups, Masks, Fix,
Process**. Under each name is its state: ✓ done, ● needs you, → next, ○ waiting. You can always just
go to the step marked **→ next** or **● needs you**. Every screen opens with one line saying what to
do there.

At the bottom is the **job line**: what is running, how far it got and roughly how long is left,
with **Cancel** (finished steps are kept) and **Log** (everything the job printed). Jobs keep
running if you close the window; open the project again and the job line picks them up.

When a job ends badly, a banner above the job line says what happened in plain words, with a
button to the screen that fixes it and one to the log.

![The main window with the step list on the left and the job line at the bottom](img/walkthrough/01-window.png)

## 1. Import: choose your photos

1. Click **Photo folder…** and choose the folder that holds the photos (RAW, JPEG, or both). The
   app only ever reads this folder; it never changes or moves your photos.
2. The **New project** panel opens:
   - **Photos**: the folder you chose (**Change…** picks another).
   - **Project folder**: where the project will be made. The first time, the app asks once where
     new projects should go (**Projects folder…**) and remembers it. The project is named after the
     photo folder, which is often a camera folder such as `100MSDCF` or `capture01`: type a better
     name at the end of this path (see
     [Known issues](KNOWN_ISSUES.md#the-project-is-named-after-the-photo-subfolder)).
   - **Turntable diameter** and **Object size**: optional now, and can be entered later in Setup.
   - **Copy originals**: makes a copy of the photos inside the project. Leave it off unless the
     photos are on a card or a removable drive (the app suggests a copy then).
   - Under these, a summary of what was found (photo count, RAW/JPEG pairs, camera and lens) and
     any warnings about camera settings that make photos disagree (for example "Focus varies (3
     distances). Keep one focus.").
3. Click **Prepare**. The job line shows it reading the photos, finding the backdrop, sorting the
   photos into rings and making previews (about 5 minutes for 215 photos). Then it stops for you: a
   banner says "Preparing needs you · Confirm the rings on Groups", with a **Go to Groups** button.

   If Prepare stops with "Backdrop masks empty on … photos", see
   [Known issues](KNOWN_ISSUES.md#prepare-stops-backdrop-masks-empty-on--photos).

**Check setup** (top right) lists anything this computer is still missing, and how to get it. If a
banner on Import says something is missing, start there.

To come back to a project later: **Open project…**, or click it in the **Recent** list.

![Import with the New project panel filled in, before Prepare](img/walkthrough/02-import-new-project.png)

## 2. Setup: camera and sizes

- **Camera**: model, lens and focal length as the photos' own data (EXIF) gives them. Leave the
  fields empty to use those values. Only the focal length affects the result; change it only if the
  EXIF value is wrong (for example a manual lens that reports nothing).
- **Sizes**: the **turntable diameter** gives the model its real-world size; the object's length,
  width and height (optional) are a check on it. Type the number and pick the unit (in, cm, mm or
  m) beside it. **Length** is always the longest side; if you measured only one side, put it there.

Click **Save**. If you entered the diameter when you made the project, Setup is already ✓ done
and **Save** stays grey until you change something.

![Setup with the camera read from EXIF and the turntable diameter entered](img/walkthrough/03-setup.png)

## 3. Groups: check and confirm the rings

The app has sorted the photos into rings, shown as a table: one row per ring with its first photo,
its **Placement** (a letter for each time the object was put down or the camera height changed), its
name (placement and height, such as `A_high` or `C_mid2`), the number of frames, the first and last
photo and a **Note** (camera elevation, and "continues …" when it carries on from another ring). The
line above says **Grouping not confirmed** and counts rings, placements, heights and frames. Under
the rings, **Frames outside rings** lists the photos left out (with the reason), and any clean
plates (photos of the empty turntable) or colour chart shots it found.

Check that each ring is one camera height and one full turn. If the app got it wrong, select a ring
and use:

- **Merge next**: this ring and the one shot after it become one.
- **Split…**: a new ring starts at the photo you pick.
- **Exclude…**: leave a photo out, with a reason (blurred, hand in frame).
- **Clean plate…**: mark a photo as the empty turntable (used as a reference, never masked).
- **Rename…** and **Renumber**: tidy the names.
- **Put back** / **Unmark plate**: undo an exclusion or a plate.
- **Undo** takes the last change back.

Photos of the empty turntable are found by themselves and listed as clean plates. If one is
still in a ring (its picture shows no object), mark it with **Clean plate…**.

When the rings look right, click **Confirm**. Sometimes the app asks you to confirm rings that were
fine all along; that's expected (see [Known issues](KNOWN_ISSUES.md#grouping-asks-for-a-check-it-didnt-need)).

![Groups after Prepare: six rings, one selected, and the two clean plates it found, before Confirm](img/walkthrough/04-groups.png)

### Optional: drop blurred and broken photos (the cull)

The app can look for photos that would hurt the result: blurred ones, duplicates, photos cut off
at the frame edge, files that don't open, or exposure far from the rest of the ring.

In this release the cull works like this:

- **You start it yourself; it never runs on its own.** Once the masks are made (after **Check** in
  step 5), go to **Process**, open **Run one step**, pick **cull** and click **Run step**. It takes
  a couple of minutes.
- **Ticking or unticking Drop changes the rings,** so afterwards you confirm the rings again on
  **Groups** and run **Check** again on **Process**.

Back on **Groups**, a **Cull** panel then appears under **Frames outside rings**, headed with what
it found (for example "Cull · 1 proposed"). One row per photo: a **Drop** tick, the frame, its ring,
the reason, and the state:

- **Proposed**: the cull would drop it; it is still in its ring.
- **Dropped**: left out of its ring.
- **Kept**: the cull found something but keeps the photo (the ring needs it to cover every side).
- **Kept by hand**: you put it back after the cull dropped it.

Hold the pointer over a frame to see a close-up of it. Tick **Drop** to leave a photo out; untick
it to put it back. The app asks first ("Change rings?"). A dropped photo then shows under **Frames
outside rings** as **Excluded**, with the cull's reason, and the line above the rings reads
**Grouping not confirmed** again (the same after unticking). Click **Confirm**, then **Check** on
Process. Nothing is deleted: a dropped photo is only left out. If the cull found nothing, there is
no panel.

![Groups with the Cull panel, one duplicate photo proposed](img/walkthrough/04b-groups-cull.png)

## 4. Fix: anchor clicks on every ring

Before any masks are made, each ring needs a few clicks on two **anchor frames**: the first photo
of the ring and the one half a turn later (so the parts hidden in the first are clicked too). Go to
**Fix** in the step list. It opens on the first ring that still needs you, on its first anchor
frame. The **ring box** at the top lists every ring as "needs anchors" or "✓ anchors saved"; pick
one there to go to it.

1. The **Clicks** tool (key **A**) is on the tool rail at the left of the photo.
   - **Click** on the object: a green **+**, "keep this".
   - **Shift+click** on the turntable: a red **−**, "this is not the object".
   - After each click the overlay shows the mask SAM 2 would make. A few clicks of each are usually
     enough, but **spread the green ones over every part** of the object: on a graphics card, the
     heat sink, the board and the bracket. Clicks on one part only keep that part, and the rest
     turns red. Put red ones on the turntable.
   - A green click on the backdrop gets a warning ("Point on backdrop. Shift-click removes.").
2. **Save** (**Y**). The clicks for this anchor are saved ("A_high saved. 0/6 rings anchored.": the
   ring counts once both anchors have clicks). (**Preview**, **S**, is an optional look at the
   result first; on a ring that already has masks, Save works the ring out on a copy before
   anything is written.)
3. **Next** (**N**) goes to the ring's second anchor; after that the button reads **Next ring**.
   When every ring is done the line says "All anchored. Process next." and the button reads
   **Process**.

Useful while clicking:

- **V** copies the clicks from the nearest ring onto an empty anchor. They show on screen and you
  move or delete any that landed off the object before you save.
- **Undo** (**U**) takes the last click back; **Clear anchor** (**Delete**) removes all of them.
- Zoom with the mouse wheel; pan with the middle button or **Space** + drag; **Ctrl 0** fits the
  photo to the window. **PgUp / PgDn** go to the previous / next ring.

![Fix on an anchor frame with green and red clicks placed](img/walkthrough/05-fix-anchors.png)

## 5. Process: Check

Go to **Process**. The line at the top says what's next ("No flag list yet. Press Check."). On the
left are the outputs, each a tick box; on the right the **Project** panel (photos, rings, masks,
anchors) and **Will make**, a summary of what will run. The Project panel
fills in a few seconds after the screen opens (see
[Known issues](KNOWN_ISSUES.md#the-project-panel-fills-in-a-few-seconds-late)).

Tick what you want now. **COLMAP export** is ticked to start with. For this walkthrough tick
**Finished asset** too: **Will make** then lists the **OpenMVS textured mesh** as well, because the
finished asset is made from that mesh (its own tick box stays as it was). Ticking **Brush Gaussian
splat** as well is fine.

Then click **Check**. This makes the masks for every ring, solves the cameras, lets the app correct
the masks it can by itself (autofix), and writes the list of frames that still need a human. This
is the long part: expect one to several hours on a few hundred photos.

- **Nothing flagged:** **Make outputs** starts by itself, and you can skip to step 8.
- **Frames flagged:** the app opens the first flagged frame on **Fix**. Steps 6 and 7.

Autofix skips a round it doesn't expect to finish within 90 minutes. If it does, a banner says
"Mask fixing ran out of time", with a **More time** button (see
[Known issues](KNOWN_ISSUES.md#autofix-stops-at-its-90-minute-limit)).

![Process with Finished asset ticked, before Check](img/walkthrough/06-process-check.png)

## 6. Masks: look over the flagged frames

**Masks** shows every frame as a small overlay picture. The line at the top counts frames, rings
and anchors, then how many frames **need you** and how many are only **noted**, with the colour key
(green: kept as object; the other colours: what was taken away, and by what).

**Flagged frames** lists one row per frame: the overlay, a **Zoom** on the problem area, the ring,
the frame, its **Status** and the reason. Rows marked **needs you** come first; **noted** rows are
for information and don't stop anything. **All frames** shows every frame, all rings or one at a
time (pick it in **Ring**). Green should cover the object and nothing else.

Select a frame and click **Fix frame**, or double-click any picture, to open it on Fix.

It's worth looking over the unflagged frames too: a small piece of turntable left in a single
frame can go unflagged (see
[Known issues](KNOWN_ISSUES.md#a-small-piece-of-turntable-kept-on-one-frame-isnt-flagged)).

![Masks with the flagged frames at the top: 16 need you on this card](img/walkthrough/07-masks.png)

## 7. Fix: correct a flagged frame

Fix opens on the flagged frame, with a strip of the ring's frames below (flagged and changed ones
marked). The top bar shows the ring, the frame and the reason, and which flag you are on (such as **Flag 6 of 16**), with arrows to
step through the flags; the panel on the right shows the frame, your edit, any autofix suggestion
and the overlay. **Tab** / **Shift Tab** go to the next / previous flag. **Before** (**B**) shows the mask as
it was when you opened the frame. **Overlay** (**O**) and its slider show or hide the colours.

If autofix has a suggestion for the frame, the **Autofix suggestion** panel offers **Use
suggestion** or **Keep current**.

Otherwise, pick a tool on the rail:

- **Lasso** (**L**): draw round a part the mask missed to add it. Hold **Shift** or **Ctrl** while
  drawing to cut a part out instead. The change can reach the frames around this one, which is
  usually what you want: the same fault is often on the neighbours too.
- **Clicks** (**A**): add a green or red click on this frame, as on the anchors.
- **Per-frame cut** (**Shift+C**): cut something out of this frame only (hold **Shift** to keep
  instead). Best for a one-frame fault such as a hand or a stray piece of turntable.

Then **Preview** (**S**) to see the result on a copy: the Edit panel says how many pixels change
on this frame and on the frames around it ("Preview: 18100 px here, 187419 around."). **Save**
(**Y**) keeps it ("Saved. Undo save reverts it."). **Back** (**Esc**) leaves
the preview and keeps your drawing; **Discard** drops it; **Undo save** puts the masks back as they
were before the last save.

**When a save is refused.** A lasso that would change frames far from the one you are fixing is
refused, with a short "Can't save" line. A **This frame** button then appears: it saves the same
edit on this frame only. Neighbouring frames with the same fault then need fixing one by one (see
[Known issues](KNOWN_ISSUES.md#this-frame-fixes-only-the-frame-youre-on)).

When every flagged frame is fixed, go back to **Process** and click **Check** again: it re-solves
with the new masks and writes a new flag list. Repeat until nothing is flagged.

![Fix on a flagged frame: a lasso round the missed bracket, with the preview showing](img/walkthrough/08-fix-flagged.png)

## 8. Process: Make outputs

When a Check finds nothing flagged, **Make outputs** starts by itself. You can also click it
(**Ctrl Enter**) yourself, for example after changing a setting. It makes everything ticked, as one
job: the full-resolution photos, then the mesh (densify, reconstruct, refine, texture), the splat
if ticked, then the finished asset.

Each output has its settings under it. For **Finished asset** these are shown:

- **Watertight**: closes every hole in the light mesh with a smooth patch. Off by default; turn it
  on for printing or for engines that need a closed mesh.
- **Texture level**: **Auto** picks the sharpest the memory allows; **0** textures from the
  full-size photos, **1** from half size, and so on.

Under **Advanced**:

- **Normal map**: on, bakes the full mesh's detail into a normal map.
- **Face count**: faces in the light mesh, 100,000 by default.
- **Sharpening**: on by default (the texturing tool's own light sharpening). Untick it to turn
  sharpening off: on fine detail that can look closer to the photos.
- **Frames**: **All** textures from every photo. **List file…** picks a plain text file with the
  photo names to texture from, one a line (see [FINISH.md](FINISH.md#texture-from-a-subset-of-frames---frames) for an example). The
  box then shows the file's name and how many of the mesh's photos it names, such as "36 of 213".
  If some names don't match a photo of the mesh, it says how many ("2 not in the mesh"): check the
  spelling.
- **Memory target (GiB)**: Auto uses half the RAM.

The column on the right says where each value comes from: "default", or "changed here" once you
change it. **Will make** then counts the change ("1 setting changed") and lists what will be made
again.

**Preset** (top) fills the ticks and settings from a preset of your own. **GPU** picks the card for
masks and splats.

![Make outputs running after a changed setting (Frames: a list file of 36 photos); the step list reads Process as next](img/walkthrough/09-process-make.png)

### When Process reads "done"

When the job ends, **Process** in the step list reads **✓ done** once every output you ticked is
made and up to date, together with what it is made from (the finished asset needs the OpenMVS
mesh, for instance). The button at the top right then reads **Up to date** and **Will make** says
"All up to date".

Only ticked outputs count. An output you haven't ticked can be out of date and Process still reads
done. Nor does the **Built with older code** list: those are steps made by an earlier version of the
app, kept as they are. Tick one only if you want it made again with the current version.

Process goes back from done when you tick an output that isn't made yet, or when something a
ticked output is made from changes (masks fixed on **Fix**, rings changed on **Groups**). A setting
you change shows under **Will make** ("1 setting changed"), the button reads **Make outputs** again
and the step list reads Process as next: click **Make outputs** to apply it.

![Process reading done: Up to date, and All up to date under Will make](img/walkthrough/12-process-done.png)

## 9. Results: your finished asset

Click **Results** (**Ctrl R**) on Process. It opens in a window of its own. Each output has a card with a few key numbers, small
previews, **Folder** (opens it) and, on the finished asset, **Blender** (opens the asset in Blender, ready to look at; see below).

The finished asset is in the project's `60_exports/finish/<mask mode>/`:

| File | What it is |
|---|---|
| `asset.obj` | the light mesh, with its own UVs and smooth vertex normals |
| `colour.png` | the colour texture, baked from the full-detail OpenMVS texture |
| `normal.png` | a tangent-space normal map baked from the full-detail mesh |
| `uv_layout.png` | a picture of the UV layout, for checking |
| `summary.json` | how it was made: settings, frames, timings, and a checksum of every file |

The textured full-detail mesh stays in `60_exports/mesh-openmvs/<mask mode>/`, and the splat, if you
made one, in `60_exports/splat-brush/`.

If the camera solve didn't pass its checks, Results says so at the top in plain words and nothing
after the COLMAP project was made. Better masks usually fix it: **Masks** takes you to the flagged
frames.

![Results with the finished asset's card](img/walkthrough/10-results.png)

**Blender** opens a saved scene of the asset: `colour.png` in the material's Base Color, and
`normal.png` (Non-Color) through a Normal Map node (Tangent Space) into its Normal, with smooth
shading as the finish step made it. The scene is lit evenly for looking at the asset (a white
world, no lamps, no cast shadows), so it shows about as bright as its colour map, and the 3D view
opens in Material Preview, framed on it. The first time, the card reads "Making the Blender
scene…" for a few seconds while a background Blender (factory settings, none of your add-ons)
builds it; Blender opens only once the saved file holds the mesh. If the build fails, Blender
isn't opened and the card reads "Blender scene not made. Details in the log."; hover it for the
log's place. The scene is kept in `~/.cache/turntable2mesh/blender/` (Blender's snap is
unconfined, so it reads that folder).

![The scene the Blender button opens, colour and normal map connected; a render made in Blender, not a Blender window](img/walkthrough/11-asset-blender.png)

## If something goes wrong

- A banner above the job line says what happened and offers the fix. **Log** shows the full output.
- Everything the app logs is in `~/.local/state/turntable2mesh/app.log`; each job's own log is in the
  project's `50_reports/logs/app/`. Attach both when you report a problem.
- [Known issues](KNOWN_ISSUES.md) lists what can go wrong that isn't your fault, and what to do.
