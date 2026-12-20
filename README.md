# Character face pipeline

Turns a 3D head into a character with the 52 ARKit face shapes (blink, jaw, smile, the mouth shapes speech needs), and can
join that head to a generated body to give one rigged character file (`.glb`) that walks and talks in Familiar.

It is a folder of Python scripts. There is no installer and no window. Everything runs on your own computer except the
optional step of generating a 3D model from concept images, which uses your own Meshy account.

## The preferred way: with Familiar

[Familiar](https://github.com/appleweed/familiar) is a desktop app that gives your AI agent an animated character to talk
through. It is the easiest way to use this pipeline: you talk to your agent, it runs these steps for you, shows you the
check pictures beside the character, and when the new character is approved it steps on screen and talks back.

- Official Familiar builds, with early updates to this pipeline: https://www.patreon.com/AgentDisco
- Familiar's source: https://github.com/appleweed/familiar

## Or by itself, with any agent

**This file is written so that an AI coding agent can do all of it for you.** Open this folder in your agent (Claude Code or
similar) and say: "Read README.md and set this up", then "Make a character from these images". The agent runs the commands,
looks at the check pictures, and shows you the ones that need your approval. You can also run the commands by hand.

Status: tested on Windows 11 with Blender 5.2 and Python 3.12. Not yet run on a Mac; the Mac commands below are the expected
ones, not tested ones. Treat results as a strong first pass that needs review, not a finished character.

## For the agent: how to work

- Run one step at a time and read its output before the next. Several steps write a check picture or a report: open it.
- Stop for the person's approval at the two gates marked **GATE**. Do not build on a head whose shapes were not approved.
- Ask before anything that costs money (Meshy credits) and before the first large download (about 3 GB of model weights).
- Do not send the person's images anywhere except Meshy, and only when they asked for a model to be generated.
- Paths with spaces need quotes. Give Blender absolute paths: it does not resolve relative ones the way a shell does.
- If a step fails, read the last lines of its output. Do not skip a step or invent a file it should have written.
- Keep each character in its own folder (below: `work/<name>` for inputs, `out/<name>` for results).

## What you need

| Thing | Notes |
| --- | --- |
| Blender 5.2 or later | Free, from blender.org. The person installs it. Not included. |
| Python 3.12 | For the fitting steps. `uv` (astral.sh/uv) is the easiest way to get it. |
| Git | To fetch GNM. |
| About 8 GB of disk | Python packages plus about 3.1 GB of GNM model weights. |
| A Meshy account | Only for making a 3D model from concept images. About 30 credits a model in our runs. |

No graphics card is needed. The fit takes about 10 minutes on a desktop processor.

GNM is Google's open face model (Apache 2.0, https://github.com/google/GNM). It supplies the face shapes. It is not in
this repository: the set-up below fetches it from Google's repository.

## Set up (once)

Run from this folder. Windows, in PowerShell or Git Bash:

```
git clone https://github.com/google/GNM.git GNM
git -C GNM checkout 201a9cfb3a0b124ea591466c1ecd9bf8b4dcfd09
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e "./GNM[predict-all]"
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Mac: the same, with `.venv/bin/python` in place of `.venv/Scripts/python.exe`.

The `checkout` line pins GNM to the version these scripts were tested with. Without `uv`: create a Python 3.12 virtual
environment named `.venv` any other way and use its `pip install` for the last two lines.

Below, `PY` means the environment's Python (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Mac) and
`BLENDER` means the Blender program:

- Windows: `C:\Program Files\Blender Foundation\Blender 5.2\blender.exe`
- Mac: `/Applications/Blender.app/Contents/MacOS/Blender`

Check the set-up:

```
BLENDER -b --version
PY -c "import gnm, scipy, trimesh, pygltflib, cv2, PIL; print('ok')"
```

The model weights (about 3.1 GB) download by themselves into `cache/` the first time `fit_views.py` runs. No account was
needed for that in our tests. Tell the person before starting that download.

GNM's own install notes mention LLVM. It is only needed for GNM's built-in viewers, which these scripts do not use.

## Concept images (if you are generating the model)

The face in the image becomes the rest face of the character, so:

- Neutral expression: mouth closed and relaxed, no smile, eyes open and looking straight ahead, head level.
- No hair over the face; no hair or lashes at all is easier.
- Head: a front view and a side view. Body: one full-body view in an A-pose (arms held away from the sides).
- Plain background, even light. Resize to 2048 px before sending to Meshy: it refuses very large images.

Faces close to human proportions work best. Heavily exaggerated cartoon faces often fail the fit (see "When the fit fails").

## Route A: head from concept images

Result: a textured head with 52 face shapes, `out/<name>/tex/<name>_gnm.glb`.

**1. Generate the head (Meshy, costs credits, ask first).** With the Meshy command-line tool or website: a multi-image
model from the front and side images, textured, saved as GLB. Put it at `work/<name>/head_dl/model.glb`.

**2. Prepare it.** One welded mesh, real size, facing the right way.

```
BLENDER -b --factory-startup --python scripts/prepare_generated.py -- work/<name>/head_dl/model.glb work/<name>/head.glb --height 0.30
```

`--height` is the model's height in metres: about 0.30 for a head with a neck, 0.38 for a head with shoulders. The head
must end up facing Blender's front view (looking along -Y, Z up); `--turn 180` (degrees) turns it if it faces away.

**3. Render the views.** Three sets: plain ones for the fit, close ones for the eyes, and unlit ones all round for the texture.

```
BLENDER -b --factory-startup --python scripts/render_views.py -- work/<name>/head.glb work/<name>/views --head Head
BLENDER -b --factory-startup --python scripts/render_views.py -- work/<name>/head.glb work/<name>/views_hi --head Head --res 2048 --zoom 1.35 --centre 0.60
BLENDER -b --factory-startup --python scripts/render_views.py -- work/<name>/head.glb work/<name>/views_flat --head Head --res 2048 --zoom 1.35 --centre 0.60 --flat --around
```

Open `views/view_00.png` and `views_hi/view_00.png`. The face should fill most of the picture with the whole head in
frame. `--zoom` moves closer; `--centre` (0 to 1) moves the aim up the model. A head with shoulders needed
`--centre 0.68 --zoom 1.3` for `views` and `--centre 0.70 --zoom 1.7` for the other two. Use the same `--res`, `--zoom`
and `--centre` for `views_hi` and `views_flat`.

**4. Fit GNM to the views** (about 10 minutes; first run downloads the weights).

```
PY scripts/fit_views.py work/<name>/views out/<name>/fit.npz
PY scripts/evaluate_fit.py work/<name>/views out/<name>/fit.npz out/<name>/eval
```

Read what `evaluate_fit.py` prints. A good fit has landmarks about 1 to 2 mm from the surface. If they are tens of
millimetres off, or the detector's confidence is near zero, go to "When the fit fails".

**5. Warp the GNM head onto the model, then clean up collisions.**

```
PY scripts/warp_to_mesh.py work/<name>/views_hi out/<name>/fit.npz out/<name>/eval out/<name>/warp
```

Read `out/<name>/warp/warp_report.json`. If `teeth_fit_possible` is `false`, the mouth has no room for teeth: add
`--no-teeth` to the next two commands. The head is then built without teeth, gums or tongue; the jaw still opens.

```
PY scripts/collide_warped.py out/<name>/warp/warped.npz out/<name>/warp/warped_clean.npz
PY scripts/project_texture.py out/<name>/warp/warped_clean.npz work/<name>/views_flat out/<name>/tex
```

**6. Build the head.**

```
BLENDER -b --factory-startup --python scripts/build_textured.py -- <abs>/out/<name>/warp/warped_clean.npz <abs>/out/<name>/tex <abs>/out/<name>/tex/<name>_gnm.glb
```

**7. GATE: the shape sheet.**

```
PY scripts/shape_sheet.py out/<name>/tex/<name>_gnm.glb out/<name>/shapes
```

It finds Blender by itself; pass `--blender <path>` if it cannot. It writes `shapes_sheet.jpg`: the rest face, each of the
52 shapes at full strength, then 19 combinations (expressions and the mouth mixes of speech), each from the front and
from three-quarters. Red labels mark a shape that is missing or moves nothing.

Agent: look at the sheet yourself first, then show it to the person and wait for a yes. Check in particular:

- Blinks close the eye fully and the lid does not cut through the eyeball.
- "smile, jaw open", "ee" and "pucker, jaw 0.25": no teeth through the lips, no dark cracks at the mouth corners.
- "jaw open, lips closed": the lips meet. (`mouthClose` alone looks wrong on every face; judge it here.)
- The rest face still looks like the character.

Once one character has turned out well, keep its `shapes` folder and compare later ones against it:
`--compare <name>=<that folder>` writes `compare_<name>.jpg`, with amber labels where a shape moves less than half or more
than twice as far.

To see a single pose larger:

```
BLENDER -b --factory-startup --python scripts/render_glb.py -- <abs head .glb> <abs>/work/<name>/views/cameras.json <abs out prefix> 0,3 jawOpen=0.5 mouthSmileLeft=0.7 mouthSmileRight=0.7
```

## Route B: join the head to a body

Result: one rigged character, `out/<name>/char/<name>.glb`. Do this only after the gate above.

**Or use a set body (free, no generation).** `make_body.py` builds a rigged body from MakeHuman's base mesh (CC0), which
it reads from the MPFB extension in Blender (see step 2b for installing it). It has 52 bones with Mixamo's names, fingers
included, and MakeHuman's own weights, so every character built this way shares one skeleton. Then skip steps 1, 2 and 2b.

```
BLENDER -b --factory-startup --python scripts/make_body.py -- <abs>/work/<name>/body_rig.blend <abs>/work/<name>/joints.json --gender female --build slender --height 1.62 --skin 0.86,0.76,0.75
```

`--gender female|male`, `--build slender|normal|heavy`, `--age child|young|old`, `--skin r,g,b` (one flat colour; take it
from the head's neck). The body is bare, so by default a plain dark bodysuit is painted into its texture (`--suit r,g,b`
to change the colour, `--suit none` for none). Only the slender young female has been tried so far.

**1. Generate the body (Meshy, costs credits, ask first).** One image-to-3D model from the full-body A-pose image, with
Meshy's A-pose option on, textured, as GLB. Put it at `work/<name>/body_dl/model.glb`.

**2. Prepare and rig it.** `--height` is the character's height in metres.

```
BLENDER -b --factory-startup --python scripts/prepare_generated.py -- work/<name>/body_dl/model.glb work/<name>/body.glb --height 1.62 --faces 120000
BLENDER -b --factory-startup --python scripts/rig_body.py -- <abs>/work/<name>/body.glb <abs>/work/<name>/body_rig.blend <abs>/work/<name>/joints.json
```

`rig_body.py` measures the joints from the body's shape and builds a 24-bone skeleton with Mixamo's bone names. It needs
a clear A-pose: arms away from the body, legs apart. There are no finger bones yet: the next step adds them.

**2b. Hands with fingers (optional, recommended).** Generated bodies have mitten hands: the fingers are one lump. This
step replaces both hands with modelled ones that have separate fingers, 30 finger bones and weights, joined at the forearm
with no visible line. The hands come from MakeHuman's base mesh (CC0), read from the MPFB extension for Blender, which the
user installs once: Blender > Edit > Preferences > Get Extensions > search "MPFB" > Install. Ask the user to do that.

```
BLENDER -b --factory-startup --python scripts/graft_hands.py -- <abs>/work/<name>/body_rig.blend <abs>/work/<name>/joints.json <abs>/work/<name>/body_rig_hands.blend --report <abs>/work/<name>/hands_report.json
```

Then give `body_rig_hands.blend` to the join step in place of `body_rig.blend`. In the report, `thumb_forward` should be
near 1 and `wrist_width_new_over_old` between about 0.8 and 1.3. `--thumb-in <degrees>` (default 24) sets how far the thumb
is brought in toward the hand. The new hands are plain skin colour, taken from the body at the wrist and from the old hand.

**3. Join, then fix the shading data.** Always run the second command after the first.

```
BLENDER -b --factory-startup --python scripts/assemble_character.py -- <abs>/work/<name>/body_rig.blend <abs>/out/<name>/warp/warped_clean.npz <abs>/out/<name>/tex <abs>/work/<name>/joints.json <abs>/out/<name>/char/<name>.glb --report <abs>/out/<name>/char/report.json
PY scripts/fix_morph_normals.py out/<name>/char/<name>.glb out/<name>/char/<name>.glb
```

Teeth options for `assemble_character.py`, if teeth show over the lower lip in the puckered mouth shapes:
`--teeth-back 5` (mm), `--teeth-narrow 0.85` (width of the arch), `--teeth-apart 3` (mm between the rows). The teeth stay
where they are at rest and in a smile; the puckering shapes draw them back by these amounts. Those three values worked on
our test character. The join also closes any small gap between the lips at rest and shades the teeth, gums and tongue
darker toward the back of the mouth.

**4. GATE: stills of the whole character.**

```
BLENDER -b --factory-startup --python scripts/render_character.py -- <abs>/out/<name>/char/<name>.glb <abs>/out/<name>/char/r
PY scripts/shape_sheet.py out/<name>/char/<name>.glb out/<name>/char/shapes
```

Show the person `r_full.png` (front, three-quarter, back), `r_neck.png` and the new shape sheet.

## Starting from a 3D model you already have

A head model with no face shapes can enter Route A at step 2 in place of the Meshy file, as long as it is a GLB (or FBX)
of the head facing forward. If the head is one mesh with eyes, teeth and tongue inside it, split it into named parts first:

```
BLENDER -b --factory-startup --python scripts/prepare_single_mesh.py -- <in.fbx or .glb> <out.glb> [--texture <image>]
```

To put the shapes onto the model's own mesh instead of replacing it with the GNM head, use `export_original.py`,
`transfer_to_original.py` and `apply_shapes.py`, in that order; each file starts with its usage line. This route has been
used on one character only.

## When the fit fails

On strongly stylised faces GNM's landmark detector may find no face, or a small one in the wrong place. Use the fallback,
which finds key points from the head's shape and painted features instead:

```
PY scripts/sparse_landmarks.py work/<name>/views out/<name>/eval_sparse out/<name>/fit_sparse.npz --ref-fit out/<name>/fit.npz
PY scripts/warp_to_mesh.py work/<name>/views out/<name>/fit_sparse.npz out/<name>/eval_sparse out/<name>/warp
```

`--ref-fit` takes the `fit.npz` from step 4, even a failed one: only its list of landmark points is read. Then continue
from the report check in step 5.
Open `out/<name>/eval_sparse/sparse_points.jpg`: the points should sit on the eyes, nose, mouth, chin and ears. Results
from this route are rougher, and such faces often have no room for teeth.

## Using the character in Familiar

Make a folder `characters/<name>/` in Familiar's folder, copy the `.glb` into it, and add `character.json`:

```
{ "name": "Name", "model": "<name>.glb" }
```

Familiar's own character guide lists the other fields (voice, walk style). Realistic faces usually read better with
gentler settings than cartoon ones. These per-character values, set with Familiar's `tune` tool, worked for our test
character: `expression_strength` 1.4, `lip_sync_softness` 1.4, `mouth_size` 0.75, `stress_nod_softness` 3.

## Known limits

- Above the join the neck can be a slightly different tone from the body, since it is painted from the head's own model.
- Without the hands step, fingers do not move. With it, the hands are one plain skin colour (no nails or creases painted). Shoulders can look stiff in the walk.
- Hair, lashes and jewellery in the concept image become flat texture on the skin.
- Very large cartoon eyes show a slight polygon edge at the lids.
- Faces with almost no jaw below the mouth are built without teeth.
- Mac is untested.

## The scripts

| Script | Runs in | Does |
| --- | --- | --- |
| `prepare_generated.py` | Blender | Welds a generated model, sets its size and face count |
| `prepare_single_mesh.py` | Blender | Splits a one-mesh head into skin, eyes, teeth, tongue |
| `render_views.py` | Blender | Renders the head from known cameras (`--flat` unlit, `--around` all round) |
| `fit_views.py` | Python | Finds face landmarks in the views and fits GNM to them |
| `evaluate_fit.py` | Python | Measures the fit against the model |
| `sparse_landmarks.py` | Python | Fallback landmarks for faces the detector cannot read |
| `warp_to_mesh.py` | Python | Shapes the GNM head to the model and carries the face shapes across |
| `collide_warped.py` | Python | Keeps skin, teeth and mouth lining from passing through each other |
| `project_texture.py` | Python | Paints the head's texture from the views |
| `build_textured.py` | Blender | Writes the textured head with its 52 shapes |
| `shape_sheet.py` | Python, starts Blender | The review sheet and comparisons |
| `render_glb.py`, `render_fitted.py`, `render_character.py` | Blender | Check pictures |
| `rig_body.py` | Blender | Skeleton and skinning for a generated A-pose body |
| `make_body.py` | Blender | Builds a rigged set body (sex, build, age, height) from MakeHuman's base mesh |
| `graft_hands.py` | Blender | Replaces mitten hands with modelled ones that have fingers and finger bones |
| `assemble_character.py` | Blender | Joins head and body into one character |
| `fix_morph_normals.py` | Python | Repairs shading data after the join |
| `export_original.py`, `export_parts.py`, `transfer_to_original.py`, `apply_shapes.py` | mixed | Shapes onto a model's own mesh |
| `shape_strength.py`, `body_profile.py`, `inspect_glb.py`, `inspect_fbx.py` | mixed | Measurements and listings |

Every script starts with a comment giving its exact arguments. Blender scripts are run as
`BLENDER -b --factory-startup --python scripts/<file> -- <arguments>`; the others as `PY scripts/<file> <arguments>`.

## Licence

These scripts are free software under the GNU General Public License, version 3 or later. See `LICENSE`. Characters you
make with them are yours.

Other people's software, none of it included here:

- GNM: Google, Apache License 2.0. Fetched by you from https://github.com/google/GNM.
- Blender: Blender Foundation, GNU GPL. Installed by you.
- Meshy: a paid service under its own terms. Models you generate there are covered by your Meshy plan.
