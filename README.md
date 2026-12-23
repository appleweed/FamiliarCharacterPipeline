# Character pipeline

Turns concept images of a face into a whole rigged character, with no modelling by hand: head, body and hands as one
mesh on Google's GNM Body, the 52 ARKit face shapes (blink, jaw, smile, the mouth shapes speech needs), generated hair,
painted hands and clothes. The result is one file (`.glb`) that walks and talks in Familiar.

The steps below are the path we use. Each is one script with its own options, so change, skip or replace any of them to
suit your character.

It is a folder of Python scripts. There is no installer and no window. Everything runs on your own computer except the
optional step of generating the head model from concept images, which uses your own Meshy account.

## The preferred way: with Familiar

[Familiar](https://github.com/appleweed/familiar) is a desktop app that gives your AI agent an animated character to talk
through. It is the easiest way to use this pipeline: you talk to your agent, it runs these steps for you, shows you the
check pictures beside the character, and when the new character is approved it steps on screen and talks back.

- Official Familiar builds, with early updates to this pipeline: https://www.patreon.com/AgentDisco/posts/official-build-177671874
- Familiar's source: https://github.com/appleweed/familiar

## Or by itself, with any agent

**This file is written so that an AI coding agent can do all of it for you.** Open this folder in your agent (Claude Code or
similar) and say: "Read README.md and set this up", then "Make a character from these images". The agent runs the commands,
looks at the check pictures, and shows you the ones that need your approval. You can also run the commands by hand.

Status: tested on Windows 11 with Blender 5.2 and Python 3.12. Not yet run on a Mac; the Mac commands below are the expected
ones, not tested ones. Treat results as a strong first pass that needs review, not a finished character.

## For the agent: how to work

- Run one step at a time and read its output before the next. Several steps write a check picture or a report: open it.
- Stop for the person's approval at the gates marked **GATE**. Do not build on a head whose shapes were not approved.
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
| MPFB extension for Blender | Free. Supplies MakeHuman's base mesh (CC0), used for the skeleton. Blender > Edit > Preferences > Get Extensions > search "MPFB" > Install. The person installs it. |
| About 8 GB of disk | Python packages plus about 3.1 GB of GNM model weights. |
| A Meshy account | Only for making the head model from concept images. About 30 credits a model in our runs. |

No graphics card is needed. The fit takes about 10 minutes on a desktop processor.

GNM is Google's model of the human face and body. It supplies the face shapes and the body mesh.

- GNM: https://github.com/google/GNM
- Its licence: https://github.com/google/GNM/blob/main/LICENSE

It is not in this repository: the set-up below fetches it from Google's repository.

## Set up (once)

Run from this folder. Windows, in PowerShell or Git Bash:

```
git clone https://github.com/google/GNM.git GNM
git -C GNM checkout 201a9cfb3a0b124ea591466c1ecd9bf8b4dcfd09
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e "./GNM[predict-all]"
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe jax optax
git clone https://github.com/google/GNM.git GNM_body
git -C GNM_body checkout 69a73d4e70c0daacdb2af9e71cc8e52260868781
```

Mac: the same, with `.venv/bin/python` in place of `.venv/Scripts/python.exe`.

There are two copies of GNM on purpose. `GNM` is the version the head fit (Part 1) was tested with. `GNM_body` is a newer
one that has the body model (Part 2). Each `checkout` line pins the version these scripts were tested with. Without `uv`: create a Python 3.12 virtual
environment named `.venv` any other way and use its `pip install` for the last two lines.

Below, `PY` means the environment's Python (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Mac) and
`BLENDER` means the Blender program:

- Windows: `C:\Program Files\Blender Foundation\Blender 5.2\blender.exe`
- Mac: `/Applications/Blender.app/Contents/MacOS/Blender`

`PYB` means `PY` run with the environment variable `PYTHONPATH=GNM_body`, for the steps that use the body model (Git
Bash: `PYTHONPATH=GNM_body PY ...`; PowerShell: `$env:PYTHONPATH = "GNM_body"` first, and clear it afterwards).

Check the set-up:

```
BLENDER -b --version
PY -c "import gnm, scipy, trimesh, pygltflib, cv2, PIL; print('ok')"
```

The head model's weights (about 3.1 GB) download by themselves into `cache/` the first time `fit_views.py` runs, and the
body model's (about 130 MB) into `.cache/gnm` in your home folder the first time `fit_gnm_body.py` runs. No account was
needed for that in our tests. Tell the person before starting that download.

GNM's own install notes mention LLVM. It is only needed for GNM's built-in viewers, which these scripts do not use.

## Concept images (if you are generating the head)

The face in the image becomes the rest face of the character, so:

- Neutral expression: mouth closed and relaxed, no smile, eyes open and looking straight ahead, head level.
- No hair over the face; no hair or lashes at all is easier.
- A front view and a side view of the head. No body image is needed: the body is made in Part 2.
- Plain background, even light. Resize to 2048 px before sending to Meshy: it refuses very large images.

Faces close to human proportions work best. Heavily exaggerated cartoon faces often fail the fit (see "When the fit fails").

## The steps at a glance

| Part | What happens | Result |
| --- | --- | --- |
| 1. Head | A head model is fitted with GNM's face, textured and given the 52 shapes | `out/<name>/tex/<name>_gnm.glb` |
| 2. Body | GNM Body is fitted to that head and to a set body, and built on a 52-bone skeleton | `out/<name>/gnmbody/<name>.glb` |
| 3. Clothes | Garments are worn by the set body and carried onto the character | the same file |
| 4. Hair | A hairstyle is grown on the character's own head | the same file |
| 5. Hands | Nails, knuckles and creases are painted onto the hands | the same file |
| 6. Review | Stills and the shape sheet, for the person to approve | pictures |

## Part 1: the head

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

## Part 2: the body

Result: `out/<name>/gnmbody/<name>.glb`. Body, head and hands are one mesh, GNM Body, fitted to the character, so there
is no join at the neck. Do this only after the gate above.

**1. Make the set body.** `make_body.py` builds a rigged body from MakeHuman's base mesh, read from the MPFB extension.
It is used twice: as the shape the body model is fitted to, and as the skeleton of the finished character (52 bones with
Mixamo's names, fingers included), so every character built this way shares one skeleton and the same animation clips.

```
BLENDER -b --factory-startup --python scripts/make_body.py -- <abs>/work/<name>/bare_rig.blend <abs>/work/<name>/bare_joints.json --gender female --build slender --height 1.62 --skin 0.86,0.76,0.75
```

`--gender female|male`, `--build slender|normal|heavy`, `--age child|young|old`, `--skin r,g,b` (one flat colour; take it
from the head's neck).

**2. Targets.** The body as arrays, the finished head as arrays, and the list that says which body-model vertex each
head vertex is.

```
BLENDER -b --factory-startup --python scripts/gnm_body_targets.py -- <abs>/work/<name>/bare_rig.blend <abs>/out/<name>/gnmbody/mh_body.npz
BLENDER -b --factory-startup --python scripts/assemble_character.py -- <abs>/work/<name>/bare_rig.blend <abs>/out/<name>/warp/warped_clean.npz <abs>/out/<name>/tex <abs>/work/<name>/bare_joints.json <abs>/out/<name>/gnmbody/ref.glb --dump <abs>/out/<name>/gnmbody/head_dump.npz
PYB scripts/gnm_head_map.py out/<name>/gnmbody/head_to_body.npy
```

`assemble_character.py` finishes the head (teeth, lips at rest, mouth lining, eye turns) and saves it with `--dump`; its
`ref.glb` is not used further. If teeth show over the lower lip in the puckered mouth shapes, give it `--teeth-back 5`
(mm), `--teeth-narrow 0.85` (width of the arch) and `--teeth-apart 3` (mm between the rows): those values worked on our
test character. `gnm_head_map.py` should print `quads exact 17662 17662`. Its result is the same for every character;
make it once and keep it.

**3. Fit.**

```
PYB scripts/fit_gnm_body.py out/<name>/warp/warped_clean.npz out/<name>/tex/uv.npz out/<name>/gnmbody/mh_body.npz out/<name>/gnmbody/mh_body.npz.bones.json work/<name>/bare_joints.json out/<name>/gnmbody/head_to_body.npy out/<name>/gnmbody
```

The head is fitted vertex to vertex, the body by nearest points on the set body's surface, started from the two rigs'
joints, with the knuckles as targets so the wrists do not twist. It writes `fit.npz`, `fit_report.json` and three
`.obj` files to look at. In the report, on our character: head error 2.2 mm median, body to target 1.5 mm median,
height within 1 mm of the one asked for. The identity figures (`rms`, in units of the model's own spread) were near 1;
figures of 2 or more mean the model was pushed to a shape it does not hold well.

**4. Build.**

```
PYB scripts/gnm_body_prepare.py out/<name>/gnmbody/fit.npz out/<name>/gnmbody/head_dump.npz out/<name>/gnmbody
BLENDER -b --factory-startup --python scripts/gnm_body_character.py -- <abs>/work/<name>/bare_rig.blend <abs>/out/<name>/gnmbody/char.npz <abs>/out/<name>/gnmbody/skin_body.png <abs>/out/<name>/gnmbody/<name>.glb [--wear <abs>/work/<name>/dressed.glb]
PY scripts/fix_morph_normals.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/<name>.glb
```

`gnm_body_prepare.py` puts the finished head exactly where the fit has it, eases the move out over a band of the neck,
paints the face's colour into the body's own skin picture (one tone below the neck, taken from the head), and names the
weights for the rig's bones. `gnm_body_character.py` keeps the set body's skeleton and moves each bone, without
turning it, to the fitted model's joint, so clips made for that skeleton still apply. Always run `fix_morph_normals.py`
after it. Without `--wear` the body is bare skin; Part 3 makes the file `--wear` takes.

## Part 3: clothes

Garments are MakeHuman's kind: a `.mhclo` file with its `.obj`, `.mhmat` and pictures beside it. Each garment vertex is
stored as a place on MakeHuman's base mesh, so one garment file fits every set body, whatever its sex, build or height.
The set body wears them first, and the character takes them from it.

**1. Dress a copy of the set body.** The same `make_body.py` command as Part 2 step 1, with `--clothes`, listing the
outermost garment first, then the head joined on so the file is a whole figure:

```
BLENDER -b --factory-startup --python scripts/make_body.py -- <abs>/work/<name>/dressed_rig.blend <abs>/work/<name>/dressed_joints.json --gender female --build slender --height 1.62 --skin 0.86,0.76,0.75 --clothes <abs>/clothes/jacket/jacket.mhclo <abs>/clothes/pants/pants.mhclo@0.2,0.2,0.25
BLENDER -b --factory-startup --python scripts/assemble_character.py -- <abs>/work/<name>/dressed_rig.blend <abs>/out/<name>/warp/warped_clean.npz <abs>/out/<name>/tex <abs>/work/<name>/dressed_joints.json <abs>/work/<name>/dressed.glb
PY scripts/fix_morph_normals.py work/<name>/dressed.glb work/<name>/dressed.glb
```

`@r,g,b` after a garment dyes it that colour and keeps its weave and shading. A garment moves with the weights of the
skin under it. In `dressed.glb` each garment is a mesh named `Clothes_<name>`.

**2. Wear them.** Run Part 2 step 4 with `--wear <abs>/work/<name>/dressed.glb`. Every mesh named `Clothes_...` is
taken, with its own weights and materials. Body faces under the clothes are removed, and cloth the new body stands
through is moved clear.

**3. Even out the weights.**

```
PY scripts/smooth_garment_weights.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/<name>.glb
```

A garment vertex moves with the skin it lies on, so under an arm two vertices a few millimetres apart can follow
different bones (one the arm, one the ribs), and the cloth between them pulls out into a spike when the arm lifts. This
evens the weights out around such places and leaves the rest of the garment exactly as it was. Check it with the arms
raised.

### Where garments come from

- MakeHuman's asset packs (http://www.makehumancommunity.org): ready to wear. Each file's `license` line near the top
  says what its author allows. CC0 is free of conditions; CC-BY needs the author credited wherever the character is
  shown. Check it before a character is published.
- Any other garment model, fitted with `fit_clothes.py`, below.

**Fitting a garment made for another figure.** `fit_clothes.py` takes a garment modelled for some other body (a game
mannequin, a figure from another character tool), fits it to a set body and writes the three MakeHuman files, so
`--clothes` can wear it like any other.

```
BLENDER -b --factory-startup --python scripts/fit_clothes.py -- <abs>/jacket.fbx <abs>/clothes/jacket --name jacket --garment <object name> --mannequin-file <abs>/mannequin.fbx --colour <abs>/jacket_colour.png --normal <abs>/jacket_normal.png --gender female --build slender --height 1.62
```

The model can be `.fbx`, `.obj`, `.glb` or `.blend`. Give the same `--gender`, `--build` and `--height` as the body it
is first meant for; it will still fit the others. Run a downloaded `.blend` with Blender's `--disable-autoexec`, so
scripts inside it do not run.

| Option | Meaning |
| --- | --- |
| `--garment a,b` | The objects that make up the garment, by name. `inspect_fbx.py` lists a file's objects. |
| `--material <name>` | Only the faces with this material: for one object that holds several pieces (a hair cap and its strands). |
| `--mannequin <object>` | The figure the garment was made on, when it is in the same file. |
| `--mannequin-file <fbx or glb>` | That figure, from a file of its own. |
| `--landmarks <json>` | Where the wearer's joints are, when there is no mannequin with a skeleton (see below). |
| `--centre x[,y,z]` | Where the wearer's middle is, for a pack that lays its pieces out side by side. |
| `--ease 1.2` | Wider about the body than the wearer is. 1.2 to 1.3 for a garment that should hang big, such as a padded jacket. |
| `--bind skirt` | Bind to MakeHuman's skirt helper, so a skirt does not split with the legs. |
| `--colour`, `--normal`, `--opacity` | The garment's pictures. `--flip-green` for a normal map whose green channel runs the other way (bumps look like dents). |
| `--texture-size 2048` | The pictures are made no larger than this. |
| `--clear 0.004` | How far off the skin the garment is kept, in metres. |
| `--licence`, `--author` | Written into the `.mhclo`, so the terms travel with the garment. |

How it fits. The wearer's joints, in pairs, are treated as bones. The garment is carried from the wearer's bones to the
body's, each vertex by the bones it is near, with lengths and girths scaled to this body. Where there is a mannequin,
each vertex is then moved as the mannequin's skin beside it has to move to become this body's skin. Last, nothing is
left under the skin, and each vertex is bound to the nearest place on the body's own part: a sleeve to the arm, not to
the ribs beside it.

The joints are read from the mannequin's skeleton when it is one the script knows: Unreal's mannequins, Character
Creator figures, and Mixamo-named rigs. It prints them as `LANDMARKS`. Otherwise write them in a file, for the +x side
only (the other side is its mirror), in the model's own metres, Z up, the figure facing -Y:

```
{"pelvis": [x, y, z], "neck": .., "head_top": .., "shoulder": .., "elbow": .., "wrist": .., "hip": .., "knee": .., "ankle": ..}
```

A garment that came with no mannequin can be fitted from landmarks measured off the garment itself; the result is
rougher, since there is no skin to compare with.

**Check the fit before wearing it.** The script prints a `FITTED` report and writes `<name>_fit.glb`, the garment on the
body it was fitted to, and `<name>_fit.json`. Render the preview (`render_glb.py`) and look closely at the wrists,
shoulders, hem and the back of the neck: those are where a fit goes wrong. In the report, `skin_showing` should be near
zero and `from_mannequin.under_its_skin` small. Then build the character and watch it walk: some faults only show in
motion.

What has not worked well: garments much bulkier than the body lose their volume unless `--ease` is raised, and thin
openings (cuffs, hems, collars) can flare where the garment's bones meet. Garments keep the terms they came with: a
licensed download stays licensed after fitting, and the fitted files should not be shared unless its terms allow it.

## Part 4: hair

`make_hair.py` grows a hairstyle on the finished character. Nothing is taken from another model: it measures the head
from the character itself (the brows and chin from its own face shapes, the skull in every direction), works out a path
over the skull for each lock, and turns each path into a strip of mesh (a "card") with a picture of strands that it
paints as well. Under the cards lies a cap in the hair's colour, so no skin shows between them.

```
BLENDER -b --factory-startup --python scripts/make_hair.py -- <abs>/out/<name>/gnmbody/<name>.glb <abs>/out/<name>/hair/hair.glb --preview <abs>/out/<name>/hair/preview --colour 0.86,0.86,0.87 --skin 0.93,0.84,0.82
PY scripts/swap_hair.py out/<name>/gnmbody/<name>.glb out/<name>/hair/hair.glb out/<name>/gnmbody/<name>.glb
```

Open the pictures in the preview folder (the character wearing the hair, from every side) before the second command,
and change the options until the person likes it. `swap_hair.py` then takes out every mesh of the character with "hair"
in its name and puts the new hair on, moving with the head. Nothing else in the file changes.

| Option | Meaning |
| --- | --- |
| `--style sweep` | The default. A parting on the character's left, the hair combed across the top and down the right side to about the chin, and an undercut on the left that fades from the hair's colour to the skin's. |
| `--style bob` | Hair falls from the crown down every side to about the chin and turns in at the ends, with a light fringe above the brows. |
| `--colour r,g,b` | The hair's colour, 0 to 1 each. |
| `--skin r,g,b` | The skin's colour at the hairline, which the undercut fades to. |
| `--part 38` | Where the parting is, in degrees from the top of the head. |
| `--no-undercut` | Grows the left side instead of cropping it. |
| `--length 0.0` | How far below the chin the sides reach, in metres. Negative is shorter. |
| `--fringe 0.014` | How far above the brows the bob's fringe stops, in metres. |
| `--cards 1100` | How many points are tried over the head; about four in ten grow a lock. More is fuller and heavier to draw. |
| `--seed 1` | Another number gives another arrangement of the same style. |

A hairstyle modelled elsewhere can be worn instead: fit it with `fit_clothes.py` as two garments (the scalp cap, named
`<name>_scalp`, and the cards; `--material` takes each from one object), wear it as in Part 3, then seat it on this
head, since it was fitted to the set body's:

```
PY scripts/reseat_hair.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/<name>.glb
```

`--forward <degrees>` (default 8, about 2 mm a degree) brings the hairline down the forehead.

## Part 5: hands

The body's skin below the neck is one flat colour. Clothes hide most of it, but a hand of one colour held up beside a
painted face looks like a glove. `paint_hands.py` paints the hands in the character's own skin picture:

```
PY scripts/paint_hands.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/<name>.glb --preview out/<name>/gnmbody/hands.png
```

Everything is worked out from the hand itself: where the finger joints are (from the skeleton), which side is the back
and which the palm, and where the surface folds inward. It paints nails with a pale edge and a half moon, redder
knuckles with fine creases, a pinker palm and fingertips, darker folds between the fingers, and slight mottling. The
colours start from the skin's own colour at the wrist, so the hand meets the arm with no line. Open the preview picture.

`--flush 1.0` makes the pinks stronger (above 1) or fainter. `--nail r,g,b` gives the nails a colour of their own, for
varnish. Only the skin picture changes; the mesh, the shapes and the skeleton are copied as they are.

## Part 6: review

**GATE: stills of the whole character.**

```
BLENDER -b --factory-startup --python scripts/render_character.py -- <abs>/out/<name>/gnmbody/<name>.glb <abs>/out/<name>/gnmbody/r
PY scripts/shape_sheet.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/shapes
```

Show the person the `r_full` pictures (front, side, back), the `r_neck` close-ups and the new shape sheet. Look at the
neck, the wrists, the hairline and wherever cloth ends. Then put the character in Familiar and watch it walk and talk:
some faults only show in motion.

## Starting from a 3D model you already have

A head model with no face shapes can enter Part 1 at step 2 in place of the Meshy file, as long as it is a GLB (or FBX)
of the head facing forward. If the head is one mesh with eyes, teeth and tongue inside it, split it into named parts first:

```
BLENDER -b --factory-startup --python scripts/prepare_single_mesh.py -- <in.fbx or .glb> <out.glb> [--texture <image>]
```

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

- Below the neck the skin is one flat tone, apart from the painted hands. The neck can be a slightly different tone from
  the face above it.
- Hair: two styles. Close up, the strand picture is flat and the edge of the undercut is a little ragged.
- Clothes keep the weights made for the set body, so cloth near cuffs, collar and hem may cut into the body in strong poses.
- The body model has no shapes that correct a bent elbow or hip, and a crease shows at the hip when the leg lifts.
- Hair, lashes and jewellery in the concept image become flat texture on the skin.
- Very large cartoon eyes show a slight polygon edge at the lids. Faces with almost no jaw below the mouth are built
  without teeth.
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
| `make_body.py` | Blender | Builds the rigged set body (sex, build, age, height) from MakeHuman's base mesh, bare or dressed |
| `assemble_character.py` | Blender | Finishes the head on the set body: for the fit's targets, and for the dressed copy |
| `fix_morph_normals.py` | Python | Repairs shading data after a build |
| `gnm_body_targets.py` | Blender | Saves the set body and its bones as arrays |
| `gnm_head_map.py` | Python | Which GNM Body vertex each GNM Head vertex is |
| `fit_gnm_body.py` | Python | Fits GNM Body to the head and the set body |
| `gnm_body_prepare.py` | Python | Finished head, skin picture, shapes and weights for the fitted model |
| `gnm_body_character.py` | Blender | Builds the one-mesh character on the set body's skeleton, and dresses it |
| `fit_clothes.py` | Blender | Fits a garment or hairstyle made for another figure to the set body, as MakeHuman garment files |
| `smooth_garment_weights.py` | Python | Evens out a garment's bone weights where neighbouring vertices follow different bones, so cloth does not pull into spikes when a limb lifts |
| `make_hair.py` | Blender | Grows a hairstyle on the character's own head, as hair cards with a painted strand picture and a scalp cap |
| `swap_hair.py` | Python | Puts new hair on a character in place of the hair it has |
| `reseat_hair.py` | Python | Seats a fitted hairstyle with a scalp cap on the finished head and lowers the hairline |
| `paint_hands.py` | Python | Paints nails, knuckles, creases and palms onto the hands in the skin picture |
| `render_glb.py`, `render_fitted.py`, `render_character.py` | Blender | Check pictures |
| `shape_strength.py`, `body_profile.py`, `inspect_glb.py`, `inspect_fbx.py` | mixed | Measurements and listings |

Every script starts with a comment giving its exact arguments. Blender scripts are run as
`BLENDER -b --factory-startup --python scripts/<file> -- <arguments>`; the others as `PY scripts/<file> <arguments>`.

The `scripts` folder also holds a few that this path does not use (a generated body with its own rig, grafted hands,
shapes put onto a model's own mesh). Each says what it is for in its first lines.

## Licence

These scripts are free software under the GNU General Public License, version 3 or later. See `LICENSE`. Characters you
make with them are yours.

Other people's software and models, none of it included here:

- GNM: https://github.com/google/GNM. Its licence: https://github.com/google/GNM/blob/main/LICENSE. Fetched by you.
- Blender: Blender Foundation, GNU GPL. Installed by you.
- MPFB and MakeHuman's base mesh: installed by you as a Blender extension. The base mesh is CC0.
- Meshy: a paid service under its own terms. Models you generate there are covered by your Meshy plan.
