# Character face pipeline

Turns a 3D head into a character with the 52 ARKit face shapes (blink, jaw, smile, the mouth shapes speech needs), and can
join that head to a body to give one rigged character file (`.glb`) that walks and talks in Familiar.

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

## Clothes and hair

A set body (`make_body.py`) can be dressed. Garments are MakeHuman's kind: a `.mhclo` file with its `.obj`, `.mhmat` and
pictures beside it. Each garment vertex is stored as a place on MakeHuman's base mesh, so one garment file fits every
set body, whatever its sex, build or height.

**Wearing garments.** Add `--clothes` to `make_body.py`, listing the outermost garment first:

```
BLENDER -b --factory-startup --python scripts/make_body.py -- <abs>/work/<name>/body_rig.blend <abs>/work/<name>/joints.json --gender female --build slender --height 1.62 --skin 0.86,0.76,0.75 --clothes <abs>/clothes/jacket/jacket.mhclo <abs>/clothes/pants/pants.mhclo@0.2,0.2,0.25
```

`@r,g,b` after a garment dyes it that colour and keeps its weave and shading. A garment moves with the weights of the
skin under it; hair and hats move with the head alone. Skin a garment covers is left out, so none shows through, and
the painted bodysuit is not added. Then join the head as in Route B step 3. In the finished file each garment is a mesh
named `Clothes_<name>`, which is what Route C's `--wear` looks for.

Where garments come from:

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

Hair is fitted the same way, as a garment on the head. A hairstyle made of a scalp cap and cards of hair is two
garments (use `--material` to take each from the one object, and name the cap `<name>_scalp`). After the head is joined,
run `reseat_hair.py` (Route C, step 4): the hair was fitted to the set body's own head, not to the character's.

What has not worked well: garments much bulkier than the body lose their volume unless `--ease` is raised, and thin
openings (cuffs, hems, collars) can flare where the garment's bones meet. Garments keep the terms they came with: a
licensed download stays licensed after fitting, and the fitted files should not be shared unless its terms allow it.

## Route C: the whole character on GNM Body (newer, less tried)

Result: the same kind of file as Route B, `out/<name>/gnmbody/<name>.glb`, but the body, head and hands are one mesh:
Google's GNM Body, fitted to the character. There is no join at the neck to hide, and the neck bends more smoothly when
the head turns. The face, the 52 shapes, the rig's 52 bone names and the clips are the same as in Route B, so Familiar
treats both alike.

GNM Body came out as a preview on 2026-12-21, in the same repository as GNM Head. One model covers body shape, face
shape, hands and expressions, and its head has the same layout as GNM Head, vertex for vertex. Google is still
changing it, which is the reason to keep this route beside Route B: when the body model improves, characters built
this way improve with a re-run. Route B stays the tried one. This route has been run on one character.

It starts from a finished Route A head and a Route B set body (`make_body.py`), and uses them as targets. So do Route A,
then make the bare body:

```
BLENDER -b --factory-startup --python scripts/make_body.py -- <abs>/work/<name>/bare_rig.blend <abs>/work/<name>/bare_joints.json --gender female --build slender --height 1.62 --skin 0.86,0.76,0.75
```

**Set up (once).** The body model is in a newer version of GNM than the one Route A is pinned to. Keep both: fetch the
newer one beside the first, and point Python at it only for this route's steps.

```
git clone https://github.com/google/GNM.git GNM_body
git -C GNM_body checkout 69a73d4e70c0daacdb2af9e71cc8e52260868781
uv pip install --python .venv/Scripts/python.exe jax optax
```

In the steps below, `PYB` means `PY` run with the environment variable `PYTHONPATH=GNM_body` (Git Bash:
`PYTHONPATH=GNM_body PY ...`; PowerShell: `$env:PYTHONPATH = "GNM_body"` first, and clear it afterwards). The body
model's weights (about 130 MB with the head's) download by themselves into `.cache/gnm` in your home folder the first
time. Google's repository does not state a licence for those weights separately from its Apache 2.0 code: read its
terms before you publish a character built on them.

**1. Targets.** The body as arrays, the finished head as arrays, and the list that says which body-model vertex each
head vertex is.

```
BLENDER -b --factory-startup --python scripts/gnm_body_targets.py -- <abs>/work/<name>/bare_rig.blend <abs>/out/<name>/gnmbody/mh_body.npz
BLENDER -b --factory-startup --python scripts/assemble_character.py -- <abs>/work/<name>/bare_rig.blend <abs>/out/<name>/warp/warped_clean.npz <abs>/out/<name>/tex <abs>/work/<name>/bare_joints.json <abs>/out/<name>/gnmbody/ref.glb --dump <abs>/out/<name>/gnmbody/head_dump.npz
PYB scripts/gnm_head_map.py out/<name>/gnmbody/head_to_body.npy
```

Give `assemble_character.py` the same teeth options as you would in Route B: the head it saves with `--dump` is the
finished one (teeth, lips at rest, mouth lining, eye turns), and this route uses it as it is. `gnm_head_map.py` should
print `quads exact 17662 17662`. Its result is the same for every character; make it once and keep it.

**2. Fit.**

```
PYB scripts/fit_gnm_body.py out/<name>/warp/warped_clean.npz out/<name>/tex/uv.npz out/<name>/gnmbody/mh_body.npz out/<name>/gnmbody/mh_body.npz.bones.json work/<name>/bare_joints.json out/<name>/gnmbody/head_to_body.npy out/<name>/gnmbody
```

The head is fitted vertex to vertex, the body by nearest points on the set body's surface, started from the two rigs'
joints, with the knuckles as targets so the wrists do not twist. It writes `fit.npz`, `fit_report.json` and three
`.obj` files to look at. In the report, on our character: head error 2.2 mm median, body to target 1.5 mm median,
height within 1 mm of the one asked for. The identity figures (`rms`, in units of the model's own spread) were near 1;
figures of 2 or more mean the model was pushed to a shape it does not hold well.

**3. Build.**

```
PYB scripts/gnm_body_prepare.py out/<name>/gnmbody/fit.npz out/<name>/gnmbody/head_dump.npz out/<name>/gnmbody
BLENDER -b --factory-startup --python scripts/gnm_body_character.py -- <abs>/work/<name>/bare_rig.blend <abs>/out/<name>/gnmbody/char.npz <abs>/out/<name>/gnmbody/skin_body.png <abs>/out/<name>/gnmbody/<name>.glb [--wear <abs>/<a Route B character>.glb]
PY scripts/fix_morph_normals.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/<name>.glb
```

`gnm_body_prepare.py` puts the finished head exactly where the fit has it, eases the move out over a band of the neck,
paints the face's colour into the body's own skin picture (one tone below the neck, taken from the head), and names the
weights for the rig's bones. `gnm_body_character.py` keeps the set body's skeleton and moves each bone, without
turning it, to the fitted model's joint, so clips made for that skeleton still apply (on our character the bones moved
13 mm at the median).

`--wear` dresses the character in the clothes and hair of a character already built by Route B on the same set body:
every mesh in it named `Clothes_...`. They keep their own weights and materials. Body faces under them are removed, and
cloth the new body stands through is moved clear. Without `--wear` the body is bare skin.

**4. GATE: stills, as in Route B step 4.** Compare with the Route B character if there is one, at rest and posed.
Look at the neck, the wrists and wherever cloth ends.

If the character wears a hairstyle that came with a scalp cap (a mesh whose name ends in `_scalp`), seat it on this
head: the fitted head sits a little lower than Route B's, and the hair does not follow by itself.

```
PY scripts/reseat_hair.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/<name>.glb
PY scripts/smooth_garment_weights.py out/<name>/gnmbody/<name>.glb out/<name>/gnmbody/<name>.glb
```

The first also brings the hairline down the forehead (`--forward <degrees>`, default 8, about 2 mm a degree), and works on a
Route B character as well.

The second is for the clothes. A garment vertex moves with the skin it lies on, so under an arm two vertices a few
millimetres apart can follow different bones (one the arm, one the ribs), and the cloth between them pulls out into a
spike when the arm lifts. `smooth_garment_weights.py` evens the weights out around such places and leaves the rest of
the garment exactly as it was. It works on a Route B character as well. Check it with the arms raised.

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
- Route C: the body below the neck is one flat skin tone; the fingers rest in the body model's own pose; clothes taken
  with `--wear` keep the weights made for the set body, so cloth near cuffs, collar and hem may cut into the body in
  strong poses; the preview model has no shapes that correct a bent elbow or hip, and a crease shows at the hip when the leg lifts.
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
| `make_body.py` | Blender | Builds a rigged set body (sex, build, age, height) from MakeHuman's base mesh, bare or dressed |
| `fit_clothes.py` | Blender | Fits a garment or hairstyle made for another figure to the set body, as MakeHuman garment files |
| `graft_hands.py` | Blender | Replaces mitten hands with modelled ones that have fingers and finger bones |
| `assemble_character.py` | Blender | Joins head and body into one character |
| `fix_morph_normals.py` | Python | Repairs shading data after the join |
| `gnm_body_targets.py` | Blender | Route C: saves a set body and its bones as arrays |
| `gnm_head_map.py` | Python | Route C: which GNM Body vertex each GNM Head vertex is |
| `fit_gnm_body.py` | Python | Route C: fits GNM Body to the head and the set body |
| `gnm_body_prepare.py` | Python | Route C: finished head, skin picture, shapes and weights for the fitted model |
| `gnm_body_character.py` | Blender | Route C: builds the one-mesh character on the set body's rig, and dresses it |
| `reseat_hair.py` | Python | Seats a hairstyle with a scalp cap on the finished head and lowers the hairline |
| `smooth_garment_weights.py` | Python | Evens out a garment's bone weights where neighbouring vertices follow different bones (under the arms, between the legs), so the cloth does not pull into spikes when a limb lifts |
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
