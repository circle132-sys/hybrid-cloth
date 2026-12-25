# Material presets

`hybrid_cloth/materials.py` holds one set of values per fabric for each solver. The two
solvers use different units, so the values cannot be copied from one to the other. They were
matched by measurement: same small scenes, same triangles, same frame rate.

## How it was measured

`tests/calibrate_materials.py` runs three tests per fabric. Triangles have 2.5 cm edges, the
frame rate is 30, there are 90 frames, Blender runs at quality 8 and ZOZO at 60 steps per second.

| Test | Scene | What it tells |
|---|---|---|
| cantilever | 30 cm strip clamped at one edge | bending: how far the tip stays out (`reach`) |
| drape | round sheet, 32.5 cm radius, on a 12 cm ball | fold shape: `rim_drop` and `shadow` (covered area seen from above, 1 = flat) |
| swing | 40 x 50 cm sheet, clamp moved 25 cm and stopped | damping: movement left after 1.5 s (`tail`), and `stretch` below the clamp |

Reach and shadow are ratios, rim drop and tail are metres. B is Blender, Z is ZOZO.

| Fabric | reach B / Z | rim drop B / Z | shadow B / Z | tail B / Z | stretch B / Z |
|---|---|---|---|---|---|
| default | 0.035 / 0.035 | 0.220 / 0.224 | 0.35 / 0.44 | 0.15 / 0.25 | 0.6 % / 0.6 % |
| silk | 0.003 / 0.002 | 0.232 / 0.240 | 0.27 / 0.26 | 0.07 / 0.08 | 0.5 % / 0.5 % |
| cotton | 0.022 / 0.021 | 0.218 / 0.226 | 0.38 / 0.39 | 0.15 / 0.15 | 0.3 % / 0.3 % |
| denim | 0.114 / 0.105 | 0.190 / 0.187 | 0.57 / 0.54 | 0.31 / 0.26 | 0.4 % / 0.4 % |
| leather | 0.166 / 0.148 | 0.165 / 0.169 | 0.65 / 0.64 | 0.20 / 0.25 | 0.2 % / 0.1 % |
| rubber | 0.040 / 0.025 | 0.242 / 0.252 | 0.32 / 0.31 | 0.40 / 0.28 | 3.2 % / 3.1 % |
| wool_coat | 0.062 / 0.047 | 0.203 / 0.209 | 0.47 / 0.53 | 0.22 / 0.24 | 0.3 % / 0.3 % |
| chiffon | 0.001 / 0.002 | 0.230 / 0.230 | 0.26 / 0.31 | 0.01 / 0.08 | 0.3 % / 0.3 % |

Rim drop agrees within 1 cm for every fabric. Shadow depends on how many folds happen to
form, so single values scatter. The ZOZO numbers come from its CPU build; a CUDA run of the
same scene gave the same drape and stretch to within 0.012.

## Where the values come from

**Blender.** The starting point is the set of cloth presets shipped with Blender 5.3. Silk,
cotton, denim, leather and rubber keep their mass, stretch stiffness and damping. Bending was
raised for all but leather, because at this mesh size built-in silk, cotton, denim and rubber
hang almost alike:

| Fabric | built-in bending | here |
|---|---|---|
| silk | 0.05 | 0.15 |
| cotton | 0.5 | 8 |
| denim | 10 | 200 |
| rubber | 25 | 60 |
| leather | 150 | 150 |

Wool coat and chiffon have no built-in preset; their Blender values were chosen here. The
Blender side of `default` was fitted to its ZOZO side, which had already proven itself on
real garments and is unchanged.

**ZOZO.** Its stiffness is normalised by density, and the sweeps gave simple relations that
served as first guesses:

* `bend` is close to `bending_stiffness / mass` (0.75 to 1.2 times it in the final values;
  chiffon is 5 times it, where both are too small to matter).
* stretch in the swing test is about `9 / young-mod` (in one: 0.03 at 300, 0.006 at 1500).
* `deformation-damping` is the only per-object setting tried that calms the swing.

`density` hardly changes the motion on its own, so it is set to a plausible weight.
Friction values are plausible choices, not measurements. `strain-limit` is left out because
it had made the solver fail before and nothing here needed it.

## Layering

`resolve(key, layering)` returns a copy of the preset with other thickness and bending.
Bending is multiplied by the same factor on both sides.

| | thickness | bending |
|---|---|---|
| soft | x 0.6 | x 0.4 |
| standard | x 1 | x 1 |
| layered | x 1.5, at most 5 mm | x 2.5 |
| layered, leather | x 1.5 | x 1.6 |
| layered, silk and chiffon | x 1.25 | x 2, which is still limp |

Standard thickness in mm: chiffon 0.8, silk 1, default, cotton and rubber 2, denim 2.5,
leather 3, wool coat 4. That is a finished garment with lining and hems, and a choice, not a
measurement.

This was tested with a small sheet lying on a larger one over the ball
(`HC_TEST=layers`), with the thickness used as the cloth to cloth distance:

| Fabric | layering | rim drop B / Z | shadow of the lower sheet B / Z | crossings B / Z |
|---|---|---|---|---|
| cotton | soft | 0.227 / 0.229 | 0.29 / 0.35 | 0 / 0 |
| cotton | standard | 0.220 / 0.221 | 0.34 / 0.43 | 0 / 0 |
| cotton | layered | 0.210 / 0.207 | 0.41 / 0.53 | 0 / 0 |
| denim | soft | 0.210 / 0.207 | 0.41 / 0.55 | 0 / 0 |
| denim | standard | 0.190 / 0.186 | 0.48 / 0.55 | 0 / 0 |
| denim | layered | 0.178 / 0.168 | 0.61 / 0.67 | 0 / 0 |
| leather | soft | 0.194 / 0.188 | 0.47 / 0.57 | 0 / 0 |
| leather | standard | 0.167 / 0.168 | 0.58 / 0.65 | 0 / 0 |
| leather | layered | 0.146 / 0.155 | 0.59 / 0.72 | 0 / 0 |
| wool_coat | soft | 0.220 / 0.217 | 0.34 / 0.45 | 0 / 0 |
| wool_coat | standard | 0.204 / 0.205 | 0.46 / 0.54 | 0 / 0 |
| wool_coat | layered | 0.188 / 0.186 | 0.52 / 0.53 | 0 / 0 |
| silk | soft | 0.233 / 0.235 | 0.26 / 0.30 | 2 / 0 |
| silk | standard | 0.232 / 0.236 | 0.29 / 0.28 | 15 / 0 |
| silk | layered | 0.233 / 0.236 | 0.27 / 0.28 | 0 / 0 |
| chiffon | soft | 0.231 / 0.235 | 0.28 / 0.30 | 0 / 0 |
| chiffon | standard | 0.230 / 0.233 | 0.28 / 0.30 | 2 / 0 |
| chiffon | layered | 0.231 / 0.230 | 0.27 / 0.33 | 14 / 0 |

Rim drop falls steadily from soft to layered for cotton, denim, leather and wool coat, so the
sheets stand further out; silk and chiffon stay within 5 mm. The spread by itself is noisier
because the number of folds changes.

The thickness itself changed nothing that could be measured here: repeating the test with a
0.5 mm distance (`HC_THIN=1`) gave the same rim drop within 5 mm and no fewer crossings. The
visible difference comes from bending. In Blender the two sheets of silk or chiffon
sometimes cross in a few places, at any layering (its smallest self collision distance is 1 mm); ZOZO never did.

## Limits

* **Mesh size matters in Blender.** Its mass is per vertex and its bending per edge. With
  edges half as long, leather fell from a shadow of 0.65 to 0.34 and looked like cotton.
  Dividing the mass by four brought it back to 0.49 only. ZOZO hardly changed (0.64 to 0.63).
  The match above holds for edges near 2.5 cm; on finer proxies the Blender part is softer.
* **Blender Cloth ignores the scene frame rate.** One frame is about 1/31.6 s at 24, 30 and
  60 fps alike. The numbers here need `time_scale = sqrt(1000) / fps`.
* Chiffon and silk hang alike; they differ in movement, and mostly in Blender, where chiffon
  gets more air drag. The solver has no per-object air drag.
* `default`, denim and rubber keep swinging by different amounts in the two solvers.
* Only these synthetic scenes were measured, not real fabric and not whole garments.

## Guessing the fabric from names

`guess(names)` reads material and texture names in Chinese, Japanese and English.

1. Folders and file extensions are ignored.
2. A fabric word beats a garment word: "leather coat" is leather, a plain "coat" is wool coat.
3. Within one name the first fabric word counts. Each name has one vote; on a tie the
   earliest name wins.
4. Skirt, cape and dress say nothing about the fabric. If nothing is recognised the answer
   is `default`.

Look-alikes such as skin, clearcoat, petticoat or the Chinese word for "revolution", which
contains the character for leather, are excluded and covered by `tests/test_materials.py`.
