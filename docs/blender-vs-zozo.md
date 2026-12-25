# Blender Cloth compared with ZOZO's Contact Solver

Both solvers got the same job: same cloth, body, pins and motion, 150 frames at 30 fps.

**Short version.** Blender Cloth is enough for a single layer or well separated layers on a body that
does not squeeze the cloth, including fast turns. It also keeps layered garments out of the body, but
their layers cross each other more. It fails when the cloth is squeezed between body parts, as in a
deep squat. The contact solver is the right tool there.

## Setup

* Blender 5.3.1, 3 CPU threads, `blender_backend.solve` with quality 8, the `default` material and
  automatic refinement.
* ZOZO's Contact Solver, CUDA backend on a GeForce RTX 5060 Ti, 1/60 s steps, self contact on, arms
  pulled softly. It was driven by a script that predates this add-on, not by `zozo_backend.py`. Its
  results describe those settings, not the limit of the solver.
* The two materials are similar, not identical.
* Generated clips come from `tests/cloth_scenes.py`; `x0.4`, `x0.7` and `x2` are its `strength`.
  A skirt has 1,920 triangles and 29 mm edges; `layers` has two skirts 12 mm apart.
* The three real garments (1,600 to 3,200 triangles) are private and not included.
* Other work was running on the machine, so times are only good to about 30 %.

Columns: **body** = mean crossing cloth/body triangle pairs per frame, worst frame in brackets.
**self** = mean cloth/cloth crossings. **shake** = mean length of the fourth difference of the free
vertices in mm, which reacts to jitter more than to the movement. **stretch** = worst frame's 99th
percentile of edge length over rest length. **time** in seconds.

## Results

| Clip | Original body / self | Blender body | self | shake | stretch | time | ZOZO body | self | shake | stretch | time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| slow sway | 7 / 0 | 0 (0) | 0 | 0.85 | 1.02 | 7 | 0 (0) | 0 | 0.03 | 1.01 | 26 |
| fast turns and kicks | 19 / 0 | 0 (0) | 0 | 24 | 1.22 | 7 | **8.4 (256)** | 0 | 9.1 | 1.09 | 24 |
| two layers | 9 / 0 | 0 (0) | 0 | 4.3 | 1.02 | 14 | 0 (0) | 0 | 1.1 | 1.01 | 33 |
| two layers x2 | 133 / 0 | 0 (0) | 0 | 17 | 1.09 | 14 | 2.2 (29) | 0 | 17 | 1.12 | 46 |
| squat x0.4 | 113 / 0 | 0 (0) | 0 | 2.2 | 1.05 | 7 | 0 (0) | 0 | 1.2 | 1.05 | 29 |
| squat x0.7 | 134 / 0 | 0 (0) | **17** | 7.0 | 1.12 | 22 | 0 (0) | 0 | 2.8 | 1.18 | 27 |
| deep squat | 160 / 0 | **failed** 104 of 150 frames | - | - | - | 28 | 0.1 (2) | 0 | 5.1 | 1.44 | 41 |
| turns x2 (unrealistic) | 18 / 0 | **failed** 60 of 150 frames | - | - | - | 61 | **73 (1003)** | 17 | 39 | 1.12 | 218 |
| real skirt, several layers | 41 / 184 | 0 (0) | **250** | 24 | 1.17 | 61 | 12 (79) | 160 | 17 | 1.39 | 61 |
| real coat | 90 / 89 | 0 (0) | 48 | 13 | 1.24 | 22 | 1.5 (44) | 22 | 13 | 1.07 | 53 |
| real skirt, double shell 0.5 mm apart | 0 / 0 | 0 (0) | **37** | 18 | 1.13 | 75 | 0 (0) | 0 | 7.3 | 1.08 | 41 |

Failed frames keep the original motion and are listed in `failed_ranges`.

Load: Blender used 2 to 3 CPU cores and no GPU. ZOZO used 0.7 to 0.8 of a core; the average GPU load
was 10 to 20 % (36 % for turns x2), including about 14 % from the idle desktop. Total video memory
stayed below 2.5 GB, of which the desktop held about 1.8 GB.

## Reading the table

* **Blender is good enough** for sways, turns, kicks, a half squat and separate layers. It was also
  2 to 4 times faster on these clips.
* **Blender is not good enough** for squeezed cloth, and for touching layers that must not cross.
* **ZOZO is steadier.** On calm motion Blender always shook more.
* ZOZO's body crossings on the real garments are partly by design: that script lets the arms give way.
* The deep squat first looked acceptable because an earlier version reported it as solved with 64
  crossings per frame. Results that stretch too far are now reported as failed.

## What each collision setting does

One change at a time, quality fixed at 8, collision quality 2, bending 5, no refinement. Each cell is
**body / self / shake / time**.

| Setting | two layers x2 | squat x0.7 | real coat | real layered skirt | Used? |
|---|---|---|---|---|---|
| base | 5.3 / 0.9 / 15 / 15 | 2.2 / 15 / 5.1 / 8 | 0 / 328 / 12 / 16 | 122 / 365 / 18 / 13 | |
| self distance 5 mm | 62 / 0.4 / 16 / 14 | 9 / 15 / 4.5 / 7 | 168 / 1482 / 18 / 32 | 115 / 620 / 18 / 15 | only below the layer spacing |
| quality steps 10 | 2.9 / 0.1 / 16 / 15 | 0 / 48 / 4.8 / 9 | 0 / 149 / 13 / 22 | 49 / 327 / 20 / 15 | refinement |
| quality steps 15 | 0 / 0 / 19 / 22 | 0 / 17 / 5.7 / 12 | 0 / 122 / 15 / 27 | 27 / 319 / 21 / 20 | refinement |
| collision quality 5 | 0 / 3.5 / 15 / 15 | 1.4 / 18 / 4.7 / 9 | 0 / 47 / 12 / 24 | 0 / 293 / 17 / 18 | **yes, new default** |
| collision quality 8 | 0 / 0 / 15 / 18 | 0 / 18 / 4.6 / 11 | 0 / 46 / 12 / 30 | 0 / 292 / 17 / 24 | at high quality |
| bending 15 | 8.8 / 0 / 16 / 13 | 1.5 / 13 / 5.3 / 7 | 0 / 507 / 12 / 17 | 116 / 342 / 19 / 14 | look only, no collision gain |
| bending 25 | 10 / 0.1 / 16 / 14 | 0 / 27 / 6.1 / 7 | 0 / 250 / 14 / 15 | 67 / 278 / 20 / 14 | look only, no clear gain |
| cloth split once | 64 / 100 / 12 / 53 | 6.2 / 16 / 3.3 / 25 | 35 / 1294 / 9 / 76 | 129 / 467 / 13 / 64 | **no** |

* Collision quality is the cheapest improvement. Going from 5 to 8 adds little.
* Splitting the cloth took 3 to 5 times longer and did not reduce crossings. It also makes Blender's
  cloth limper, because its stiffness depends on edge length. It was removed from the backend.
* In these runs vertices whose layer spacing was below the self distance were left out of self
  collision. That is why 10 and 15 mm are not in the table: they switched self collision off almost
  completely (686 to 2,549 self crossings).

### Self distance has to stay below the layer spacing

Two skirts 12 mm apart, calm motion, all limits removed:

| Self distance | body | self | worst stretch |
|---|---|---|---|
| 5 mm | 0 | 0 | 1.02 |
| 10 mm | 11.5 | 0 | 1.34 |
| 15 mm | **674** | 59 | **2.43** |

The backend measures the spacing on the rest shape and always stays below it, even if a larger
distance is requested.

### Layering: "layered" against "standard"

"layered" uses at least 12 quality steps, collision quality 7 or more, stiffer bending from the material and a self
distance of 5 to 15 mm, limited as above. Each cell is **body / self / shake / time**.

| Clip | standard | layered |
|---|---|---|
| slow sway | 0 / 0 / 0.85 / 7 | 0 / 0 / 0.87 / 12 |
| two layers | 0 / 0 / 4.3 / 14 | 0 / 0 / 4.9 / 26 |
| two layers x2 | 0 / 0 / 17 / 14 | 0 / 0 / 23 / 31 |
| squat x0.7 | 0 / 17 / 7.0 / 22 | 0 / **0** / 7.7 / 13 |
| real coat | 0 / 48 / 13 / 22 | 0 / **23** / 17 / 35 |
| real layered skirt | 0 / 250 / 24 / 61 | 0 / **191** / 24 / 32 |

A first version allowed a wider distance on garments whose layers already touch. That made them worse
(skirt 416, coat 70 self crossings), so such garments keep the standard distance. Whether "layered"
*looks* thicker was not judged here.

## Findings about Blender Cloth

* It ignores the scene frame rate. Free fall is `0.001 * g * time_scale**2` per frame, which gives
  0.625 g at 25 fps with the default time scale. The backend sets `sqrt(1000) / fps`.
* Rounding sometimes adds a sub-step: 10 steps at 30 fps really took 11 and fell 21 % faster. The
  backend moves the time scale by a tiny amount to avoid it.
* Layers that already touch or cross at rest must be left out of self collision, otherwise they push
  each other through the body (real skirt: 266 body crossings, 0 after the change and refinement).

## Limits of this comparison

* One run per clip, one material, one machine, 11 clips.
* Solving only part of a clip gives folds that differ by about 25 to 60 mm on average from a full
  solve (measured on the coat), so the seam has to be faded.
* `preview` shows the overall movement only. It has no self collision.
* Crossings are counted on every second frame. A crossing that is not visible still counts.
