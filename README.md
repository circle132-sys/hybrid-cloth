# Hybrid Cloth (beta)

A Blender extension that cleans up clothing on animated characters. It finds the
skirt or coat, finds the frames where the body pokes through it, and simulates
those frames with either Blender's built-in Cloth or
[ZOZO's Contact Solver](https://github.com/st-tech/ppf-contact-solver).

[日本語](README.ja.md) · Version 0.1.0 · GPL-3.0-or-later

> Unofficial project. Not affiliated with ZOZO, Inc., st-tech or the Blender
> Foundation. The ZOZO solver is optional and is **not** included.

![Demo scene, original motion above, result below](docs/before-after.png)

*Demo scene from `tests/scene.py`: original motion above, result below.*

## What it is for

Characters that come with a finished dance or walk cycle often have skirts moved
only by a few bones, so the legs go straight through. Simulating the whole clip
by hand means choosing the cloth faces, preparing a collision body, picking
settings and trying again when a pose traps the cloth. Hybrid Cloth automates
that:

1. finds the clothing and the body on the character;
2. guesses a fabric preset, which you can change;
3. marks the frame ranges that need simulation and leaves the rest alone;
4. tries both solvers on them and keeps the better result. Usually one solver wins for the whole
   clip; the two are only mixed when that is measurably better;
5. in *Fast* mode, starts with Blender Cloth and calls ZOZO only for the ranges it left unclean;
6. compares the result with the original motion;
7. stores the result as a PC2 point cache, or holds it back if it is no better.

Your original mesh, weights and animation are not edited.

## How it relates to the official ZOZO add-on

ZOZO's project has its own Blender add-on. It connects Blender to the solver, has
material presets, and gives you direct control over objects, pins and solver
parameters. If you want to set up a scene yourself or use the solver's full range
of features, use that one.

Hybrid Cloth has a narrower purpose: clothing on an already animated character,
with little setup. It adds the automatic selection, the choice between two
solvers, the fallback and the final check. You do not need the official add-on to
use it.

## Install

Requires Blender 5.0 or newer.

1. Download the `hybrid_cloth-*.zip` file from the [releases page](https://github.com/circle132-sys/hybrid-cloth/releases).
   Do not unpack it.
2. In Blender open *Edit > Preferences > Get Extensions*, open the menu at the top
   right and choose *Install from Disk*.
3. In the 3D View press `N` and open the *Hybrid Cloth* tab.

That is enough to use Blender Cloth.

**Optional, for the ZOZO solver:** download a release from the
[ZOZO's Contact Solver page](https://github.com/st-tech/ppf-contact-solver),
unpack it, then set *ZOZO Solver Folder* under *Advanced* (or in the add-on
preferences) and press *Test Solver*. The test lists the devices it can use.
Check the solver's page for its hardware requirements.

## Use

1. Select the character (mesh or armature) and press **Detect Clothing**. The best
   match is ticked.
2. Check the **fabric**: Default, Silk, Chiffon, Cotton, Denim, Leather, Rubber or Wool coat.
   Two optional choices sit below it: *Layering* (Soft, Standard, Thick Layers) sets how
   much body folds and stacked layers have, and *Real Thickness* adds a Solidify modifier
   with the fabric's thickness.
3. Press **Start**.

Progress is shown in the panel and **Cancel** stops it. Blender stays responsive
while the solvers work, but freezes for a while when the animation is read. When
it is done the panel shows the check result and which solver was used for which
frames. **Remove Result** brings the original motion back.

If detection misses the garment, select its faces in Edit Mode and press *Use
Selected Faces* under *Advanced*. The same section has the solver choice, frame
range, quality, an extra collision body and a pin group.

Save the .blend first: caches go in a `hybrid_cloth_cache` folder next to it.

### Try it without a character

`tests/scene.py` makes a capsule figure in a skirt, 120 frames long:

```
blender -b --factory-startup -P tests/scene.py -- --save demo.blend
```

### Command line

```
blender -b file.blend -P hybrid_cloth/cli.py -- --object Character \
    --start 1 --end 120 --material auto --backend auto \
    --solver /path/to/solver --out result.blend
```

`--backend` is `auto`, `blender` or `zozo`. `--layering` is `soft`, `standard` or
`layered`, and `--solidify` adds real thickness. `--out` is a .blend to save, or a
folder if you only want the caches. Exit codes: 0 applied, 1 failed, 2 wrong
arguments or nothing found, 3 held back by the quality check, 4 ZOZO requested
but not usable. Run with `--help` for the rest.

## Limits

- This is a beta. Keep a copy of your file.
- It is meant for skirts, coats and similar pieces. Tight clothing, hair, knots
  and tearing are out of scope.
- If the body itself crushes the cloth, for example a hand pressed into a skirt,
  some clipping can remain.
- Dense clothing is simulated on a simplified mesh and transferred back, so small
  wrinkles depend on the original mesh.
- Changing the animation or the mesh afterwards means running it again.
- The check compares numbers, not looks. Watch the result before you render.

## Test status

The test data below was produced by running the tests with Claude Code.

Only tested with **Blender 5.3 on Windows**. 5.0 to 5.2, Linux and macOS should
work with Blender Cloth but have not been tried.

Demo scene, 120 frames:

| Solver | Time | Problem score before | Problem score after |
| --- | --- | --- | --- |
| Automatic | 28.6 s | 45.0 | 0.0 |
| Blender Cloth only | 6.8 s | 45.0 | 0.0 |
| ZOZO only | 21.7 s | 45.0 | 0.15 |

Private MMD dance characters, 150 frames each, Automatic. The problem score is the mean number of
crossing triangle pairs per frame (cloth against body plus cloth against itself):

| Garment | Before | After | Note |
| --- | --- | --- | --- |
| Long coat | 19.6 | 0.01 | ZOZO was kept |
| Pleated skirt | 284 | 7.5 | Blender Cloth was kept |
| Long split skirt, generated mesh | 172 | 29.6 | some clipping remains at the hip |
| Layered skirt | 0.5 | 0.5 | already clean, left alone |

Test machine: Ryzen 9 5900X, 64 GB RAM, GeForce RTX 5060 Ti 16 GB. Each clip was run once with other
work on the machine. More comparisons: [docs/blender-vs-zozo.md](docs/blender-vs-zozo.md).

## Development

```
blender -b --factory-startup --python-exit-code 1 -P tests/test_addon.py
python build.py --blender /path/to/blender
```

## License and credits

Hybrid Cloth is licensed under [GPL-3.0-or-later](LICENSE), by 隔壁小王.

ZOZO's Contact Solver is a separate project by st-tech under the Apache License
2.0. It is started as a separate program and nothing from it is distributed here;
see [NOTICE](NOTICE).

This project was developed with the assistance of AI (Claude).

## Support

If this project saved you time, consider buying me a coffee. It helps me fix bugs, keep up with new versions, and build more tools.

[![Support me on Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20me-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/circlekxfi)
