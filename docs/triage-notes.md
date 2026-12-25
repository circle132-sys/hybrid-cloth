# Triage notes: when is Blender Cloth enough?

> Development notes behind the 0.1.0 selection rule. "Current rules" below means an earlier draft;
> the released add-on tries both solvers and keeps the better result.

For `hybrid.py`. Measured on 11 clips of 150 frames at 30 fps: eight generated ones
(`tests/cloth_scenes.py`) and three garments extracted from real characters. Every clip was solved
completely by both backends, then compared in windows of 15 frames with the statistics `triage`
computes. Numbers are in `blender-vs-zozo.md`. This is a small sample: treat the limits as
starting points.

## What the data says about the current rules

| Rule in `Thresholds` | Measured | Suggestion |
|---|---|---|
| `blender_body_hits = 25` | Blender cleaned clips whose original had 120 to 254 crossings per frame (half squat, high kicks, coat) | Do not use body hits to rule Blender out |
| `blender_depth = 0.02` | Blender cleaned original depths of 0.038 to 0.049 | Do not use depth either |
| `blender_speed = 2.5` sends fast frames to ZOZO | Wrong way round for the ZOZO settings tested: at 3 to 5 m/s Blender had 0 crossings, ZOZO a mean of 70 in the worst window | Fast *and* loose cloth goes to Blender first. At 6 m/s and more both fail |
| `jam_pinch` sends squeezed frames to Blender | Wrong way round: in the deep squat Blender fails (104 of 150 frames), ZOZO keeps 0 to 0.4 crossings | Squeezed frames go to ZOZO first, Blender is the fallback when ZOZO reports them as failed |
| `pinch` as a detector | At most 0.004 in the deep squat, where Blender fails | It does not detect the problem. Do not rely on it |
| `blender_self_hits = 6` | Agrees: layered garments keep far more self crossings with Blender | Keep |

No statistic of the *original* motion separated the squeezed clips. Half squat (Blender clean) and
deep squat (Blender fails) have the same hits (243 and 256), depth (0.038 and 0.050) and share of
cloth deeper than 2 cm (0.04 and 0.05). Rays cast between body parts did not separate them either.

## Recommended rule

Try and check, instead of predicting:

1. `keep` frames as now.
2. Garment test, once per job, on the rest pose. `blender_backend.rest_layers(rest, faces, 0.008)`
   returns `(distance, crossing)`. Send the whole garment to ZOZO when
   `crossing.mean() > 0.05` or `(distance < 0.002).mean() > 0.2`: layers that cross or nearly
   coincide. This catches both real skirts (0.10 crossing; 0.41 below 2 mm) and not the coat (0.03;
   0.04), which Blender handled. Each limit rests on a single garment.
3. Everything else goes to Blender first. It needs no GPU and took 7 to 14 seconds per 150 frames
   when the first pass was clean.
4. Read `weak_ranges` from the result of `blender_backend.solve`: solved frames that still have
   more than 2 body crossings, or more than 6 self crossings beyond the original. Send
   `failed_ranges + weak_ranges` to ZOZO, widened by the usual fade.
5. Where ZOZO fails, or `judge` finds more crossings than the Blender piece had, use the Blender
   piece. That covers fast turns.

If a plan must be made before anything is solved, use this order:

    not trouble                                   -> keep
    layered garment (step 2)                      -> zozo
    everything else                               -> blender, then escalate weak_ranges

## Notes for merge and judge

* `done_ranges` means "finite, not over-stretched", not "clean". Look at
  `weak_ranges` for solved frames with crossings left.
* Blender's stretch limit is 1.6 or 1.1 times the stretch of the original frame, whichever is larger.
* Blender output shakes more. Fourth differences are 1.8 to 4 times ZOZO's on moderate motion, so
  let ZOZO win where both are clean and time does not matter.
* `failed_ranges` can be long: after a failure the backend looks for the next calm frame to restart.
* The layering key `layered` lowers self crossings (coat 48 to 23, half squat 17 to 0). It does not
  change which clips fail, as far as tested; the deep squat was not run with it.
* The probe values above came from an earlier run with collision quality 2. The final defaults
  differ, and the conclusions were checked again against the final per-clip results only.
