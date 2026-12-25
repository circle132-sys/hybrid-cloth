# SPDX-License-Identifier: GPL-3.0-or-later
"""Triage, merge and judge on generated data.

    blender -b --factory-startup --python-exit-code 1 -P tests/test_hybrid.py
"""

import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybrid_cloth import collide, hybrid  # noqa: E402

FPS = 30
LEG = 0.06          # radius of the leg


def tube(radii, heights, segments, center=(0.0, 0.0)):
    """Open tube with outward triangles."""
    angle = 2 * np.pi * np.arange(segments) / segments
    verts = np.array([[center[0] + r * np.cos(a), center[1] + r * np.sin(a), z]
                      for r, z in zip(radii, heights) for a in angle])
    faces = []
    for row in range(len(radii) - 1):
        for s in range(segments):
            n = (s + 1) % segments
            a, b = row * segments, (row + 1) * segments
            faces += [(a + s, a + n, b + n), (a + s, b + n, b + s)]
    return verts, np.array(faces, np.int32)


def make_job(frames=300, trouble=((100, 160),), depth=0.03, rows=10, segments=32):
    """A swaying skirt; during ``trouble`` a leg pushes ``depth`` through it."""
    drop = np.linspace(0, 1, rows)
    cloth, cloth_faces = tube((0.16 + 0.12 * drop)[::-1], (1.0 - 0.45 * drop)[::-1], segments)
    leg, leg_faces = tube([LEG] * 14, np.linspace(0.2, 0.76, 14), 16)
    time_ = np.arange(frames) / FPS
    sway = np.stack([0.05 * np.sin(2 * time_), 0.03 * np.cos(1.5 * time_), 0 * time_], 1)
    push = np.zeros(frames)
    for a, b in trouble:
        ramp = np.clip(np.minimum(np.arange(frames) - a, b - np.arange(frames)) / 10, 0, 1)
        push = np.maximum(push, ramp * ramp * (3 - 2 * ramp))
    # At mid height the skirt radius is about 0.22; the leg radius is 0.06.
    offset = np.stack([push * (0.16 + depth), 0 * push, 0 * push], 1)
    return {
        "rest_cloth": cloth, "faces_cloth": cloth_faces, "rest_body": leg, "faces_body": leg_faces,
        "anim_cloth": (cloth[None] + sway[:, None]).astype(np.float32),
        "anim_body": (leg[None] + (sway + offset)[:, None]).astype(np.float32),
        "pin": (cloth[:, 2] > 0.94).astype(np.float32), "fps": float(FPS), "frame_start": 1,
    }


def solved(job, lift=0.0, clearance=0.012):
    """A stand-in for a solver: a smooth bulge that always stays in front of the leg."""
    verts = job["anim_cloth"].astype(float).copy()
    leg = job["anim_body"].mean(axis=1)[:, None]
    x, y, z = verts[..., 0], verts[..., 1] - leg[..., 1], job["rest_cloth"][None, :, 2]
    radius = LEG + clearance
    front = leg[..., 0] + radius - y ** 2 / (2 * radius)        # never behind the round leg
    low = np.clip((0.93 - z) / 0.14, 0, 1)
    low = low * low * (3 - 2 * low)
    soft = 0.006
    bulge = soft * np.logaddexp(0, (front - x) / soft)
    # The rear of the skirt is much farther away than the bulge is long.
    verts[..., 0] += low * bulge * (x - verts[..., 0].mean(axis=1, keepdims=True) > 0)
    verts[..., 2] += lift * low
    return verts.astype(np.float32)


def steps(verts):
    """Largest change of the per-frame step, for every inner frame."""
    return np.linalg.norm(verts[2:] - 2 * verts[1:-1] + verts[:-2], axis=2).max(axis=1)


class Triage(unittest.TestCase):
    def test_finds_the_trouble(self):
        job = make_job()
        plan = hybrid.triage(job, "default")
        self.assertEqual([r[2] for r in plan.ranges], ["keep", "blender", "keep"])
        a, b, _ = plan.ranges[1]
        self.assertLessEqual(a, 100)                # room for the fade
        self.assertGreaterEqual(b, 160)
        self.assertGreater(a, 60)
        self.assertLess(b, 200)

    def test_ranges_cover_the_clip(self):
        job = make_job(400, ((20, 60), (110, 150), (330, 400)))
        ranges = hybrid.triage(job).ranges
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], 400)
        for left, right in zip(ranges, ranges[1:]):
            self.assertGreaterEqual(left[1], right[0])
            self.assertLess(left[0], right[0])

    def test_clean_motion_is_kept(self):
        plan = hybrid.triage(make_job(trouble=()))
        self.assertEqual(plan.ranges, [(0, 300, "keep")])

    def test_layered_garment_goes_to_the_solver(self):
        job = make_job()
        shift = len(job["rest_cloth"])
        for key in ("rest_cloth", "anim_cloth"):        # a lining 2 mm inside
            lining = job[key] * np.array([0.99, 0.99, 1], job[key].dtype)
            job[key] = np.concatenate([job[key], lining], axis=-2)
        job["faces_cloth"] = np.concatenate([job["faces_cloth"], job["faces_cloth"] + shift])
        job["pin"] = np.concatenate([job["pin"]] * 2)
        plan = hybrid.triage(job)
        self.assertTrue(plan.stats["layered"])
        self.assertEqual({r[2] for r in plan.ranges}, {"keep", "zozo"})
        self.assertFalse(hybrid.triage(make_job()).stats["layered"])

    def test_depth_without_a_crossing_is_not_trouble(self):
        job = make_job(trouble=())
        # A body shell around the skirt: every point is inside, nothing crosses.
        shell, faces = tube([0.5, 0.5], [0.3, 1.2], 32)
        sway = job["anim_cloth"][:, :1] - job["rest_cloth"][None, :1].astype(np.float32)
        job.update(rest_body=shell, faces_body=faces, anim_body=(shell + sway).astype(np.float32))
        self.assertEqual(hybrid.triage(job).ranges, [(0, 300, "keep")])

    def test_single_frame(self):
        self.assertEqual(hybrid.triage(make_job(1, ())).ranges, [(0, 1, "keep")])


class Merge(unittest.TestCase):
    def setUp(self):
        self.job = make_job()
        self.good = solved(self.job)

    def part(self, source, ranges, verts=None, **more):
        return dict(source=source, verts=self.good if verts is None else verts,
                    done_ranges=ranges, **more)

    def assertSmooth(self, result, limit=0.016):
        self.assertTrue(np.isfinite(result["verts"]).all())
        self.assertLess(steps(result["verts"]).max(), limit)

    def test_source_and_untouched_frames(self):
        result = hybrid.merge(self.job, [self.part(2, [(85, 175)])])
        self.assertEqual(set(result["source"][100:160]), {2})
        self.assertEqual(set(result["source"][:85]) | set(result["source"][175:]), {0})
        self.assertTrue(np.array_equal(result["verts"][:75], self.job["anim_cloth"][:75]))
        self.assertEqual(result["verts"].dtype, np.float32)
        self.assertEqual(result["source"].dtype, np.uint8)
        self.assertSmooth(result)

    def test_different_cloth_is_faded_without_a_jump(self):
        far = solved(self.job, lift=0.06)
        result = hybrid.merge(self.job, [self.part(2, [(80, 180)], far)])
        self.assertSmooth(result)
        step = np.linalg.norm(np.diff(result["verts"], axis=0), axis=2).max(axis=1)
        plain = np.linalg.norm(np.diff(far, axis=0), axis=2).max()
        self.assertLess(step.max(), plain + 0.02)   # 6 cm are spread over many frames

    def test_overlapping_backends(self):
        far = solved(self.job, lift=0.04)
        result = hybrid.merge(self.job, [self.part("zozo", [(80, 130)]),
                                         self.part("blender", [(118, 180)], far)])
        self.assertEqual(set(result["source"][90:115]), {2})
        self.assertEqual(set(result["source"][135:170]), {1})
        self.assertSmooth(result)

    def test_backends_without_overlap(self):
        far = solved(self.job, lift=0.03)
        result = hybrid.merge(self.job, [self.part("zozo", [(80, 130)]),
                                         self.part("blender", [(130, 180)], far)])
        self.assertSmooth(result, 0.018)
        raw = np.concatenate([self.good[80:130], far[130:180]])
        self.assertGreater(steps(raw).max(), 0.025)

    def test_failed_range_falls_back(self):
        blender = self.part("blender", [(110, 170)])
        zozo = self.part("zozo", [(80, 190)], failed_ranges=[(120, 160)])
        result = hybrid.merge(self.job, [zozo, blender])
        self.assertEqual(set(result["source"][125:155]), {1})
        only = hybrid.merge(self.job, [zozo])
        self.assertEqual(set(only["source"][135:145]), {0})
        self.assertSmooth(result)
        self.assertSmooth(only)

    def test_short_gap_is_interpolated(self):
        result = hybrid.merge(self.job, [self.part(2, [(80, 126), (132, 180)])])
        self.assertIn("Interpolated", result["log"])
        self.assertLess(np.abs(result["verts"][126:132] - self.good[126:132]).max(), 0.02)
        self.assertSmooth(result)

    def test_broken_frames_are_dropped(self):
        for value in (np.nan, np.inf, 50.0):
            broken = self.good.copy()
            broken[140, 7] = value
            result = hybrid.merge(self.job, [self.part(2, [(80, 180)], broken)])
            self.assertIn("broken", result["log"])
            self.assertSmooth(result)
        broken = np.full_like(self.good, np.nan)
        result = hybrid.merge(self.job, [self.part(2, [(80, 180)], broken)])
        self.assertTrue(np.array_equal(result["verts"], self.job["anim_cloth"]))

    def test_leftovers(self):
        plan = hybrid.Plan([(0, 80, "keep"), (80, 180, "blender"), (180, 300, "keep")])
        broken = self.good.copy()
        broken[140] = np.nan
        parts = [self.part(1, [(80, 180)], broken, failed_ranges=[(100, 110)])]
        lost = hybrid.leftovers(self.job, plan, parts, weak=False)
        self.assertEqual(lost, [(100, 110), (137, 144)])
        wide = hybrid.leftovers(self.job, plan, parts)
        self.assertTrue(any(a <= 90 and b >= 120 for a, b in wide))
        self.assertGreaterEqual(min(a for a, b in wide), 80)
        self.assertLessEqual(max(b for a, b in wide), 180)
        self.assertEqual(hybrid.leftovers(self.job, plan, [self.part(1, [(80, 180)])]), [])

    def test_leftovers_find_remaining_crossings(self):
        plan = hybrid.Plan([(0, 80, "keep"), (80, 180, "blender"), (180, 300, "keep")])
        poor = self.good.copy()
        poor[120:130] = self.job["anim_cloth"][120:130]
        (a, b), = hybrid.leftovers(self.job, plan, [self.part(1, [(80, 180)], poor)])
        self.assertTrue(80 <= a < 120 and 130 < b <= 180)
        told = [self.part(1, [(80, 180)], weak_ranges=[(100, 110)])]
        self.assertEqual(len(hybrid.leftovers(self.job, plan, told)), 1)

    def test_fewer_crossings_win(self):
        poor = self.good.copy()
        poor[120:140] = self.job["anim_cloth"][120:140]
        for bad, fine in ((1, 2), (2, 1)):
            result = hybrid.merge(self.job, [self.part(bad, [(80, 180)], poor),
                                             self.part(fine, [(80, 180)])])
            self.assertEqual(set(result["source"][115:145]), {fine})
            self.assertSmooth(result)

    def test_less_shaking_wins_between_clean_results(self):
        shaky = self.good.copy()
        shaky[::2, self.job["pin"] < 0.5, 2] += 0.002
        for bad, fine in ((1, 2), (2, 1)):
            result = hybrid.merge(self.job, [self.part(bad, [(80, 180)], shaky),
                                             self.part(fine, [(80, 180)])])
            self.assertEqual(set(result["source"][100:160]), {fine})

    def test_choice_does_not_flicker(self):
        first, second = self.good.copy(), self.good.copy()
        for k in range(100, 160, 4):        # each one is bad in different single frames
            first[k], second[k + 2] = self.job["anim_cloth"][k], self.job["anim_cloth"][k + 2]
        source = hybrid.merge(self.job, [self.part(1, [(80, 180)], first),
                                         self.part(2, [(80, 180)], second)])["source"]
        lengths = [b - a for a, b, _ in hybrid._runs(source)]
        self.assertLess(len(lengths), 9)
        self.assertGreaterEqual(min(lengths), 8)

    def test_snap_is_slowed_down(self):
        snap = self.good.copy()
        free = self.job["pin"] < 0.5
        back = free & (self.job["rest_cloth"][:, 0] < -0.05)
        snap[165:, back, 1] += 0.06                 # the rear comes free within one frame
        job = dict(self.job, anim_cloth=self.job["anim_cloth"].copy())
        parts = [self.part(2, [(80, 300)], snap)]
        self.assertGreater(steps(snap).max(), 0.05)
        result = hybrid.merge(job, parts, hybrid.Thresholds(original_cost=1e9))
        self.assertIn("Slowed down a snap", result["log"])
        self.assertLess(steps(result["verts"]).max(), 0.02)

    def test_far_apart_results_are_not_faded_often(self):
        # Clean on alternating halves, but 20 cm apart: one backend for the whole segment.
        first, second = self.good.copy(), self.good.copy()
        second[:, self.job["pin"] < 0.5, 2] += 0.2
        first[128:131] = self.job["anim_cloth"][128:131]
        source = hybrid.merge(self.job, [self.part(1, [(80, 180)], first),
                                         self.part(2, [(80, 130)], second)])["source"]
        self.assertNotIn(2, source)

    def test_choose_prefers_one_backend(self):
        poor = self.job["anim_cloth"].copy()
        blender, zozo = self.part(1, [(80, 180)]), self.part(2, [(80, 180)], poor)
        result, verdict = hybrid.choose(self.job, [blender, zozo])
        self.assertTrue(verdict.ok, verdict.reasons)
        self.assertEqual(set(result["source"]), {0, 1})

    def test_original_stays_when_the_solver_is_worse(self):
        job = make_job(trouble=())
        sunk = solved(make_job())           # a dent without a leg is fine ...
        sunk[:, job["pin"] < 0.5, 0] += 0.2     # ... but a skirt pushed into the leg is not
        result = hybrid.merge(job, [self.part(2, [(80, 180)], sunk)])
        self.assertFalse(result["source"].any())
        self.assertTrue(np.array_equal(result["verts"], job["anim_cloth"]))

    def test_nothing_solved(self):
        result = hybrid.merge(self.job, [])
        self.assertTrue(np.array_equal(result["verts"], self.job["anim_cloth"]))
        self.assertFalse(result["source"].any())

    def test_short_array_with_start(self):
        whole = hybrid.merge(self.job, [self.part(2, [(80, 180)])])
        piece = hybrid.merge(self.job, [self.part(2, [(80, 180)], self.good[70:200], start=70)])
        self.assertTrue(np.array_equal(whole["verts"], piece["verts"]))

    def test_fade_is_pushed_out_of_the_body(self):
        # The solved range starts late, so the fade happens while the leg is outside.
        result = hybrid.merge(self.job, [self.part(2, [(112, 175)])])
        limits = hybrid.Thresholds(push_rounds=0)
        plain = hybrid.merge(self.job, [self.part(2, [(112, 175)])], limits)
        probe = hybrid._Probe(self.job, limits)

        def hits(verts):
            return probe.body_hits(verts[112:124], self.job["anim_body"][112:124]).sum()
        self.assertLess(hits(result["verts"]), 0.5 * hits(plain["verts"]))
        shake, _ = hybrid._motion(result["verts"], probe.free)
        self.assertLess(shake.max(), hybrid.DEFAULTS.max_jitter)

    def test_frames_worse_than_the_original_are_replaced(self):
        # The safety net behind the first choice, which is told to avoid the original here.
        bad, free = self.good.copy(), self.job["pin"] < 0.5
        slip = np.exp(-((np.arange(300) - 90) / 5.0) ** 2)[:, None]     # sideways into the leg
        bad[:, free, 0] += 0.22 * slip
        parts = [self.part(2, [(60, 190)], bad)]
        limits = hybrid.Thresholds(bad_stretch=50, worse_slack=10 ** 9, original_cost=1e9)
        plain = hybrid.merge(self.job, parts, limits)
        self.assertFalse(hybrid.judge(self.job, plain).ok)
        result = hybrid.merge(self.job, parts, hybrid.Thresholds(bad_stretch=50, original_cost=1e9))
        verdict = hybrid.judge(self.job, result)
        self.assertTrue(verdict.ok, verdict.reasons)
        self.assertEqual(verdict.details["worse_frames"], [])
        self.assertEqual(result["source"][90], 0)
        self.assertEqual(result["source"][130], 2)
        self.assertIn("worse than the original", result["log"])

    def test_faded_layers_are_separated(self):
        """Two layers 5 mm apart whose fade passes through each other."""
        rows, segments = 10, 32
        drop = np.linspace(0, 1, rows)[::-1]
        heights = 1.0 - 0.45 * drop
        outer, faces = tube(0.165 + 0.12 * drop, heights, segments)
        inner, _ = tube(0.160 + 0.12 * drop, heights, segments)
        cloth = np.concatenate([outer, inner])
        faces = np.concatenate([faces, faces + len(outer)])
        frames, leg = 120, make_job(120, ())
        anim = np.repeat(cloth[None], frames, 0)
        # In the original motion the lining swells through the outer layer at the hem.
        hem = np.clip((0.8 - inner[:, 2]) / 0.2, 0, 1)[:, None]
        anim[:, len(outer):] += inner * [0.05, 0.05, 0] * hem
        job = dict(leg, rest_cloth=cloth, faces_cloth=faces, anim_cloth=anim.astype(np.float32),
                   pin=(cloth[:, 2] > 0.94).astype(np.float32))
        clean = np.repeat(cloth[None], frames, 0).astype(np.float32)
        parts = [dict(source=2, verts=clean, done_ranges=[(40, 120)])]
        probe = hybrid._Probe(job, hybrid.DEFAULTS)
        window = slice(44, 56)
        plain = hybrid.merge(job, parts, hybrid.Thresholds(push_rounds=0))
        result = hybrid.merge(job, parts)
        before = probe.self_hits(plain["verts"][window]).sum()
        after = probe.self_hits(result["verts"][window]).sum()
        self.assertGreater(before, 0)
        self.assertLess(after, before)
        shake, _ = hybrid._motion(result["verts"], probe.free)
        self.assertLess(shake.max(), hybrid.DEFAULTS.max_jitter)

    def test_layer_push_restores_the_order(self):
        rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 0.005], [0.3, 0.2, 0.005],
                         [0.2, 0.3, 0.005]], float)
        layers = hybrid._Layers(rest, np.array([[0, 1, 2], [3, 4, 5]]), 0.012)
        wrong = rest.copy()
        wrong[3:, 2] = -0.004
        for _ in range(12):
            wrong = wrong + layers.push(wrong[None], 0.003, 0.03)[0]
        self.assertGreater(wrong[3:, 2].min() - wrong[:3, 2].max(), 0.0)
        self.assertLess(np.abs(layers.push(rest[None], 0.003, 0.03)).max(), 1e-9)

    def test_inputs_are_not_changed(self):
        before = {k: v.copy() for k, v in self.job.items() if isinstance(v, np.ndarray)}
        good = self.good.copy()
        hybrid.merge(self.job, [self.part(2, [(80, 180)])])
        for key, value in before.items():
            self.assertTrue(np.array_equal(value, self.job[key]), key)
        self.assertTrue(np.array_equal(good, self.good))


class Judge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job = make_job()
        cls.good = solved(cls.job)
        cls.result = hybrid.merge(cls.job, [dict(source=2, verts=cls.good,
                                                 done_ranges=[(80, 180)])])

    def check(self, change, word):
        verts = self.result["verts"].copy()
        change(verts)
        verdict = hybrid.judge(self.job, dict(self.result, verts=verts))
        self.assertFalse(verdict.ok)
        self.assertIn(word, " ".join(verdict.reasons))

    def test_good_result_passes(self):
        verdict = hybrid.judge(self.job, self.result)
        self.assertTrue(verdict.ok, verdict.reasons)
        self.assertLess(verdict.score_after, 0.3 * verdict.score_before)

    def test_nan(self):
        self.check(lambda v: v.__setitem__((50, 3), np.nan), "invalid numbers")

    def test_shape(self):
        verdict = hybrid.judge(self.job, dict(self.result, verts=self.good[:10]))
        self.assertFalse(verdict.ok)

    def test_nothing_simulated(self):
        verdict = hybrid.judge(self.job, hybrid.merge(self.job, []))
        self.assertFalse(verdict.ok)
        self.assertIn("nothing to apply", verdict.reasons[0])

    def test_jump(self):
        free = self.job["pin"] < 0.5

        def shift(verts):
            verts[130:, free] += np.array([0.0, 0.0, 0.06], np.float32)
        self.check(shift, "jumps at frame")

    def test_shaking(self):
        free = np.nonzero(self.job["pin"] < 0.5)[0]
        noise = np.random.default_rng(1).normal(0, 0.006, (100, len(free), 3))

        def shake(verts):
            verts[80:180, free] += noise.astype(np.float32)
        self.check(shake, "shakes")

    def test_one_bad_frame_is_found(self):
        free = self.job["pin"] < 0.5

        def slip(verts):
            verts[241, free, 0] += 0.22
        self.check(slip, "did not before")

    def test_messages_use_scene_frames(self):
        verts = self.result["verts"].copy()
        verts[50, 3] = np.nan
        job = dict(self.job, frame_start=200)
        self.assertIn("frame 250", hybrid.judge(job, dict(self.result, verts=verts)).reasons[0])

    def test_stretch(self):
        low = self.job["rest_cloth"][:, 2] < 0.6

        def pull(verts):
            verts[:, low, 2] -= 0.3
        self.check(pull, "stretched")

    def test_tiny_edges_do_not_count_as_stretch(self):
        job = dict(self.job)
        lines = np.array([[0.3 + 0.01 * i, 0, 0.6] for i in range(40)])
        extra = np.stack([lines, lines + [0.001, 0, 0], lines + [0, 0.001, 0]], 1).reshape(-1, 3)
        shift = len(job["rest_cloth"])
        job["rest_cloth"] = np.concatenate([job["rest_cloth"], extra])
        wide = extra + np.tile([[0, 0, 0], [0.002, 0, 0], [0, 0.002, 0]], (40, 1))
        job["faces_cloth"] = np.concatenate([
            job["faces_cloth"], np.arange(120).reshape(-1, 3) + shift])
        new = np.concatenate([self.job["anim_cloth"][:5], np.tile(wide, (5, 1, 1))], axis=1)
        old = np.concatenate([self.job["anim_cloth"][:5], np.tile(extra, (5, 1, 1))], axis=1)
        stretch, before, pull = hybrid._Strain(job).measure(new, old)
        self.assertLess(stretch.max(), 1.1)
        self.assertLess(pull.max(), 0.004)

    def test_spike(self):
        def pull(verts):
            verts[:, 60] += [0.08, 0, 0]
        self.check(pull, "spikes")

    def test_sudden_push_by_a_limb(self):
        job = make_job(60, ())
        verts = job["anim_cloth"].copy()
        body = job["anim_body"].copy()
        rest = job["rest_cloth"]
        hit = (rest[:, 0] > 0.15) & (np.abs(rest[:, 1]) < 0.06) & (rest[:, 2] < 0.75)
        verts[30:, hit, 0] += 0.06
        self.assertFalse(hybrid._pushed(job, verts, 29, hybrid.DEFAULTS))
        body[:, :, 0] += 0.16               # next to the front of the skirt
        body[30:, :, 0] += 0.06
        self.assertTrue(hybrid._pushed(dict(job, anim_body=body), verts, 29, hybrid.DEFAULTS))

    def test_worse_than_before(self):
        def sink(verts):
            center = verts.mean(axis=1, keepdims=True)
            free = self.job["pin"] < 0.5
            verts[:, free] = (center + (verts - center) * [0.27, 0.27, 1])[:, free]
        self.check(sink, "got worse")


class Collide(unittest.TestCase):
    """Small cases with a known answer; they hold for every backend."""

    flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    wall = np.array([[0.2, 0.2, -1], [0.2, 0.2, 1], [0.3, 0.1, 1]], float)

    def test_backend_name(self):
        self.assertIn(collide.backend(), ("python", "native"))

    def test_count_body(self):
        frames = np.stack([self.wall, self.wall + [5, 0, 0]])
        count = collide.count_body(np.stack([self.flat] * 2), [[0, 1, 2]], frames, [[0, 1, 2]])
        self.assertEqual(count.tolist(), [1, 0])

    def test_count_self_ignores_neighbours(self):
        both = np.concatenate([self.flat, self.wall])
        faces = [[0, 1, 2], [3, 4, 5], [0, 1, 3]]
        count = collide.count_self(np.stack([both, both * [1, 1, 0.5]]), faces)
        self.assertEqual(count.tolist(), [1, 1])

    def test_closest(self):
        points = [[0.2, 0.2, 0.5], [0.2, 0.2, -0.25], [-3, 0, 4]]
        face, spot, distance = collide.closest(points, self.flat, [[0, 1, 2]])
        self.assertEqual(face.tolist(), [0, 0, 0])
        self.assertTrue(np.allclose(spot, [[0.2, 0.2, 0], [0.2, 0.2, 0], [0, 0, 0]], atol=1e-6))
        self.assertTrue(np.allclose(distance, [0.5, -0.25, 5], atol=1e-6))

    def test_empty(self):
        none = np.zeros((0, 3), int)
        pair = np.stack([self.flat] * 2)
        self.assertEqual(collide.count_body(pair, [[0, 1, 2]], pair, none).tolist(), [0, 0])
        self.assertEqual(collide.count_self(pair, none).tolist(), [0, 0])
        face, _, distance = collide.closest(self.flat, self.flat, none)
        self.assertEqual(face.tolist(), [-1, -1, -1])
        self.assertTrue(np.isinf(distance).all())


class Speed(unittest.TestCase):
    def test_long_clip(self):
        # 1800 frames, about 3000 cloth and 6000 body triangles.
        job = make_job(1800, tuple((a, a + 60) for a in range(100, 1700, 200)),
                       rows=26, segments=60)
        leg, faces = tube([LEG] * 61, np.linspace(0.2, 0.76, 61), 50)
        move = job["anim_body"][:, :1] - job["rest_body"][:1].astype(np.float32)
        job.update(rest_body=leg, faces_body=faces,
                   anim_body=(leg[None].astype(np.float32) + move))
        self.assertGreaterEqual(len(job["faces_cloth"]), 3000)
        self.assertGreaterEqual(len(faces), 6000)
        clock = time.perf_counter()
        plan = hybrid.triage(job)
        triage = time.perf_counter() - clock
        ranges = [r[:2] for r in plan.ranges if r[2] != "keep"]
        verts = solved(job)
        clock = time.perf_counter()
        result = hybrid.merge(job, [dict(source=2, verts=verts, done_ranges=ranges)])
        merge = time.perf_counter() - clock
        clock = time.perf_counter()
        verdict = hybrid.judge(job, result)
        judge = time.perf_counter() - clock
        print(f"\n1800 frames: triage {triage:.1f} s, merge {merge:.1f} s, judge {judge:.1f} s")
        self.assertTrue(verdict.ok, verdict.reasons)
        self.assertLess(triage, 60)
        self.assertLess(judge, 60)


if __name__ == "__main__":
    unittest.main(argv=["test_hybrid"], verbosity=2)
