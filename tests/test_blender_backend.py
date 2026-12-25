# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with: blender -b --factory-startup -P tests/test_blender_backend.py"""

import importlib.util
import os
import sys
import unittest
from unittest import mock

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, *parts):
    """Import a single file, so the add-on package itself is not needed."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, *parts))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


backend = load("blender_backend", "..", "hybrid_cloth", "blender_backend.py")
scenes = load("cloth_scenes", "cloth_scenes.py")


def small(name="slow", frames=24):
    return scenes.make(name, frames=frames, sides=32, rows=8)


def falling_sheet(fps, frames=12):
    verts, faces = np.array([[x * 0.1, y * 0.1, 1.0] for y in range(4) for x in range(4)]), []
    for y in range(3):
        for x in range(3):
            i = y * 4 + x
            faces += [(i, i + 1, i + 5), (i, i + 5, i + 4)]
    return {
        "rest_cloth": verts,
        "faces_cloth": np.array(faces),
        "rest_body": np.zeros((0, 3)),
        "faces_body": np.zeros((0, 3), int),
        "anim_cloth": np.repeat(verts[None], frames, 0).astype(np.float32),
        "anim_body": np.zeros((frames, 0, 3), np.float32),
        "pin": np.zeros(16),
        "bones": np.zeros((0, 2, 3)),
        "limb": np.zeros(0, bool),
        "fps": fps,
    }


class Helpers(unittest.TestCase):
    def test_rigid_fit(self):
        points = np.random.default_rng(1).normal(size=(20, 3))
        turn, move = scenes.rotation("z", 170) @ scenes.rotation("x", 20), np.array([1.0, 2.0, 3.0])
        rotation, offset = backend.rigid_fit(points, points @ turn.T + move)
        np.testing.assert_allclose(rotation, turn, atol=1e-9)
        np.testing.assert_allclose(offset, move, atol=1e-9)

    def test_thin_body(self):
        verts, faces = scenes.capsule((0, 0, 0), (0, 0, 1), 0.1)
        for bones in (np.array([[[0, 0, 0], [0, 0, 1.0]]]), np.zeros((0, 2, 3))):
            thin = backend.thin_body(verts, faces, bones, 0.3)
            radius, before = np.hypot(*thin[:, :2].T).max(), np.hypot(*verts[:, :2].T).max()
            self.assertLess(radius, 0.8 * before)

    def test_rest_layers(self):
        inner = scenes.cone(1.0, 0.6, 0.12, 0.3, 8, 32)
        outer = scenes.cone(1.0, 0.6, 0.123, 0.303, 8, 32)
        verts = np.concatenate([inner[0], outer[0]])
        faces = np.concatenate([inner[1], outer[1] + len(inner[0])])
        distance, crossing = backend.rest_layers(verts, faces, 0.01)
        self.assertFalse(crossing.any())
        self.assertTrue(0.002 < distance.min() and distance.max() < 0.0035)
        distance, _ = backend.rest_layers(*inner, 0.01)
        self.assertEqual(distance.min(), 0.01)

    def test_self_gap_stays_below_the_layers(self):
        job = scenes.make("layers", frames=2)
        spacing = backend.rest_layers(job["rest_cloth"], job["faces_cloth"], 0.05)[0].min()
        for layering in ("soft", "standard", "layered"):
            job["layering"], job["thickness"] = layering, 0.02
            self.assertLess(backend._Solver(job, {}).self_gap, spacing)
        self.assertLess(backend._Solver(job, {"self_gap": 0.05}).self_gap, spacing)
        plain = dict(scenes.make("slow", frames=2), layering="layered", thickness=0.0)
        self.assertGreaterEqual(backend._Solver(plain, {}).self_gap, 0.005)

    def test_weak_ranges(self):
        job = small("squat", 60)
        everything = backend.weak_ranges(job, job["anim_cloth"], [(20, 60)])
        self.assertTrue(everything and everything[0][0] >= 20)
        self.assertEqual(backend.weak_ranges(job, job["anim_cloth"] + 5, [(0, 60)]), [])

    def test_exact_time_scale(self):
        for fps in (24, 25, 30, 60):
            for quality in range(1, 40):
                scale = backend.CLOTH_FPS / fps
                fixed = backend.exact_time_scale(scale, quality)
                self.assertEqual(backend.steps_taken(fixed, quality), quality)
                self.assertAlmostEqual(fixed / scale, 1, delta=0.02)


class Solve(unittest.TestCase):
    def test_half_pinned_is_free(self):
        job = falling_sheet(30.0)
        job["pin"][:4], job["pin"][4:8] = 0.5, 0.51
        solver = backend._Solver(job, {})
        self.assertEqual(np.nonzero(solver.hard)[0].tolist(), [4, 5, 6, 7])

    def test_gravity_is_real(self):
        params = {"grow": 0, "blend_in": 1, "warm": 0, "air_damping": 0.0}
        for fps in (24.0, 30.0, 60.0):
            z = backend.solve(falling_sheet(fps), params, quality=10)["verts"][:, :, 2].mean(1)
            self.assertAlmostEqual(-np.diff(z, 2).mean() * fps * fps, 9.81, delta=0.05)

    def test_clean_and_pins_follow(self):
        job = small("whip", 45)
        result = backend.solve(job, {}, quality=6)
        verts, pin = result["verts"], job["pin"] > 0.5
        self.assertEqual(result["done_ranges"], [(0, 45)])
        self.assertEqual(result["failed_ranges"], [])
        self.assertEqual(verts.shape, job["anim_cloth"].shape)
        self.assertGreater(np.ptp(job["anim_cloth"][:, pin], axis=0).max(), 0.05)
        self.assertLess(np.abs(verts[:, pin] - job["anim_cloth"][:, pin]).max(), 1e-3)
        faces = backend.body_faces_away_from_pins(job, 0.025).tolist()
        cloth = job["faces_cloth"].tolist()
        hits = [backend.count_hits(verts[k], cloth, job["anim_body"][k], faces) for k in range(45)]
        self.assertLess(np.mean(hits), 1)

    def test_ranges_leave_the_rest_alone(self):
        job = small("slow", 40)
        result = backend.solve(job, {}, ranges=[(10, 18), (25, 40)], quality=5)
        changed = np.abs(result["verts"] - job["anim_cloth"]).max((1, 2)) > 1e-4
        self.assertEqual(result["done_ranges"], [(10, 18), (25, 40)])
        self.assertFalse(changed[:10].any() or changed[18:25].any())
        self.assertTrue(changed[10:18].all() and changed[25:].all())

    def test_soft_pull(self):
        job = small("slow", 20)
        apart = []
        for pull in (0.0, 0.9):
            verts = backend.solve(job, {"soft_pull": pull}, quality=5)["verts"]
            apart.append(np.abs(verts - job["anim_cloth"]).mean())
        self.assertLess(apart[1], 0.8 * apart[0])

    def test_failure_is_reported(self):
        job = small("slow", 30)
        with mock.patch.object(backend._Solver, "stretch_limit", return_value=0.5):
            result = backend.solve(job, {"max_quality": 4}, quality=4)
        self.assertEqual(result["done_ranges"], [])
        self.assertEqual(result["failed_ranges"], [(0, 30)])
        np.testing.assert_array_equal(result["verts"], job["anim_cloth"])

    def test_nan_in_motion_fails_only_there(self):
        job = small("slow", 60)
        job["anim_cloth"][40] = np.nan
        result = backend.solve(job, {"max_quality": 4}, quality=4)
        self.assertTrue(result["done_ranges"] and result["done_ranges"][0][0] == 0)
        self.assertTrue(any(a <= 40 < b for a, b in result["failed_ranges"]))

    def test_nothing_left_behind(self):
        scene = bpy.context.scene
        cube = scene.objects.get("Cube") or scene.objects[0]
        cube.select_set(True)
        scene.frame_set(7)
        calls = []
        handler = lambda *_: calls.append(1)
        bpy.app.handlers.frame_change_post.append(handler)
        kinds = ("scenes", "objects", "meshes", "collections", "node_groups", "materials", "worlds", "actions")
        count = lambda: {k: len(getattr(bpy.data, k)) for k in kinds}
        before = count()
        try:
            backend.solve(small(frames=6), {}, quality=3)

            def stop(_):
                raise backend.Cancelled

            with self.assertRaises(backend.Cancelled):
                backend.solve(small(frames=6), {}, quality=3, progress=stop)
            steps = backend.solve_steps(small(frames=6), {}, quality=3)
            next(steps)
            steps.close()
            self.assertIn(handler, bpy.app.handlers.frame_change_post)
        finally:
            bpy.app.handlers.frame_change_post.remove(handler)
        self.assertEqual(before, count())
        self.assertEqual((bpy.context.scene, scene.frame_current, cube.select_get()), (scene, 7, True))
        self.assertEqual(calls, [])

    def test_preview_and_progress(self):
        seen = []
        job = small(frames=10)
        result = backend.preview(job, {"no_such_setting": 1}, progress=seen.append)
        self.assertEqual(result["done_ranges"], [(0, 10)])
        self.assertIn("no_such_setting", result["log"])
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(seen[-1], 1.0)


if __name__ == "__main__":
    outcome = unittest.main(argv=["test_blender_backend"], exit=False).result
    sys.stdout.flush()
    if bpy.app.background:
        sys.exit(0 if outcome.wasSuccessful() else 1)
