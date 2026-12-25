# SPDX-License-Identifier: GPL-3.0-or-later
"""Applying a result to a mesh and removing it again.

    blender -b --factory-startup --python-exit-code 1 -P tests/test_apply.py
"""

import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hybrid_cloth"))

import apply_pc2  # noqa: E402

FRAMES, START = 24, 10
ROWS, SEGMENTS = 9, 24


def grid(radius, rows=ROWS, segments=SEGMENTS):
    verts, faces = [], []
    for r in range(rows):
        t = r / (rows - 1)
        for s in range(segments):
            a = 2 * math.pi * s / segments
            verts.append(((radius + 0.1 * t) * math.cos(a), (radius + 0.1 * t) * math.sin(a),
                          1.0 - 0.4 * t))
    for r in range(rows - 1):
        for s in range(segments):
            n = (s + 1) % segments
            a, b = r * segments, (r + 1) * segments
            faces.append((b + s, b + n, a + n, a + s))
    return verts, faces


class Case(unittest.TestCase):
    matrix = Matrix()
    unit = 1.0

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = START, START + FRAMES - 1
        scene.unit_settings.scale_length = self.unit
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        # Skirt, a lining 2 mm inside, a button, and a distant ornament.
        skirt, faces = grid(0.2)
        lining, lining_faces = grid(0.198)
        verts = list(skirt)
        self.cloth_faces = len(faces)
        self.lining = np.arange(len(verts), len(verts) + len(lining))
        faces = faces + [tuple(i + len(verts) for i in f) for f in lining_faces]
        verts += lining
        self.button = np.arange(len(verts), len(verts) + 4)
        x = 0.2 + 0.1 * 0.5 + 0.004
        verts += [(x, -0.01, 0.79), (x, 0.01, 0.79), (x, 0.01, 0.81), (x, -0.01, 0.81)]
        faces.append(tuple(self.button.tolist()))
        self.far = np.arange(len(verts), len(verts) + 3)
        verts += [(0.8, 0, 0.8), (0.9, 0, 0.8), (0.8, 0, 0.9)]
        faces.append(tuple(self.far.tolist()))
        self.world = np.array(verts)
        self.count = len(skirt)

        local = self.matrix.inverted()
        mesh = bpy.data.meshes.new("Dress")
        mesh.from_pydata([local @ (Vector(v) / self.unit) for v in verts], [], faces)
        self.obj = bpy.data.objects.new("Dress", mesh)
        scene.collection.objects.link(self.obj)
        self.obj.matrix_world = self.matrix

        rig = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
        scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        for name in ("hips", "skirt"):
            bone = rig.data.edit_bones.new(name)
            bone.head, bone.tail = (0, 0, 1), (0, 0, 0.6)
        bpy.ops.object.mode_set(mode="OBJECT")
        pin = np.array([1.0 if i < 2 * SEGMENTS else 0.0 for i in range(self.count)])
        self.pin = pin
        hips = self.obj.vertex_groups.new(name="hips")
        cloth = self.obj.vertex_groups.new(name="skirt")
        for i in range(len(verts)):
            held = pin[i % self.count] > 0.5 if i < 2 * self.count else False
            (hips if held else cloth).add([i], 1.0, "REPLACE")
        self.obj.modifiers.new("Armature", "ARMATURE").object = rig
        bpy.context.view_layer.update()

    def job(self, simplified=False, **more):
        """Rest and result; the solver turns and lifts the free part of the skirt."""
        rest = self.world[:self.count]
        src = np.arange(self.count)
        quads = [tuple(p.vertices) for p in self.obj.data.polygons][:self.cloth_faces]
        if simplified:
            src = np.array([r * SEGMENTS + s for r in range(0, ROWS, 2)
                            for s in range(0, SEGMENTS, 2)])
            _, quads = grid(0, (ROWS + 1) // 2, SEGMENTS // 2)
        tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
        rest = rest[src]
        anim = np.repeat(rest[None], FRAMES, 0).astype(np.float32)
        verts = np.stack([self.moved(rest, k, self.pin[src]) for k in range(FRAMES)])
        job = {
            "rest_cloth": rest, "faces_cloth": np.array(tris, np.int32), "anim_cloth": anim,
            "pin": self.pin[src], "src_vert": src.astype(np.int32), "simplified": simplified,
            "src_faces": np.arange(self.cloth_faces, dtype=np.int32),
            "fps": 24.0, "frame_start": START, "unit_scale": self.unit, **more,
        }
        return job, {"verts": verts.astype(np.float32)}

    @staticmethod
    def moved(points, k, pin=0.0):
        angle = 0.03 * k
        turn = np.array([[math.cos(angle), -math.sin(angle), 0],
                         [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        free = (1 - np.asarray(pin))[..., None]
        return points * (1 - free) + (points @ turn.T + [0.01 * k, 0, 0.004 * k]) * free

    def shape(self, frame):
        bpy.context.scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        ev = self.obj.evaluated_get(graph)
        flat = np.empty(len(ev.data.vertices) * 3, np.float32)
        ev.data.vertices.foreach_get("co", flat)
        m = np.array(ev.matrix_world)
        return (flat.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]) * self.unit

    def snapshot(self):
        o = self.obj
        return ([(m.name, m.type, m.show_viewport, m.show_render) for m in o.modifiers],
                [g.name for g in o.vertex_groups], o.vertex_groups.active_index,
                sorted(o.keys()), o.animation_data is None,
                [[(g.group, g.weight) for g in v.groups] for v in o.data.vertices],
                [tuple(v.co) for v in o.data.vertices])

    def assertNear(self, a, b, limit=1e-4):
        self.assertLess(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1).max(), limit)


class Placement(Case):
    def test_exact_cloth_lining_and_button(self):
        job, result = self.job()
        apply_pc2.apply(self.obj, job, result, self.temp.name)
        free = np.arange(3 * SEGMENTS, self.count)
        for k in (0, 7, FRAMES - 1):
            now = self.shape(START + k)
            self.assertNear(now[:self.count], result["verts"][k])
            lining = self.lining[free]
            self.assertNear(now[lining], self.moved(self.world[lining], k), 1.5e-3)
            self.assertNear(now[self.button], self.moved(self.world[self.button], k), 1e-3)
            self.assertNear(now[self.far], self.world[self.far])        # left to the rig

    def test_simplified_cloth(self):
        job, result = self.job(simplified=True)
        apply_pc2.apply(self.obj, job, result, self.temp.name)
        now = self.shape(START + 12)
        waist, free = np.arange(2 * SEGMENTS), np.arange(4 * SEGMENTS, self.count)
        self.assertNear(now[waist[:SEGMENTS]], self.world[waist[:SEGMENTS]])
        self.assertNear(now[free], self.moved(self.world[free], 12), 1e-3)

    def test_rest_result_changes_nothing(self):
        for simplified in (False, True):
            job, _ = self.job(simplified)
            apply_pc2.apply(self.obj, job, {"verts": job["anim_cloth"]}, self.temp.name)
            self.assertNear(self.shape(START + 5), self.world)

    def test_follow_faces_from_the_job(self):
        button_face = np.array([len(self.obj.data.polygons) - 2], np.int32)
        job, result = self.job(src_follow=button_face)
        apply_pc2.apply(self.obj, job, result, self.temp.name)
        now = self.shape(START + 9)
        self.assertNear(now[self.button], self.moved(self.world[self.button], 9), 1e-3)
        self.assertNear(now[self.lining], self.world[self.lining])

    def test_moving_object(self):
        job, result = self.job()
        base = self.obj.matrix_world.copy()
        for frame, x in ((START, 0.0), (START + FRAMES - 1, 2.0)):
            self.obj.location.x = base.translation.x + x
            self.obj.keyframe_insert("location", frame=frame)
        bpy.context.scene.frame_set(START + 3)
        apply_pc2.apply(self.obj, job, result, self.temp.name)
        self.assertEqual(bpy.context.scene.frame_current, START + 3)
        for k in (0, 11, FRAMES - 1):
            self.assertNear(self.shape(START + k)[:self.count], result["verts"][k])


class Thickness(Case):
    THICK = 0.003

    def inner(self):
        """A body inside the skirt, needed to tell inside from outside."""
        verts, faces = grid(0.12)
        return {"rest_body": np.array(verts), "faces_body": np.array(
            [t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))], np.int32)}

    def solid(self, job, result):
        apply_pc2.apply(self.obj, job, result, self.temp.name, solidify=self.THICK)
        return self.shape(START + 6)

    def test_grows_outward_and_leaves_the_rest_alone(self):
        job, _ = self.job(**self.inner())
        plain = {"verts": job["anim_cloth"]}
        before = len(self.obj.data.vertices)
        now = self.solid(job, plain)
        # Solidify decides which of the two sides keeps the old vertex numbers.
        extra = len(now) - before
        self.assertGreater(extra, 0.9 * self.count)
        self.assertLess(extra, self.count + len(self.lining) + 5)   # no copy of the ornament
        self.assertNear(now[self.far], self.world[self.far])
        for co in self.world[:self.count]:                          # the inside stays in place
            self.assertLess(np.linalg.norm(now - co, axis=1).min(), 1e-4)
        shell = now[np.setdiff1d(np.arange(len(now)), self.far)]
        self.assertGreater(np.linalg.norm(shell[:, :2], axis=1).max(), 0.3 + 0.8 * self.THICK)
        self.assertLess(np.linalg.norm(shell[:, :2], axis=1).max(), 0.3 + 1.2 * self.THICK)
        # Nothing ends up closer to the body than the cloth was.
        height = np.clip((1.0 - shell[:, 2]) / 0.4, 0, 1)
        self.assertTrue((np.linalg.norm(shell[:, :2], axis=1) > 0.198 + 0.1 * height - 2e-3).all())

    def test_layers_are_not_pushed_through_each_other(self):
        job, _ = self.job(**self.inner())
        self.solid(job, {"verts": job["anim_cloth"]})
        group = self.obj.vertex_groups[apply_pc2.SOLID].index
        weight = {v.index: g.weight for v in self.obj.data.vertices for g in v.groups
                  if g.group == group}
        middle = self.lining[4 * SEGMENTS:6 * SEGMENTS]
        self.assertTrue(all(weight.get(i, 0) * self.THICK < 0.002 for i in middle.tolist()))

    def test_inverted_normals(self):
        self.obj.data.flip_normals()
        self.test_grows_outward_and_leaves_the_rest_alone()

    def test_coincident_lining_stays_visible(self):
        mesh = self.obj.data
        back = np.linalg.inv(np.array(self.matrix)) if self.matrix != Matrix() else np.eye(4)
        for i, j in enumerate(self.lining.tolist()):
            self.world[j] = self.world[i]
            mesh.vertices[j].co = back[:3, :3] @ self.world[i] + back[:3, 3]
        for polygon in list(mesh.polygons)[self.cloth_faces:2 * self.cloth_faces]:
            polygon.flip()
        if self.unit != 1.0:
            self.skipTest("the same in every unit")
        mesh.update()
        job, _ = self.job(**self.inner())
        now = self.solid(job, {"verts": job["anim_cloth"]})
        bpy.context.scene.frame_set(START + 6)
        ev = self.obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        lining = {i for i in self.lining.tolist()}
        middle = set(range(4 * SEGMENTS, 6 * SEGMENTS))
        lined = [p for p in ev.polygons if set(p.vertices) <= lining]
        self.assertEqual(len(lined), self.cloth_faces)
        self.assertNear(now[self.lining], self.world[self.lining])
        others = np.setdiff1d(np.arange(len(now)), np.r_[self.lining, self.far, self.button])
        for i in middle:                            # nothing else lies on the lining
            gap = np.linalg.norm(now[others] - self.world[i], axis=1).min()
            self.assertGreater(gap, 1e-4)

    def test_remove_and_replace(self):
        before = self.snapshot()
        job, result = self.job(**self.inner())
        self.solid(job, result)
        self.solid(job, result)
        self.assertEqual([m.type for m in self.obj.modifiers],
                         ["ARMATURE", "MESH_CACHE", "SOLIDIFY", "VERTEX_WEIGHT_MIX", "MASK"])
        apply_pc2.remove(self.obj)
        self.assertEqual(before, self.snapshot())


class ThicknessScaled(Thickness):
    matrix = Matrix.LocRotScale((1, 0, 0), Matrix.Rotation(-0.4, 3, "Z").to_quaternion(),
                                (-0.08, 0.08, 0.08))


class ThicknessCentimetres(Thickness):
    unit = 0.01


class Scaled(Placement):
    matrix = Matrix.LocRotScale((0.3, -2, 0.5), Matrix.Rotation(0.7, 3, (1, 2, 3)).to_quaternion(),
                                (0.5, 2.0, 1.3))


class Mirrored(Placement):
    matrix = Matrix.LocRotScale((1, 0, 0), Matrix.Rotation(-0.4, 3, "Z").to_quaternion(),
                                (-0.08, 0.08, 0.1))


class Centimetres(Placement):
    unit = 0.01


class Life(Case):
    def test_remove_restores_everything(self):
        cloth = self.obj.modifiers.new("Old Cloth", "CLOTH")
        cloth.show_render = False
        before = self.snapshot()
        job, result = self.job()
        bpy.context.scene.frame_end += 50           # needs a driver as well
        apply_pc2.apply(self.obj, job, result, self.temp.name)
        self.assertFalse(cloth.show_viewport)
        self.assertNotEqual(before, self.snapshot())
        self.assertTrue(apply_pc2.remove(self.obj))
        self.assertEqual(before, self.snapshot())
        self.assertFalse(apply_pc2.remove(self.obj))

    def test_applying_again_replaces(self):
        job, result = self.job()
        first = apply_pc2.apply(self.obj, job, result, self.temp.name).filepath
        lifted = result["verts"] + np.array([0, 0, 0.1], np.float32) * (job["pin"] < 0.5)[:, None]
        second = apply_pc2.apply(self.obj, job, {"verts": lifted}, self.temp.name)
        self.assertEqual(second.filepath, first)
        self.assertEqual([m.type for m in self.obj.modifiers], ["ARMATURE", "MESH_CACHE"])
        self.assertEqual(sum(g.name.startswith(apply_pc2.NAME) for g in self.obj.vertex_groups), 1)
        self.assertNear(self.shape(START + 6)[:self.count], lifted[6])

    def test_sits_between_armature_and_subdivision(self):
        self.obj.modifiers.new("Subdivision", "SUBSURF")
        job, result = self.job()
        apply_pc2.apply(self.obj, job, result, self.temp.name)
        self.assertEqual([m.type for m in self.obj.modifiers],
                         ["ARMATURE", "MESH_CACHE", "SUBSURF"])

    def test_vertex_changes_before_the_armature_are_refused(self):
        self.obj.modifiers.new("Subdivision", "SUBSURF")
        self.obj.modifiers.move(1, 0)
        job, result = self.job()
        with self.assertRaises(apply_pc2.ApplyError):
            apply_pc2.apply(self.obj, job, result, self.temp.name)
        self.assertIsNone(apply_pc2._find(self.obj))

    def test_outside_the_range_the_rig_takes_over(self):
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 100
        job, result = self.job()
        apply_pc2.apply(self.obj, job, result, self.temp.name)
        for frame in (1, START - 1, START + FRAMES, 100):
            self.assertNear(self.shape(frame)[:self.count], self.world[:self.count])
        self.assertNear(self.shape(START + 12)[:self.count], result["verts"][12])

    def test_bad_results_are_refused(self):
        job, result = self.job()
        broken = result["verts"].copy()
        broken[3, 3, 0] = np.nan
        bad = types.SimpleNamespace(ok=False, reasons=["The cloth jumps."])
        before = self.snapshot()
        for args, more in (((job, {"verts": broken}), {}), ((job, {"verts": broken[:4]}), {}),
                           ((job, result), {"verdict": bad})):
            with self.assertRaises(apply_pc2.ApplyError):
                apply_pc2.apply(self.obj, *args, self.temp.name, **more)
        self.assertEqual(before, self.snapshot())

    def test_edited_mesh_is_refused(self):
        job, result = self.job()
        self.obj.data.transform(Matrix.Diagonal((1, 1, 1, 1)) @ Matrix.Rotation(1, 4, "X"))
        for v in self.obj.data.vertices:
            v.co.x += 0.1 * math.sin(40 * v.co.z)
        with self.assertRaises(apply_pc2.ApplyError):
            apply_pc2.apply(self.obj, job, result, self.temp.name)

    def test_relative_path_survives_saving(self):
        job, result = self.job()
        modifier = apply_pc2.apply(self.obj, job, result, os.path.join(self.temp.name, "cache"))
        self.assertTrue(os.path.isabs(modifier.filepath))
        blend = os.path.join(self.temp.name, "scene.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        apply_pc2.make_relative(self.obj)
        self.assertTrue(self.obj.modifiers[apply_pc2.NAME].filepath.startswith("//"))
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=blend)
        self.obj = bpy.data.objects["Dress"]
        self.assertNear(self.shape(START + 8)[:self.count], result["verts"][8])
        # Applying in a saved file is relative right away.
        modifier = apply_pc2.apply(self.obj, job, result, os.path.join(self.temp.name, "cache"))
        self.assertTrue(modifier.filepath.startswith("//"))
        bpy.ops.wm.read_factory_settings(use_empty=True)


if __name__ == "__main__":
    unittest.main(argv=["test_apply"], verbosity=2)
