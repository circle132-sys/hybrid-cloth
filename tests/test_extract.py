# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for hybrid_cloth/extract.py. All scenes are generated.

    blender -b --factory-startup --python-exit-code 1 -P tests/test_extract.py
"""

import importlib.util
import math
import os
import sys
import unittest

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


extract = _load("hc_extract", os.path.join(HERE, "..", "hybrid_cloth", "extract.py"))
demo = _load("hc_scene", os.path.join(HERE, "scene.py"))


def empty():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def tube(name, radius, top, bottom, rings, sides, flare=0.0):
    """Open vertical tube with outward normals."""
    verts, faces = [], []
    for r in range(rings + 1):
        t = r / rings
        for s in range(sides):
            a = 2 * math.pi * s / sides
            k = radius + flare * t
            verts.append((k * math.cos(a), k * math.sin(a), top + (bottom - top) * t))
    for r in range(rings):
        for s in range(sides):
            n = (s + 1) % sides
            faces.append((r * sides + s, (r + 1) * sides + s, (r + 1) * sides + n, r * sides + n))
    return mesh_object(name, verts, faces)


def group(obj, name, picked):
    g = obj.vertex_groups.new(name=name)
    g.add([int(i) for i in picked], 1.0, "REPLACE")
    return g


def cloth_and_leg(rings=10, sides=24):
    """A tube skirt around a moving leg; no armature anywhere."""
    empty()
    skirt = tube("Garment", .2, 1.0, .5, rings, sides, flare=.1)
    leg = tube("Leg", .1, 1.0, 0.0, 12, 16)
    for frame, x in ((1, 0.0), (10, .12)):
        leg.location.x = x
        leg.keyframe_insert("location", frame=frame)
    bpy.context.scene.frame_set(1)
    return skirt, leg


def skirt_faces(obj):
    slots = np.zeros(len(obj.data.polygons), int)
    obj.data.polygons.foreach_get("material_index", slots)
    return np.nonzero(slots == 1)[0]


def outward(job, points="rest_cloth"):
    """Share of cloth triangles whose normal points away from the vertical axis."""
    p, f = np.asarray(job[points]), job["faces_cloth"]
    a, b, c = (p[f[:, i]] for i in range(3))
    n, mid = np.cross(b - a, c - a), (a + b + c) / 3 - p.mean(0)
    return ((n[:, :2] * mid[:, :2]).sum(1) > 0).mean()


def snapshot():
    scene, layer = bpy.context.scene, bpy.context.view_layer
    return {
        "frame": (scene.frame_current, scene.frame_subframe),
        "visible": [(o.name, o.hide_viewport, o.hide_get(), o.select_get()) for o in scene.objects],
        "active": layer.objects.active and layer.objects.active.name,
        "data": [(len(getattr(bpy.data, k))) for k in ("objects", "meshes", "scenes", "armatures", "actions", "shape_keys")],
        "pose": [a.pose_position for a in bpy.data.armatures],
        "mods": [[(m.name, m.show_viewport) for m in o.modifiers] for o in scene.objects],
        "bones": [np.round(np.array(p.matrix), 6).tolist() for o in scene.objects if o.pose for p in o.pose.bones],
    }


class Skeleton(unittest.TestCase):
    def check_demo(self, obj):
        found = extract.detect(obj)
        self.assertTrue(found)
        self.assertEqual(found[0].kind, "skirt")
        self.assertTrue(found[0].reason)
        true = set(skirt_faces(obj).tolist())
        got = set(found[0].faces.tolist())
        self.assertGreaterEqual(len(got & true) / len(true), .9)
        self.assertFalse(got - true)
        return found[0]

    def test_skirt_by_bones(self):
        obj = demo.build(30)
        best = self.check_demo(obj)
        self.assertEqual(best.source, "bones")
        before = snapshot()
        job = extract.build_job(obj, best.faces, [obj], 1, 30)
        self.assertEqual(before, snapshot())
        self.assertEqual(job["anim_cloth"].shape[0], 30)
        self.assertEqual(job["kind"], "skirt")
        self.assertGreaterEqual((job["pin"] > .5).sum(), 48)
        self.assertGreater(len(job["bones"]), 6)
        # The body keeps moving legs, and arms (if near) are flagged.
        self.assertGreater(np.ptp(job["anim_body"], axis=0).max(), .1)
        # Every sampled point equals Blender's own evaluation of the original object.
        for frame in (1, 17, 30):
            bpy.context.scene.frame_set(frame)
            ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            true = np.array([ev.matrix_world @ ev.data.vertices[i].co for i in job["src_vert"]])
            self.assertLess(np.abs(true - job["anim_cloth"][frame - 1]).max(), 1e-5)

    def test_unkeyed_pose_survives(self):
        obj = demo.build(10)
        bpy.context.scene.frame_set(5)
        bone = obj.find_armature().pose.bones["thigh.L"]
        bone.rotation_quaternion = (1, .3, 0, 0)
        bpy.context.view_layer.update()
        before = snapshot()
        extract.build_job(obj, None, [obj], 1, 10)
        self.assertEqual(before, snapshot())

    def test_meaningless_bone_names(self):
        obj = demo.build(10)
        rig = obj.find_armature()
        for i, b in enumerate(rig.data.bones):
            b.name = f"Bone.{i:03d}"
        self.check_demo(obj)
        roles = extract._Rig(obj).role
        for role in ("thigh", "shin", "upper_arm"):
            self.assertEqual(roles.count(role), 2, role)

    def test_detection_ignores_current_pose(self):
        obj = demo.build(40)
        first = self.check_demo(obj).faces
        bpy.context.scene.frame_set(33)
        np.testing.assert_array_equal(first, self.check_demo(obj).faces)

    def test_skirt_with_its_own_root(self):
        """A garment weighted to nothing but its bones is held by their root."""
        obj = demo.build(10)
        rig = obj.find_armature()
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        edit = rig.data.edit_bones
        root = edit.new("skirt_root")
        root.head, root.tail, root.parent = (0, 0, 1), (0, 0, .97), edit["hips"]
        for b in edit:
            if b.name.startswith("skirt_") and b.name.endswith("_0"):
                b.parent = root
        bpy.ops.object.mode_set(mode="OBJECT")
        verts = np.unique([v for f in skirt_faces(obj) for v in obj.data.polygons[f].vertices]).tolist()
        hips = extract._group_weights(obj, "hips")
        waist = [v for v in verts if hips[v] > 0]
        obj.vertex_groups["hips"].remove(waist)
        group(obj, "skirt_root", waist)
        best = self.check_demo(obj)
        self.assertNotIn("skirt_root", best.bones)
        self.assertGreater((extract.build_job(obj, best.faces, [obj], 1, 2)["pin"] > .5).sum(), 40)

    def test_known_naming_styles(self):
        cases = {
            "mixamorig:LeftArm": "arm", "mixamorig:LeftForeArm": "forearm", "mixamorig:LeftUpLeg": "thigh",
            "mixamorig:LeftLeg": "leg", "mixamorig:Head": "head", "J_Bip_L_UpperLeg": "thigh", "J_Bip_C_Hips": "hips",
            "J_Bip_R_LowerArm": "forearm", "J_Sec_L_SkirtSide1_01": None, "upper_arm.L": "upper_arm", "DEF-thigh.L": "thigh",
            "足.L": "thigh", "ひざ.R": "shin", "手首.L": "hand", "足首.L": "foot", "首": "neck", "頭": "head",
            "上半身2": "spine", "前髪1": None, "スカート_0_1": None, "Bip01 L Thigh": "thigh",
        }
        for name, role in cases.items():
            self.assertEqual(extract._name_role(name), role, name)

    def test_rigid_bodies_without_addon(self):
        """Bones owned by dynamic rigid bodies are found through constraints alone."""
        obj = demo.build(12)
        rig = obj.find_armature()
        bpy.ops.object.select_all(action="DESELECT")
        for b in [b for b in rig.data.bones if b.name.startswith("skirt")]:
            box = tube("body_" + b.name, .01, .02, 0, 1, 4)
            box.location = b.head_local
            bpy.context.view_layer.objects.active = box
            bpy.ops.rigidbody.object_add(type="ACTIVE")
            c = box.constraints.new("CHILD_OF")
            c.target, c.subtarget, c.mute = rig, b.name, True
        best = self.check_demo(obj)
        self.assertEqual(best.source, "rigid_body")

    def test_pose_follows_rigid_body_world(self):
        """With a live simulation the user's scene is stepped, then restored."""
        obj = demo.build(12)
        rig = obj.find_armature()
        ball = tube("Weight", .02, .04, 0, 1, 6)
        bpy.context.view_layer.objects.active = ball
        bpy.ops.rigidbody.object_add(type="ACTIVE")
        c = rig.pose.bones["skirt_0_0"].constraints.new("COPY_ROTATION")
        c.target = ball
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.context.scene.frame_set(1)
        before = snapshot()
        job = extract.build_job(obj, None, [obj], 1, 12)
        self.assertEqual(before, snapshot())
        self.assertEqual(len(job["anim_cloth"]), 12)


class OtherSources(unittest.TestCase):
    def test_cloth_modifier_only(self):
        skirt, leg = cloth_and_leg()
        pins = group(skirt, "hold", range(48))
        skirt.modifiers.new("Cloth", "CLOTH").settings.vertex_group_mass = pins.name
        leg.modifiers.new("Collision", "COLLISION")
        best = extract.detect(skirt)[0]
        self.assertEqual((best.source, len(best.faces)), ("cloth_modifier", 240))
        before = snapshot()
        job = extract.build_job(skirt, best.faces, None, 1, 10)
        self.assertEqual(before, snapshot())
        self.assertEqual(int((job["pin"] > .5).sum()), 48)
        np.testing.assert_allclose(job["anim_cloth"][9], job["rest_cloth"], atol=1e-6)     # not simulated
        self.assertAlmostEqual(float(np.ptp(job["anim_body"][:, 0, 0])), .12, 4)

    def test_no_pin_information(self):
        skirt, leg = cloth_and_leg()
        job = extract.build_job(skirt, range(240), [leg], 1, 3)
        held = job["rest_cloth"][job["pin"] > .5]
        self.assertEqual(len(held), 24)
        self.assertGreater(held[:, 2].min(), .99)
        self.assertIn("top edge", job["notes"])

    def test_chosen_group_and_material(self):
        skirt, leg = cloth_and_leg()
        group(skirt, "Part A", range(24 * 6))
        for name in ("Plain", "Silk"):
            skirt.data.materials.append(bpy.data.materials.new(name))
        for p in skirt.data.polygons:
            p.material_index = p.index % 2
        self.assertEqual(len(extract.detect(skirt)), 0)
        best = extract.detect(skirt, vertex_group="Part A")[0]
        self.assertEqual((best.source, len(best.faces)), ("vertex_group", 24 * 5))
        self.assertEqual(len(extract.detect(skirt, material="Silk")[0].faces), 120)
        with self.assertRaises(extract.ExtractError):
            extract.detect(skirt, vertex_group="nope")
        job = extract.build_job(skirt, best.faces, [leg], 1, 2)
        self.assertEqual(len(job["src_faces"]), 120)

    def test_named_vertex_group(self):
        skirt, _ = cloth_and_leg()
        group(skirt, "Skirt", range(24 * 11))
        self.assertEqual(extract.detect(skirt)[0].source, "vertex_group")


class Transforms(unittest.TestCase):
    def test_parents_scale_units_and_mirroring(self):
        skirt, leg = cloth_and_leg()
        scene = bpy.context.scene
        scene.unit_settings.system, scene.unit_settings.scale_length = "METRIC", .01
        root = bpy.data.objects.new("Root", None)
        scene.collection.objects.link(root)
        root.scale = (100, 100, 130)
        root.keyframe_insert("rotation_euler", frame=1)
        root.rotation_euler = Euler((0, 0, 1.0))
        root.keyframe_insert("rotation_euler", frame=10)
        for o in (skirt, leg):
            o.parent = root
        skirt.scale = (-1, 1, .9)
        skirt.matrix_parent_inverse = Matrix.Translation((0, 0, .02))
        scene.frame_set(4)
        before = snapshot()
        job = extract.build_job(skirt, range(240), [leg], 1, 10)
        self.assertEqual(before, snapshot())
        self.assertAlmostEqual(job["unit_scale"], .01, 6)
        self.assertAlmostEqual(float(np.ptp(job["rest_cloth"][:, 2])), .5 * .9 * 1.3, 4)
        for frame in (1, 7, 10):
            scene.frame_set(frame)
            true = np.array([skirt.matrix_world @ skirt.data.vertices[i].co for i in job["src_vert"]]) * .01
            self.assertLess(np.abs(true - job["anim_cloth"][frame - 1]).max(), 1e-5)
        self.assertEqual(outward(job), 1.0)               # negative scale must not turn the cloth inside out

    def test_shape_keys_and_modifiers(self):
        skirt, leg = cloth_and_leg()
        skirt.shape_key_add(name="Basis")
        wide = skirt.shape_key_add(name="Wide")
        for i, v in enumerate(skirt.data.vertices):
            wide.data[i].co = v.co * 1.2
        wide.value = 0
        wide.keyframe_insert("value", frame=1)
        wide.value = 1
        wide.keyframe_insert("value", frame=10)
        twist = skirt.modifiers.new("Twist", "SIMPLE_DEFORM")
        twist.deform_axis, twist.angle = "Z", .5
        skirt.modifiers.new("Thick", "SOLIDIFY").thickness = .01
        skirt.modifiers.new("Smooth", "SUBSURF")
        before = snapshot()
        job = extract.build_job(skirt, range(240), [leg], 1, 10)
        self.assertEqual(before, snapshot())
        skirt.modifiers["Thick"].show_viewport = skirt.modifiers["Smooth"].show_viewport = False
        bpy.context.scene.frame_set(10)
        ev = skirt.evaluated_get(bpy.context.evaluated_depsgraph_get())
        true = np.array([ev.data.vertices[i].co for i in job["src_vert"]])
        self.assertLess(np.abs(true - job["anim_cloth"][9]).max(), 1e-5)

    def test_earlier_result_is_ignored(self):
        skirt, leg = cloth_and_leg()
        first = extract.build_job(skirt, range(240), [leg], 1, 3)
        old = skirt.modifiers.new("Hybrid Cloth", "MESH_CACHE")            # an applied result
        old.cache_format, old.filepath = "PC2", os.path.join(bpy.app.tempdir, "gone.pc2")
        again = extract.build_job(skirt, range(240), [leg], 1, 3)
        np.testing.assert_array_equal(first["anim_cloth"], again["anim_cloth"])
        self.assertIn("Hybrid Cloth", skirt.modifiers)

    def test_mirror_modifier(self):
        skirt, leg = cloth_and_leg()
        half = leg.data
        leg.data = half.copy()
        leg.modifiers.new("Mirror", "MIRROR").use_axis = (False, True, False)
        self.assertTrue(len(extract.build_job(skirt, range(240), [leg], 1, 2)["faces_body"]))
        skirt.modifiers.new("Mirror", "MIRROR")
        before = snapshot()
        with self.assertRaisesRegex(extract.ExtractError, "Mirror"):
            extract.build_job(skirt, range(240), [leg], 1, 2)
        self.assertEqual(before, snapshot())               # clean after a failure too

    def test_edit_mode(self):
        skirt, leg = cloth_and_leg()
        bpy.context.view_layer.objects.active = skirt
        bpy.ops.object.mode_set(mode="EDIT")
        before = snapshot()
        job = extract.build_job(skirt, range(240), [leg], 1, 2)
        self.assertEqual((before, skirt.mode), (snapshot(), "EDIT"))
        self.assertEqual(len(job["faces_cloth"]), 480)


class Geometry(unittest.TestCase):
    def test_several_bodies_and_reach(self):
        skirt, leg = cloth_and_leg()
        other = tube("Other", .05, .9, .6, 6, 12)
        other.location.x = -.12
        far = tube("Far", .3, 5, 4, 6, 12)
        job = extract.build_job(skirt, range(240), [leg, other, far], 1, 4)
        self.assertLess(job["rest_body"][:, 2].max(), 1.5)
        self.assertGreater((job["rest_body"][:, 0] < -.13).sum(), 5)
        self.assertGreater(job["rest_body"][:, 2].min(), .1)              # the foot is out of reach

    def test_repairs_bad_faces(self):
        skirt, leg = cloth_and_leg()
        verts = [tuple(v.co) for v in skirt.data.vertices]
        faces = [tuple(p.vertices) for p in skirt.data.polygons]
        n = len(verts)
        shifted = [Vector(v) + Vector((1e-5, 0, 0)) for v in verts[:48]]
        faces += [(n + a, n + b, n + c, n + d) for a, b, c, d in faces[:24]]              # repeated layer
        faces += [(0, 1, n + 1), (5, 6, 6 + n)]                                            # needles
        bad = mesh_object("Bad", verts + [tuple(v) for v in shifted], faces)
        job = extract.build_job(bad, range(len(faces)), [leg], 1, 2)
        self.assertEqual(len(job["faces_cloth"]), 480)
        self.assertEqual(len(job["rest_cloth"]), n)

    def test_unpinned_bits_are_dropped(self):
        skirt, leg = cloth_and_leg()
        verts = [tuple(v.co) for v in skirt.data.vertices] + [(.4, 0, .7), (.45, 0, .7), (.4, .05, .7)]
        n = len(verts)
        faces = [tuple(p.vertices) for p in skirt.data.polygons] + [(n - 3, n - 2, n - 1)]
        obj = mesh_object("Bits", verts, faces)
        group(obj, "Pin", range(24))
        job = extract.build_job(obj, range(len(faces)), [leg], 1, 2, pin_group="Pin")
        self.assertEqual(len(job["rest_cloth"]), n - 3)
        self.assertIn("left to the rig", job["notes"])

    def test_simplify_keeps_borders_and_pins(self):
        skirt, leg = cloth_and_leg(rings=80, sides=120)
        group(skirt, "Pin", range(120 * 5))
        job = extract.build_job(skirt, range(9600), [leg], 1, 2, pin_group="Pin", max_faces=3000)
        self.assertTrue(job["simplified"])
        self.assertLessEqual(len(job["faces_cloth"]), 3000)
        self.assertGreater(len(job["faces_cloth"]), 2800)
        z, pin, p = job["rest_cloth"][:, 2], job["pin"] > .5, job["rest_cloth"]
        line = z[pin].min()
        self.assertAlmostEqual(line, 1 - .5 * 4 / 80, 5)                  # last pinned row survives
        edge, count = np.unique(extract._edges(job["faces_cloth"]), axis=0, return_counts=True)
        self.assertLessEqual(count.max(), 2)
        rim = np.unique(edge[count == 1])
        self.assertTrue(np.all((np.abs(z[rim] - 1) < 1e-6) | (np.abs(z[rim] - .5) < 1e-6)))
        radius = np.linalg.norm(p[job["faces_cloth"]].mean(1)[:, :2], axis=1)
        height = p[job["faces_cloth"]].mean(1)[:, 2]
        self.assertLess(np.abs(radius - (.2 + .1 * (1 - height) / .5)).max(), .004)
        self.assertEqual(outward(job), 1.0)


class Validation(unittest.TestCase):
    def setUp(self):
        skirt, leg = cloth_and_leg()
        self.job = extract.build_job(skirt, range(240), [leg], 1, 3)

    def broken(self, pattern, **change):
        with self.assertRaisesRegex(extract.JobError, pattern):
            extract.validate_job({**self.job, **change})

    def test_accepts_good_job_and_npz(self):
        self.assertEqual(extract.validate_job(self.job), [])
        path = os.path.join(bpy.app.tempdir, "job.npz")
        np.savez(path, **self.job)
        with np.load(path) as z:
            self.assertEqual(extract.validate_job(dict(z)), [])

    def test_rejects(self):
        j = self.job
        nan = j["anim_cloth"].copy()
        nan[1, 3, 2] = np.nan
        self.broken("NaN", anim_cloth=nan)
        self.broken("duplicate", faces_cloth=np.concatenate([j["faces_cloth"], j["faces_cloth"][:1, ::-1]]))
        self.broken("pinned", pin=np.zeros_like(j["pin"]))
        self.broken("every cloth", pin=np.ones_like(j["pin"]))
        self.broken("shape", anim_body=j["anim_body"][:2])
        self.broken("outside", faces_body=j["faces_body"] + len(j["rest_body"]))
        with self.assertRaisesRegex(extract.JobError, "missing: pin"):
            extract.validate_job({k: v for k, v in j.items() if k != "pin"})
        fin = np.concatenate([j["faces_cloth"], [[*j["faces_cloth"][0][:2], len(j["rest_cloth"]) - 1]]])
        self.assertIn("more than two", " ".join(extract.validate_job({**j, "faces_cloth": fin})))

    def test_errors_for_users(self):
        skirt, leg = cloth_and_leg()
        for args in ((skirt, [], [leg], 1, 2), (skirt, range(240), [leg], 5, 1), (skirt, range(999), [leg], 1, 2),
                     (skirt, range(240), None, 1, 2), (skirt, None, [leg], 1, 2)):
            with self.assertRaises(extract.ExtractError):
                extract.build_job(*args)


if __name__ == "__main__":
    result = unittest.main(argv=["test_extract"], exit=False, verbosity=2).result
    sys.stdout.flush()
    if not result.wasSuccessful():
        raise SystemExit(1)
