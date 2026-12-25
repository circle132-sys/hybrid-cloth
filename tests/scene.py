# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural demo scene: a capsule figure with a skirt, stepping and kicking.

    blender -b --factory-startup -P tests/scene.py -- --save demo.blend

The original animation deliberately pushes the legs through the skirt, because
the skirt bones are not animated. Everything is generated; no assets are used.
"""

import argparse
import math
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

FRAMES = 120
FPS = 30
NAME = "HC_Demo"

# name: (parent, head, tail, capsule radius)
BODY_BONES = {
    "hips": (None, (0, 0, 0.90), (0, 0, 1.00), 0.0),
    "spine": ("hips", (0, 0, 1.00), (0, 0, 1.32), 0.115),
    "head": ("spine", (0, 0, 1.46), (0, 0, 1.58), 0.095),
}
for _side, _x in (("L", 1), ("R", -1)):
    BODY_BONES.update({
        f"thigh.{_side}": ("hips", (0.085 * _x, 0, 0.90), (0.085 * _x, 0, 0.48), 0.068),
        f"shin.{_side}": (f"thigh.{_side}", (0.085 * _x, 0, 0.48), (0.085 * _x, 0, 0.08), 0.048),
        f"upper_arm.{_side}": ("spine", (0.17 * _x, 0, 1.33), (0.42 * _x, 0, 1.24), 0.036),
        f"forearm.{_side}": (f"upper_arm.{_side}", (0.42 * _x, 0, 1.24), (0.64 * _x, 0, 1.16), 0.030),
    })

SKIRT_CHAINS = 8
SKIRT_RINGS = 14
SKIRT_SEGMENTS = 48
SKIRT_TOP, SKIRT_BOTTOM = 1.00, 0.54


def _skirt_radius(t):
    """Horizontal radius at t=0 (waist) .. 1 (hem)."""
    return 0.158 + 0.165 * t ** 0.8


def _capsule(head, tail, radius, segments=18, cap=5):
    """Closed quad/tri capsule around the head-tail segment."""
    head, tail = Vector(head), Vector(tail)
    axis = tail - head
    turn = Vector((0, 0, 1)).rotation_difference(axis.normalized())
    rows = []
    for i in range(1, cap + 1):
        a = -math.pi / 2 + (math.pi / 2) * i / cap
        rows.append((radius * math.cos(a), radius * math.sin(a)))
    for i in range(1, 6):
        rows.append((radius, axis.length * i / 6))
    for i in range(cap):
        a = (math.pi / 2) * i / cap
        rows.append((radius * math.cos(a), axis.length + radius * math.sin(a)))

    verts = [head + turn @ Vector((0, 0, -radius))]
    for r, z in rows:
        for s in range(segments):
            a = 2 * math.pi * s / segments
            verts.append(head + turn @ Vector((r * math.cos(a), r * math.sin(a), z)))
    verts.append(head + turn @ Vector((0, 0, axis.length + radius)))

    faces = []
    for s in range(segments):
        n = (s + 1) % segments
        faces.append((0, 1 + n, 1 + s))
        for r in range(len(rows) - 1):
            a, b = 1 + r * segments, 1 + (r + 1) * segments
            faces.append((a + s, a + n, b + n, b + s))
        last = 1 + (len(rows) - 1) * segments
        faces.append((last + s, last + n, len(verts) - 1))
    return verts, faces


def _skirt():
    """Return verts, faces and per-vertex (angle, t)."""
    verts, faces, where = [], [], []
    for r in range(SKIRT_RINGS + 1):
        t = r / SKIRT_RINGS
        z = SKIRT_TOP + (SKIRT_BOTTOM - SKIRT_TOP) * t
        for s in range(SKIRT_SEGMENTS):
            a = 2 * math.pi * s / SKIRT_SEGMENTS
            rad = _skirt_radius(t)
            verts.append(Vector((rad * math.cos(a), rad * math.sin(a), z)))
            where.append((a, t))
    for r in range(SKIRT_RINGS):
        for s in range(SKIRT_SEGMENTS):
            n = (s + 1) % SKIRT_SEGMENTS
            a, b = r * SKIRT_SEGMENTS, (r + 1) * SKIRT_SEGMENTS
            faces.append((b + s, b + n, a + n, a + s))
    return verts, faces, where


def _material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    return mat


def _make_rig(scene):
    data = bpy.data.armatures.new(NAME + "_Rig")
    rig = bpy.data.objects.new(NAME + "_Rig", data)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    edit = data.edit_bones
    for name, (parent, head, tail, _radius) in BODY_BONES.items():
        bone = edit.new(name)
        bone.head, bone.tail, bone.roll = head, tail, 0.0
        if parent:
            bone.parent = edit[parent]
    middle = (SKIRT_TOP + SKIRT_BOTTOM) / 2
    for c in range(SKIRT_CHAINS):
        a = 2 * math.pi * c / SKIRT_CHAINS
        out = Vector((math.cos(a), math.sin(a), 0))
        points = [out * _skirt_radius(t) + Vector((0, 0, z))
                  for t, z in ((0, SKIRT_TOP), (0.5, middle), (1, SKIRT_BOTTOM))]
        parent = edit["hips"]
        for i in range(2):
            bone = edit.new(f"skirt_{c}_{i}")
            bone.head, bone.tail = points[i], points[i + 1]
            bone.parent = parent
            parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def _make_mesh(scene, rig):
    verts, faces, slots, weights = [], [], [], {}

    def add(new_verts, new_faces, slot):
        base = len(verts)
        verts.extend(new_verts)
        faces.extend(tuple(i + base for i in f) for f in new_faces)
        slots.extend([slot] * len(new_faces))
        return base

    pelvis = _capsule((-0.055, 0, 0.93), (0.055, 0, 0.93), 0.095)
    base = add(*pelvis, 0)
    weights["hips"] = [(base + i, 1.0) for i in range(len(pelvis[0]))]
    for name, (_parent, head, tail, radius) in BODY_BONES.items():
        if radius:
            part = _capsule(head, tail, radius)
            base = add(*part, 0)
            weights[name] = [(base + i, 1.0) for i in range(len(part[0]))]

    skirt_verts, skirt_faces, where = _skirt()
    base = add(skirt_verts, skirt_faces, 1)
    for i, (angle, t) in enumerate(where):
        v = base + i
        if t < 0.1:                                 # waistband follows the hips
            weights["hips"].append((v, 1.0))
            continue
        spot = angle / (2 * math.pi) * SKIRT_CHAINS
        c = int(spot) % SKIRT_CHAINS
        side = spot - int(spot)
        low = min(1.0, max(0.0, (t - 0.35) / 0.3))
        for chain, w in ((c, 1 - side), ((c + 1) % SKIRT_CHAINS, side)):
            for level, k in ((0, 1 - low), (1, low)):
                if w * k > 1e-4:
                    weights.setdefault(f"skirt_{chain}_{level}", []).append((v, w * k))

    mesh = bpy.data.meshes.new(NAME)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(_material("Skin", (0.80, 0.62, 0.52)))
    mesh.materials.append(_material("Skirt_Cotton", (0.12, 0.25, 0.60)))
    mesh.polygons.foreach_set("material_index", slots)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    mesh.update()

    obj = bpy.data.objects.new(NAME, mesh)
    scene.collection.objects.link(obj)
    for name, pairs in weights.items():
        group = obj.vertex_groups.new(name=name)
        for v, w in pairs:
            group.add([v], w, "REPLACE")
    obj.parent = rig
    obj.modifiers.new("Armature", "ARMATURE").object = rig
    return obj


def _turn(pose_bone, axis, degrees):
    """Rotate a pose bone about an armature-space axis."""
    rest = pose_bone.bone.matrix_local.to_quaternion()
    turn = Quaternion(axis, math.radians(degrees))
    pose_bone.rotation_mode = "QUATERNION"
    pose_bone.rotation_quaternion = rest.inverted() @ turn @ rest


def _animate(rig, frames):
    """Step in place with growing knee lifts, a hip twist and a side sway."""
    pose = rig.pose.bones
    for f in range(1, frames + 1, 2):
        time = (f - 1) / FPS
        ramp = min(1.0, time / 0.5)
        ramp *= ramp * (3 - 2 * ramp)
        beat = 2 * math.pi * time * 0.7
        for side, phase in (("L", 0.0), ("R", math.pi)):
            lift = max(0.0, math.sin(beat + phase)) ** 1.5 * ramp * (45 + 25 * time / (frames / FPS))
            _turn(pose[f"thigh.{side}"], (1, 0, 0), -lift + 8 * ramp * math.sin(beat + phase + 1.0))
            _turn(pose[f"shin.{side}"], (1, 0, 0), 1.1 * lift)
            _turn(pose[f"upper_arm.{side}"], (0, 0, 1), -18 * ramp * math.sin(beat + phase))
        _turn(pose["hips"], (0, 0, 1), 16 * ramp * math.sin(beat))
        hips = pose["hips"]
        shift = Vector((0.05 * math.sin(beat), 0, 0.015 * math.cos(2 * beat) - 0.015)) * ramp
        hips.location = hips.bone.matrix_local.to_quaternion().inverted() @ shift
        names = ["hips"] + [f"{b}.{s}" for b in ("thigh", "shin", "upper_arm") for s in "LR"]
        for name in names:
            pose[name].keyframe_insert("rotation_quaternion", frame=f)
        hips.keyframe_insert("location", frame=f)


def build(frames=FRAMES, clear=True):
    """Create the scene and return the character mesh object."""
    if clear:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 1, frames
    rig = _make_rig(scene)
    obj = _make_mesh(scene, rig)
    _animate(rig, frames)

    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.location = (1.35, -2.6, 1.05)
    camera.rotation_euler = (Vector((0, 0, 0.80)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(camera)
    scene.camera = camera
    light = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    light.data.energy = 3.0
    light.matrix_world = Matrix.Rotation(math.radians(40), 4, (1, 0.5, 0))
    scene.collection.objects.link(light)

    for other in bpy.context.view_layer.objects:
        other.select_set(other == obj)
    bpy.context.view_layer.objects.active = obj
    scene.frame_set(1)
    return obj


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="scene.py")
    parser.add_argument("--save", help="write the scene to this .blend file")
    parser.add_argument("--frames", type=int, default=FRAMES)
    args = parser.parse_args(argv)
    obj = build(args.frames)
    print(f"Demo scene: object {obj.name!r}, {len(obj.data.vertices)} vertices, {args.frames} frames")
    if args.save:
        import os
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.save))


if __name__ == "__main__":
    main()
