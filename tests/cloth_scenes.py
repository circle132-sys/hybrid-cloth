# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural cloth jobs used by the tests and the solver comparison (numpy only).

A capsule figure wears a cone skirt.  Every scene is made here, no asset is needed.
"""

import numpy as np

NAMES = ("slow", "whip", "squat", "layers")

# name: (parent, head, tail, radius)
BONES = {
    "torso": (None, (0, 0, 0.93), (0, 0, 1.32), 0.12),
    "thigh_l": ("torso", (0.09, 0, 0.90), (0.09, 0, 0.50), 0.075),
    "shin_l": ("thigh_l", (0.09, 0, 0.50), (0.09, 0, 0.08), 0.055),
    "thigh_r": ("torso", (-0.09, 0, 0.90), (-0.09, 0, 0.50), 0.075),
    "shin_r": ("thigh_r", (-0.09, 0, 0.50), (-0.09, 0, 0.08), 0.055),
    "arm_l": ("torso", (0.17, 0, 1.32), (0.42, 0, 1.32), 0.04),
    "hand_l": ("arm_l", (0.42, 0, 1.32), (0.70, 0, 1.32), 0.035),
    "arm_r": ("torso", (-0.17, 0, 1.32), (-0.42, 0, 1.32), 0.04),
    "hand_r": ("arm_r", (-0.42, 0, 1.32), (-0.70, 0, 1.32), 0.035),
}


def rotation(axis, angle):
    """Rotation matrix about x, y or z, angle in degrees."""
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def capsule(head, tail, radius, sides=16, rings=9):
    """Closed triangle mesh around a bone."""
    head, tail = np.asarray(head, float), np.asarray(tail, float)
    axis = tail - head
    length = np.linalg.norm(axis)
    z = axis / length
    x = np.cross(z, [0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    profile = [(-radius * np.cos(t), radius * np.sin(t)) for t in np.linspace(0, np.pi / 2, 5)[1:]]
    profile += [(h, radius) for h in np.linspace(0, length, rings)[1:-1]]
    profile += [(length + radius * np.sin(t), radius * np.cos(t)) for t in np.linspace(0, np.pi / 2, 5)[:-1]]
    angles = np.arange(sides) * 2 * np.pi / sides
    verts = [head - z * radius]
    for h, r in profile:
        verts += [head + z * h + r * (np.cos(a) * x + np.sin(a) * y) for a in angles]
    verts.append(tail + z * radius)
    faces = [(0, 1 + (i + 1) % sides, 1 + i) for i in range(sides)]
    faces += grid_faces(len(profile), sides, 1)
    last, base = len(verts) - 1, 1 + (len(profile) - 1) * sides
    faces += [(last, base + i, base + (i + 1) % sides) for i in range(sides)]
    return np.array(verts), np.array(faces)


def grid_faces(rows, sides, first=0):
    """Triangles of a tube made of ``rows`` rings."""
    faces = []
    for r in range(rows - 1):
        for i in range(sides):
            a, b = first + r * sides + i, first + r * sides + (i + 1) % sides
            faces += [(a, b, b + sides), (a, b + sides, a + sides)]
    return faces


def cone(top, bottom, radius_top, radius_bottom, rows, sides):
    """Open skirt, first row at the waist."""
    t = np.linspace(0, 1, rows)
    angles = np.arange(sides) * 2 * np.pi / sides
    r = radius_top + (radius_bottom - radius_top) * t
    z = top + (bottom - top) * t
    ring = np.stack([np.cos(angles), np.sin(angles)], 1)
    verts = [np.column_stack([ring * a, np.full(sides, b)]) for a, b in zip(r, z)]
    return np.concatenate(verts), np.array(grid_faces(rows, sides))


def ease(t, start, length):
    """0 to 1 between start and start + length."""
    x = np.clip((t - start) / length, 0, 1)
    return x * x * (3 - 2 * x)


def pose(name, t, strength=1.0):
    """Root rotation, root offset and local joint rotations at time t (seconds).

    ``strength`` scales the swing, the turn or the depth of the squat.
    """
    wave = lambda hz: strength * np.sin(2 * np.pi * hz * t)
    fade = ease(t, 0, 0.5)
    root, offset, joints = np.eye(3), np.zeros(3), {}
    if name == "slow":
        root = rotation("z", 15 * wave(0.4))
        offset = np.array([0.05 * wave(0.4), 0, 0])
        joints = {"thigh_l": rotation("x", 20 * wave(0.5)), "thigh_r": rotation("x", -20 * wave(0.5))}
    elif name == "whip":
        turn = 180 * ease(t, 0.8, 0.35) + 180 * ease(t, 1.8, 0.35) - 360 * ease(t, 2.9, 0.5) + 180 * ease(t, 4.1, 0.3)
        turn *= strength
        kick = 60 * strength * (ease(t, 1.3, 0.2) - ease(t, 1.6, 0.2) + ease(t, 3.5, 0.2) - ease(t, 3.8, 0.2))
        root = rotation("z", turn)
        joints = {"thigh_l": rotation("x", -kick), "shin_l": rotation("x", kick * 0.4)}
    elif name == "squat":
        depth = ease(t, 0.6, 0.6) - ease(t, 2.0, 0.5) + ease(t, 2.9, 0.4) - ease(t, 4.2, 0.5)
        depth *= strength
        root = rotation("x", 25 * depth)
        offset = np.array([0, 0.0, -0.46 * depth])
        for side in "lr":
            joints["thigh_" + side] = rotation("x", -115 * depth)
            joints["shin_" + side] = rotation("x", 125 * depth)
            sign = 1 if side == "l" else -1
            joints["arm_" + side] = rotation("x", -70 * depth) @ rotation("y", sign * 75 * depth)
    elif name == "layers":
        root = rotation("z", 40 * fade * wave(0.8))
        offset = np.array([0, 0, 0.03 * fade * wave(1.6)])
        joints = {
            "thigh_l": rotation("x", -35 * fade * max(0, wave(0.8))),
            "thigh_r": rotation("x", -35 * fade * max(0, -wave(0.8))),
        }
    return root, offset, joints


def make(name, frames=150, fps=30.0, sides=64, rows=16, strength=1.0):
    """Build the job dict of one scene."""
    parts, rest, faces, bone_of = [], [], [], []
    first = 0
    for i, (key, (_, head, tail, radius)) in enumerate(BONES.items()):
        v, f = capsule(head, tail, radius)
        parts.append(key)
        rest.append(v)
        faces.append(f + first)
        bone_of += [i] * len(v)
        first += len(v)
    rest_body, faces_body, bone_of = np.concatenate(rest), np.concatenate(faces), np.array(bone_of)

    cloth, faces_cloth = cone(1.0, 0.60, 0.128, 0.30, rows, sides)
    pin = np.zeros(len(cloth))
    pin[: 2 * sides] = 1
    if name == "layers":
        outer, more = cone(1.0, 0.64, 0.140, 0.33, rows, sides)
        faces_cloth = np.concatenate([faces_cloth, more + len(cloth)])
        cloth, pin = np.concatenate([cloth, outer]), np.concatenate([pin, pin])

    heads = {k: np.array(b[1], float) for k, b in BONES.items()}
    anim_body = np.empty((frames, len(rest_body), 3), np.float32)
    anim_cloth = np.empty((frames, len(cloth), 3), np.float32)
    for k in range(frames):
        root, offset, joints = pose(name, k / fps, strength)
        world = {}
        for i, key in enumerate(parts):
            parent = BONES[key][0]
            if parent is None:
                r, h = root, heads[key] + offset
            else:
                pr, ph = world[parent]
                r, h = pr @ joints.get(key, np.eye(3)), ph + pr @ (heads[key] - heads[parent])
            world[key] = (r, h)
            mine = bone_of == i
            anim_body[k, mine] = (rest_body[mine] - heads[key]) @ r.T + h
        r, h = world["torso"]
        anim_cloth[k] = (cloth - heads["torso"]) @ r.T + h
    limb = np.isin(bone_of, [i for i, k in enumerate(parts) if k.startswith(("arm", "hand"))])
    return {
        "rest_cloth": cloth,
        "faces_cloth": faces_cloth.astype(np.int32),
        "rest_body": rest_body,
        "faces_body": faces_body.astype(np.int32),
        "anim_cloth": anim_cloth,
        "anim_body": anim_body,
        "pin": pin.astype(np.float32),
        "src_vert": np.arange(len(cloth), dtype=np.int32),
        "src_faces": np.arange(len(faces_cloth), dtype=np.int32),
        "bones": np.array([[b[1], b[2]] for b in BONES.values()], float),
        "limb": limb,
        "fps": float(fps),
        "frame_start": 1,
        "kind": "skirt",
        "simplified": False,
        "material": "default",
    }
