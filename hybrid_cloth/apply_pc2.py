# SPDX-License-Identifier: GPL-3.0-or-later
"""Put a solved garment back on the original mesh, as a point cache (PC2).

The solver works on a cleaned and often simplified copy of the cloth.  Here every vertex
of the original garment, its lining and its trims is bound to the nearest triangle of that
copy and carried along.  The result is a PC2 file plus one Mesh Cache modifier behind the
Armature, limited by a vertex group.  The mesh itself is never changed.
"""

import os
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

NAME = "Hybrid Cloth"           # modifier and vertex group
SOLID, SHELL = NAME + " Thickness", NAME + " Shell"     # the same for real thickness
STATE = "hybrid_cloth_state"    # custom property with what remove() has to restore
CHUNK = 100                     # frames written at a time
LAYER = 0.008                   # metres: closer layers are told apart by their normals
TRIM_NEAR, TRIM_FAR = 0.03, 0.15  # metres: median / largest distance of a trim to the cloth
RIGID_SIZE = 0.03               # metres: trims up to this size keep their shape
LINING_GAP = 0.1                # share of the thickness left free above a lining
OUTSIDE_FADE = 0.3              # seconds: easing where the simulated range ends

# Modifiers that change the number of vertices; a point cache has to come before them.
_TOPOLOGY = {
    "ARRAY", "BEVEL", "BOOLEAN", "BUILD", "DECIMATE", "EDGE_SPLIT", "MASK", "MIRROR", "MULTIRES",
    "REMESH", "SCREW", "SKIN", "SOLIDIFY", "SUBSURF", "TRIANGULATE", "WELD", "WIREFRAME",
}


class ApplyError(RuntimeError):
    """The result cannot be used on this object; the text is shown to the user."""


# ---------------------------------------------------------------- arrays


def _transform(points, matrix):
    return points @ np.swapaxes(matrix[..., :3, :3], -1, -2) + matrix[..., None, :3, 3]


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class _Normals:
    """Area-weighted vertex normals for many frames of one mesh."""

    def __init__(self, faces, count):
        self.faces, self.count = faces, count
        corner = faces.T.ravel()
        order = np.argsort(corner, kind="stable")
        self.face_of = np.tile(np.arange(len(faces)), 3)[order]
        self.used, self.first = np.unique(corner[order], return_index=True)

    def __call__(self, verts):
        a = verts[:, self.faces[:, 0]]
        normal = np.cross(verts[:, self.faces[:, 1]] - a, verts[:, self.faces[:, 2]] - a)
        out = np.zeros((len(verts), self.count, 3))
        out[:, self.used] = np.add.reduceat(normal[:, self.face_of], self.first, axis=1)
        return out / np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-20)


def _frames_on(verts, normals, tris, bary):
    """Origin and 3x3 axes (columns) of the surface at the given triangle points."""
    corners = verts[:, tris]                                    # (N, K, 3, 3)
    origin = np.einsum("kc,nkcx->nkx", bary, corners)
    up = np.einsum("kc,nkcx->nkx", bary, normals[:, tris])
    edge = corners[:, :, 1] - corners[:, :, 0]
    flat = np.cross(edge, corners[:, :, 2] - corners[:, :, 0])
    weak = np.linalg.norm(up, axis=2) < 1e-3                    # opposite normals cancel out
    up[weak] = flat[weak]
    up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-20)
    side = edge - up * np.einsum("nkx,nkx->nk", edge, up)[..., None]
    side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-20)
    return origin, np.stack([side, np.cross(up, side), up], axis=3)


def _barycentric(points, corners):
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    e1, e2, p = b - a, c - a, points - a
    d11, d12, d22 = ((x * y).sum(1) for x, y in ((e1, e1), (e1, e2), (e2, e2)))
    p1, p2 = (p * e1).sum(1), (p * e2).sum(1)
    det = d11 * d22 - d12 * d12
    safe = np.where(det > 1e-20, det, 1)
    v = np.where(det > 1e-20, (d22 * p1 - d12 * p2) / safe, 0)
    w = np.where(det > 1e-20, (d11 * p2 - d12 * p1) / safe, 0)
    out = np.clip(np.stack([1 - v - w, v, w], axis=1), 0, 1)
    return out / out.sum(axis=1, keepdims=True)


class _Binding:
    """Original vertices tied to points on the proxy cloth, exact in the rest pose."""

    def __init__(self, job):
        self.rest = np.asarray(job["rest_cloth"], float)
        self.faces = np.asarray(job["faces_cloth"], np.int64)
        self.free = 1 - np.asarray(job["pin"], float)
        self.normals = _Normals(self.faces, len(self.rest))
        self.tree = BVHTree.FromPolygons(self.rest.tolist(), self.faces.tolist())
        self.verts, self.tri, self.bary, self.local, self.weight = [], [], [], [], []

    def nearest(self, point, normal=None):
        """(position, face, distance); with a normal, prefer the layer facing the same way."""
        point = Vector(point)
        spot, _, face, distance = self.tree.find_nearest(point)
        if spot is None or normal is None:
            return spot, face, distance
        best = None
        for q, n, f, d in self.tree.find_nearest_range(point, distance + LAYER):
            cost = d + (LAYER if n.dot(Vector(normal)) < 0 else 0)
            if best is None or cost < best[3]:
                best = (q, f, d, cost)
        return best[:3] if best else (spot, face, distance)

    def add(self, verts, points, hits):
        """Tie ``points`` to the surface spots in ``hits`` [(position, face), ...]."""
        spots = np.array([list(h[0]) for h in hits])
        tri = self.faces[[h[1] for h in hits]]
        bary = _barycentric(spots, self.rest[tri])
        origin, axes = _frames_on(self.rest[None], self.normals(self.rest[None]), tri, bary)
        self.verts.append(np.asarray(verts))
        self.tri.append(tri)
        self.bary.append(bary)
        self.local.append(np.einsum("kxa,kx->ka", axes[0], points - origin[0]))
        # Pinned cloth follows the rig already.  Easing into it hides the small difference
        # between the simplified copy and the real waistband.
        self.weight.append(_smoothstep((bary * self.free[tri]).sum(1) / 0.5))

    def finish(self):
        empty = {"verts": (0,), "tri": (0, 3), "bary": (0, 3), "local": (0, 3), "weight": (0,)}
        for name, shape in empty.items():
            parts = getattr(self, name)
            kind = np.int64 if name in ("verts", "tri") else float
            setattr(self, name, np.concatenate(parts) if parts else np.zeros(shape, kind))

    def pose(self, verts):
        origin, axes = _frames_on(verts, self.normals(verts), self.tri, self.bary)
        return origin + np.einsum("nkxa,ka->nkx", axes, self.local)


# ---------------------------------------------------------------- reading the object


def _moves(obj):
    """Could the object's own transform change over time?  Pose animation does not count."""
    seen = set()
    while obj is not None and obj not in seen:
        seen.add(obj)
        if obj.constraints or obj.rigid_body or (obj.parent and obj.parent_type != "OBJECT"):
            return True
        data = obj.animation_data
        if data:
            if data.nla_tracks or any(not d.data_path.startswith(("pose.", "modifiers["))
                                      for d in data.drivers):
                return True
            if data.action:
                try:
                    curves = [c for layer in data.action.layers for strip in layer.strips
                              for bag in strip.channelbags for c in bag.fcurves]
                except AttributeError:
                    return True
                if any(not c.data_path.startswith(("pose.", "modifiers[")) for c in curves):
                    return True
        obj = obj.parent
    return False


def _matrices(obj, start, count, unit):
    """Local-to-world matrices in metres: one, or one per frame when the object moves."""
    scene = bpy.context.scene
    scale = np.diag([unit, unit, unit, 1.0])

    def now():
        graph = bpy.context.evaluated_depsgraph_get()
        return scale @ np.array(obj.evaluated_get(graph).matrix_world, float)

    if not _moves(obj):
        bpy.context.view_layer.update()
        out = now()[None]
    else:
        frame, sub = scene.frame_current, scene.frame_subframe
        out = []
        try:
            for k in range(count):
                scene.frame_set(start + k)
                out.append(now())
        finally:
            scene.frame_set(frame, subframe=sub)
        out = np.array(out)
        if np.abs(out - out[0]).max() < 1e-7:
            out = out[:1]
    if (np.abs(np.linalg.det(out[:, :3, :3])) < 1e-12).any():
        raise ApplyError(f"'{obj.name}' has a scale of zero")
    return out


def _rest_points(obj, job, matrix):
    """World positions of all vertices in the pose that ``rest_cloth`` was taken in."""
    mesh = obj.data
    flat = np.empty(len(mesh.vertices) * 3, np.float32)
    if mesh.shape_keys:
        mesh.shape_keys.reference_key.data.foreach_get("co", flat)
    else:
        mesh.vertices.foreach_get("co", flat)
    local = flat.reshape(-1, 3).astype(float)
    index = np.asarray(job["src_vert"], np.int64)
    if len(index) and (index.min() < 0 or index.max() >= len(local)):
        raise ApplyError(f"'{obj.name}' has changed since it was simulated; run it again")
    target = np.asarray(job["rest_cloth"], float)

    def error(points):
        return float(np.median(np.linalg.norm(points[index] - target, axis=1)))

    points = _transform(local, matrix)
    if error(points) > 1e-3:
        # The rest pose was sampled with another object transform, e.g. a bone parent.
        known = np.c_[local[index], np.ones(len(index))]
        fit, _, rank, _ = np.linalg.lstsq(known, target, rcond=1e-6)
        moved = np.c_[local, np.ones(len(local))] @ fit
        if rank == 4 and error(moved) < error(points):
            points = moved
    if error(points) > 0.01:
        raise ApplyError(f"'{obj.name}' no longer matches the simulated cloth; run it again")
    return points


def _pieces(faces, points):
    """Split polygons (vertex index lists) into connected pieces; seams count as connected."""
    ids = {}
    place = [ids.setdefault(tuple(p), len(ids)) for p in np.round(points, 4).tolist()]
    parent = list(range(len(ids)))

    def top(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for face in faces:
        for v in face[1:]:
            parent[top(place[face[0]])] = top(place[v])
    out = {}
    for face in faces:
        out.setdefault(top(place[face[0]]), set()).update(face)
    return [sorted(p) for p in out.values()]


def _cloth_share(obj, garment, free):
    """How much of each vertex's rigging belongs to the groups that move the cloth."""
    count = len(obj.data.vertices)
    armature = obj.find_armature()
    names = set(armature.data.bones.keys()) if armature else set()
    groups = {g.index for g in obj.vertex_groups if g.name in names}
    rows = [(v.index, g.group, g.weight) for v in obj.data.vertices for g in v.groups
            if g.group in groups and g.weight > 1e-4]
    if not rows:
        return np.zeros(count)
    vert, group, weight = (np.array(x) for x in zip(*rows))
    size = group.max() + 1
    everywhere = np.bincount(group, weight, size)
    loose = np.zeros(count, bool)
    loose[garment[free]] = True
    on_cloth = np.bincount(group, weight * loose[vert], size)
    # Lining and trims share these bones, so a small part of the weight is enough.
    mine = on_cloth > 0.1 * np.maximum(everywhere, 1e-9)
    total = np.bincount(vert, weight, count)
    return np.bincount(vert, weight * mine[group], count) / np.maximum(total, 1e-9)


def _bind(obj, job, points, mirrored):
    """Returns (exact vertex numbers, their proxy points, _Binding for everything else)."""
    mesh = obj.data
    polygons = [list(p.vertices) for p in mesh.polygons]
    chosen = np.asarray(job["src_faces"], np.int64)
    if len(chosen) and chosen.max() >= len(polygons):
        raise ApplyError(f"'{obj.name}' has changed since it was simulated; run it again")
    garment = np.unique([v for i in chosen.tolist() for v in polygons[i]]).astype(np.int64)
    binding = _Binding(job)
    if job.get("simplified"):
        exact = proxy = np.zeros(0, np.int64)
    else:
        exact, proxy = np.asarray(job["src_vert"], np.int64), np.arange(len(job["src_vert"]))
    done = np.zeros(len(points), bool)
    done[exact] = True

    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape(-1, 3)
    normals = _Normals(tris, len(points))(points[None])[0] * (-1 if mirrored else 1)

    rest = garment[~done[garment]]
    if len(rest):
        hits = [binding.nearest(points[v], normals[v]) for v in rest.tolist()]
        near = [i for i, h in enumerate(hits) if h[0] is not None and h[2] < TRIM_NEAR]
        if near:
            binding.add(rest[near], points[rest[near]], [hits[i] for i in near])
        done[rest] = True

    # Lining, duplicated layers, buttons and bows.
    follow = job.get("src_follow")
    extra = [] if follow is None else np.asarray(follow, np.int64).ravel().tolist()
    if not extra:                           # hand-picked cloth: look for them here
        spots = [binding.nearest(points[v]) for v in garment.tolist()]
        free = np.array([s[0] is not None and binding.free[binding.faces[s[1]]].min() > 0.5
                         for s in spots])
        share = _cloth_share(obj, garment, free)
        inside = set(chosen.tolist())
        extra = [i for i, p in enumerate(polygons) if i not in inside and share[p].max() > 0.05]
    for piece in _pieces([polygons[i] for i in extra], points):
        piece = np.array([v for v in piece if not done[v]], np.int64)
        if not len(piece):
            continue
        hits = [binding.nearest(points[v]) for v in piece.tolist()]
        distance = np.array([h[2] if h[0] is not None else np.inf for h in hits])
        if np.median(distance) >= TRIM_NEAR or distance.max() >= TRIM_FAR:
            continue                        # too far away: leave it to the rig
        if np.ptp(points[piece], axis=0).max() <= RIGID_SIZE:
            hits = [hits[int(distance.argmin())]] * len(piece)
        binding.add(piece, points[piece], hits)
        done[piece] = True
    binding.finish()
    return exact, proxy, binding


# ---------------------------------------------------------------- writing


def _write(path, count, verts, matrices, exact, proxy, binding):
    """PC2 with local coordinates; vertices outside the group stay zero."""
    back = np.linalg.inv(matrices)
    draft = path + ".tmp"
    with open(draft, "wb") as handle:
        handle.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, count, 0.0, 1.0, len(verts)))
        for k in range(0, len(verts), CHUNK):
            block = np.asarray(verts[k:k + CHUNK], float)
            matrix = back[k:k + CHUNK] if len(back) > 1 else np.repeat(back, len(block), 0)
            out = np.zeros((len(block), count, 3), "<f4")
            out[:, exact] = _transform(block[:, proxy], matrix)
            if len(binding.verts):
                out[:, binding.verts] = _transform(binding.pose(block), matrix)
            handle.write(out.tobytes())
    os.replace(draft, path)


def _file_name(obj):
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in obj.name)
    if name != obj.name:                    # "a b" and "a_b" must not share a file
        name += "_%08x" % zlib.crc32(obj.name.encode("utf-8"))
    return name + ".pc2"


def _path_for_blend(path):
    """Relative to the saved .blend when both are on the same drive."""
    if bpy.data.filepath:
        try:
            return bpy.path.relpath(path)
        except ValueError:
            pass
    return path


def make_relative(obj):
    """Call after the .blend was saved for the first time or somewhere else."""
    modifier = _find(obj)
    if modifier and modifier.filepath:
        modifier.filepath = _path_for_blend(bpy.path.abspath(modifier.filepath))


def _find(obj):
    return next((m for m in obj.modifiers
                 if m.type == "MESH_CACHE" and m.name.startswith(NAME)), None)


def _place(obj, modifier):
    """Right behind the last Armature, but before anything that changes the vertices."""
    others = [m for m in obj.modifiers if m != modifier]
    spot = max((i + 1 for i, m in enumerate(others) if m.type == "ARMATURE"), default=0)
    first = next((i for i, m in enumerate(others)
                  if m.type in _TOPOLOGY and (m.show_viewport or m.show_render)), len(others))
    if first < spot:
        raise ApplyError(f"The '{others[first].name}' modifier changes the vertices before the "
                         "Armature; apply it first")
    obj.modifiers.move(len(obj.modifiers) - 1, spot)


def _limit_to_range(obj, modifier, first, last):
    """Outside the cached frames Mesh Cache freezes, so hand over to the rig there."""
    scene = bpy.context.scene
    fade = max(1, round(OUTSIDE_FADE * scene.render.fps / scene.render.fps_base))
    fade = min(fade, max(1, (last - first) // 3))
    terms = []
    if first > scene.frame_start:
        terms.append(f"smoothstep({first - 1}, {first + fade}, frame)")
    if last < scene.frame_end:
        terms.append(f"(1 - smoothstep({last - fade}, {last + 1}, frame))")
    if terms:
        driver = modifier.driver_add("factor").driver
        driver.type = "SCRIPTED"
        driver.expression = " * ".join(terms)


def _outward(obj, job, points, matrix, verts):
    """Which way out is for every vertex in ``verts``.

    Returns unit world directions along the vertex normals and +1 where that normal points
    away from the body, -1 where it points at the body (linings, inverted meshes).
    """
    flat = np.empty(len(points) * 3, np.float32)
    obj.data.vertex_normals.foreach_get("vector", flat)
    # Solidify moves points along the local normal, so this is not a normal transform.
    way = (flat.reshape(-1, 3)[verts] @ matrix[:3, :3].T).astype(float)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-20)
    body = BVHTree.FromPolygons(np.asarray(job["rest_body"], float).tolist(),
                                np.asarray(job["faces_body"]).tolist())
    side = np.ones(len(verts))
    for i, co in enumerate(points[verts].tolist()):
        spot = body.find_nearest(co)[0]
        if spot is not None and way[i] @ (np.array(co) - np.array(spot)) < 0:
            side[i] = -1
    return way, side


def _room(tree, points, way, thickness):
    """0..1: how much of the thickness fits before the next cloth layer or trim."""
    out = np.ones(len(points))
    for i, (co, direction) in enumerate(zip(points, way)):
        hit = tree.ray_cast((co + direction * 1e-4).tolist(), direction.tolist(), 2 * thickness)
        if hit[0] is not None:
            out[i] = min(1.0, 0.5 * (hit[3] + 1e-4) / thickness)
    return out


def _solidify(obj, job, points, matrix, bound, after, thickness):
    """Give the cloth real thickness, outward only.  Returns the names that were added.

    Solidify copies the whole mesh even where its vertex group is empty.  The copies of the
    skin are therefore marked and masked away again.
    """
    inside = np.zeros(len(points), bool)
    inside[bound] = True
    polygons = [list(p.vertices) for p in obj.data.polygons]
    cloth = [p for p in polygons if inside[p].all()]
    outside = np.zeros(len(points), bool)
    for p in polygons:
        if not inside[p].all():
            outside[p] = True
    way, side = _outward(obj, job, points, matrix, bound)
    main = 1.0 if side.sum() >= 0 else -1.0
    room = _room(BVHTree.FromPolygons(points.tolist(), cloth), points[bound], way * main, thickness)
    # Edges shared with the rest of the mesh taper off, otherwise a step would stay open.
    room[outside[bound]] = 0.01
    room = np.maximum(room, 0.01)
    use = side == main                      # a lining would grow towards the body

    active = obj.vertex_groups.active_index
    solid, shell = (obj.vertex_groups.new(name=name) for name in (SOLID, SHELL))
    if active >= 0:
        obj.vertex_groups.active_index = active
    for value in np.unique(np.round(room[use], 2)):
        some = bound[use][np.round(room[use], 2) == value]
        solid.add(some.tolist(), float(value), "REPLACE")

    scale = abs(np.linalg.det(matrix[:3, :3])) ** (1 / 3)       # already contains the unit
    thick = obj.modifiers.new(SOLID, "SOLIDIFY")
    thick.thickness = thickness / max(scale, 1e-12)
    # A lining often lies exactly on the cloth; lift the inner side a little to keep it visible.
    thick.offset = main if use.all() else main * (1 + 2 * LINING_GAP)
    thick.vertex_group, thick.shell_vertex_group = solid.name, shell.name
    thick.use_rim = True
    # shell = shell - thickness: stays 1 only on copies that got no thickness.
    mark = obj.modifiers.new(SHELL, "VERTEX_WEIGHT_MIX")
    mark.vertex_group_a, mark.vertex_group_b = shell.name, solid.name
    mark.mix_set, mark.mix_mode = "A", "SUB"
    trim = obj.modifiers.new(SHELL + " Trim", "MASK")
    trim.vertex_group, trim.threshold = shell.name, 0.995
    trim.invert_vertex_group = True
    names = [thick.name, mark.name, trim.name]
    spot = obj.modifiers.find(after.name) + 1
    for i, name in enumerate(names):
        obj.modifiers.move(obj.modifiers.find(name), spot + i)
    return names, [solid.name, shell.name]


def apply(obj, job, result, folder, verdict=None, solidify=0.0):
    """Bind, write ``folder``/<object>.pc2 and add the modifier.  Replaces an older result.

    ``solidify`` (metres) adds real thickness on the outside of the cloth.
    With a ``verdict`` that is not ok nothing is touched and ApplyError is raised.
    """
    if verdict is not None and not verdict.ok:
        raise ApplyError("The result did not pass the check: " + " ".join(verdict.reasons))
    verts = np.asarray(result["verts"])
    if verts.shape != np.shape(job["anim_cloth"]) or not len(verts):
        raise ApplyError(f"The result has the wrong size {verts.shape}")
    if not np.isfinite(verts).all():
        raise ApplyError("The result contains invalid numbers")
    if obj.mode == "EDIT":
        raise ApplyError("Leave Edit Mode first")

    start = int(job["frame_start"])
    unit = float(job.get("unit_scale") or 1.0)
    matrices = _matrices(obj, start, len(verts), unit)
    points = _rest_points(obj, job, matrices[0])
    exact, proxy, binding = _bind(obj, job, points, np.linalg.det(matrices[0][:3, :3]) < 0)
    folder = os.path.abspath(bpy.path.abspath(folder))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, _file_name(obj))

    remove(obj)
    had_animation = obj.animation_data is not None
    modifier = obj.modifiers.new(NAME, "MESH_CACHE")
    try:
        _place(obj, modifier)
        _write(path, len(points), verts, matrices, exact, proxy, binding)
    except BaseException:
        obj.modifiers.remove(modifier)
        raise
    active = obj.vertex_groups.active_index
    group = obj.vertex_groups.new(name=NAME)
    group.add(exact.tolist(), 1.0, "REPLACE")
    solid = binding.weight >= 0.999
    group.add(binding.verts[solid].tolist(), 1.0, "REPLACE")
    for v, w in zip(binding.verts[~solid].tolist(), binding.weight[~solid].tolist()):
        if w > 0.001:
            group.add([v], w, "REPLACE")
    if active >= 0:
        obj.vertex_groups.active_index = active
    modifier.cache_format = "PC2"
    modifier.filepath = _path_for_blend(path)
    modifier.interpolation = "LINEAR"
    modifier.time_mode = "FRAME"
    modifier.play_mode = "SCENE"
    modifier.frame_start = start
    modifier.frame_scale = 1.0
    modifier.vertex_group = group.name

    # An existing Cloth modifier would simulate the finished result once more.
    paused = []
    for other in obj.modifiers:
        if other.type == "CLOTH" and (other.show_viewport or other.show_render):
            paused.append([other.name, int(other.show_viewport), int(other.show_render)])
            other.show_viewport = other.show_render = False
    extra = ([], [])
    if solidify and solidify > 0:
        bound = np.unique(np.concatenate([exact, binding.verts]))
        extra = _solidify(obj, job, points, matrices[0], bound, modifier, float(solidify))
    obj[STATE] = {
        "groups": [group.name] + extra[1], "modifiers": extra[0], "had_animation": had_animation,
        "paused": {name: [a, b] for name, a, b in paused},
    }
    _limit_to_range(obj, modifier, start, start + len(verts) - 1)
    obj.update_tag()
    return modifier


def remove(obj):
    """Undo apply().  The PC2 file stays, other saved .blend files may use it."""
    state = obj.get(STATE)
    modifier = _find(obj)
    if modifier is None and state is None:
        return False
    state = state.to_dict() if state is not None else {}
    if modifier is not None:
        modifier.driver_remove("factor")
        obj.modifiers.remove(modifier)
    for name in state.get("modifiers") or ():
        if name in obj.modifiers:
            obj.modifiers.remove(obj.modifiers[name])
    for name in state.get("groups") or (NAME,):
        group = obj.vertex_groups.get(name)
        if group is not None:
            obj.vertex_groups.remove(group)
    for name, (viewport, render) in state.get("paused", {}).items():
        other = obj.modifiers.get(name)
        if other is not None:
            other.show_viewport, other.show_render = bool(viewport), bool(render)
    data = obj.animation_data
    if data and not state.get("had_animation", True) and not (
            data.action or data.drivers or data.nla_tracks):
        obj.animation_data_clear()
    if STATE in obj:
        del obj[STATE]
    obj.update_tag()
    return True
