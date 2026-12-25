# SPDX-License-Identifier: GPL-3.0-or-later
"""Solve a cloth job with Blender's own Cloth and Collision modifiers.

Everything happens in a throw-away scene.  Cloth and body motion are streamed in
through temporary PC2 files, so pinned vertices follow the original animation on
every frame instead of staying where they were on the first one.

Entry points
    solve(job, blender_params, ranges=None, quality=8, progress=None) -> dict
    solve_steps(...)   same work as a generator, for modal operators
    preview(...)       one cheap pass, no refinement

No operator is called and no window is needed, so it works with ``blender -b``.
"""

import os
import shutil
import struct
import tempfile

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

# Solver options.  They may be mixed into ``blender_params``; every other key is
# treated as an attribute of ClothSettings, then of ClothCollisionSettings.
OPTIONS = {
    "preview": False,  # one pass at the given quality
    "max_quality": 32,  # upper limit when refining
    "self_collision": True,
    "soft_pull": 0.0,  # 0..1, how strongly free vertices are drawn to anim_cloth
    "gap": 0.0,  # cloth to body distance in metres, 0 = automatic
    "self_gap": 0.0,  # cloth to cloth distance in metres, 0 = automatic
    "collision_quality": 0,  # collision iterations, 0 = automatic
    "warm": 12,  # animated frames solved before a range and thrown away
    "grow": 10,  # frames used to inflate the body from its thin version
    "blend_in": 14,  # frames used to move from the rest pose to the first pose
    "shrink": 0.3,  # body thickness at the start
    "pin_clearance": 0.025,  # body faces this close to a pinned vertex are ignored
    "max_stretch": 1.6,  # 99.5th percentile edge length ratio that counts as failed
    "clean_hits": 0.5,  # mean cloth/body crossings per frame that count as clean
    "clean_folds": 2.0,  # same for cloth/cloth crossings beyond the original motion's
}
PIN_LEVEL = 0.5  # pinned means pin > PIN_LEVEL; exactly 0.5 is free
FIRST = 1  # scene frame of the first cached sample
LOOK_AHEAD = 60  # how far to search for a better place to restart after a failure
LIMB_NEAR = 0.05  # limbs closer than this to the cloth may be what jams it
LAYERED_QUALITY = 12  # least number of sub-steps when folds have to stack
SEAM = 6  # frames blended when a range had to be restarted
# Cloth ignores the scene frame rate: measured free fall is 0.001 * g * time_scale ** 2
# per frame, so real gravity needs time_scale = sqrt(1000) / fps.
CLOTH_FPS = 1000.0**0.5


class Cancelled(Exception):
    """Raise this from ``progress`` to stop; temporary data is still removed."""


# --------------------------------------------------------------------------- geometry


def unique_edges(faces):
    """Undirected edges of a triangle array."""
    faces = np.asarray(faces)
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def rigid_fit(source, target):
    """Rotation and translation that best map source points onto target points."""
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T)) or 1.0])
    rotation = vt.T @ flip @ u.T
    return rotation, b - rotation @ a


def thin_body(verts, faces, bones, shrink):
    """Body pulled towards its bones, or towards a smoothed copy without bones."""
    edges = unique_edges(faces)
    count = np.zeros(len(verts))
    np.add.at(count, edges.ravel(), 1)

    def smooth(points):
        total = np.zeros_like(points)
        np.add.at(total, edges[:, 0], points[edges[:, 1]])
        np.add.at(total, edges[:, 1], points[edges[:, 0]])
        average = total / np.maximum(count, 1)[:, None]
        return np.where(count[:, None] > 0, 0.5 * points + 0.5 * average, points)

    if len(bones):
        head, axis = bones[:, 0], bones[:, 1] - bones[:, 0]
        length2 = np.maximum((axis * axis).sum(1), 1e-9)
        t = ((verts[:, None] - head) * axis).sum(2) / length2
        on_bone = head + axis * np.clip(t, 0, 1)[..., None]
        nearest = np.linalg.norm(verts[:, None] - on_bone, axis=2).argmin(1)
        core = on_bone[np.arange(len(verts)), nearest]
        rounds = 15
    else:
        core, rounds = verts, 60
    for _ in range(rounds):
        core = smooth(core)
    return core + (verts - core) * shrink


def body_faces_away_from_pins(job, clearance):
    """Body faces that can collide; the waistband always touches the body."""
    faces = np.asarray(job["faces_body"], np.int64)
    pins = np.asarray(job["rest_cloth"])[np.asarray(job["pin"]) > PIN_LEVEL]
    if not len(pins) or not len(faces):
        return faces
    body = np.asarray(job["rest_body"], np.float64)
    near = np.full(len(body), np.inf)
    for chunk in np.array_split(pins, max(1, len(pins) // 64)):
        near = np.minimum(near, np.linalg.norm(body[:, None] - chunk, axis=2).min(1))
    return faces[(near[faces] > clearance).all(1)]


def count_hits(cloth, faces_cloth, body, faces_body):
    """Crossing cloth/body triangle pairs on one frame.  Face arguments are lists."""
    a = BVHTree.FromPolygons(cloth.tolist(), faces_cloth)
    b = BVHTree.FromPolygons(body.tolist(), faces_body)
    return len(a.overlap(b))


def rest_layers(rest, faces, reach):
    """How close cloth layers lie at rest.

    Returns the distance from each vertex to the nearest face that is not its own
    neighbourhood (``reach`` if none is that close) and a mask of vertices whose faces
    already cross other faces.
    """
    points, polygons = rest.tolist(), faces.tolist()
    tree = BVHTree.FromPolygons(points, polygons)
    corners = [set(f) for f in polygons]
    around = [set() for _ in points]
    for face in polygons:
        for v in face:
            around[v].update(face)
    crossing = np.zeros(len(points), bool)
    for a, b in tree.overlap(tree):
        if a < b and not corners[a] & corners[b]:
            crossing[polygons[a] + polygons[b]] = True
    distance = np.full(len(points), reach)
    for v, point in enumerate(points):
        for _, _, face, d in tree.find_nearest_range(point, reach):
            if d < distance[v] and not corners[face] & around[v]:
                distance[v] = d
    return distance, crossing


def count_folds(cloth, faces_cloth, corners):
    """Cloth triangle pairs that cross without sharing a vertex."""
    tree = BVHTree.FromPolygons(cloth.tolist(), faces_cloth)
    return sum(1 for a, b in tree.overlap(tree) if a < b and not corners[a] & corners[b])


def smoothstep(n):
    """n weights rising from just above 0 to just below 1."""
    t = np.linspace(0, 1, n + 2)[1:-1]
    return (t * t * (3 - 2 * t)).astype(np.float32)


# --------------------------------------------------------------------------- temporary scene


def write_pc2(path, frames):
    frames = np.asarray(frames, "<f4")
    with open(path, "wb") as f:
        f.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, frames.shape[1], 0.0, 1.0, len(frames)))
        f.write(frames.tobytes())


class _QuietHandlers:
    """Keep other add-ons from reacting to frame changes of the temporary scene."""

    NAMES = ("frame_change_pre", "frame_change_post", "depsgraph_update_pre", "depsgraph_update_post")

    def __enter__(self):
        self.saved = [(getattr(bpy.app.handlers, n), list(getattr(bpy.app.handlers, n))) for n in self.NAMES]
        for handlers, _ in self.saved:
            handlers.clear()

    def __exit__(self, *_):
        for handlers, old in self.saved:
            handlers[:] = old


class _Stage:
    """Temporary scene with one cloth object and one collider."""

    def __init__(self, fps):
        self.folder = tempfile.mkdtemp(prefix="hybrid_cloth_")
        self.meshes = []
        self.objects = []
        self.scene = bpy.data.scenes.new("hybrid_cloth_tmp")
        self.scene.render.fps = max(1, int(round(fps)))
        self.scene.render.fps_base = self.scene.render.fps / float(fps)
        self.scene.use_gravity = True
        self.scene.gravity = (0.0, 0.0, -9.81)
        self.scene.frame_start = FIRST

    def add(self, name, verts, faces, frames):
        """Mesh object whose vertices are driven by ``frames``."""
        mesh = bpy.data.meshes.new("hybrid_cloth_tmp_" + name)
        self.meshes.append(mesh)
        mesh.from_pydata(np.asarray(verts).tolist(), [], np.asarray(faces).tolist())
        obj = bpy.data.objects.new(mesh.name, mesh)
        self.objects.append(obj)
        self.scene.collection.objects.link(obj)
        path = os.path.join(self.folder, name + ".pc2")
        write_pc2(path, frames)
        cache = obj.modifiers.new("motion", "MESH_CACHE")
        cache.cache_format = "PC2"
        cache.filepath = path
        cache.frame_start = FIRST
        cache.interpolation = "LINEAR"
        cache.forward_axis, cache.up_axis = "POS_Y", "POS_Z"
        return obj

    def run(self, obj, frames):
        """Yield the evaluated vertices of ``obj`` for each frame."""
        self.scene.frame_end = FIRST + frames - 1
        layer = self.scene.view_layers[0]
        for k in range(frames):
            with _QuietHandlers():
                self.scene.frame_set(FIRST + k)
                evaluated = obj.evaluated_get(layer.depsgraph)
                out = np.empty(len(evaluated.data.vertices) * 3, np.float32)
                evaluated.data.vertices.foreach_get("co", out)
            yield out.reshape(-1, 3)

    def close(self):
        for obj in self.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in self.meshes:
            bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(self.scene)
        shutil.rmtree(self.folder, ignore_errors=True)


def steps_taken(time_scale, quality):
    """Sub-steps Blender really takes; its float32 loop sometimes adds one."""
    scale = np.float32(time_scale)
    dt = np.float32(np.float32(1.0) / np.float32(quality)) * scale
    step, n = np.float32(0.0), 0
    while step < scale and n < 1000:
        step, n = np.float32(step + dt), n + 1
    return n


def exact_time_scale(time_scale, quality):
    """Nearest time scale without the extra sub-step (it would add 10 % speed at 10 steps)."""
    for i in range(400):
        value = time_scale * (1 + (i + 1) // 2 * (1 if i % 2 else -1) * 1e-4)
        if steps_taken(value, quality) == quality:
            return value
    return time_scale


def _assign(target, values):
    """Set the attributes that exist; the rest is returned."""
    left = {}
    for key, value in values.items():
        if hasattr(target, key):
            setattr(target, key, value)
        else:
            left[key] = value
    return left


# --------------------------------------------------------------------------- solver


class _Solver:
    def __init__(self, job, params):
        self.opt = {k: params.get(k, v) for k, v in OPTIONS.items()}
        self.layering = str(job.get("layering", "standard"))
        self.thickness = float(job.get("thickness", 0.0))
        self.params = {k: v for k, v in params.items() if k not in OPTIONS and k != "quality"}
        self.job = job
        self.log = []
        self.rest = np.asarray(job["rest_cloth"], np.float64)
        self.faces = np.asarray(job["faces_cloth"], np.int64)
        self.anim = np.asarray(job["anim_cloth"], np.float32)
        self.body_anim = np.asarray(job["anim_body"], np.float32)
        self.fps = float(job["fps"])
        self.pin = np.asarray(job["pin"], np.float64)
        self.hard = self.pin > PIN_LEVEL
        self.limb = np.asarray(job["limb"], bool)

        self.body_faces = body_faces_away_from_pins(job, self.opt["pin_clearance"])
        self.body_rest = np.asarray(job["rest_body"], np.float64)
        bones = np.asarray(job["bones"], np.float64).reshape(-1, 2, 3)
        self.body_thin = thin_body(self.body_rest, np.asarray(job["faces_body"]), bones, self.opt["shrink"])

        edges = unique_edges(self.faces)
        length = np.linalg.norm(self.rest[edges[:, 0]] - self.rest[edges[:, 1]], axis=1)
        self.edge = float(np.median(length)) if len(length) else 0.02
        # Slivers and fully pinned edges say nothing about how the solver behaved.
        use = (length > 0.2 * self.edge) & ~self.hard[edges].all(1)
        self.edges, self.length = edges[use], length[use]
        self.gap = self.opt["gap"] or float(np.clip(0.25 * self.edge, 0.002, 0.01))
        self.self_gap, layer, crossing = self.pick_self_gap()
        self.tangled = crossing | (layer < self.self_gap)

    def pick_self_gap(self):
        """Self collision distance, layer spacing per vertex, vertices crossing at rest.

        A distance wider than the spacing of the layers pushes them through the body
        and stretches the cloth, so the wish is always held below that spacing.
        """
        plain = float(np.clip(0.12 * self.edge, 0.001, 0.004))
        wide = plain
        if self.layering == "layered":
            wide = float(np.clip(max(self.thickness, 0.2 * self.edge), 0.005, 0.015))
        wide = min(self.opt["self_gap"] or wide, 0.4 * self.edge)
        layer, crossing = rest_layers(self.rest, self.faces, 2 * max(wide, plain))
        if crossing.any():
            wide = min(wide, plain)  # tangled garments got worse with more distance
        for reach in (2 * plain, 2 * wide):
            close = layer[(layer < reach) & ~crossing]
            if len(close):
                wide = min(wide, max(0.0005, 0.8 * float(np.percentile(close, 10))))
        return wide, layer, crossing

    def stretch_limit(self, frame):
        """Allowed stretch; the original motion may already stretch the cloth more."""
        return max(self.opt["max_stretch"], 1.1 * self.stretch(self.anim[frame]))

    def stretch(self, verts):
        """99.5th percentile of edge length over rest length."""
        if not len(self.edges):
            return 1.0
        now = np.linalg.norm(verts[self.edges[:, 0]] - verts[self.edges[:, 1]], axis=1)
        return float(np.percentile(now / self.length, 99.5))

    def quality_of(self, verts, first):
        """Mean body crossings, and mean self crossings beyond those of the original."""
        if not len(verts):
            return 0.0, 0.0
        cloth, body = self.faces.tolist(), self.body_faces.tolist()
        corners = [set(f) for f in cloth]
        hits = folds = 0
        for k in range(0, len(verts), 2):
            if body:
                hits += count_hits(verts[k], cloth, self.body_anim[first + k], body)
        for k in range(0, len(verts), 6):
            folds += count_folds(verts[k], cloth, corners) - count_folds(self.anim[first + k], cloth, corners)
        return hits / len(range(0, len(verts), 2)), max(0.0, folds / len(range(0, len(verts), 6)))

    def motion(self, start, end):
        """Driving frames: thin body, grown body, move to the first pose, the animation."""
        guide = self.hard if self.hard.sum() >= 3 else np.ones(len(self.rest), bool)
        rotation, offset = rigid_fit(self.rest[guide], self.anim[start][guide].astype(np.float64))
        rest, body, thin = (p @ rotation.T + offset for p in (self.rest, self.body_rest, self.body_thin))
        grow, blend = int(self.opt["grow"]), int(self.opt["blend_in"])
        w = np.linspace(0, 1, grow + 1)[:, None, None]
        u = np.append(smoothstep(blend - 1), 1.0)[:, None, None] if blend > 1 else np.ones((1, 1, 1))
        cloth = [np.repeat(rest[None], grow + 1, 0), rest + (self.anim[start] - rest) * u, self.anim[start + 1 : end]]
        solid = [thin + (body - thin) * w, body + (self.body_anim[start] - body) * u, self.body_anim[start + 1 : end]]
        lead = grow + len(u)  # driving frame that shows animation frame ``start``
        return np.concatenate(cloth).astype(np.float32), np.concatenate(solid).astype(np.float32), lead

    def pass_steps(self, start, end, quality, use_limb=True):
        """One simulation.  Yields after each frame, returns (good frames, reason)."""
        cloth_motion, body_motion, lead = self.motion(start, end)
        faces = self.body_faces
        if not use_limb and len(faces):
            faces = faces[~self.limb[faces].any(1)]
        stage = _Stage(self.fps)
        try:
            cloth = stage.add("cloth", cloth_motion[0], self.faces, cloth_motion)
            self.setup_cloth(cloth, quality, len(cloth_motion))
            if len(faces):
                used, index = np.unique(faces, return_inverse=True)
                body_motion = body_motion[:, used]
                body = stage.add("body", body_motion[0], index.reshape(-1, 3), body_motion)
                body.modifiers.new("collision", "COLLISION")
                body.collision.thickness_outer = 0.001
                body.collision.thickness_inner = max(0.005, 2 * self.gap)
                body.collision.cloth_friction = 5.0
                body.collision.use_culling = False
            good, bad, reason = [], 0, ""
            for k, verts in enumerate(stage.run(cloth, len(cloth_motion))):
                finite = bool(np.isfinite(verts).all())
                stretch = self.stretch(verts) if finite else np.inf
                if k >= lead:
                    limit = self.stretch_limit(start + k - lead)
                    if finite:
                        good.append(verts)
                    # A single stretched frame is a snap that recovers; three are a failure.
                    bad = bad + 1 if stretch > limit else 0
                    if not finite or stretch > 4 * limit or bad >= 3:
                        reason = "stretch %.2f" % stretch if finite else "not finite"
                        good = good[: max(0, k - lead + 1 - max(bad, 1) - 2)]
                        break
                elif not finite:
                    reason = "not finite during warm-up"
                    break
                yield k + 1, len(cloth_motion)
        finally:
            stage.close()
        shape = (0, len(self.rest), 3)
        return (np.stack(good) if good else np.empty(shape, np.float32)), reason

    def setup_cloth(self, obj, quality, frames):
        """Pin group, material, collision distances and point cache."""
        group = obj.vertex_groups.new(name="pin")
        group.add(np.nonzero(self.hard)[0].tolist(), 1.0, "REPLACE")
        soft = float(np.clip(self.opt["soft_pull"], 0, 0.95))
        if soft > 0:
            group.add(np.nonzero(~self.hard)[0].tolist(), soft, "REPLACE")
        modifier = obj.modifiers.new("cloth", "CLOTH")
        settings, collision = modifier.settings, modifier.collision_settings
        settings.vertex_group_mass = group.name
        settings.pin_stiffness = 1.0
        collision.distance_min = self.gap
        collision.self_distance_min = self.self_gap
        collision.use_self_collision = bool(self.opt["self_collision"])
        # Pinned vertices cannot move, pushing them only disturbs their neighbours.
        fixed = obj.vertex_groups.new(name="fixed")
        fixed.add(np.nonzero(self.hard)[0].tolist(), 1.0, "REPLACE")
        loose = obj.vertex_groups.new(name="no_self")
        loose.add(np.nonzero(self.hard | self.tangled)[0].tolist(), 1.0, "REPLACE")
        collision.vertex_group_self_collisions = loose.name
        collision.vertex_group_object_collisions = fixed.name
        unknown = _assign(collision, _assign(settings, self.params))
        if unknown and not self.log:
            self.log.append("ignored parameters: " + ", ".join(sorted(unknown)))
        settings.quality = int(quality)
        settings.time_scale = exact_time_scale(settings.time_scale * CLOTH_FPS / self.fps, int(quality))
        collision.collision_quality = int(self.opt["collision_quality"] or np.clip(0.6 * quality, 5, 8))
        modifier.point_cache.frame_start = FIRST
        modifier.point_cache.frame_end = FIRST + frames - 1

    def best_steps(self, start, end, quality):
        """Refine until clean, at the limit, or no longer improving."""
        best, best_score, note, clean = None, None, "", False
        limit = quality if self.opt["preview"] else max(quality, int(self.opt["max_quality"]))
        tries = []
        q = quality
        while q <= limit:
            tries.append((q, True))
            q *= 2
        if not self.opt["preview"] and self.limbs_touch(start, end):
            tries.append((quality * 2, False))
        worthwhile = True
        for q, use_limb in tries:
            if use_limb and not worthwhile:
                continue  # more sub-steps did not help, even more will not either
            if not use_limb and len(best) >= end - start:
                break  # leaving the arms out is only worth it when nothing else survives
            verts, reason = yield from self.pass_steps(start, end, q, use_limb)
            hits, folds = self.quality_of(verts, start)
            self.log.append(
                "%d-%d quality %d%s: %d frames, %.1f body hits, %.1f extra self hits %s"
                % (start, end, q, "" if use_limb else " without limbs", len(verts), hits, folds, reason)
            )
            before, score = best_score, (-len(verts), hits + folds)
            if before is None or score < before:
                best, best_score, note = verts, score, reason
                clean = hits <= self.opt["clean_hits"] and folds <= self.opt["clean_folds"]
            worthwhile = before is None or score[0] < before[0] or score[1] < 0.75 * before[1]
            if len(best) >= end - start and (clean or not worthwhile):
                break
        return best, note

    def limbs_touch(self, start, end):
        """Whether an arm comes near the cloth in these frames."""
        points = np.nonzero(self.limb)[0][::4].tolist()
        for k in range(start, end, 5):
            tree = BVHTree.FromPolygons(self.anim[k].tolist(), self.faces.tolist())
            for v in points:
                if tree.find_nearest(self.body_anim[k, v].tolist(), LIMB_NEAR)[0] is not None:
                    return True
        return False

    def next_try(self, pos, end, stride):
        """Frame to go on from after a failure.

        A start in the middle of a squeeze fails again, so the simulation is started
        where the original motion has the fewest body crossings.
        """
        warm, cloth, body = int(self.opt["warm"]), self.faces.tolist(), self.body_faces.tolist()
        places = list(range(pos + stride, min(end, pos + stride + LOOK_AHEAD), 5))
        if not places:
            return end
        frames = [max(0, k - warm) for k in places]
        hits = [count_hits(self.anim[k], cloth, self.body_anim[k], body) if body else 0 for k in frames]
        # A few crossings more or less mean nothing, take the earliest good place.
        return next(k for k, n in zip(places, hits) if n <= 1.2 * min(hits) + 2)

    def range_steps(self, a, b, quality, out):
        """Solve [a, b) into ``out``.  Returns (done ranges, failed ranges)."""
        done, failed, pos, stride = [], [], a, 10
        warm = int(self.opt["warm"])
        while pos < b:
            start = max(0, pos - warm)
            verts, reason = yield from self.best_steps(start, b, quality)
            verts = verts[pos - start :]
            if len(verts) < min(8, b - pos):  # no real progress, step over the hard part
                skip = self.next_try(pos, b, stride)
                stride *= 2  # do not crawl through a long hard part
                failed.append((pos, skip))
                self.log.append("%d-%d failed: %s" % (pos, skip, reason))
                pos = skip
                continue
            end, stride = pos + len(verts), 10
            if done and done[-1][1] == pos:  # restarted right behind solved frames
                n = min(SEAM, len(verts))
                u = smoothstep(n)[:, None, None]
                verts[:n] = (out[pos - 1] + self.anim[pos : pos + n] - self.anim[pos - 1]) * (1 - u) + verts[:n] * u
            out[pos:end] = verts
            done.append((pos, end))
            pos = end
        return _join(done), _join(failed)


def weak_ranges(job, verts, ranges, hits=2, folds=6, step=3, pad=8):
    """Frames where the solved cloth still crosses the body, or itself more than before.

    Squeezed cloth cannot be told from the original motion beforehand, but it shows
    here.  These are the frames worth giving to a contact solver.
    """
    cloth = np.asarray(job["faces_cloth"], np.int64).tolist()
    body = body_faces_away_from_pins(job, OPTIONS["pin_clearance"]).tolist()
    corners, out = [set(f) for f in cloth], []
    for a, b in ranges:
        for k in range(a, b, step):
            bad = bool(body) and count_hits(verts[k], cloth, job["anim_body"][k], body) > hits
            if not bad:
                extra = count_folds(verts[k], cloth, corners)
                bad = extra > folds and extra - count_folds(job["anim_cloth"][k], cloth, corners) > folds
            if bad:
                low, high = max(a, k - pad), min(b, k + pad + 1)
                if out and low <= out[-1][1]:
                    out[-1] = (out[-1][0], high)
                else:
                    out.append((low, high))
    return out


def _join(ranges):
    """Merge ranges that touch."""
    out = []
    for a, b in ranges:
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def solve_steps(job, blender_params, ranges=None, quality=8):
    """Generator version of :func:`solve`: yields 0..1, returns the result dict.

    Closing the generator at any point removes the temporary data.
    """
    solver = _Solver(job, dict(blender_params or {}))
    total = len(solver.anim)
    if solver.layering == "layered" and not solver.opt["preview"]:
        quality = max(int(quality), LAYERED_QUALITY)
    ranges = [(0, total)] if ranges is None else ranges
    ranges = [(max(0, int(a)), min(total, int(b))) for a, b in ranges]
    ranges = [r for r in ranges if r[1] > r[0]]
    out, done, failed = solver.anim.copy(), [], []
    size, before, shown = sum(b - a for a, b in ranges), 0, 0.0
    for a, b in ranges:
        steps = solver.range_steps(a, b, max(1, int(quality)), out)
        while True:
            try:
                frame, frames = next(steps)
            except StopIteration as stop:
                done += stop.value[0]
                failed += stop.value[1]
                break
            # Refinement passes start over, so never let the bar run backwards.
            shown = max(shown, (before + (b - a) * frame / frames * 0.98) / size)
            yield shown
        before += b - a
    weak = [] if solver.opt["preview"] else weak_ranges(job, out, done)
    solver.log.append(
        "layering %s, body distance %.1f mm, self distance %.1f mm"
        % (solver.layering, solver.gap * 1000, solver.self_gap * 1000)
    )
    yield 1.0
    return {
        "verts": out,
        "done_ranges": done,
        "failed_ranges": failed,
        "weak_ranges": weak,
        "log": "\n".join(solver.log),
    }


def solve(job, blender_params, ranges=None, quality=8, progress=None):
    """Solve ``job`` and return verts, done_ranges, failed_ranges, weak_ranges and log.

    ``weak_ranges`` are solved frames that still have crossings, see :func:`weak_ranges`.

    Frames outside the solved ranges keep the original animation.  ``progress`` gets
    a 0..1 float after each frame and may raise :class:`Cancelled`.
    """
    steps = solve_steps(job, blender_params, ranges, quality)
    try:
        while True:
            try:
                value = next(steps)
            except StopIteration as stop:
                return stop.value
            if progress:
                progress(value)
    finally:
        steps.close()


def preview(job, blender_params, ranges=None, progress=None):
    """Rough single pass without cloth self collision, to judge the look."""
    params = dict(blender_params or {}, preview=True, self_collision=False)
    return solve(job, params, ranges, 6, progress)
