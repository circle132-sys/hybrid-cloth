# SPDX-License-Identifier: GPL-3.0-or-later
"""Find cloth on a character and sample cloth and body into a solver job.

``detect(obj)`` proposes which faces are cloth, ``build_job(...)`` samples the
animation into plain arrays (metres, world space, Z up) and ``validate_job``
checks those arrays before a solver sees them.

Everything is evaluated on temporary copies in a temporary scene. Only when the
pose depends on the rigid body world is the user's own scene stepped instead. The
frame, visibility, selection and pose are put back in both cases.
"""

import heapq
import math
import re
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

BODY_FACES = 6000        # collision body is reduced to about this many faces
BODY_REACH = 0.15        # metres: body farther from the cloth than this is dropped
WELD_DISTANCE = 2e-4     # metres: UV and material seams are closed below this
PINNED = 0.5             # a point is held when its pin weight is above this
MIN_PINS = 8             # fewer pinned points than this cannot hold a garment
TINY_AREA = 1e-12        # square metres: thinner triangles are degenerate
SHRINK_ABOVE = 60000     # vertices: larger meshes are cut down before sampling


class ExtractError(ValueError):
    """The scene cannot be turned into a job; the message tells the user why."""


class JobError(ExtractError):
    """A job is malformed and would be rejected by a solver."""


@dataclass
class Candidate:
    """Faces that look like cloth. ``score`` is 0..1, ``reason`` is for people."""

    faces: np.ndarray
    kind: str
    score: float
    reason: str
    bones: tuple = ()
    source: str = ""
    follow: np.ndarray = None    # trims that hang on the same bones


# --------------------------------------------------------------------------
# Names. They only help; hierarchy and geometry have the last word.

_CLOTH_WORDS = re.compile(
    r"skirt|dress|cloth|coat|jacket|cape|cloak|mantle|robe|gown|hem\b|poncho|scarf|"
    r"スカート|ドレス|コート|マント|ケープ|裾|袴|布|裙|披風|披风|斗篷|大衣|外套|下摆|下擺|衣襬|衣摆", re.I)
_NOT_CLOTH_WORDS = re.compile(
    r"hair|bangs|ahoge|tail\b|tail[_.\d]|(?:^|[_ .])ears?(?:$|[_ .\d])|breast|bust|boob|weapon|wing|"
    r"髪|髮|头发|頭髮|しっぽ|尻尾|尾巴|耳|胸|乳|おっぱい|武器|翼", re.I)
_PIN_WORDS = re.compile(r"(?:^|[_ .-])pin(?:ned|ning)?(?:$|[_ .-])", re.I)
_PREFIX = re.compile(r"^(?:mixamorig\d*[:_]|j_(?:bip|sec|adj)_[clr]_|def[-_]|org[-_]|bip\d*[ _]+|"
                     r"valvebiped[._]bip\d*_|cc_base_|b_)", re.I)
_ROLES = (
    ("hand", r"手首|手腕|手掌|hand|wrist"),
    ("foot", r"足首|つま先|foot|ankle|toe|脚踝|腳踝"),
    ("forearm", r"ひじ|肘|fore_?arm|lower_?arm|elbow|前臂|小臂"),
    ("upper_arm", r"^腕|upper_?arm|^上臂|大臂"),
    ("shoulder", r"肩|shoulder|clavicle|collar"),
    ("shin", r"ひざ|膝|knee|lower_?leg|shin|calf|小腿"),
    ("thigh", r"^足(?:$|[._ ])|upper_?leg|up_?leg|thigh|大腿"),
    ("neck", r"^首|neck|^颈|^頸|脖子"),
    ("head", r"^頭|^头|^head(?:$|[._ \d])"),
    ("spine", r"上半身|spine|chest|torso|waist|脊"),
    ("hips", r"下半身|^腰|^hips?(?:$|[._ \d])|pelvis|骨盆"),
    ("arm", r"arm(?:$|[._ \d])"),
    ("leg", r"leg(?:$|[._ \d])"),
)
_ROLES = tuple((role, re.compile(pattern, re.I)) for role, pattern in _ROLES)
_HELPER = re.compile(r"twist|捩|roll|ik\b|ＩＫ|_ik|pole|target|dummy|shadow|キャンセル", re.I)


def _name_role(name):
    """Body part suggested by a bone name, or None."""
    if _CLOTH_WORDS.search(name) or _NOT_CLOTH_WORDS.search(name) or _HELPER.search(name):
        return None
    name = _PREFIX.sub("", name)
    return next((role for role, pattern in _ROLES if pattern.search(name)), None)


# --------------------------------------------------------------------------
# Small array helpers

def _unit_scale(scene):
    """Metres per Blender unit."""
    units = scene.unit_settings
    return 1.0 if units.system == "NONE" else float(units.scale_length)


def _to_world(points, matrix, unit):
    m = np.array(matrix, dtype=np.float64)
    return (points @ m[:3, :3].T + m[:3, 3]) * unit


def _positions(mesh):
    flat = np.empty(len(mesh.vertices) * 3, np.float32)
    if len(flat):
        position = mesh.attributes.get("position")              # missing while in edit mode
        if position:
            position.data.foreach_get("vector", flat)
        else:
            mesh.vertices.foreach_get("co", flat)
    return flat.reshape(-1, 3)


def _triangles(mesh):
    """Return triangle corners and the polygon each triangle came from."""
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    corners, polygon = np.empty(count * 3, np.int32), np.empty(count, np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    mesh.loop_triangles.foreach_get("polygon_index", polygon)
    return corners.reshape(-1, 3), polygon


def _edges(tris):
    """All triangle sides, sorted by index (three rows per triangle)."""
    return np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)


def _areas(points, tris):
    a, b, c = (points[tris[:, i]] for i in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def _components(count, pairs):
    """Connected-component label of every item, given index pairs."""
    label = np.arange(count)
    if not len(pairs):
        return label
    a, b = pairs[:, 0], pairs[:, 1]
    while True:
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, label[a], low)
        np.minimum.at(new, label[b], low)
        while True:
            jump = new[new]
            if np.array_equal(jump, new):
                break
            new = jump
        if np.array_equal(new, label):
            return label
        label = new


def _same_place(points, step=1e-4):
    """Give coincident points the same id."""
    grid = np.round((points - points.min(0)) / step).astype(np.int64)
    span = grid.max(0) + 1
    key = (grid[:, 0] * span[1] + grid[:, 1]) * span[2] + grid[:, 2]
    return np.unique(key, return_inverse=True)[1].reshape(-1)


def _clean_triangles(points, tris):
    """Mask of triangles that are neither collapsed, needle thin nor repeated."""
    s = np.sort(tris, axis=1)
    good = (s[:, 0] != s[:, 1]) & (s[:, 1] != s[:, 2])
    longest = np.max([np.linalg.norm(points[tris[:, i]] - points[tris[:, (i + 1) % 3]], axis=1)
                      for i in range(3)], axis=0)
    area = _areas(points, tris)
    good &= (area > TINY_AREA) & (2 * area > 1e-5 * longest)       # height above 10 micrometres
    index = np.nonzero(good)[0]
    first = np.unique(s[index], axis=0, return_index=True)[1]
    mask = np.zeros(len(tris), bool)
    mask[index[first]] = True
    return mask


# --------------------------------------------------------------------------
# Understanding a skinned mesh

class _Rig:
    """Bones, weights and faces of one mesh, as arrays."""

    def __init__(self, obj):
        self.obj, self.arm = obj, _armature(obj)
        self.unit = _unit_scale(bpy.context.scene)
        mesh = obj.data
        self.X = _to_world(_positions(mesh), obj.matrix_world, self.unit)
        self.nv, self.nf = len(mesh.vertices), len(mesh.polygons)
        if not self.nf:
            raise ExtractError(f"'{obj.name}' has no faces")
        loops = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        totals = np.empty(self.nf, np.int32)
        mesh.polygons.foreach_get("loop_total", totals)
        self.first, self.sides = np.cumsum(totals) - totals, totals
        self.loop_vert, self.loop_face = loops, np.repeat(np.arange(self.nf), totals)   # loops are stored face by face
        self.floor, self.top = self.X[:, 2].min(), self.X[:, 2].max()
        self.height = max(self.top - self.floor, 1e-6)
        self.point = _same_place(self.X)
        self._read_weights(mesh)
        self._read_bones()

    # -- reading ----------------------------------------------------------

    def _read_weights(self, mesh):
        bones = self.arm.data.bones if self.arm else {}
        self.names = [b.name for b in bones] if self.arm else []
        self.index = {n: i for i, n in enumerate(self.names)}
        groups = {g.index: self.index[g.name] for g in self.obj.vertex_groups if g.name in self.index}
        vert, bone, weight = [], [], []
        if groups:
            for v in mesh.vertices:
                for g in v.groups:
                    if g.weight > 1e-4 and g.group in groups:
                        vert.append(v.index)
                        bone.append(groups[g.group])
                        weight.append(g.weight)
        self.w_vert = np.array(vert, np.int64)
        self.w_bone = np.array(bone, np.int64)
        self.w = np.array(weight, np.float64)
        self.total = np.bincount(self.w_vert, self.w, self.nv)
        self.own = np.full(self.nv, -1)                 # strongest bone of every vertex
        order = np.argsort(self.w, kind="stable")
        self.own[self.w_vert[order]] = self.w_bone[order]

    def _read_bones(self):
        n = len(self.names)
        self.parent = np.full(n, -1)
        self.head, self.tail = np.zeros((n, 3)), np.zeros((n, 3))
        self.role, self.kids = [None] * n, [[] for _ in range(n)]
        self.hips, self.dynamic = None, set()
        if not n:
            return
        bones = self.arm.data.bones
        flat = np.empty(n * 3, np.float32)
        for name, out in (("head_local", self.head), ("tail_local", self.tail)):
            bones.foreach_get(name, flat)
            out[:] = _to_world(flat.reshape(-1, 3), self.arm.matrix_world, self.unit)
        for i, b in enumerate(bones):
            if b.parent:
                self.parent[i] = self.index[b.parent.name]
                self.kids[self.parent[i]].append(i)
        self.role = [_name_role(x) for x in self.names]
        self._settle_plain_arm_leg()
        self._roles_from_shape()
        self.zone_arm = self._below("upper_arm")
        self.zone_head = self._below("head")
        self.zone_hand = self._below("hand")
        thighs = [i for i in range(n) if self.role[i] == "thigh"]
        self.hips = self.head[thighs].mean(0) if thighs else None
        self.dynamic = {self.index[x] for x in _physics_bones(self.arm) if x in self.index}

    def _settle_plain_arm_leg(self):
        """'LeftArm' and 'leg.L' depend on what sits above them."""
        for i in self._top_down():
            role, above = self.role[i], self.parent[i]
            up = self.role[above] if above >= 0 else None
            if role == "arm":
                self.role[i] = "forearm" if up in ("upper_arm", "forearm") else "upper_arm"
            elif role == "leg":
                self.role[i] = "shin" if up in ("thigh", "shin") else "thigh"

    def _roles_from_shape(self):
        """Find legs, arms and head by symmetry when the names say nothing."""
        n, h = len(self.names), self.height
        have = set(self.role)
        if {"thigh", "upper_arm", "head"} <= have:
            return
        low, wide = np.minimum(self.head[:, 2], self.tail[:, 2]), np.maximum(self.head[:, 0], self.tail[:, 0])
        high, depth = np.maximum(self.head[:, 2], self.tail[:, 2]), np.ones(n, int)
        carried = np.bincount(self.w_bone, self.w, n)
        for i in reversed(self._top_down()):
            p = self.parent[i]
            if p >= 0:
                low[p], high[p] = min(low[p], low[i]), max(high[p], high[i])
                wide[p], depth[p] = max(wide[p], wide[i]), max(depth[p], depth[i] + 1)
                carried[p] += carried[i]
        middle = np.median(self.head[:, 0])
        pairs = []
        for i in range(n):
            for j in self.kids[self.parent[i]] if self.parent[i] >= 0 else []:
                a, b = self.head[i], self.head[j]
                if a[0] - middle > .01 * h and b[0] - middle < -.01 * h and abs(a[0] + b[0] - 2 * middle) < .02 * h \
                        and np.abs(a[1:] - b[1:]).max() < .02 * h and min(depth[i], depth[j]) >= 2:
                    pairs.append((i, j))
        pairs = [p for p in pairs if not any(_CLOTH_WORDS.search(self.names[k]) for k in p)]
        legs = [p for p in pairs if low[p[0]] < self.floor + .1 * h and self.head[p[0], 2] > self.floor + .3 * h
                and abs(self.head[p[0], 0] - middle) < .15 * h]
        if "thigh" not in have and legs:
            best = max(legs, key=lambda p: carried[p[0]])
            for i in best:
                self._name_chain(i, ("thigh", "shin", "foot"), 2)
        if "head" not in have:
            centre = [i for i in range(n) if abs(self.head[i, 0] - middle) < .02 * h and self.role[i] is None
                      and self.head[i, 2] > self.floor + .8 * h and high[i] > self.floor + .85 * h]
            if centre:
                self.role[max(centre, key=lambda i: carried[i])] = "head"
        hip = np.mean([self.head[i, 2] for i in range(n) if self.role[i] == "thigh"] or [self.floor + .5 * h])
        skull = self._below("head")                              # hair can reach as far as an arm
        arms = [p for p in pairs if self.head[p[0], 2] > hip + .1 * h and wide[p[0]] - middle > .2 * h
                and p[0] not in skull]
        if "upper_arm" not in have and arms:
            for i in max(arms, key=lambda p: wide[p[0]]):
                self._name_chain(i, ("shoulder", "upper_arm", "forearm", "hand"), 0, .05 * h)
        if "spine" not in have:                                  # between the legs' root and the head
            legs_root = {p for i, r in enumerate(self.role) if r == "thigh" for p in self.up(i)}
            for i in {p for i in skull for p in self.up(i)} - legs_root:
                self.role[i] = self.role[i] or ("spine" if i not in skull else None)

    def _name_chain(self, i, roles, axis, near=0.0):
        """Name a limb from its root, following the child that reaches farthest
        along ``axis``. Bones stacked on one spot share a role.

        The first role is skipped when its bone starts farther than ``near`` from
        the middle, which tells a shoulder from an upper arm.
        """
        middle = np.median(self.head[:, 0])
        if near and abs(self.head[i, 0] - middle) > near:
            roles = roles[1:]
        roles, spot = list(roles), self.head[i]
        while roles:
            if np.linalg.norm(self.head[i] - spot) > .02 * self.height:
                roles.pop(0)
                spot = self.head[i]
                if not roles:
                    return
            self.role[i] = roles[0]
            if not self.kids[i]:
                return
            i = max(self.kids[i], key=lambda k: max(abs(self.tail[x][axis] - spot[axis]) for x in self.below(k)))

    def _top_down(self):
        order, stack = [], [i for i in range(len(self.names)) if self.parent[i] < 0]
        while stack:
            i = stack.pop()
            order.append(i)
            stack += self.kids[i]
        return order

    # -- questions --------------------------------------------------------

    def up(self, i):
        """The bone and all its ancestors, nearest first."""
        chain = []
        while i >= 0:
            chain.append(i)
            i = self.parent[i]
        return chain

    def below(self, i):
        out, stack = [], [i]
        while stack:
            k = stack.pop()
            out.append(k)
            stack += self.kids[k]
        return out

    def _below(self, role):
        return {k for i, r in enumerate(self.role) if r == role for k in self.below(i)}

    def share(self, bones):
        """How much of each vertex's weight is on these bones (0..1)."""
        if not len(self.w):
            return np.zeros(self.nv)
        pick = np.isin(self.w_bone, list(bones))
        return np.bincount(self.w_vert[pick], self.w[pick], self.nv) / np.maximum(self.total, 1e-9)

    def owned_by(self, bones):
        return np.isin(self.own, list(bones)) & (self.own >= 0)

    def around(self, verts, centre):
        """In how many of twelve directions around a vertical axis there are points."""
        if not len(verts):
            return 0
        d = self.X[verts, :2] - centre[:2]
        return len(np.unique(((np.arctan2(d[:, 1], d[:, 0]) + math.pi) / math.tau * 12).astype(int) % 12))

    def face_any(self, vert_mask):
        return np.bincount(self.loop_face, vert_mask[self.loop_vert], self.nf) > 0

    def face_all(self, vert_mask):
        return ~self.face_any(~vert_mask)

    def verts_of(self, faces):
        sides = self.sides[faces]
        offset = np.arange(sides.sum()) - np.repeat(np.cumsum(sides) - sides, sides)
        return np.unique(self.loop_vert[np.repeat(self.first[faces], sides) + offset])

    def pieces(self, faces):
        """Split faces into connected parts; coincident points count as connected."""
        faces = np.asarray(faces)
        if not len(faces):
            return []
        mask = np.zeros(self.nf, bool)
        mask[faces] = True
        pick = mask[self.loop_face]
        f, p = self.loop_face[pick], self.point[self.loop_vert[pick]]
        label = _components(self.nf + self.point.max() + 1, np.stack([f, p + self.nf], 1))[faces]
        order = np.argsort(label, kind="stable")
        cuts = np.nonzero(np.diff(label[order]))[0] + 1
        return [faces[x] for x in np.split(order, cuts)]

    def loose(self):
        """Hanging bones and why we think so: physics first, then plain skeletons."""
        if self.dynamic:
            return set(self.dynamic), "bones driven by rigid bodies"
        core = {i for i, r in enumerate(self.role) if r}
        core |= {p for i in core for p in self.up(i)}
        limbs = [i for i, r in enumerate(self.role) if r in ("thigh", "shin", "foot", "upper_arm", "forearm", "hand")]
        found, named = set(), False
        stack = [i for i in range(len(self.names)) if i not in core and self.parent[i] in core]
        while stack:
            i = stack.pop()
            if i in self.zone_arm or i in self.zone_head:
                continue
            chain = self.below(i)
            if _NOT_CLOTH_WORDS.search(self.names[i]) or _HELPER.search(self.names[i]):
                stack += self.kids[i]                            # cloth may still hang on it
                continue
            hint = any(_CLOTH_WORDS.search(self.names[k]) for k in chain)
            drop = self.head[i, 2] - min(self.tail[k, 2] for k in chain)
            reach = max(np.linalg.norm(self.tail[k] - self.head[i]) for k in chain)
            hangs = drop > .06 * self.height and drop > .5 * reach and not self._on_limb(chain, limbs)
            if hint or hangs:
                found |= set(chain)
                named |= hint
            else:
                stack += self.kids[i]
        return found, "hanging bone chains" + (" with cloth-like names" if named else "")

    def _on_limb(self, chain, limbs):
        """Helper bones that run inside a leg or an arm are not cloth."""
        if not limbs:
            return False
        a, d = self.head[limbs], self.tail[limbs] - self.head[limbs]
        for p in np.concatenate([self.head[chain], self.tail[chain]]):
            t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
            if np.linalg.norm(a + d * t[:, None] - p, axis=1).min() > .02 * self.height:
                return False
        return True

    def anchor(self, i, loose):
        """First solid bone above a loose one (-1 for none)."""
        chain = self.up(i)
        last = max(k for k, b in enumerate(chain) if b in loose)
        return chain[last + 1] if last + 1 < len(chain) else -1

    def segments(self):
        """Body bones as world-space segments in rest pose."""
        out = []
        for i, role in enumerate(self.role):
            if not role or (role in ("hand", "foot") and self.role[self.parent[i]] == role):
                continue
            nexts = [k for k in self.kids[i] if self.role[k]]
            end = self.head[nexts].mean(0) if nexts and role in ("hips", "spine", "neck") else \
                self.head[nexts[0]] if nexts else self.tail[i]
            twin = any(np.abs(np.array(s) - [self.head[i], end]).max() < .01 * self.height for s in out)
            if np.linalg.norm(end - self.head[i]) > .01 * self.height and not twin:
                out.append([self.head[i], end])
        return np.array(out, np.float64).reshape(-1, 2, 3)


def _armature(obj):
    for m in obj.modifiers:
        if m.type == "ARMATURE" and m.object:
            return m.object
    return obj.find_armature()


def _root(obj):
    while obj.parent:
        obj = obj.parent
    return obj


def _physics_bones(arm):
    """Names of bones moved by dynamic rigid bodies. Works without any add-on."""
    names, home = set(), _root(arm)
    for o in bpy.context.scene.objects:
        body = o.rigid_body
        if body is None:
            continue
        for c in o.constraints:                 # body follows a bone: owner bone is the subtarget
            if c.type == "CHILD_OF" and c.target == arm and c.subtarget and not body.kinematic:
                names.add(c.subtarget)
        rigid = getattr(o, "mmd_rigid", None)   # present only while mmd_tools is enabled
        if rigid is not None and getattr(o, "mmd_type", "") == "RIGID_BODY":
            if rigid.type != "0" and _root(o) == home:
                names.add(rigid.bone)
    for bone in arm.pose.bones:
        for c in bone.constraints:
            target = getattr(c, "target", None)
            if target is None:
                continue
            driver = target if target.rigid_body else target.parent
            if driver is not None and driver.rigid_body and not driver.rigid_body.kinematic:
                names.add(bone.name)
    names.discard("")
    return names


# --------------------------------------------------------------------------
# Detection

def _from_bones(rig):
    """Skirts, coats and other flaps that hang on loose bones."""
    loose, why = rig.loose()
    loose = {i for i in loose if i not in rig.zone_head and i not in rig.zone_arm} if rig.arm else set()
    if not loose:
        return []
    hips = rig.hips if rig.hips is not None else np.array([*np.median(rig.X[:, :2], axis=0), rig.floor + .5 * rig.height])
    groups = {}
    for i in loose:
        groups.setdefault(rig.anchor(i, loose), set()).add(i)
    skirt, coat, flap = set(), set(), set()
    for anchor, bones in groups.items():
        above = {rig.role[i] for i in rig.up(anchor)} if anchor >= 0 else set()
        low = {b for b in bones if min(rig.tail[k, 2] for k in rig.below(b)) < hips[2]}
        verts = np.nonzero(rig.owned_by(low) & (rig.X[:, 2] < hips[2] + .03 * rig.height))[0]
        flap |= low
        if rig.around(verts, hips) >= 8:
            skirt |= {x for b in low for x in rig.up(b) if x in loose} | low
        elif "spine" in above:
            coat |= {b for b in bones if not _NOT_CLOTH_WORDS.search(rig.names[b])}
    coat -= skirt

    result, taken = [], set()
    rules = (("skirt", skirt, 24, .85), ("coat", coat, int(np.clip(.025 * rig.nf, 60, 800)), .75),
             ("generic", flap - skirt - coat, int(np.clip(.0025 * rig.nf, 24, 80)), .4))
    for kind, bones, least, score in rules:
        if not bones:
            continue
        w = rig.share(bones)
        faces, trims = [], []
        parts = rig.pieces(np.nonzero(rig.face_any(w > .05))[0])
        large = [rig.verts_of(p) for p in parts if len(p) >= least]
        if large and all(w[v].min() >= .5 for v in large):
            # Garments of their own, skinned to nothing but these bones: the roots hold them.
            roots = {b for b in bones if rig.parent[b] not in bones and rig.kids[b]}
            roots &= set(rig.own[np.concatenate(large)].tolist())
            if roots != bones:
                bones = bones - roots
                w = rig.share(bones)
        for part in parts:
            part = np.array([f for f in part if f not in taken]) if taken else part
            if not len(part):
                continue
            v = rig.verts_of(part)
            tall, moving, held = np.ptp(rig.X[v, 2]) / rig.height, (w[v] > .5).mean(), w[v].min() < .5
            if kind == "skirt":
                good = len(part) >= least and rig.around(v[w[v] > .5], hips) >= 8 and held
            elif kind == "coat":
                good = len(part) >= least and tall > .2 and moving > .5 and held
            else:
                good = len(part) >= least and tall > .12 and moving > .4 and held
            (faces if good else trims).append(part)
        if faces:
            faces = np.sort(np.concatenate(faces)).astype(np.int32)
            taken |= set(faces.tolist())
            shape = {"skirt": "wraps around the hips", "coat": "long part hanging from the torso",
                     "generic": "hanging part, pinned at one end"}[kind]
            follow = np.sort(np.concatenate(trims)).astype(np.int32) if trims else np.empty(0, np.int32)
            result.append(Candidate(faces, kind, score + (.1 if rig.dynamic else 0),
                                    f"{why}; {shape} ({len(bones)} bones, {len(faces)} faces)",
                                    tuple(sorted(rig.names[b] for b in bones)), "rigid_body" if rig.dynamic else "bones",
                                    follow))
    return result


def _shape_kind(rig, faces):
    """Skirt, coat or generic, judged from where the faces are."""
    v = rig.verts_of(faces)
    if rig.hips is None or not len(v):
        return "generic"
    z = rig.X[v, 2]
    if z.max() > rig.hips[2] + .2 * rig.height:
        return "coat"
    wraps = rig.around(v[z < rig.hips[2] + .03 * rig.height], rig.hips) >= 8
    return "skirt" if wraps else "generic"


def _group_weights(obj, name):
    """Weights of one vertex group as an array."""
    group = obj.vertex_groups.get(name)
    if group is None:
        raise ExtractError(f"Vertex group '{name}' does not exist on '{obj.name}'")
    out = np.zeros(len(obj.data.vertices))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == group.index:
                out[v.index] = g.weight
    return out


def detect(obj, vertex_group=None, material=None):
    """Return cloth candidates, best first.

    ``vertex_group`` or ``material`` names an explicit choice by the user, which
    then outranks everything else. Candidates may overlap; pass the ``faces`` of
    one, or a union of several, to :func:`build_job`.
    """
    return _detect(_prepare_rig(obj), vertex_group, material)


def _prepare_rig(obj):
    if obj is None or obj.type != "MESH":
        raise ExtractError("Pick a mesh object")
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    return _Rig(obj)


def _detect(rig, vertex_group=None, material=None):
    obj, found = rig.obj, []

    def add(faces, score, reason, source):
        faces = np.asarray(faces, np.int32)
        if len(faces):
            found.append(Candidate(faces, _shape_kind(rig, faces), score, reason, (), source, np.empty(0, np.int32)))

    slots = np.zeros(rig.nf, np.int32)
    obj.data.polygons.foreach_get("material_index", slots)
    materials = [(i, s.material.name) for i, s in enumerate(obj.material_slots) if s.material]
    if vertex_group:
        add(np.nonzero(rig.face_all(_group_weights(obj, vertex_group) > .01))[0], 1.0,
            f"vertex group '{vertex_group}' chosen by the user", "vertex_group")
    if material:
        picked = [i for i, name in materials if name == material]
        if not picked:
            raise ExtractError(f"Material '{material}' is not used on '{obj.name}'")
        add(np.nonzero(np.isin(slots, picked))[0], 1.0, f"material '{material}' chosen by the user", "material")

    if any(m.type == "CLOTH" for m in obj.modifiers):
        add(np.arange(rig.nf), .97, "the object already has a Cloth modifier", "cloth_modifier")
    found += _from_bones(rig)
    for g in obj.vertex_groups:
        if g.name not in rig.index and g.name != vertex_group and _CLOTH_WORDS.search(g.name) \
                and not _PIN_WORDS.search(g.name):
            add(np.nonzero(rig.face_all(_group_weights(obj, g.name) > .01))[0], .6,
                f"vertex group '{g.name}' has a cloth-like name", "vertex_group")
    named = [(i, n) for i, n in materials if n != material and _CLOTH_WORDS.search(n)]
    if named:
        add(np.nonzero(np.isin(slots, [i for i, _ in named]))[0], .5,
            "cloth-like material names: " + ", ".join(sorted({n for _, n in named})), "material")
    return sorted(found, key=lambda c: (-c.score, -len(c.faces)))


def find_body(obj):
    """Meshes the cloth can collide with, when the user picked none."""
    arm, scene = _armature(obj), bpy.context.scene
    out = [obj] if arm else []
    for o in scene.objects:
        if o.type != "MESH" or o == obj or o.rigid_body or o.hide_get() or o.hide_viewport:
            continue
        if (arm and _armature(o) == arm) or any(m.type == "COLLISION" for m in o.modifiers):
            if not any(m.type == "CLOTH" for m in o.modifiers):
                out.append(o)
    return out


# --------------------------------------------------------------------------
# Sampling animated meshes

_SIMULATED = {"CLOTH", "COLLISION", "SOFT_BODY", "PARTICLE_SYSTEM", "PARTICLE_INSTANCE", "FLUID", "DYNAMIC_PAINT", "EXPLODE"}
_DECORATION = {"SOLIDIFY", "SUBSURF", "MULTIRES", "BEVEL", "EDGE_SPLIT", "TRIANGULATE", "WIREFRAME", "REMESH", "DECIMATE",
               "WEIGHTED_NORMAL", "NORMAL_EDIT", "UV_PROJECT", "UV_WARP", "DATA_TRANSFER", "BUILD", "WELD"}
_REPEATING = {"MIRROR", "ARRAY", "SCREW", "SKIN", "MASK", "BOOLEAN"}


class _Sampler:
    """Evaluates copies of objects frame by frame and cleans up on exit."""

    def __init__(self, scene, objects, cloth):
        self.user, self.unit, self.cloth = scene, _unit_scale(scene), cloth
        self.objects = list(objects)
        self.arms = {a for a in map(_armature, self.objects) if a}
        self.live = _needs_rigid_world(self.arms, self.objects) and scene.rigidbody_world is not None
        self.copies, self.trash, self.hidden, self.keep = {}, [], [], {}
        self.temp = None

    def __enter__(self):
        try:
            self._open()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _open(self):
        self.old_frame = (self.user.frame_current, self.user.frame_subframe)
        self.channels = _read_channels(self.user)
        self.old_pose = [(a.data, a.data.pose_position) for a in self.arms]
        if self.live:
            self.scene = self.user
            layer = bpy.context.view_layer
            self.selected, self.active = [o for o in layer.objects if o.select_get()], layer.objects.active
            for o in self.scene.objects:            # do not pay for meshes nobody samples
                if o.type == "MESH" and not o.rigid_body and not o.hide_viewport:
                    self.hidden.append(o)
                    o.hide_viewport = True
        else:
            self.scene = self.temp = bpy.data.scenes.new("hybrid_cloth_sampling")
            for name in ("fps", "fps_base", "frame_map_old", "frame_map_new"):
                setattr(self.scene.render, name, getattr(self.user.render, name))
            self.scene.frame_start, self.scene.frame_end = self.user.frame_start, self.user.frame_end
            self.scene.gravity = self.user.gravity
        for obj in self.objects:
            self.copies[obj] = self._copy(obj)

    def _copy(self, obj):
        copy = obj.copy()
        self.trash.append(copy)
        if obj.mode == "EDIT":
            copy.data = obj.data.copy()
            self.trash.append(copy.data)
        self.scene.collection.objects.link(copy)
        copy.hide_viewport = False
        for m in list(copy.modifiers):
            ours = m.type == "MESH_CACHE" and re.match(r"hybrid[ _]?cloth", m.name, re.I)
            if obj == self.cloth and m.type in _REPEATING and m.show_viewport:
                raise ExtractError(f"Apply the '{m.name}' modifier on '{obj.name}' first: cloth needs its real mesh")
            if m.type in _SIMULATED or m.type in _DECORATION or ours:
                copy.modifiers.remove(m)
        return copy

    def __exit__(self, *_):
        for data, value in getattr(self, "old_pose", []):
            if data.pose_position != value:
                data.pose_position = value
        for item in self.trash:
            if isinstance(item, bpy.types.Object):
                bpy.data.objects.remove(item)
            else:
                bpy.data.meshes.remove(item)
        for o in self.hidden:
            o.hide_viewport = False
        if self.hidden:                                          # hiding also deselects
            layer = bpy.context.view_layer
            layer.update()
            for o in self.selected:
                o.select_set(True)
            layer.objects.active = self.active
        if self.temp:
            bpy.data.scenes.remove(self.temp)
        if hasattr(self, "channels"):                            # evaluation writes animated poses back
            self.user.frame_set(self.old_frame[0], subframe=self.old_frame[1])
            if _write_channels(self.channels):
                bpy.context.view_layer.update()
        self.trash, self.hidden, self.temp = [], [], None

    def frame(self, number):
        self.scene.frame_set(number)

    def rest(self, on):
        for arm in self.arms:
            if arm.data.library is None:
                arm.data.pose_position = "REST" if on else "POSE"
        self.graph()

    def graph(self):
        layer = self.scene.view_layers[0] if self.temp else bpy.context.view_layer
        layer.update()
        return layer.depsgraph

    def drop_unstable_nodes(self, obj):
        """Geometry nodes are welcome on cloth only if they keep the vertices."""
        copy, count = self.copies[obj], len(obj.data.vertices)
        for m in reversed(list(copy.modifiers)):
            if len(copy.evaluated_get(self.graph()).data.vertices) == count:
                return
            if m.type == "NODES":
                copy.modifiers.remove(m)
        if len(copy.evaluated_get(self.graph()).data.vertices) != count:
            raise ExtractError(f"A modifier on '{obj.name}' changes its vertices; apply it first")

    def mesh(self, obj):
        return self.copies[obj].evaluated_get(self.graph())

    def points(self, obj):
        """World positions (metres) in the current frame, in original vertex order."""
        ev = self.copies[obj].evaluated_get(self.scene.view_layers[0].depsgraph if self.temp
                                            else bpy.context.view_layer.depsgraph)
        return _to_world(_positions(ev.data), ev.matrix_world, self.unit)

    def shrink(self, obj, verts):
        """Keep only these vertices in a heavy copy. Returns True when it did."""
        copy, keys = self.copies[obj], obj.data.shape_keys
        plain = all(m.type == "ARMATURE" for m in copy.modifiers)
        still = keys is None or (keys.animation_data is None and all(k.value == 0 or k.mute for k in keys.key_blocks[1:]))
        if len(obj.data.vertices) < SHRINK_ABOVE or not plain or not still or len(verts) > .5 * len(obj.data.vertices):
            return False
        groups = {g.index: g.name for g in obj.vertex_groups}
        rows = {}
        source = obj.data.vertices
        for new, old in enumerate(verts.tolist()):
            for g in source[old].groups:
                if g.weight > 0:
                    rows.setdefault((groups[g.group], g.weight), []).append(new)
        small = bpy.data.meshes.new("hybrid_cloth_points")
        self.trash.append(small)
        small.vertices.add(len(verts))
        flat = _positions(obj.data) if keys is None else _basis(keys)
        small.vertices.foreach_set("co", flat[verts].ravel())
        copy.data = small
        copy.vertex_groups.clear()
        for name in groups.values():
            copy.vertex_groups.new(name=name)
        for (name, weight), index in rows.items():
            copy.vertex_groups[name].add(index, weight, "REPLACE")
        return True


_CHANNELS = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale")


def _read_channels(scene):
    """Transforms the user may have changed without keying them."""
    owners = [o for o in scene.objects]
    owners += [b for o in owners if o.pose for b in o.pose.bones]
    return [(o, [tuple(getattr(o, c)) for c in _CHANNELS]) for o in owners]


def _write_channels(saved):
    changed = False
    for owner, values in saved:
        for channel, value in zip(_CHANNELS, values):
            if tuple(getattr(owner, channel)) != value:
                setattr(owner, channel, value)
                changed = True
    return changed


def _basis(keys):
    flat = np.empty(len(keys.reference_key.data) * 3, np.float32)
    keys.reference_key.data.foreach_get("co", flat)
    return flat.reshape(-1, 3)


def _needs_rigid_world(arms, objects):
    """True when the pose, or an object, follows a rigid body simulation."""
    owners = [b for a in arms for b in a.pose.bones] + list(arms) + list(objects)
    for owner in owners:
        for c in owner.constraints:
            target = getattr(c, "target", None)
            if target is not None and not c.mute and (target.rigid_body or (target.parent and target.parent.rigid_body)):
                return True
    return any(o.rigid_body for o in objects)


# --------------------------------------------------------------------------
# Simplifying cloth: every remaining point is an original vertex

def _simplify(points, tris, pinned, target):
    """Reduce triangles by half-edge collapses, cheapest quadric error first.

    Open borders and the line between pinned and free cloth may only be thinned
    along themselves, so seams and the waistband keep their shape.
    """
    if len(tris) <= target:
        return tris
    P = [tuple(p) for p in points.tolist()]
    faces = [list(f) for f in tris.tolist()]
    around = [set() for _ in P]
    for i, f in enumerate(faces):
        for v in f:
            around[v].add(i)
    edge, count = np.unique(_edges(tris), axis=0, return_counts=True)
    locked = set(edge[count > 2].ravel().tolist())
    free = ~pinned
    rim_face = tris[free[tris].any(1) & pinned[tris].any(1)]
    rim = _edges(rim_face) if len(rim_face) else np.empty((0, 2), int)
    rim = rim[pinned[rim].all(1)]
    line = [set() for _ in P]                                    # neighbours along a feature line
    for a, b in np.concatenate([edge[count == 1], rim]).tolist():
        line[a].add(b)
        line[b].add(a)

    a, b, c = (points[tris[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1)
    unit = normal / np.maximum(area, 1e-20)[:, None]
    plane = np.concatenate([unit, -(unit * a).sum(1)[:, None]], 1)
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    quad = np.stack([plane[:, i] * plane[:, j] for i, j in pairs], 1) * area[:, None] / 6
    Q = np.zeros((len(points), 10))
    for k in range(3):
        np.add.at(Q, tris[:, k], quad)
    for i, f in enumerate(tris.tolist()):                        # walls that hold the feature lines
        for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if v in line[u]:
                d = points[v] - points[u]
                side = np.cross(d, unit[i])
                size = np.linalg.norm(side)
                if size > 1e-12:
                    side /= size
                    wall = np.append(side, -side @ points[u])
                    q = np.array([wall[m] * wall[n] for m, n in pairs]) * (d @ d) * 4
                    Q[u] += q
                    Q[v] += q
    Q = [tuple(q) for q in Q.tolist()]
    stamp, alive, left, heap = [0] * len(P), [True] * len(faces), len(faces), []

    def cost(v, u):
        """Price of moving v onto u."""
        q, r, (x, y, z) = Q[v], Q[u], P[u]
        q = [m + n for m, n in zip(q, r)]
        error = (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y
                 + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9])
        long = sum((m - n) ** 2 for m, n in zip(P[v], P[u]))
        return max(error, 0.0) + 2e-3 * long * long

    def neighbours(v):
        return {u for i in around[v] for u in faces[i]} - {v}

    def push(v):
        if v in locked or len(line[v]) not in (0, 2):
            return
        options = line[v] or neighbours(v)
        if options:
            price, u = min((cost(v, u), u) for u in options)
            heapq.heappush(heap, (price, v, u, stamp[v], 0))

    def cross(p, q, r):
        a0, a1, a2 = q[0] - p[0], q[1] - p[1], q[2] - p[2]
        b0, b1, b2 = r[0] - p[0], r[1] - p[1], r[2] - p[2]
        return a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0

    def allowed(v, u):
        shared = around[v] & around[u]
        if not shared or len(neighbours(v) & neighbours(u)) != len(shared):
            return False
        if line[v] and len(line[v] | line[u]) < 4 and line[v] - {u} <= line[u]:
            return False                                         # would close a small hole
        for i in around[v] - shared:
            f = faces[i]
            g = [u if k == v else k for k in f]
            old, new = cross(*(P[k] for k in f)), cross(*(P[k] for k in g))
            lo, ln = math.sqrt(sum(k * k for k in old)), math.sqrt(sum(k * k for k in new))
            if ln < 1e-10 or sum(m * n for m, n in zip(old, new)) < .3 * lo * ln:
                return False
            longest = max(sum((m - n) ** 2 for m, n in zip(P[g[k]], P[g[k - 1]])) for k in range(3))
            before = max(sum((m - n) ** 2 for m, n in zip(P[f[k]], P[f[k - 1]])) for k in range(3))
            if ln / longest < min(.1, .5 * lo / before):
                return False
        return True

    for v in range(len(P)):
        if around[v]:
            push(v)
    while heap and left > target:
        price, v, u, mark, tried = heapq.heappop(heap)
        if mark != stamp[v] or not around[v]:
            continue
        if not allowed(v, u):
            options = sorted((cost(v, k), k) for k in (line[v] or neighbours(v)))
            if tried + 1 < min(len(options), 6):
                price, u = options[tried + 1]
                heapq.heappush(heap, (price, v, u, mark, tried + 1))
            continue
        ring = neighbours(v)
        for i in around[v] & around[u]:
            alive[i] = False
            left -= 1
            for k in faces[i]:
                if k != v:
                    around[k].discard(i)
        for i in around[v]:
            if alive[i]:
                faces[i] = [u if k == v else k for k in faces[i]]
                around[u].add(i)
        around[v] = set()
        if line[v]:
            other = next(iter(line[v] - {u}))
            line[other].discard(v)
            line[u].discard(v)
            line[other].add(u)
            line[u].add(other)
            line[v] = set()
        Q[u] = tuple(m + n for m, n in zip(Q[u], Q[v]))
        for k in ring:
            stamp[k] += 1
            push(k)
    return np.array([f for f, ok in zip(faces, alive) if ok], np.int32).reshape(-1, 3)


# --------------------------------------------------------------------------
# Cloth and body meshes

def _weld_map(points, used, pin):
    """Map used vertices to one representative per place, preferring pinned ones."""
    used = used[np.argsort(-pin[used], kind="stable")]
    bm = bmesh.new()
    for p in points[used].tolist():
        bm.verts.new(p)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    pairs = bmesh.ops.find_doubles(bm, verts=bm.verts, dist=WELD_DISTANCE)["targetmap"]
    links = np.array([(a.index, b.index) for a, b in pairs.items()], np.int64).reshape(-1, 2)
    bm.free()
    out = np.arange(len(points))
    out[used] = used[_components(len(used), links)]              # label = smallest index = most pinned
    return out


def _cloth_mesh(rest, tris, pin, max_faces):
    """Weld, clean and if needed simplify. Triangles keep original vertex numbers."""
    used = np.unique(tris)
    tris = _weld_map(rest, used, pin)[tris]
    tris = tris[_clean_triangles(rest, tris)]
    # Loose bits without a pinned point would just fall off: leave them to the rig.
    label = _components(len(rest), _edges(tris))
    held = np.zeros(len(rest), int)
    np.add.at(held, label[np.unique(tris)], pin[np.unique(tris)] > PINNED)
    keep = held[label[tris[:, 0]]] >= 3
    dropped = tris[~keep]
    tris = tris[keep]
    if not len(tris):
        raise ExtractError("No cloth part has a pinned edge; choose a pin group")
    simplified = len(tris) > max_faces
    if simplified:
        used, small = np.unique(tris, return_inverse=True)
        small = _simplify(rest[used], small.reshape(-1, 3), pin[used] > PINNED, max_faces)
        tris = used[small]
        tris = tris[_clean_triangles(rest, tris)]
    return tris, simplified, len(dropped)


def _band_pin(rest, tris):
    """Last resort: hold the top edge of every connected part."""
    pin = np.zeros(len(rest))
    label = _components(len(rest), np.concatenate([_edges(tris), _coincident_links(rest, np.unique(tris))]))
    used = np.unique(tris)
    for part in np.unique(label[used]):
        v = used[label[used] == part]
        z = rest[v, 2]
        band = max(.04 * np.ptp(z), 1e-3)
        order = np.sort(z)[::-1]
        pin[v[z >= min(z.max() - band, order[min(MIN_PINS, len(z)) - 1])]] = 1
    return pin


def _coincident_links(points, used):
    ids = _same_place(points[used])
    first = np.full(ids.max() + 1, -1)
    first[ids[::-1]] = used[::-1]
    return np.stack([used, first[ids]], 1)


def _body_faces(rig, cloth_faces, follow):
    """Faces of a skinned mesh that act as the solid body."""
    free = np.ones(rig.nf, bool)
    free[cloth_faces] = False
    free[follow] = False
    if rig.arm is None or not len(rig.w):
        return np.nonzero(free)[0]
    loose, _ = rig.loose()
    away = {i for i in range(len(rig.names)) if i in rig.zone_head or i in rig.zone_hand}
    solid = (rig.own >= 0) & ~rig.owned_by(away)
    firm = solid & ~rig.owned_by(loose)
    faces = np.nonzero(free & rig.face_any(firm) & rig.face_all(solid))[0]
    out = []
    for part in rig.pieces(faces):                               # buttons and buckles only get in the way
        v = rig.verts_of(part)
        if np.linalg.norm(np.ptp(rig.X[v], axis=0)) > .06 * rig.height and firm[v].mean() > .5:
            out.append(part)
    return np.sort(np.concatenate(out)) if out else np.empty(0, np.int64)


def _near_mask(points, cloth, reach):
    """Points within roughly ``reach`` of any cloth point (voxel test)."""
    low = np.minimum(points.min(0), cloth.min(0)) - 2 * reach
    span = ((np.maximum(points.max(0), cloth.max(0)) - low) / reach).astype(np.int64) + 3

    def key(p):
        c = ((p - low) / reach).astype(np.int64)
        return (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]

    cells = np.unique(key(cloth))
    steps = [((x * span[1]) + y) * span[2] + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    return np.isin(key(points), np.unique(np.concatenate([cells + s for s in steps])))


def _new_mesh(points, tris):
    mesh = bpy.data.meshes.new("hybrid_cloth_body")
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.asarray(points, np.float32).ravel())
    mesh.loops.add(len(tris) * 3)
    mesh.loops.foreach_set("vertex_index", np.asarray(tris, np.int32).ravel())
    mesh.polygons.add(len(tris))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(tris) * 3, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    return mesh


def _decimate(points, tris, target):
    """Blender's Decimate on plain arrays, in a scene of its own."""
    used, small = np.unique(tris, return_inverse=True)
    points, tris = points[used], small.reshape(-1, 3)
    place = _same_place(points)
    first = np.unique(place, return_index=True)[1]
    points, tris = points[first], place[tris]
    tris = tris[_clean_triangles(points, tris)]
    if len(tris) > target:
        scene, mesh = bpy.data.scenes.new("hybrid_cloth_decimate"), _new_mesh(points, tris)
        obj = bpy.data.objects.new("hybrid_cloth_decimate", mesh)
        try:
            scene.collection.objects.link(obj)
            obj.modifiers.new("Decimate", "DECIMATE").ratio = target / len(tris)
            layer = scene.view_layers[0]
            layer.update()
            result = obj.evaluated_get(layer.depsgraph).data
            points, tris = _positions(result).astype(np.float64), _triangles(result)[0]
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)
            bpy.data.scenes.remove(scene)
        tris = tris[_clean_triangles(points, tris)]
    used, small = np.unique(tris, return_inverse=True)
    return points[used], small.reshape(-1, 3).astype(np.int32)


class _Binding:
    """Carries points along with the nearest triangle of an animated mesh."""

    def __init__(self, points, rest, tris):
        tree = BVHTree.FromPolygons(rest.tolist(), tris.tolist())
        hits = [tree.find_nearest(p) for p in points.tolist()]
        self.tri = tris[[h[2] for h in hits]]
        a, b, c = (rest[self.tri[:, i]] for i in range(3))
        e1, e2, d = b - a, c - a, points - a
        n = np.cross(e1, e2)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        aa, ab, bb = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        da, db = (d * e1).sum(1), (d * e2).sum(1)
        det = np.maximum(aa * bb - ab * ab, 1e-30)
        self.u, self.v = ((bb * da - ab * db) / det)[:, None], ((aa * db - ab * da) / det)[:, None]
        self.h = (d * n).sum(1)[:, None]

    def __call__(self, points):
        a, b, c = (points[self.tri[:, i]] for i in range(3))
        e1, e2 = b - a, c - a
        n = np.cross(e1, e2)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        return a + e1 * self.u + e2 * self.v + n * self.h


# --------------------------------------------------------------------------
# Building the job

def _choose_pin(rig, faces, pin_group, candidates, notes):
    """Pin weights per vertex, the matching candidates' kind and their trims."""
    chosen = np.zeros(rig.nf, bool)
    chosen[faces] = True
    match = [c for c in candidates if c.bones and chosen[c.faces].mean() > .5]
    kinds = {c.kind for c in match}
    kind = next((k for k in ("skirt", "coat") if k in kinds), None) or _shape_kind(rig, faces)
    follow = np.unique(np.concatenate([c.follow for c in match])) if match else np.empty(0, np.int64)
    follow = follow[~chosen[follow]].astype(np.int64)
    if pin_group:
        return _group_weights(rig.obj, pin_group), kind, follow
    cloth = next((m for m in rig.obj.modifiers if m.type == "CLOTH"), None)
    if cloth and cloth.settings.vertex_group_mass:
        return _group_weights(rig.obj, cloth.settings.vertex_group_mass), kind, follow
    if rig.arm:
        bones = {rig.index[b] for c in match for b in c.bones} or rig.loose()[0]
        if bones:
            pin = np.where(rig.total > 0, 1 - rig.share(bones), 1.0)
            verts = rig.verts_of(faces)
            if (pin[verts] > PINNED).sum() >= MIN_PINS and (pin[verts] <= PINNED).any():
                return np.clip(pin, 0, 1), kind, follow
    named = next((g.name for g in rig.obj.vertex_groups if _PIN_WORDS.search(g.name) and g.name not in rig.index), None)
    if named:
        notes.append(f"pinned by vertex group '{named}'")
        return _group_weights(rig.obj, named), kind, follow
    notes.append("no pin information found: the top edge is held")
    return None, kind, follow


def build_job(obj, faces, body_objs, f0, f1, pin_group=None, max_faces=4000, material="default"):
    """Sample frames ``f0``..``f1`` (inclusive) into a job dictionary.

    ``faces`` are polygon indices of ``obj`` (None: best guess). ``body_objs`` may
    contain ``obj`` itself; None or empty means :func:`find_body`. Besides the
    documented fields the job has ``unit_scale`` (metres per Blender unit),
    ``src_follow`` (trim faces that should ride along) and ``notes``.
    """
    scene, notes = bpy.context.scene, []
    f0, f1 = int(f0), int(f1)
    if f1 < f0:
        raise ExtractError("The last frame is before the first one")
    rig = _prepare_rig(obj)
    candidates = _detect(rig)
    if faces is None:
        if not candidates:
            raise ExtractError(f"No cloth found on '{obj.name}'")
        faces = candidates[0].faces
    faces = np.unique(np.asarray(faces, np.int64))
    if not len(faces) or faces[0] < 0 or faces[-1] >= rig.nf:
        raise ExtractError("The cloth selection is empty or does not belong to this mesh")
    bodies = [o for o in dict.fromkeys(body_objs or find_body(obj)) if o.type == "MESH" and len(o.data.polygons)]
    if not bodies:
        raise ExtractError("No body to collide with; pick at least one body object")

    pin, kind, follow = _choose_pin(rig, faces, pin_group, candidates, notes)
    tris, polygon = _triangles(obj.data)
    cloth_tris = tris[np.isin(polygon, faces)].astype(np.int64)
    rigs = {o: rig if o == obj else _prepare_rig(o) for o in bodies}
    objects = list(dict.fromkeys([obj, *bodies]))

    with _Sampler(scene, objects, obj) as sampler:
        sampler.frame(f0)
        sampler.rest(True)
        sampler.drop_unstable_nodes(obj)
        rest = sampler.points(obj)
        body_rest, body_tris = {}, {}
        for o in bodies:
            ev = sampler.mesh(o)
            t, poly = _triangles(ev.data)
            if len(ev.data.polygons) == rigs[o].nf and len(ev.data.vertices) == rigs[o].nv:
                own_cloth, trims = (faces, follow) if o == obj else (np.empty(0, int), np.empty(0, int))
                t = t[np.isin(poly, _body_faces(rigs[o], own_cloth, trims))]
            body_rest[o], body_tris[o] = sampler.points(o), t.astype(np.int64)
        mirrored = {o: np.linalg.det(np.array(sampler.mesh(o).matrix_world)[:3, :3]) < 0 for o in objects}
        segments = rig.segments() if rig.arm else np.zeros((0, 2, 3))
        if rig.arm:
            move = np.array(rig.arm.evaluated_get(sampler.graph()).matrix_world) @ \
                np.linalg.inv(np.array(rig.arm.matrix_world))
            segments = _to_world(segments.reshape(-1, 3) / rig.unit, move, rig.unit).reshape(-1, 2, 3)
        sampler.rest(False)

        if pin is None:
            pin = _band_pin(rest, cloth_tris)
        cloth_tris, simplified, dropped = _cloth_mesh(rest, cloth_tris, pin, int(max_faces))
        if dropped:
            notes.append(f"{dropped} triangles without a pinned edge are left to the rig")
        src_vert, faces_cloth = np.unique(cloth_tris, return_inverse=True)
        faces_cloth = faces_cloth.reshape(-1, 3).astype(np.int32)
        if mirrored[obj]:
            faces_cloth = faces_cloth[:, ::-1].copy()

        # First pass: which part of the body ever comes close to the cloth?
        near = {o: _near_mask(body_rest[o], rest[src_vert], BODY_REACH) for o in bodies}
        for k in _probe_frames(f0, f1, sampler.live, scene):
            sampler.frame(k)
            cloth_now = sampler.points(obj)[src_vert]
            for o in bodies:
                now = sampler.points(o)
                if len(now) != len(body_rest[o]):
                    raise ExtractError(f"'{o.name}' changes its vertices during the animation; apply its modifiers")
                near[o] |= _near_mask(now, cloth_now, BODY_REACH)
        for o in bodies:
            body_tris[o] = body_tris[o][near[o][body_tris[o]].any(1)]
        total = sum(map(len, body_tris.values()))
        if not total:
            raise ExtractError("The body never comes near the cloth in these frames")

        rest_body, faces_body, limb, carry, at = [], [], [], [], 0
        for o in bodies:
            t = body_tris[o]
            if not len(t):
                continue
            p, f = _decimate(body_rest[o], t, max(200, round(BODY_FACES * len(t) / total)))
            if not len(f):
                continue
            solid = t[_areas(body_rest[o], t) > TINY_AREA]
            bind = _Binding(p, body_rest[o], solid)
            r = rigs[o]
            is_limb = r.owned_by(r.zone_arm) if r.arm and len(body_rest[o]) == r.nv else np.zeros(len(body_rest[o]), bool)
            limb.append(is_limb[bind.tri].sum(1) >= 2)
            rest_body.append(p)
            faces_body.append((f[:, ::-1] if mirrored[o] else f) + at)
            carry.append((o, bind))
            at += len(p)

        needed = {o: [] for o in objects}
        needed[obj].append(src_vert)
        for o, bind in carry:
            needed[o].append(bind.tri.ravel())
        for o in objects:
            verts = np.unique(np.concatenate(needed[o])) if needed[o] else np.empty(0, int)
            if len(verts) and sampler.shrink(o, verts):
                back = np.full(len(body_rest[o]) if o in body_rest else rig.nv, -1)
                back[verts] = np.arange(len(verts))
                for q, bind in carry:
                    if q == o:
                        bind.tri = back[bind.tri]
                if o == obj:
                    cloth_at = back[src_vert]
                    continue
            if o == obj:
                cloth_at = src_vert

        # Second pass: every frame.
        count = f1 - f0 + 1
        anim_cloth = np.empty((count, len(src_vert), 3), np.float32)
        anim_body = np.empty((count, at, 3), np.float32)
        for k in range(count):
            sampler.frame(f0 + k)
            now = {o: sampler.points(o) for o in {obj, *(o for o, _ in carry)}}
            anim_cloth[k] = now[obj][cloth_at]
            anim_body[k] = np.concatenate([bind(now[o]) for o, bind in carry])

    job = {
        "rest_cloth": rest[src_vert].astype(np.float64), "faces_cloth": faces_cloth,
        "rest_body": np.concatenate(rest_body).astype(np.float64),
        "faces_body": np.concatenate(faces_body).astype(np.int32),
        "anim_cloth": anim_cloth, "anim_body": anim_body,
        "pin": pin[src_vert].astype(np.float32), "src_vert": src_vert.astype(np.int32),
        "src_faces": faces.astype(np.int32), "src_follow": follow.astype(np.int32),
        "bones": segments, "limb": np.concatenate(limb),
        "fps": float(scene.render.fps / scene.render.fps_base), "frame_start": f0,
        "kind": kind, "simplified": bool(simplified), "material": str(material),
        "unit_scale": _unit_scale(scene),
    }
    notes += validate_job(job)
    job["notes"] = "\n".join(notes)
    return job


def _probe_frames(f0, f1, live, scene):
    """Frames for the reach test. An unbaked simulation must be stepped in order."""
    if live and not scene.rigidbody_world.point_cache.is_baked:
        return range(min(f0, scene.rigidbody_world.point_cache.frame_start), f1 + 1)
    return np.unique(np.linspace(f0, f1, min(f1 - f0 + 1, max(12, (f1 - f0) // 10))).round().astype(int)).tolist()


# --------------------------------------------------------------------------
# Checking

def validate_job(job):
    """Raise :class:`JobError` for anything a solver would reject.

    Returns a list of warnings: things that work but may look wrong.
    """
    missing = [k for k in ("rest_cloth", "faces_cloth", "rest_body", "faces_body", "anim_cloth", "anim_body", "pin",
                           "src_vert", "src_faces", "bones", "limb", "fps", "frame_start", "kind", "simplified",
                           "material") if k not in job]
    if missing:
        raise JobError("Job fields missing: " + ", ".join(missing))
    c, b = len(job["rest_cloth"]), len(job["rest_body"])
    n = len(job["anim_cloth"])
    shapes = {"rest_cloth": (c, 3), "rest_body": (b, 3), "anim_cloth": (n, c, 3), "anim_body": (n, b, 3),
              "pin": (c,), "src_vert": (c,), "limb": (b,), "bones": (len(job["bones"]), 2, 3),
              "faces_cloth": (len(job["faces_cloth"]), 3), "faces_body": (len(job["faces_body"]), 3)}
    problems, warnings = [], []
    for key, shape in shapes.items():
        if np.shape(job[key]) != shape:
            problems.append(f"{key} has shape {np.shape(job[key])}, expected {shape}")
    if not (c and b and n and len(job["faces_cloth"]) and len(job["faces_body"])):
        problems.append("cloth, body or animation is empty")
    if problems:
        raise JobError("; ".join(problems))
    for key in ("rest_cloth", "rest_body", "anim_cloth", "anim_body", "pin", "bones"):
        if not np.isfinite(job[key]).all():
            problems.append(f"{key} contains NaN or infinity")
    for key, points in (("faces_cloth", "rest_cloth"), ("faces_body", "rest_body")):
        f, count = np.asarray(job[key]), len(job[points])
        if f.min() < 0 or f.max() >= count:
            problems.append(f"{key} points outside {points}")
            continue
        s = np.sort(f, axis=1)
        collapsed = int(((s[:, 0] == s[:, 1]) | (s[:, 1] == s[:, 2])).sum())
        repeated = len(s) - len(np.unique(s, axis=0))
        flat = int((_areas(np.asarray(job[points]), f) <= TINY_AREA).sum())
        if collapsed or repeated or flat:
            problems.append(f"{key}: {repeated} duplicate, {collapsed} collapsed, {flat} zero-area triangles")
        if len(np.unique(f)) != count:
            problems.append(f"{points} has points without a face")
        shared = np.unique(_edges(f), axis=0, return_counts=True)[1]
        if key == "faces_cloth" and (shared > 2).any():
            warnings.append(f"{int((shared > 2).sum())} cloth edges join more than two triangles (layers sewn together)")
    pin = np.asarray(job["pin"])
    if pin.min() < 0 or pin.max() > 1:
        problems.append("pin must be between 0 and 1")
    if (pin > PINNED).sum() < MIN_PINS:
        problems.append(f"only {int((pin > PINNED).sum())} pinned points, at least {MIN_PINS} are needed")
    if not (pin <= PINNED).any():
        problems.append("every cloth point is pinned; nothing would move")
    if len(np.unique(job["src_vert"])) != c:
        problems.append("src_vert maps two cloth points to one vertex")
    if job["kind"] not in ("skirt", "coat", "generic"):
        problems.append(f"unknown kind '{job['kind']}'")
    if not job["fps"] > 0:
        problems.append("fps must be positive")
    if problems:
        raise JobError("; ".join(problems))
    size = float(np.linalg.norm(np.ptp(job["rest_cloth"], axis=0)))
    if not .05 < size < 10:
        warnings.append(f"the cloth is {size:.3g} m across; check the scene's unit scale")
    return warnings
