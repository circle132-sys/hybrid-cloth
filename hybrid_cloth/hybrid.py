# SPDX-License-Identifier: GPL-3.0-or-later
"""Decide who simulates what, join the pieces, and check the outcome.

    plan = triage(job)                      which frames need a solver, and who tries first
    again = leftovers(job, plan, parts)     what the first one could not clean up
    result, verdict = choose(job, parts)    the best acceptable result, or a refusal

    result = merge(job, parts)              best of original / Blender / solver, per frame
    verdict = judge(job, result)            is the result really better than the original?

``parts`` is a list of solved pieces.  A piece is a dict with

    source       "zozo" or "blender" (or 2 / 1, the codes used in Result.source)
    verts        (N, C, 3) positions for the whole clip; only solved frames are read.
                 A shorter array is accepted together with ``start``, its first frame.
    done_ranges  [(a, b), ...] solved frames, ``b`` excluded
    weak_ranges  optional, solved frames that the backend itself found wanting

No statistic of the original motion tells beforehand whether Blender Cloth will cope
(docs/triage-notes.md), so one backend tries and the other one gets the leftovers.

Ranges are indices into the job arrays; texts for people name scene frames.  The module only
needs numpy, plus Blender's ``mathutils``; collision queries live in collide.py.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from . import collide

ORIGINAL, BLENDER, ZOZO = 0, 1, 2
LABELS = ("keep", "blender", "zozo")
BATCH = 64          # frames per collision query
_CODES = {"blender": BLENDER, "zozo": ZOZO}


@dataclass
class Thresholds:
    """Every tunable number.  Distances in metres, times in seconds."""

    # Triage: a sampled frame at or below all of these is left alone.
    keep_body_hits: int = 2         # intersecting cloth/body triangle pairs
    keep_self_hits: int = 2         # intersecting cloth/cloth triangle pairs
    keep_depth: float = 0.004       # deepest sampled cloth point, when anything crosses
    # Triage: a garment whose layers lie this close, or cross, at rest goes to the contact
    # solver as a whole; Blender Cloth tangles such layers.
    layer_near: float = 0.005
    layer_share: float = 0.08       # share of points with another layer that close
    layer_crossing: float = 0.02    # share of points on faces that cross at rest
    # Triage: segment clean-up.
    sample_step: float = 0.1        # time between measured frames
    max_samples: int = 700
    min_segment: float = 2.0        # shorter solved segments join a solved neighbour
    min_keep: float = 1.5           # shorter untouched gaps are solved as well
    pad: float = 0.5                # solved frames added around trouble, used for fading
    # Folds depend on where a simulation starts, so two results rarely lie on each other:
    # rather one long solved segment than several transitions.
    whole_share: float = 0.5        # more trouble than this: simulate the whole clip
    # Leftovers: a solved frame above any of these is tried again with the other backend.
    weak_body_hits: int = 2
    weak_self_hits: int = 6         # beyond what the original motion has

    # Merge.
    switch_cost: float = 40.0       # total crossings that justify another transition ...
    switch_far: float = 0.02        # ... and as many more for every such distance to cover
    mix_gain: float = 0.5           # crossings per frame a mix must save to beat one backend
    light: float = 1.0              # crossings per frame that may stay if nothing is better
    shake_unit: float = 0.004       # shake that counts as much as one crossing, metres
    original_cost: float = 0.5      # the original has to be better by this many crossings
    fade_min: float = 0.35
    fade_max: float = 0.7
    fade_speed: float = 0.4         # allowed extra speed while fading (m/s)
    bridge: float = 0.4             # failed gaps up to this long are interpolated
    bad_margin: int = 3             # frames dropped next to a broken frame
    bad_stretch: float = 3.0        # edge length ratio that means "exploded"
    bad_drift: float = 1.5          # distance from the original motion that means "lost"
    push_gap: float = 0.003         # clearance restored by the push-out
    push_reach: float = 0.05        # search distance around the body surface
    push_blind: float = 0.015       # deeper points only move if that is towards the solution
    push_rounds: int = 3
    layer_reach: float = 0.012      # cloth layers this close at rest keep their order
    # A solved frame that is worse than this many times the original frames around it, plus
    # the slack, is replaced by the best other source.
    worse_ratio: float = 1.1
    worse_slack: int = 3

    # Shared by the collision queries.
    pin_margin: float = 0.025       # body this close to pinned cloth is not counted
    probe_points: int = 300

    # Judge.
    judge_samples: int = 240
    judge_seam_samples: int = 80
    judge_body_frames: int = 3000   # up to this length every frame is checked for the body
    max_worst_ratio: float = 1.05   # worst frame compared with the original worst frame
    max_new_ratio: float = 2.0      # any frame compared with the original frames around it
    max_new_hits: int = 10          # ... plus this many
    max_extra_self_hits: float = 2.0
    max_stretch: float = 1.4        # 99 % of the edge length is stretched less than this
    max_pull: float = 0.04          # growth of any single edge, metres
    max_drift: float = 0.45
    max_jitter: float = 0.004       # high-frequency shake, metres
    max_jump: float = 0.045         # sudden change of the per-frame step, metres
    jump_ratio: float = 4.0         # ... and this many times larger than its surroundings
    push_near: float = 0.10         # a body part this close may have pushed the cloth ...
    push_speed: float = 1.3         # ... if the cloth is not faster than this many times it


DEFAULTS = Thresholds()


@dataclass
class Plan:
    """``ranges`` covers the clip in order: [(a, b, "keep" | "blender" | "zozo"), ...].

    The name is the backend that should try first; one plan never names both.
    """

    ranges: list
    stats: dict = field(default_factory=dict)


@dataclass
class Verdict:
    """``ok`` must be true before a result may be applied.

    Scores are the average number of intersecting triangle pairs per frame, lower is
    better.  ``reasons`` lists every failed check, or one summary line when it passed.
    Frames in ``reasons`` and ``details`` are scene frames.
    """

    ok: bool
    score_before: float
    score_after: float
    reasons: list
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------- geometry helpers


def _edges(faces):
    faces = np.asarray(faces)
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def _components(count, edges):
    """Connected component number of every vertex."""
    label = np.arange(count)
    while len(edges):
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        new = label.copy()
        np.minimum.at(new, edges[:, 0], low)
        np.minimum.at(new, edges[:, 1], low)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    return label


def _outward(verts, faces):
    """Flip the winding of body parts that are inside out (mirrored objects)."""
    faces = np.array(faces, dtype=np.int64).reshape(-1, 3)
    if not len(faces):
        return faces
    _, weld = np.unique(np.round(verts, 4), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    part = _components(weld.max() + 1, _edges(weld[faces]))[weld[faces[:, 0]]]
    tri = np.asarray(verts, float)[faces]
    for number in np.unique(part):
        mine = part == number
        local = tri[mine] - tri[mine].mean(axis=(0, 1))
        volume = np.einsum("ij,ij->i", local[:, 0], np.cross(local[:, 1], local[:, 2])).sum()
        if volume < 0:
            faces[mine] = faces[mine][:, ::-1]
    return faces


def _frames(job, seconds, least=1):
    return max(least, int(round(seconds * float(job.get("fps") or 30.0))))


def _first_frame(job):
    """Scene frame of index 0, for messages."""
    return int(job.get("frame_start") or 0)


def _runs(values):
    """[(start, end, value), ...] of equal neighbours."""
    values = np.asarray(values)
    if not len(values):
        return []
    cuts = np.concatenate([[0], np.nonzero(np.diff(values))[0] + 1, [len(values)]])
    return [(int(a), int(b), int(values[a])) for a, b in zip(cuts, cuts[1:])]


class _Probe:
    """Collision queries for one job.  Parts that no solver can change are left out."""

    def __init__(self, job, limits):
        self.limits = limits
        self.rest = np.asarray(job["rest_cloth"], float)
        self.faces = np.asarray(job["faces_cloth"], np.int64)
        self.pinned = np.asarray(job["pin"]) > 0.5
        self.free = np.nonzero(~self.pinned)[0]
        moving = ~self.pinned[self.faces].all(axis=1)
        self.cloth_faces = self.faces[moving]
        rest_body = np.asarray(job["rest_body"], float)
        body = _outward(rest_body, job["faces_body"])
        if self.pinned.any() and len(body):
            from mathutils.kdtree import KDTree

            tree = KDTree(int(self.pinned.sum()))
            for i, co in enumerate(self.rest[self.pinned].tolist()):
                tree.insert(co, i)
            tree.balance()
            near = np.array([tree.find(co)[2] for co in rest_body.tolist()])
            body = body[(near[body] > limits.pin_margin).all(axis=1)]
        self.body_faces = body
        step = max(1, len(self.free) // limits.probe_points)
        self.points = self.free[::step]
        # Crossings that the rest shape already has are nobody's fault.
        self.resting = int(collide.count_self(self.rest[None], self.cloth_faces)[0])

    def body_hits(self, cloth, body):
        """Intersecting triangle pairs for a stack of frames."""
        return collide.count_body(cloth, self.cloth_faces, body, self.body_faces)

    def self_hits(self, cloth):
        return np.maximum(collide.count_self(cloth, self.cloth_faces) - self.resting, 0)

    def surface(self, points, body):
        """(outward normal, height above the body, usable) for every point.

        ``height`` is negative inside.  Points that are far away, or whose closest spot is
        the open rim of the trimmed body, are not usable.
        """
        face, spot, distance = collide.closest(points, body, self.body_faces)
        if not len(self.body_faces) or not len(points):
            return np.zeros((len(points), 3)), np.full(len(points), np.inf), face >= 0
        tri = np.asarray(body, float)[self.body_faces[np.maximum(face, 0)]]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
        height = np.einsum("ij,ij->i", points - np.nan_to_num(spot), normal)
        reach = np.abs(distance)
        return normal, height, (face >= 0) & (reach <= self.limits.push_reach) & (
            np.abs(height) >= 0.5 * reach)

    def depth(self, verts, body):
        """How far the deepest sampled point is inside the body."""
        if not len(self.body_faces) or not len(self.points):
            return 0.0
        _, height, usable = self.surface(np.asarray(verts, float)[self.points], body)
        inside = height[usable & (height < 0)]
        return float(-inside.min()) if len(inside) else 0.0


# ---------------------------------------------------------------- triage


def _tidy(solved, min_segment, min_keep, pad):
    """Pad solved frames and drop gaps and segments that are not worth a transition."""
    solved = _around(solved, pad) > 0
    runs = _runs(solved.astype(int))
    for a, b, on in runs:
        if not on and b - a < min_keep and len(runs) > 1:
            solved[a:b] = True
    for a, b, on in _runs(solved.astype(int)):
        if on and b - a < min_segment:
            a = max(0, min(a - (min_segment - b + a) // 2, len(solved) - min_segment))
            solved[a:a + min_segment] = True
    return solved


def _is_layered(job, limits):
    """(does the garment have close layers at rest, share crossing, share close)."""
    from .blender_backend import rest_layers

    faces = np.asarray(job["faces_cloth"], np.int64)
    if not len(faces):
        return False, 0.0, 0.0
    distance, crossing = rest_layers(np.asarray(job["rest_cloth"], float), faces,
                                     1.6 * limits.layer_near)
    crossing, near = float(crossing.mean()), float((distance < limits.layer_near).mean())
    return crossing > limits.layer_crossing or near > limits.layer_share, crossing, near


def triage(job, material=None, thresholds=None, progress=None):
    """Measure the original motion: which frames need help, and who tries first.

    Frames without trouble are kept.  All others go to the contact solver when the garment
    has close layers, otherwise to Blender Cloth.  ``material`` is not needed any more and
    only accepted for older callers.
    """
    limits = thresholds or DEFAULTS
    cloth, body = job["anim_cloth"], job["anim_body"]
    count = len(cloth)
    if not count:
        return Plan([], {"frames": 0})
    probe = _Probe(job, limits)
    step = max(1, min(_frames(job, limits.sample_step), 1 + count // 2),
               -(-count // limits.max_samples))
    samples = sorted(set(range(0, count, step)) | {count - 1})

    hits, folds = [], []
    for start in range(0, len(samples), BATCH):
        some = samples[start:start + BATCH]
        now = cloth[some]
        hits.append(probe.body_hits(now, body[some]))
        folds.append(probe.self_hits(now))
        if progress:
            progress(0.8 * (start + len(some)) / len(samples))
    hits, folds = np.concatenate(hits).astype(float), np.concatenate(folds).astype(float)
    # Without a single crossing the cloth is not inside; the depth would only be a guess.
    depth = np.array([probe.depth(cloth[k], body[k]) if hit else 0.0
                      for k, hit in zip(samples, hits)])
    trouble = ((hits > limits.keep_body_hits) | (folds > limits.keep_self_hits)
               | (depth > limits.keep_depth))

    # A measured frame speaks for everything up to its neighbours.
    solved = np.zeros(count, bool)
    for i, k in enumerate(samples):
        a = samples[i - 1] + 1 if i else 0
        b = samples[i + 1] if i + 1 < len(samples) else count
        solved[a:b] |= trouble[i]
    layered, crossing, near = False, 0.0, 0.0
    if solved.any():
        solved = _tidy(solved, _frames(job, limits.min_segment),
                       _frames(job, limits.min_keep), _frames(job, limits.pad))
        layered, crossing, near = _is_layered(job, limits)
        if solved.mean() > limits.whole_share:
            solved[:] = True
    labels = np.where(solved, ZOZO if layered else BLENDER, ORIGINAL)
    stats = {
        "frames": count,
        "sampled": len(samples),
        "share": {name: float((labels == i).mean()) for i, name in enumerate(LABELS)},
        "layered": layered, "rest_crossing": crossing, "rest_near": near,
        "body_hits": float(hits.mean()), "worst_body_hits": int(hits.max()),
        "self_hits": float(folds.mean()), "worst_self_hits": int(folds.max()),
        "depth": float(depth.max()),
        "samples": {"frame": samples, "body_hits": hits.tolist(), "self_hits": folds.tolist(),
                    "depth": depth.tolist()},
    }
    return Plan([(a, b, LABELS[value]) for a, b, value in _runs(labels)], stats)


# ---------------------------------------------------------------- merge


class _Track:
    """Frames of one source; ``ok`` tells which of them may be used."""

    def __init__(self, count):
        self.ok = np.zeros(count, bool)
        self.pieces = []            # (start, array)
        self.owner = np.full(count, -1)

    def add(self, start, verts, usable):
        fresh = usable & ~self.ok[start:start + len(verts)]
        self.owner[start:start + len(verts)][fresh] = len(self.pieces)
        self.ok[start:start + len(verts)] |= usable
        self.pieces.append((start, verts))

    def get(self, a, b):
        out = None
        for i, k in enumerate(range(a, b)):
            start, verts = self.pieces[self.owner[k]]
            if out is None:
                out = np.empty((b - a,) + verts.shape[1:], np.float32)
            out[i] = verts[k - start]
        return out


def _healthy(job, start, verts, limits):
    """Which frames are finite, not exploded and still near the character."""
    edges = _edges(job["faces_cloth"])
    rest = np.asarray(job["rest_cloth"], float)
    length = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    edges, length = edges[length > 1e-4], length[length > 1e-4]
    anim = job["anim_cloth"]
    good = np.zeros(len(verts), bool)
    for i, frame in enumerate(verts):
        if not np.isfinite(frame).all():
            continue
        original = anim[start + i]
        if np.abs(frame - original).max() > limits.bad_drift:
            continue
        ratio = np.linalg.norm(frame[edges[:, 0]] - frame[edges[:, 1]], axis=1) / length
        base = np.linalg.norm(original[edges[:, 0]] - original[edges[:, 1]], axis=1) / length
        limit = max(limits.bad_stretch, 1.5 * float(np.quantile(base, 0.99)))
        good[i] = not len(ratio) or float(np.quantile(ratio, 0.99)) <= limit
    return good


def _collect(job, parts, limits, log):
    count = len(job["anim_cloth"])
    tracks = {BLENDER: _Track(count), ZOZO: _Track(count)}
    if isinstance(parts, dict):
        parts = [dict(part, source=name) for name, part in parts.items() if part]
    for part in parts or []:
        name = part.get("source", part.get("backend"))
        code = _CODES.get(name) if isinstance(name, str) else int(name or 0)
        if code not in tracks:
            raise ValueError(f"Unknown backend in solved part: {name!r}")
        verts = part.get("verts")
        if verts is None:
            continue
        verts, start = np.asarray(verts), int(part.get("start", 0))
        if verts.shape[1:] != job["anim_cloth"].shape[1:] or start + len(verts) > count:
            log.append(f"Ignored a {LABELS[code]} part with the wrong shape {verts.shape}.")
            continue
        done = part.get("done_ranges")
        if done is None:
            done = [(start, start + len(verts))]
        wanted = np.zeros(count, bool)
        for a, b in done:
            wanted[max(0, int(a)):int(b)] = True
        for a, b in part.get("failed_ranges") or []:
            wanted[max(0, int(a)):int(b)] = False
        usable = wanted[start:start + len(verts)]
        good = np.ones(len(verts), bool)
        for a, b, on in _runs(usable.astype(int)):
            if on:
                good[a:b] = _healthy(job, start + a, verts[a:b], limits)
        bad = np.nonzero(usable & ~good)[0]
        for k in bad:
            usable[max(0, k - limits.bad_margin):k + limits.bad_margin + 1] = False
        if len(bad):
            log.append(f"Dropped {len(bad)} broken {LABELS[code]} frames, "
                       f"first at {_first_frame(job) + start + bad[0]}.")
        tracks[code].add(start, verts, usable)
    return tracks


def leftovers(job, plan, parts, weak=True, thresholds=None):
    """Planned frames that ``parts`` leave unsolved or, with ``weak``, still crossing.

    Give these to the other backend.  With ``weak`` every planned segment that has a problem
    is returned completely: short pieces of two simulations do not fit together.
    """
    limits, count = thresholds or DEFAULTS, len(job["anim_cloth"])
    planned, solved, clean = np.zeros((3, count), bool)
    for a, b, name in plan.ranges:
        planned[a:b] = name != LABELS[ORIGINAL]
    probe, anim, body = _Probe(job, limits), job["anim_cloth"], job["anim_body"]
    for part in parts:
        fine = np.zeros(count, bool)
        for track in _collect(job, [part], limits, []).values():
            solved |= track.ok
            for a, b, on in _runs((track.ok & planned).astype(int)):
                if on and weak:
                    verts = track.get(a, b)
                    folds = _all_hits(probe.self_hits, verts)
                    folds -= _all_hits(probe.self_hits, anim[a:b])
                    fine[a:b] = (folds <= limits.weak_self_hits) & (
                        _all_hits(probe.body_hits, verts, body[a:b]) <= limits.weak_body_hits)
        weak_ranges = part.get("weak_ranges")
        for a, b in weak_ranges if weak_ranges is not None else ():
            fine[a:b] = False
        clean |= fine
    bad = planned & ~(clean if weak else solved)
    if weak:
        for a, b, on in _runs(planned.astype(int)):
            bad[a:b] = on and bad[a:b].any()
    return [(a, b) for a, b, on in _runs(bad.astype(int)) if on]


class _Strain:
    """How much every frame stretches the cloth.

    Percentiles are weighted by edge length.  Real garments have many edges of a millimetre
    or two in hems and between layers; a contact solver opens those by its contact distance,
    which doubles their length and cannot be seen.
    """

    def __init__(self, job):
        rest = np.asarray(job["rest_cloth"], float)
        edges = _edges(job["faces_cloth"])
        length = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
        self.edges, self.rest = edges[length > 1e-4], length[length > 1e-4]

    def lengths(self, verts):
        a, b = self.edges.T
        verts = np.asarray(verts, np.float32)
        return np.linalg.norm(verts[:, a] - verts[:, b], axis=2)

    def measure(self, verts, original):
        """(stretch, stretch of the original, longest growth of one edge) per frame."""
        if not len(self.rest):
            return np.ones(len(verts)), np.ones(len(verts)), np.zeros(len(verts))
        rows = []
        for a in range(0, len(verts), BATCH):
            new, old = self.lengths(verts[a:a + BATCH]), self.lengths(original[a:a + BATCH])
            grown = (new - np.maximum(old, self.rest)).max(axis=1)
            rows.append(np.stack([self._most(new), self._most(old), grown]))
        return np.concatenate(rows, axis=1)

    def _most(self, length):
        ratio = length / self.rest
        order = np.argsort(ratio, axis=1)
        share = np.cumsum(self.rest[order], axis=1)
        spot = np.minimum((share < 0.99 * share[:, -1:]).sum(axis=1), len(self.rest) - 1)
        rows = np.arange(len(ratio))
        return ratio[rows, order[rows, spot]]


def _overstretched(new, old, grown, limits):
    return (new > np.maximum(limits.max_stretch, 1.1 * old)) | (grown > limits.max_pull)


def _pick(job, tracks, limits):
    """The best source of every frame: fewest crossings, and less shaking among clean ones.

    A frame counts as clean up to the numbers that triage tolerates as well.  The original
    motion takes part too, with a handicap: a solver may make things worse.  Changing the
    source has a price, so the choice does not flicker.
    """
    anim, body = np.asarray(job["anim_cloth"], np.float32), job["anim_body"]
    count = len(anim)
    usable = tracks[BLENDER].ok | tracks[ZOZO].ok
    if not usable.any():
        return np.zeros(count, int)
    probe, room = _Probe(job, limits), _frames(job, limits.fade_min, 2) // 2 + 2
    cost, crossings = np.full((count, 3), np.inf), np.zeros((count, 3))
    strain = _Strain(job)
    cost[~usable, ORIGINAL] = 0
    for code, ok in ((ORIGINAL, usable), (BLENDER, tracks[BLENDER].ok), (ZOZO, tracks[ZOZO].ok)):
        for a, b, on in _runs(ok.astype(int)):
            if not on:
                continue
            verts = anim[a:b] if code == ORIGINAL else tracks[code].get(a, b)
            cuts, folds = _all_hits(probe.body_hits, verts, body[a:b]), _all_hits(
                probe.self_hits, verts)
            crossings[a:b, code] = cuts + folds
            hits = np.maximum(cuts - limits.keep_body_hits, 0)
            hits += np.maximum(folds - limits.keep_self_hits, 0)
            if code != ORIGINAL:
                hits += 50 * _overstretched(*strain.measure(verts, anim[a:b]), limits)
            # Widened, because a single bad frame needs room for two transitions.
            cost[a:b, code] = (_around(hits, room)
                               + _motion(verts, probe.free)[0] / limits.shake_unit)
            if code == ORIGINAL:
                cost[a:b, code] += limits.original_cost
    # Fading between cloth that hangs far apart pulls it through the legs.
    price = np.zeros((count, 3, 3))
    for one, two in ((ORIGINAL, BLENDER), (ORIGINAL, ZOZO), (BLENDER, ZOZO)):
        ok = tracks[two].ok & (usable if one == ORIGINAL else tracks[one].ok)
        for a, b, on in _runs(ok.astype(int)):
            if on and len(probe.points):
                left = anim[a:b] if one == ORIGINAL else tracks[one].get(a, b)
                apart = np.linalg.norm(left[:, probe.points]
                                       - tracks[two].get(a, b)[:, probe.points], axis=2)
                price[a:b, one, two] = np.quantile(apart, 0.95, axis=1) / limits.switch_far
        price[:, two, one] = price[:, one, two]
    price = limits.switch_cost * (1 + price) * (1 - np.eye(3))
    # Cheapest path through the clip.
    total, back, column = cost[0].copy(), np.zeros((count, 3), int), np.arange(3)
    for k in range(1, count):
        step = total[:, None] + price[k]
        back[k] = np.argmin(step + 1e-9 * (1 - np.eye(3)), axis=0)
        total = step[back[k], column] + cost[k]
    source = np.empty(count, int)
    source[-1] = total.argmin()
    for k in range(count - 1, 0, -1):
        source[k - 1] = back[k, source[k]]
    # Do not touch a segment that was no worse before.
    for a, b, on in _runs((source != ORIGINAL).astype(int)):
        solved = crossings[np.arange(a, b), source[a:b]].sum()
        if on and crossings[a:b, ORIGINAL].sum() <= solved:
            source[a:b] = ORIGINAL
    return source


def _ease(count):
    """0..1 with zero speed and acceleration at both ends (ends excluded)."""
    x = np.arange(1, count + 1) / (count + 1)
    return (x ** 3 * (x * (6 * x - 15) + 10))[:, None, None]


def _reach(ok, start, step):
    """How many frames in a row are usable from ``start`` going forward or back."""
    n, k = 0, start
    while 0 <= k < len(ok) and ok[k]:
        n, k = n + 1, k + step
    return n


def merge(job, parts, thresholds=None, progress=None):
    """Join the solved parts with the original motion.

    Every frame uses the source with the fewest crossings, and the one that shakes less when
    several are clean.  Frames that nobody solved keep the original motion.
    Returns a Result dict: ``verts``, ``source``, ``log`` and ``seams`` ((M, 2) frames
    touched by a transition).
    """
    limits, log = thresholds or DEFAULTS, []
    anim = np.asarray(job["anim_cloth"], np.float32)
    count = len(anim)
    tracks = _collect(job, parts, limits, log)

    source = _pick(job, tracks, limits)
    chosen = (source == ORIGINAL) & (tracks[BLENDER].ok | tracks[ZOZO].ok)
    # The first pass only looks for bad solved frames, so the costly clean-up can wait.
    out, used, seams = _join(job, tracks, source, chosen, replace(limits, push_rounds=0), [])
    skip = np.zeros(count, bool)
    for a, b in seams:
        skip[a:b] = True
    probe, old = _Probe(job, limits), np.zeros(count, int)
    if used.any():
        old = _all_hits(probe.body_hits, anim, job["anim_body"])
    for attempt in range(3):
        changed = _avoid_worse(job, tracks, source, chosen, out, used, skip, probe, old, log)
        if attempt and not changed:
            break
        notes, skip = [], np.zeros(count, bool)
        out, used, seams = _join(job, tracks, source, chosen, limits, notes, progress)
    log += notes
    _calm_snaps(job, out, used, seams, probe, log)
    shares = ", ".join(f"{name} {int((used == i).sum())}" for i, name in enumerate(LABELS))
    log.insert(0, f"{count} frames: {shares}; {len(seams)} transitions.")
    return {"verts": out, "source": used.astype(np.uint8), "log": "\n".join(log),
            "seams": np.array(seams, np.int32).reshape(-1, 2)}


def _around(values, reach):
    """Largest value within ``reach`` frames."""
    wide = np.pad(np.asarray(values), reach, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(wide, 2 * reach + 1).max(axis=1)


def _all_hits(count_hits, *stacks):
    """Run a hit count over whole clips without copying them into one big query."""
    return np.concatenate([count_hits(*(np.asarray(x[a:a + BATCH]) for x in stacks))
                           for a in range(0, len(stacks[0]), BATCH)])


def _avoid_worse(job, tracks, source, chosen, out, used, skip, probe, old, log):
    """Pick another source where the solved cloth cuts deeper into the body than before.

    Updates ``source`` and marks the frames in ``chosen``; true when anything changed.
    """
    if not (used != ORIGINAL).any():
        return False
    limits, anim, body = probe.limits, job["anim_cloth"], job["anim_body"]
    reach = 3
    new = old.copy()
    for a, b, moved in _runs((out != anim).any(axis=(1, 2)).astype(int)):
        if moved:
            new[a:b] = _all_hits(probe.body_hits, out[a:b], body[a:b])
    bad = new > limits.worse_ratio * _around(old, reach) + limits.worse_slack
    bad &= ~skip & ~chosen
    # Leave room for the fades, so that the bad frame itself is replaced completely.
    room = _frames(job, limits.fade_min, 2) // 2 + 2
    changed = False
    for a, b, on in _runs((_around(bad, room) > 0).astype(int)):
        if not on:
            continue
        spots = a + np.nonzero(bad[a:b])[0]
        best, before = None, int(new[spots].max())
        for code in (ORIGINAL, BLENDER, ZOZO):
            if (source[spots] == code).all():
                continue
            if code == ORIGINAL:
                hits = old[a:b]
            elif tracks[code].ok[a:b].all():
                hits = _all_hits(probe.body_hits, tracks[code].get(a, b), body[a:b])
            else:
                continue
            if best is None or (hits.max(), hits.sum()) < best[:2]:
                best = (hits.max(), hits.sum(), code)
        if best and best[0] < before:
            source[a:b] = best[2]
            chosen[a:b] = changed = True
            log.append(f"Frames {_first_frame(job) + a}-{_first_frame(job) + b - 1} were worse "
                       f"than the original ({before} hits); "
                       f"used {LABELS[best[2]] if best[2] else 'the original'} ({best[0]}).")
    return changed


def _join(job, tracks, source, chosen, limits, log, progress=None):
    """Compose the clip from one source per frame.  Returns (verts, source, seams).

    ``chosen`` marks frames whose source was picked on purpose; other short gaps in the
    solved frames are failures and get interpolated.
    """
    anim, source = np.asarray(job["anim_cloth"], np.float32), source.copy()
    count = len(anim)

    def read(code, a, b):
        return anim[a:b] if code == ORIGINAL else tracks[code].get(a, b)

    def usable(code):
        return np.ones(count, bool) if code == ORIGINAL else tracks[code].ok

    out, runs, seams = anim.copy(), _runs(source), []
    for a, b, code in runs:
        if code != ORIGINAL:
            out[a:b] = read(code, a, b)

    goal, clean = out.copy(), source != ORIGINAL    # solver positions while fading
    shortest, longest = _frames(job, limits.fade_min, 2), _frames(job, limits.fade_max, 2)
    bridge, fps = _frames(job, limits.bridge), float(job.get("fps") or 30.0)
    bridged, cuts = set(), []
    for i, (a, b, code) in enumerate(runs):
        # Triage never leaves gaps this short, so frames are missing here.
        if 0 < i < len(runs) - 1 and code == ORIGINAL and b - a <= bridge and (
                not chosen[a:b].any()):
            bridged.update((i, i + 1))
            _bridge(out, anim, a, b)
            seams.append((a, b))
            log.append("Interpolated a failed gap, frames "
                       f"{_first_frame(job) + a}-{_first_frame(job) + b - 1}.")

    for i in range(1, len(runs)):
        if i in bridged:
            continue
        (a, t, old), (_, b, new) = runs[i - 1], runs[i]
        # Keep at least half of every segment free for the transition at its other end.
        before = min(_reach(usable(new), t - 1, -1), (t - a) // 2 if i > 1 else t - a)
        after = min(_reach(usable(old), t, 1), (b - t) // 2 if i + 1 < len(runs) else b - t)
        if before + after < shortest:
            cuts.append((t, min(longest, b - t)))
            continue
        spot = slice(t, t + 1) if after else slice(t - 1, t)
        apart = read(new, spot.start, spot.stop) - read(old, spot.start, spot.stop)
        apart = float(np.quantile(np.linalg.norm(apart, axis=2), 0.99))
        need = int(np.ceil(1.875 * apart / limits.fade_speed * fps))
        size = min(max(need, shortest), longest, before + after)
        head = min(before, max(size - after, round(size * before / (before + after))))
        s, e = t - head, t - head + size
        u = _ease(size).astype(np.float32)
        out[s:e] = read(old, s, e) * (1 - u) + read(new, s, e) * u
        goal[s:e], clean[s:e] = read(max(old, new), s, e), True
        source[s:e] = np.where(u[:, 0, 0] < 0.5, old, new)
        seams.append((s, e))
    for t, size in cuts:            # nothing to fade with: carry the motion over instead
        size = _carry_over(out, t, size, limits, fps)
        seams.append((t - 1, t + size))

    seams.sort()
    if seams:
        _clear_body(job, out, goal, clean, seams, limits, progress)
    held = np.asarray(job["pin"]) >= 0.999
    out[:, held] = anim[:, held]        # no gap at the waistband
    return out, source, seams


def _calm_snaps(job, out, used, seams, probe, log, reach=9):
    """Slow down cloth that was caught somewhere and snaps free within a frame or two.

    Only for frames in which no body part explains the speed.  The motion is spread over
    more frames, unless that brings the cloth into the body.
    """
    limits, anim = probe.limits, job["anim_cloth"]
    faded = {k for a, b in seams for k in range(int(a) - 1, int(b) + 1)}
    spots = [k for k in _jump_frames(anim, out, probe.free, limits)
             if used[k] != ORIGINAL and k not in faded and not _pushed(job, out, k, limits)]
    windows = []
    for k in spots:
        a, b = max(0, k - reach), min(len(out), k + reach + 2)
        if windows and a <= windows[-1][1]:
            windows[-1][1] = b
        else:
            windows.append([a, b])
    for a, b in windows:
        s, e = max(0, a - reach), min(len(out), b + reach)
        x = np.minimum(np.arange(b - a) + (1 if a else 6), (b - a - np.arange(b - a))
                       if b < len(out) else 6) / 6
        x = np.clip(x, 0, 1)[:, None, None]
        old, held = out[a:b], np.asarray(job["pin"]) >= 0.999

        def score(verts):
            return probe.body_hits(verts, job["anim_body"][a:b]) + probe.self_hits(verts)

        done = False
        for rounds in (12, 6):
            smooth = out[s:e].astype(float)
            for _ in range(rounds):
                smooth = _over_time(smooth)
            trial = out[s:e].copy()
            trial[a - s:b - s] += ((smooth[a - s:b - s] - old) * x * x * (3 - 2 * x)).astype(
                np.float32)
            piece = dict(job, anim_body=job["anim_body"][s:e])
            _clear_body(piece, trial, out[s:e], np.ones(e - s, bool), [(a - s, b - s)], limits)
            trial[:, held] = out[s:e][:, held]
            extra = score(trial[a - s:b - s]) - score(old)
            done = extra.max() <= limits.weak_self_hits and extra.mean() <= 1 and (
                not _jump_frames(anim[s:e], trial, probe.free, limits))
            if done:
                out[s:e] = trial
                break
        first = _first_frame(job)
        log.append(f"{'Slowed down a snap' if done else 'The cloth snaps'}, "
                   f"frames {first + a}-{first + b - 1}.")


def _bridge(out, anim, a, b):
    """Fill [a, b) by easing between the distances to the original motion on both sides.

    Matching the speed of every point as well would look tempting, but it amplifies their
    small differences and the cloth crosses itself hundreds of times.
    """
    first, last = out[a - 1] - anim[a - 1], out[b] - anim[b]
    x = (np.arange(1, b - a + 1) / (b - a + 1))[:, None, None]
    out[a:b] = anim[a:b] + first + (last - first) * (x * x * (3 - 2 * x))


def _carry_over(out, t, longest, limits, fps):
    """Hard cut at ``t``: start where the old motion was heading and ease into the new one.

    The first step is the average of the old and the new one, so the speed changes in two
    small stages instead of one large jump.  Returns the number of changed frames.
    """
    before = out[t - 1] - out[t - 2] if t > 1 else 0 * out[t - 1]
    after = out[t + 1] - out[t] if t + 1 < len(out) else 0 * out[t]
    offset = out[t - 1] + (before + after) / 2 - out[t]
    apart = float(np.quantile(np.linalg.norm(offset, axis=1), 0.99))
    size = int(np.ceil(1.5 * apart / limits.fade_speed * fps))
    size = min(max(size, _frames({"fps": fps}, limits.fade_min, 2)), longest)
    x = (np.arange(size) / size)[:, None, None]
    out[t:t + size] += (offset * (1 - x * x * (3 - 2 * x))).astype(np.float32)
    return size


class _Spread:
    """Averages over neighbouring points; close layers count as neighbours too."""

    def __init__(self, rest, faces):
        from mathutils.kdtree import KDTree

        tree = KDTree(len(rest))
        for i, co in enumerate(rest.tolist()):
            tree.insert(co, i)
        tree.balance()
        links = [_edges(faces)]
        layers = [(i, j) for i, co in enumerate(rest.tolist())
                  for _, j, distance in tree.find_n(co, 8) if i < j and distance < 0.012]
        if layers:
            links.append(np.array(layers))
        links = np.unique(np.concatenate(links), axis=0)
        links = np.concatenate([links, links[:, ::-1]])
        one, self.two = links[np.argsort(links[:, 0], kind="stable")].T
        self.used, self.first, self.degree = np.unique(one, return_index=True,
                                                       return_counts=True)

    def mean(self, values):
        out = np.zeros_like(values)
        out[:, self.used] = (np.add.reduceat(values[:, self.two], self.first, axis=1)
                             / self.degree[:, None])
        return out

    def highest(self, values):
        out = values.copy()
        out[:, self.used] = np.maximum(
            values[:, self.used], np.maximum.reduceat(values[:, self.two], self.first, axis=1))
        return out


_KERNEL = (1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16)


def _over_time(values):
    wide = np.pad(values, ((2, 2), (0, 0), (0, 0)), mode="edge")
    return sum(w * wide[i:i + len(values)] for i, w in enumerate(_KERNEL))


class _Layers:
    """Points and the cloth layer lying next to them at rest, on a known side."""

    def __init__(self, rest, faces, reach):
        near = [set() for _ in rest]
        for face in faces.tolist():
            for v in face:
                near[v].update(face)
        around = [set().union(*(near[w] for w in near[v])) if near[v] else set()
                  for v in range(len(rest))]
        tree = collide.bvh(rest, faces.tolist())
        points, tris, spots = [], [], []
        for v, co in enumerate(rest.tolist()):
            best = None
            for spot, _, face, distance in tree.find_nearest_range(co, reach):
                if (best is None or distance < best[2]) and around[v].isdisjoint(
                        faces[face].tolist()):
                    best = (spot, face, distance)
            if best and best[2] > 1e-5:
                points.append(v)
                tris.append(faces[best[1]])
                spots.append(list(best[0]))
        self.points = np.array(points, np.int64)
        self.tris = np.array(tris, np.int64).reshape(-1, 3)
        if not len(points):
            return
        corner = rest[self.tris]
        edges = np.stack([corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]], axis=2)
        uv = np.einsum("kij,kj->ki", np.linalg.pinv(edges), np.array(spots) - corner[:, 0])
        self.bary = np.clip(np.c_[1 - uv.sum(axis=1), uv], 0, 1)
        self.bary /= self.bary.sum(axis=1, keepdims=True)
        apart, normal = self._apart(rest[None])
        height = np.einsum("tkx,tkx->k", apart, normal)
        keep = np.abs(height) > 0.3 * np.linalg.norm(apart[0], axis=1)  # beside, not above
        self.points, self.tris, self.bary = self.points[keep], self.tris[keep], self.bary[keep]
        self.side, self.gap = np.sign(height[keep]), np.abs(height[keep])

    def _apart(self, verts):
        corner = verts[:, self.tris]
        normal = np.cross(corner[:, :, 1] - corner[:, :, 0], corner[:, :, 2] - corner[:, :, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-20)
        spot = np.einsum("kc,tkcx->tkx", self.bary, corner)
        return verts[:, self.points] - spot, normal

    def push(self, verts, gap, reach):
        """Move both layers half of what is missing to restore their order and distance."""
        out, weight = np.zeros_like(verts), np.zeros(verts.shape[:2])
        if not len(self.points):
            return out
        apart, normal = self._apart(verts)
        height = np.einsum("tkx,tkx->tk", apart, normal) * self.side
        lack = np.minimum(self.gap, gap) - height
        t, k = np.nonzero((lack > 1e-5) & (np.linalg.norm(apart, axis=2) < reach))
        move = normal[t, k] * (self.side[k] * lack[t, k] / 2)[:, None]
        np.add.at(out, (t, self.points[k]), move)
        np.add.at(weight, (t, self.points[k]), 1)
        for corner in range(3):
            share = self.bary[k, corner]
            np.add.at(out, (t, self.tris[k, corner]), -move * share[:, None])
            np.add.at(weight, (t, self.tris[k, corner]), share)
        return out / np.maximum(weight, 1)[..., None]


def _clear_body(job, out, goal, clean, seams, limits, progress=None):
    """Separate faded cloth from the body and from itself, without shaking.

    First the fade is advanced locally: points that sank into the body, or whose faces cut
    through other cloth, take more of ``goal``, the solver's own position.  What is left is
    pushed to the body surface, and neighbouring layers are pushed apart.  All corrections
    are spread over neighbouring points, smoothed over time, and end with the transition.
    A transition that does not get better is left as it was.
    """
    probe = _Probe(job, limits)
    if not len(probe.free) or limits.push_rounds < 1:
        return
    layers = _Layers(probe.rest, probe.faces, limits.layer_reach)
    count, points = len(out), len(probe.rest)
    spread = _Spread(probe.rest, probe.faces)
    loose = np.clip(1 - np.asarray(job["pin"], float), 0, 1)[:, None]
    margin = 5
    # ``goal`` ends where the solved frames end, so its influence has to fade out before.
    trust = np.zeros(count)
    for a, b, on in _runs(clean.astype(int)):
        if on:
            k = np.arange(a, b)
            left = k - a + 1 if a else np.full(b - a, margin + 1)
            right = b - k if b < count else np.full(b - a, margin + 1)
            x = np.minimum(np.minimum(left, right) / (margin + 1), 1)
            trust[a:b] = x * x * (3 - 2 * x)
    windows = []
    for a, b in seams:
        a, b = max(0, int(a) - margin), min(count, int(b) + margin)
        if windows and a <= windows[-1][1]:
            windows[-1][1] = max(b, windows[-1][1])
        else:
            windows.append([a, b])

    for number, (a, b) in enumerate(windows):
        bodies = job["anim_body"][a:b]
        ramp = np.ones(b - a)
        edge = np.arange(1, margin + 1) / (margin + 1)
        edge = edge * edge * (3 - 2 * edge)
        if a > 0:
            ramp[:margin] = np.minimum(ramp[:margin], edge)
        if b < count:
            ramp[-margin:] = np.minimum(ramp[-margin:], edge[::-1])
        ramp = ramp[:, None, None]
        start, target = out[a:b].astype(float), goal[a:b].astype(float)

        active = np.ones(b - a, bool)

        def contacts(now, gap):
            """(outward normal, height, sunken?) of every point; pinned points never sink."""
            normal, height = np.zeros_like(now), np.full(now.shape[:2], np.inf)
            for i in np.nonzero(active)[0]:
                n, h, usable = probe.surface(now[i, probe.free], bodies[i])
                normal[i, probe.free] = n
                height[i, probe.free] = np.where(usable, h, np.inf)
            # Frames without contact stay that way; look only near the others next time.
            busy = (height < max(gap, limits.push_gap)).any(axis=1)
            active[:] = _around(busy, 4) > 0
            return normal, height, height < gap

        tangling = np.ones(b - a, bool)

        def crossing(now):
            """Points of faces that cut through other cloth."""
            mask = np.zeros(now.shape[:2], bool)
            some = np.nonzero(tangling)[0]
            if not len(some):
                return mask
            hits = probe.self_hits(now[some])
            tangling[:] = False
            for i in some[hits > 0]:
                tangling[max(0, i - 4):i + 5] = True
                pairs = collide.self_pairs(now[i], probe.cloth_faces)
                mask[i, np.unique(probe.cloth_faces[pairs.ravel()])] = True
            return mask

        now, advance = start, np.zeros((b - a, points, 1))
        reach = ramp * trust[a:b, None, None]
        if np.abs(target - start).max() > 1e-6:
            for _ in range(2):
                sunken = (contacts(now, 0.0)[2] | crossing(now))[..., None].astype(float)
                if not sunken.any():
                    break
                for _ in range(3):
                    sunken = spread.highest(sunken)
                wide = np.pad(sunken, ((3, 3), (0, 0), (0, 0)), mode="edge")
                sunken = np.max([wide[i:i + b - a] for i in range(7)], axis=0)
                for _ in range(3):
                    sunken = (sunken + spread.mean(sunken)) / 2
                advance = np.maximum(advance, _over_time(_over_time(sunken)))
                now = start + advance * reach * (target - start)

        total = np.zeros_like(start)
        for _ in range(limits.push_rounds):
            normal, height, sunken = contacts(now + total, limits.push_gap)
            sunken &= (height > -limits.push_blind) | (
                np.einsum("tvi,tvi->tv", normal, target - now) > 0)
            tangled = crossing(now + total)
            if not sunken.any() and not tangled.any():
                break
            push = np.where(sunken, limits.push_gap - height, 0)[..., None] * normal
            if tangled.any():
                area = spread.highest(spread.highest(tangled[..., None].astype(float)))
                part = layers.push(now + total, limits.push_gap, 0.03) * area
                push = np.where(sunken[..., None], push, part)
            for _ in range(4):
                around = spread.mean(push)
                larger = (around ** 2).sum(2) > (push ** 2).sum(2)
                push = np.where(larger[..., None], around, push)
            total += _over_time(push) * loose
        now = (now + total * ramp).astype(np.float32)

        def score(verts):
            return int((probe.body_hits(verts, bodies) + probe.self_hits(verts)).sum())

        if np.array_equal(now, out[a:b]) or score(now) < score(out[a:b]):
            out[a:b] = now
        if progress:
            progress((number + 1) / len(windows))


# ---------------------------------------------------------------- judge


def _motion(verts, points):
    """Per-frame shake and per-frame change of step for the given points.

    Shake is the part of the motion that a short smoothing removes; it ignores swings and
    turns but reacts to points that jump back and forth.
    """
    count = len(verts)
    shake, change = np.zeros(count), np.zeros(count)
    if count < 5 or not len(points):
        return shake, change
    for a in range(0, count, 200):
        s, e = max(0, a - 2), min(count, a + 202)
        block = np.asarray(verts[s:e][:, points], float)
        second = block[2:] - 2 * block[1:-1] + block[:-2]
        value = np.quantile(np.linalg.norm(second, axis=2), 0.99, axis=1)
        change[s + 1:e - 1] = np.maximum(change[s + 1:e - 1], value)
        if len(block) >= 5:
            fourth = second[2:] - 2 * second[1:-1] + second[:-2]
            value = np.quantile(np.linalg.norm(fourth, axis=2), 0.95, axis=1) / 16
            shake[s + 2:e - 2] = np.maximum(shake[s + 2:e - 2], value)
    return shake, change


def _jumps(change, limits):
    """Frames whose step changes far more than in the surrounding half second."""
    found = []
    for k in np.nonzero(change > limits.max_jump)[0]:
        near = np.concatenate([change[max(0, k - 8):max(0, k - 2)], change[k + 3:k + 9]])
        if not len(near) or change[k] > limits.jump_ratio * float(np.median(near)):
            found.append(int(k))
    return found


def _jump_frames(old, new, free, limits):
    """Frames with a sudden motion that the original does not have at that moment."""
    points = free[::max(1, len(free) // 800)]
    before, after = _motion(old, points)[1], _motion(new, points)[1]
    return [k for k in _jumps(after, limits) if after[k] > 1.5 * before[max(0, k - 1):k + 2].max()]


def _pushed(job, verts, k, limits):
    """Was the sudden motion at frame ``k`` caused by a fast body part next to the cloth?"""
    if not 0 < k < len(verts) - 1:
        return False
    cloth = np.asarray(verts[k - 1:k + 2], float)
    body = np.asarray(job["anim_body"][max(0, k - 2):k + 3], float)
    if not body.shape[1]:
        return False
    late = np.linalg.norm(cloth[2] - 2 * cloth[1] + cloth[0], axis=1) > limits.max_jump
    points, speed = cloth[1][late], np.linalg.norm(np.diff(cloth, axis=0), axis=2).max(0)[late]
    pace = np.linalg.norm(np.diff(body, axis=0), axis=2).max(axis=0)
    centre = body[min(k, 2)]
    fine = np.zeros(len(points), bool)
    for i, point in enumerate(points):
        near = ((centre - point) ** 2).sum(axis=1) < limits.push_near ** 2
        fine[i] = near.any() and speed[i] <= limits.push_speed * pace[near].max()
    return bool(fine.mean() >= 0.9) if len(fine) else True


def judge(job, result, thresholds=None, progress=None):
    """Compare the result with the original motion.  Never apply it when ``ok`` is false."""
    limits, first = thresholds or DEFAULTS, _first_frame(job)
    old, new = np.asarray(job["anim_cloth"]), np.asarray(result["verts"])
    if new.shape != old.shape:
        return Verdict(False, 0.0, 0.0,
                       [f"The result has shape {new.shape}, but {old.shape} was expected."])
    if not np.isfinite(new).all():
        bad = np.nonzero(~np.isfinite(new).all(axis=(1, 2)))[0]
        return Verdict(False, 0.0, 0.0, [f"{len(bad)} frames contain invalid numbers, "
                                         f"first at frame {first + bad[0]}."])
    count = len(new)
    source = np.asarray(result.get("source", np.ones(count, np.uint8)))
    if not count:
        return Verdict(False, 0.0, 0.0, ["There are no frames."])

    probe = _Probe(job, limits)
    even = set(np.unique(np.linspace(0, count - 1, min(count, limits.judge_samples))
                         .astype(int)).tolist())
    seam = [k for a, b in np.asarray(result.get("seams", ())).reshape(-1, 2)
            for k in range(max(0, int(a)), min(count, int(b)))]
    seam_frames = {k + i for k in seam for i in (-1, 0, 1)}
    seam = seam[::max(1, -(-len(seam) // limits.judge_seam_samples))]
    frames = sorted(even | set(seam))
    # Single bad frames matter, so the body is checked on every frame.
    every = np.arange(0, count, -(-count // limits.judge_body_frames))
    body_old = _all_hits(probe.body_hits, old[every], job["anim_body"][every])
    body_new = body_old.copy()
    moved = (old[every] != new[every]).any(axis=(1, 2))
    if moved.any():
        body_new[moved] = _all_hits(probe.body_hits, new[every[moved]],
                                    job["anim_body"][every[moved]])
    if progress:
        progress(0.6)
    rows = np.zeros((len(frames), 2))       # self hits, before and after
    for start in range(0, len(frames), BATCH):
        some = np.array(frames[start:start + BATCH])
        block = rows[start:start + BATCH]
        block[:, 0] = block[:, 1] = probe.self_hits(old[some])
        moved = (old[some] != new[some]).any(axis=(1, 2))
        if moved.any():
            block[moved, 1] = probe.self_hits(new[some[moved]])
        if progress:
            progress(0.6 + 0.4 * (start + len(some)) / len(frames))
    folds = rows[[k in even for k in frames]].mean(axis=0)
    mean = (body_old.mean(), folds[0], body_new.mean(), folds[1])
    worst_old, worst_new = body_old.max(), body_new.max()
    # Clean frames must not become bad ones, even when the clip has worse moments.
    worse = body_new > limits.max_new_ratio * _around(body_old, 5) + limits.max_new_hits
    score_before, score_after = float(mean[0] + mean[1]), float(mean[2] + mean[3])

    changed = np.nonzero(source != ORIGINAL)[0]
    stretch_new = stretch_old = 1.0
    drift = pull = 0.0
    if len(changed):
        strain = _Strain(job).measure(new[changed], old[changed])
        stretch_new, stretch_old, pull = (float(np.quantile(v, 0.99)) for v in strain)
        drift = float(np.quantile(
            [np.quantile(np.linalg.norm(new[k] - old[k], axis=1), 0.99)
             for k in changed[::max(1, len(changed) // 300)]], 0.99))
    points = probe.free[::max(1, len(probe.free) // 800)]
    shake_old, change_old = _motion(old, points)
    shake_new, change_new = _motion(new, points)
    jitter_old, jitter_new = (float(np.quantile(s, 0.95)) for s in (shake_old, shake_new))
    jumps = _jump_frames(old, new, probe.free, limits)
    # The cloth may move suddenly where an arm or a leg hits the cloth, unless it happens in a transition.
    pushed = [k for k in jumps if k not in seam_frames and _pushed(job, new, k, limits)]
    jumps = [k for k in jumps if k not in pushed]

    reasons = []
    if not len(changed):
        reasons.append("No simulated frame is better than the original motion, there is "
                       "nothing to apply.")
    if score_after > score_before:
        reasons.append(f"Intersections increased from {score_before:.1f} to {score_after:.1f} "
                       "per frame.")
    if worst_new > worst_old * limits.max_worst_ratio + limits.worse_slack:
        k = first + every[int(body_new.argmax())]
        reasons.append(f"The worst frame got worse: {worst_new:.0f} body intersections at frame "
                       f"{k}, the original peak was {worst_old:.0f}.")
    if worse.any():
        k = int(np.where(worse, body_new, -1).argmax())
        reasons.append(f"The cloth now cuts into the body where it did not before: {body_new[k]} "
                       f"intersections at frame {first + every[k]}, {body_old[k]} originally.")
    if mean[3] > mean[1] + limits.max_extra_self_hits:
        reasons.append(f"The cloth cuts through itself more often: {mean[1]:.1f} before, "
                       f"{mean[3]:.1f} after.")
    if stretch_new > max(limits.max_stretch, stretch_old * 1.1):
        reasons.append(f"The cloth is stretched to {stretch_new:.2f} times its rest length.")
    if pull > limits.max_pull:
        reasons.append(f"Some cloth is pulled into spikes, an edge grew by {pull * 100:.1f} cm.")
    if drift > limits.max_drift:
        reasons.append(f"The cloth moved {drift * 100:.0f} cm away from the original motion.")
    if jitter_new > max(limits.max_jitter, 2 * jitter_old):
        reasons.append(f"The cloth shakes by {jitter_new * 1000:.1f} mm, the original by "
                       f"{jitter_old * 1000:.1f} mm.")
    if jumps:
        shown = ", ".join(str(first + k) for k in jumps[:5]) + ("..." if len(jumps) > 5 else "")
        reasons.append(f"The cloth jumps at frame {shown} "
                       f"({change_new[jumps].max() * 100:.1f} cm in one frame).")
    ok = not reasons
    if ok:
        reasons.append(f"Body intersections {mean[0]:.1f} to {mean[2]:.1f} per frame, cloth "
                       f"against itself {mean[1]:.1f} to {mean[3]:.1f}.")
    details = {
        "body_before": float(mean[0]), "body_after": float(mean[2]),
        "self_before": float(mean[1]), "self_after": float(mean[3]),
        "worst_before": int(worst_old), "worst_after": int(worst_new),
        "stretch_before": stretch_old, "stretch_after": stretch_new, "drift": drift,
        "pull": pull,
        "jitter_before": jitter_old, "jitter_after": jitter_new,
        "jump_before": float(change_old.max()), "jump_after": float(change_new.max()),
        "jump_frames": [first + k for k in jumps], "pushed_frames": [first + k for k in pushed],
        "frames_checked": len(every),
        "worse_frames": (first + every[body_new > limits.worse_ratio * _around(body_old, 3)
                                       + limits.worse_slack]).tolist(),
    }
    return Verdict(ok, score_before, score_after, reasons, details)


# ---------------------------------------------------------------- choose


def choose(job, parts, thresholds=None, progress=None):
    """Return (result, verdict) of the best way to use ``parts``.

    Compares every backend on its own with a mix of both.  A mix has more transitions, so
    it must be clearly better.  When several are equally clean the calmest one wins.
    """
    limits = thresholds or DEFAULTS
    groups = [parts] + [[p for p in parts if p.get("source") in names]
                        for names in (("blender", BLENDER), ("zozo", ZOZO))]
    groups = groups if groups[1] and groups[2] else [parts]
    found = []
    for i, group in enumerate(groups):
        result = merge(job, group, limits)
        # Without both backends in it, the "mix" is one of the others.
        if i or len(groups) == 1 or len(set(result["source"].tolist()) - {ORIGINAL}) > 1:
            verdict = judge(job, result, limits)
            price = limits.mix_gain if i == 0 and len(groups) > 1 else 0.0
            rank = (not verdict.ok, round(verdict.score_after + price, 1),
                    verdict.details.get("jitter_after", 0.0))
            found.append((rank, i, result, verdict))
        if progress:
            progress((i + 1) / len(groups))
    _, _, result, verdict = min(found, key=lambda row: row[:2])
    return result, verdict
