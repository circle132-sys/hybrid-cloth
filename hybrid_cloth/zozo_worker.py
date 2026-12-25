# SPDX-License-Identifier: GPL-3.0-or-later
"""Solve cloth with ZOZO's Contact Solver.

This file is not imported by the add-on. ``zozo_backend`` starts it with the Python that
ships with the solver::

    python zozo_worker.py probe  SOLVER_DIR [backend,backend,...]
    python zozo_worker.py solve  SOLVER_DIR request.json

It talks back through lines on stdout that start with ``@HC `` followed by JSON; everything
else on stdout or stderr is plain log text. It stops when its stdin is closed, so it never
outlives the program that started it.

The requested frame ranges are cut into segments, and several segments are solved at the same
time. A segment starts a little earlier than it has to, from the rest pose, so that the cloth
has settled when the first wanted frame arrives. When the solver gets stuck, the frames that
were finished are kept and only the rest is tried again with softer settings (see ``rescues``).
Frames that cannot be solved at all are reported as failed; they are never left out silently.

Every finished piece is written to its own file at once, so nothing is lost if a later one fails.
"""

import collections
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback

import numpy as np

EVENT = "@HC "

# Settings of this worker. Any other key in the parameters is handed to the solver as a
# property of the cloth ("young-mod", "density", "friction", ...). Lengths are metres.
OPTIONS = {
    # How strongly the free cloth is pulled towards anim_cloth. Raise it when anim_cloth is
    # already a good solution, such as the output of Blender Cloth.
    "anim_pull": 0.5,
    "anim_smooth": 1.5,  # Blur of that motion over time, in 1/30 s.
    # Pull that moves the arms; 0 moves them rigidly. Pulled arms give way when they squeeze
    # the cloth, which would otherwise jam the solver.
    "arm_pull": 5.0,
    "body_pull": 0.0,  # The same for the whole body; 0 moves it rigidly.
    "use_limbs": True,  # False leaves the arms out completely.
    "body_gap": 0.005,  # Distance that is kept between cloth and body.
    "self_contact": True,  # Cloth against cloth. Without it, layers pass through each other.
    "steps_per_second": 60,
    # Segments solved at the same time. One run leaves most of a graphics card idle; with more
    # than about four they only slow each other down. Each needs roughly 250 MB of its memory.
    "jobs": 4,
    # Length of a segment. Shorter ones fill the jobs better, but every segment also solves
    # about 1.5 seconds that are thrown away, and long ones get slower per frame. None chooses.
    "segment_seconds": None,
    "trim": 0.15,  # Body faces that never come this close to the cloth are left out.
    "pin_clearance": 0.025,  # Body faces this close to pinned cloth are left out.
    "shrink": 0.3,  # The body starts this thin, so that it cannot start inside the cloth.
    # A frame is rejected when the cloth is stretched more than this, for example by a hand that
    # drags it along, or when a body that may give way was pushed this far (metres) out of place.
    "max_stretch": 1.6,
    "max_body_shift": 0.02,
    "rescue": True,
    "stall_seconds": 180.0,  # Give up on a run that finishes no frame for this long.
    "session": {},  # Extra session parameters of the solver.
}

# Values that differ per kind of garment. Sleeves hold the arms, so a coat needs rigid ones:
# arms that may give way end up inside the sleeves.
KIND_OPTIONS = {"coat": {"anim_pull": 0.1, "arm_pull": 0.0, "body_gap": 0.002}}

# Reduced meshes of long, dense skirts get trapped between the legs, so all of the body is
# allowed to give way a little and the arms are ignored.
SIMPLIFIED_OPTIONS = {"body_pull": 150.0, "use_limbs": False}

CLOTH = {
    "young-mod": 1500.0,
    "density": 0.3,
    "bend": 50.0,
    "bend-rest-from-geometry": 1.0,
    "bending-damping": 0.01,
    "friction": 0.2,
    "contact-gap": 5e-4,
}

# Durations in seconds.
GROW = 1 / 3  # The body grows from thin to full size.
LEAD = 1 / 3  # The body moves from the rest pose into the first pose.
LEAD_FIRST = 25 / 30  # The same where there is no earlier motion to settle in.
SETTLE = 1 / 3  # Solved and thrown away.
BLEND = 14 / 30  # Solved and blended with the end of the piece before.
EARLIER = 1.0  # How much earlier the second attempt starts when the first did not get going.
RESCUE = 2.0  # How long the softer settings stay on before the normal ones are tried again.
SEGMENT_SECONDS = (5.0, 25 / 3)  # Shortest and longest segment chosen automatically.
SKIP = 2 / 3  # Length given up when nothing works.
KEEP_BEFORE_STUCK = 3  # Frames right before a stuck one that are not trusted.

_print_lock = threading.Lock()


def emit(event, **data):
    """Send one message to the add-on."""
    data["event"] = event
    # The leading newline ends a progress bar that a library may have left on the line.
    with _print_lock:
        sys.stdout.write("\n" + EVENT + json.dumps(data, ensure_ascii=False) + "\n")
        sys.stdout.flush()


# --------------------------------------------------------------------------- settings


def settings_for(params, kind, simplified):
    """Split the parameters into (options, cloth properties); parameters win over defaults."""
    options = dict(OPTIONS)
    options.update(KIND_OPTIONS.get(kind, {}))
    if simplified:
        options.update(SIMPLIFIED_OPTIONS)
    cloth = dict(CLOTH)
    for key, value in (params or {}).items():
        (options if key in OPTIONS else cloth)[key] = value
    return options, cloth


def rescues(options):
    """Yield the settings to try in turn: the wanted ones first, then softer ones."""
    yield "normal", options
    if not options["rescue"]:
        return
    yield "slower start", dict(options, slow_start=True)
    softer = dict(options)
    if options["use_limbs"]:
        softer = dict(softer, use_limbs=False)
        yield "without arms", softer
    if not 0 < options["body_pull"] <= 150:
        softer = dict(softer, body_pull=150.0)
        yield "yielding body", softer
    if not 0 < options["body_pull"] <= 5:
        softer = dict(softer, body_pull=5.0)
        yield "very soft body", softer


# --------------------------------------------------------------------------- geometry


def clean_faces(faces):
    """Drop collapsed faces and repeats of the same three points, which the solver refuses."""
    ordered = np.sort(faces, axis=1)
    _, first = np.unique(ordered, axis=0, return_index=True)
    first.sort()
    a, b, c = ordered[first].T
    return faces[first[(a != b) & (b != c)]]


def edges_of(faces):
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def compact(faces, count):
    """Return (used vertex indices, faces renumbered to them)."""
    used = np.unique(faces)
    lookup = np.full(count, -1)
    lookup[used] = np.arange(len(used))
    return used, lookup[faces]


def smooth_over(values, edges, rounds):
    """Average every vertex with its neighbours a number of times."""
    count = np.bincount(edges.ravel(), minlength=len(values))[:, None]
    for _ in range(rounds):
        total = np.stack(
            [
                np.bincount(edges[:, 0], values[edges[:, 1], k], len(values))
                + np.bincount(edges[:, 1], values[edges[:, 0], k], len(values))
                for k in range(3)
            ],
            axis=1,
        )
        mean = np.where(count > 0, total / np.maximum(count, 1), values)
        values = 0.5 * values + 0.5 * mean
    return values


def core_of(body, faces, bones):
    """Return the point inside the limb that each body vertex shrinks towards."""
    edges = edges_of(faces)
    if not len(bones):
        # Smoothing a closed surface many times draws it together around its middle line.
        return smooth_over(body, edges, 200)
    start = bones[:, 0]
    along = bones[:, 1] - start
    length = np.maximum((along**2).sum(1), 1e-9)
    t = np.clip(((body[:, None] - start) * along).sum(2) / length, 0, 1)
    points = start + along * t[..., None]
    nearest = np.linalg.norm(body[:, None] - points, axis=2).argmin(1)
    # Neighbouring vertices can belong to different bones; smooth out the jump.
    return smooth_over(points[np.arange(len(body)), nearest], edges, 15)


def distance_to(points, targets):
    """Distance from every point to the closest target."""
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        out = np.empty(len(points))
        for i in range(0, len(points), 512):
            block = points[i : i + 512, None] - targets[None]
            out[i : i + 512] = np.sqrt((block**2).sum(2).min(1))
        return out
    return cKDTree(targets).query(points)[0]


def distance_to_triangles(points, corners):
    """Distance of points (N,3) to one triangle each (N,3,3)."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    height = ((points - a) * normal).sum(1)
    inside = np.ones(len(points), bool)
    nearest = np.full(len(points), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        side = q - p
        inside &= (np.cross(side, points - p) * normal).sum(1) >= 0
        t = np.clip(((points - p) * side).sum(1) / np.maximum((side**2).sum(1), 1e-12), 0, 1)
        nearest = np.minimum(nearest, np.linalg.norm(points - p - side * t[:, None], axis=1))
    return np.where(inside, np.abs(height), nearest)


def layer_spacing(verts, faces, reach=0.02):
    """How far apart layers and folds lie in the rest pose, or None for a single layer.

    This is the distance that nearly all places with a second layer within ``reach`` keep.
    The closest few are left out: layers that are sewn together touch at the seam.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    around = [set() for _ in verts]
    for face in faces.tolist():
        for v in face:
            around[v].update(face)
    centres = verts[faces].mean(1)
    size = np.linalg.norm(verts[faces] - centres[:, None], axis=2).max()
    near = cKDTree(centres).query_ball_point(verts, reach + size)
    points, others = [], []
    for v, found in enumerate(near):
        # Faces next door on the same layer are always close and do not count.
        block = set().union(*(around[k] for k in around[v]))
        for f in found:
            if block.isdisjoint(faces[f].tolist()):
                points.append(v)
                others.append(f)
    if not points:
        return None
    nearest = np.full(len(verts), np.inf)
    np.minimum.at(nearest, points, distance_to_triangles(verts[points], verts[faces[others]]))
    nearest = nearest[nearest < reach]
    return float(np.percentile(nearest, 5)) if len(nearest) > 0.01 * len(verts) else None


def blur_over_time(motion, sigma):
    """Gaussian blur along the frames."""
    if sigma <= 0 or len(motion) < 2:
        return motion
    reach = int(np.ceil(3.3 * sigma))
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    weights /= weights.sum()
    padded = np.pad(motion, ((reach, reach), (0, 0), (0, 0)), mode="edge")
    return sum(w * padded[i : i + len(motion)] for i, w in enumerate(weights))


def ease(n):
    """n steps from just above 0 to 1, slow at both ends."""
    u = np.arange(1, n + 1) / n
    return u * u * (3 - 2 * u)


# --------------------------------------------------------------------------- solving


class Stuck(RuntimeError):
    """The solver could not go on. ``frames`` holds what it finished before that."""

    def __init__(self, reason, frames):
        super().__init__(reason)
        self.frames = frames


class Job:
    """The scene, prepared once and shared by all segments."""

    def __init__(self, path, params, name):
        data = np.load(path, allow_pickle=False)
        self.name = name
        kind = str(data["kind"]) if "kind" in data else "generic"
        simplified = bool(data["simplified"]) if "simplified" in data else False
        self.options, self.cloth = settings_for(params, kind, simplified)
        self.fps = float(data["fps"])
        # Whole steps per frame, or the solver would not land on the frames.
        self.steps = max(1, int(np.ceil(self.options["steps_per_second"] / self.fps - 1e-6)))

        self.rest = np.asarray(data["rest_cloth"], float)
        self.faces = clean_faces(np.asarray(data["faces_cloth"], int))
        self.body = np.asarray(data["rest_body"], float)
        self.body_faces = clean_faces(np.asarray(data["faces_body"], int))
        self.anim_cloth = data["anim_cloth"]
        self.anim_body = data["anim_body"]
        self.limb = np.asarray(data["limb"], bool)
        pin = np.asarray(data["pin"]) > 0.5
        self.pinned, self.free = np.nonzero(pin)[0], np.nonzero(~pin)[0]
        self.keep = None  # Faces that take part in cloth against cloth; None switches it off.

        core = core_of(self.body, self.body_faces, np.asarray(data["bones"], float).reshape(-1, 2, 3))
        self.thin = core + (self.body - core) * self.options["shrink"]
        if len(self.pinned):
            clear = distance_to(self.body, self.rest[self.pinned]) > self.options["pin_clearance"]
            self.body_faces = self.body_faces[clear[self.body_faces].all(1)]

        edges = edges_of(self.faces)
        length = np.linalg.norm(self.rest[edges[:, 0]] - self.rest[edges[:, 1]], axis=1)
        long_enough = length > 0.004
        self.edges, self.edge_length = edges[long_enough], length[long_enough]

        layering = str(data["layering"]) if "layering" in data else "standard"
        if self.options["self_contact"] and layering != "soft" and "thickness" in data:
            self.keep_layers_apart(float(data["thickness"]))

    def keep_layers_apart(self, thickness):
        """Raise the gap between layers to the thickness of the fabric, as far as there is room.

        Layers that start closer than the gap would push each other away from the first step on,
        and a gap that is large next to the triangles makes neighbouring ones do the same.
        Measured on a coat of several layers: a gap of 2 instead of 0.5 mm left a third fewer
        crossings and no layers closer than 1 mm, in the same time.
        """
        gap = self.cloth["contact-gap"]
        spacing = layer_spacing(self.rest, self.faces) if thickness > gap else None
        if spacing is None:
            return
        room = min(0.8 * spacing, 0.5 * float(np.percentile(self.edge_length, 5)))
        self.cloth["contact-gap"] = max(gap, min(thickness, room))
        emit("log", text="gap between layers: %.2f mm" % (self.cloth["contact-gap"] * 1000))

    def frames(self, seconds):
        return max(1, round(seconds * self.fps))

    def body_faces_near(self, first, last):
        """Body faces that come near the cloth in this part of the motion."""
        trim = self.options["trim"]
        if trim <= 0 or not len(self.body_faces):
            return self.body_faces
        nearest = np.full(len(self.body), np.inf)
        every = max(1, round(self.fps / 10))
        for f in range(first, last, every):
            nearest = np.minimum(nearest, distance_to(self.anim_body[f], self.anim_cloth[f][::3]))
        return self.body_faces[(nearest[self.body_faces] < trim).any(1)]


def find_contact_faces(app, job):
    """Return the faces that can take part in cloth against cloth.

    Faces that already cut through each other in the rest pose make the solver refuse the
    scene, so they are taken out of the contact. Returns None when too many would go.
    """
    keep = np.arange(len(job.faces))
    corners = job.rest[job.faces].astype(np.float32)
    for attempt in range(12):
        label = f"check{attempt}"
        app.asset.add.tri(label, job.rest, job.faces[keep].astype(np.uint32))
        scene = app.scene.create(label)
        scene.add(label).param.set("contact-gap", 3e-4)
        try:
            scene.build(quiet=True)
            return keep if len(keep) > 0.95 * len(job.faces) else None
        except Exception as error:
            pairs = []
            for violation in getattr(error, "violations", None) or []:
                for pair in violation.get("tris", []):
                    found = [np.abs(corners - np.asarray(t, np.float32)).sum((1, 2)).argmin() for t in pair]
                    pairs.append([int(i) for i in found])
            if not pairs:
                return None
            # Take out the face with the most crossings until no crossing is left.
            drop = set()
            while pairs:
                worst = collections.Counter(i for pair in pairs for i in pair).most_common(1)[0][0]
                drop.add(worst)
                pairs = [pair for pair in pairs if worst not in pair]
            keep = np.setdiff1d(keep, list(drop))
    return None


def add_motion(pin, poses, fps):
    """Move a pin through one pose per frame.

    The solver moves in straight lines between keys. A corner exactly on a frame is met by an
    output from one side or the other, so each corner is cut: the pose is reached half way
    between two keys placed just before and just after the frame.
    """
    cut = 0.125
    speed = np.zeros_like(poses)
    speed[1:-1] = (poses[2:] - poses[:-2]) / 2
    last = len(poses) - 1
    keys = [(0.0, poses[0])]
    for k in range(1, last):
        keys.append((k - cut, poses[k] - speed[k] * cut))
        keys.append((k + cut, poses[k] + speed[k] * cut))
    keys.append((float(last), poses[last]))
    for (t0, p0), (t1, p1) in zip(keys, keys[1:]):
        pin.move_by(p1 - p0, t0 / fps, t1 / fps)


class FrameCheck:
    """Recognises frames that the solver finished but that are of no use."""

    def __init__(self, job, index, loose, goal, options):
        self.job = job
        self.index = index  # Where the cloth is among the vertices of the solver.
        self.loose = loose  # The same for body vertices that may give way,
        self.goal = goal  # and where these should be in every frame.
        self.options = options

    def problem(self, verts, frame):
        """Return what is wrong with a frame, or None."""
        cloth = verts[self.index]
        if not np.isfinite(cloth).all():
            return "the solver returned invalid positions"
        edges = self.job.edges
        if len(edges):
            length = np.linalg.norm(cloth[edges[:, 0]] - cloth[edges[:, 1]], axis=1)
            if np.percentile(length / self.job.edge_length, 99.5) > self.options["max_stretch"]:
                return "the cloth is pulled out of shape"
        if len(self.loose):
            shift = np.linalg.norm(verts[self.loose] - self.goal[frame], axis=1)
            if np.percentile(shift, 99) > self.options["max_body_shift"]:
                return "the cloth pushes the body out of place"
        return None


class Runner:
    """Runs solver sessions and keeps count of the progress."""

    def __init__(self, app_class, job, folder):
        self.app_class = app_class
        self.job = job
        self.folder = folder
        self.lock = threading.Lock()
        self.build_lock = threading.Lock()
        self.live = {}
        self.finished = 0
        self.total = 1
        self.last_report = 0.0
        self.serial = 0

    # -- progress

    def report(self, key, frames):
        """Tell the add-on how far all segments are, at most a few times per second."""
        with self.lock:
            self.live[key] = frames
            now = time.monotonic()
            if now - self.last_report < 0.3:
                return
            self.last_report = now
            done = self.finished + sum(self.live.values())
        emit("progress", done=min(done, self.total), total=self.total)

    def advance(self, key, frames):
        with self.lock:
            self.live[key] = 0
            self.finished += frames
            done = self.finished
        emit("progress", done=min(done, self.total), total=self.total)

    # -- one solver run

    def run(self, first, last, options, self_contact, key, wanted):
        """Solve frames first..last-1 from the rest pose. Raises Stuck."""
        job = self.job
        with self.lock:
            self.serial += 1
            name = f"{job.name}_{self.serial}"
        try:
            session, check, lead = self.build(name, first, last, options, self_contact)
            return self.watch(session, check, lead, last - first, options, key, wanted - first)
        finally:
            remove_session(self.app_class, name)

    def build(self, name, first, last, options, self_contact):
        job, fps = self.job, self.job.fps
        faces = job.body_faces_near(first, last)
        if not options["use_limbs"]:
            faces = faces[~job.limb[faces].any(1)]
        used, faces = compact(faces, len(job.body))
        thin, full = job.thin[used], job.body[used]
        body = np.asarray(job.anim_body[first:last], float)[:, used]
        cloth = np.asarray(job.anim_cloth[first:last], float)
        cloth_faces = job.faces[job.keep] if self_contact else job.faces

        grow = job.frames(GROW)
        lead = job.frames(LEAD_FIRST if first == 0 or options.get("slow_start") else LEAD)
        growing = np.linspace(0, 1, grow + 1)[:, None, None]
        leading = ease(lead)[:, None, None]

        def path(rest, motion, start=None):
            """rest pose (grown from start) -> first pose -> motion"""
            start = rest if start is None else start
            return np.concatenate(
                [start + (rest - start) * growing, rest + (motion[0] - rest) * leading, motion[1:]]
            )

        with self.build_lock:
            app = self.app_class.create(name)
            app.asset.add.tri("cloth", job.rest, cloth_faces.astype(np.uint32))
            scene = app.scene.create()
            garment = scene.add("cloth")
            for parameter, value in job.cloth.items():
                garment.param.set(parameter, value)
            garment.param.set("allow-self-intersection", int(not self_contact))

            loose = np.zeros(0, int)
            if len(faces):
                app.asset.add.tri("body", thin, faces.astype(np.uint32))
                collider = scene.add("body")
                collider.param.set("allow-self-intersection", 1)
                collider.param.set("contact-gap", options["body_gap"])
                collider.param.set("friction", job.cloth["friction"])
                pull = np.zeros(len(used))
                pull[job.limb[used]] = options["arm_pull"]
                if options["body_pull"] > 0:
                    pull[:] = options["body_pull"]
                if options["body_pull"] > 0:
                    loose = np.nonzero(~job.limb[used])[0]
                if pull.any():
                    # A pulled part must not resist the growing with a stiffness of its own.
                    collider.param.set("young-mod", 1.0).set("bend", 0.0)
                for strength in np.unique(pull):
                    part = np.nonzero(pull == strength)[0]
                    pin = collider.pin(part.tolist())
                    if strength > 0:
                        pin.pull(float(strength))
                    add_motion(pin, path(full[part], body[:, part], thin[part]), fps)

            if len(job.pinned):
                pin = garment.pin(job.pinned.tolist())
                pin.set_allow_intersection(not self_contact)
                if self_contact:
                    pin.pull(500.0)
                add_motion(pin, path(job.rest[job.pinned], cloth[:, job.pinned]), fps)
            if len(job.free) and options["anim_pull"] > 0:
                goal = blur_over_time(cloth[:, job.free], options["anim_smooth"] * fps / 30)
                pin = garment.pin(job.free.tolist())
                pin.pull(float(options["anim_pull"]))
                add_motion(pin, path(job.rest[job.free], goal), fps)

            fixed = scene.build(quiet=True)
            session = app.session.create(fixed)
            session.param.set("frames", grow + lead + last - first - 1)
            session.param.set("fps", fps)
            session.param.set("dt", 1 / (fps * self.job.steps))
            session.param.set("gravity", [0, 0, -9.8])
            for parameter, value in options["session"].items():
                session.param.set(parameter, value)
            session = session.build()
            allow_any_folder_name(os.path.join(session.info.path, "command.bat"))
        where = fixed._map_by_name
        index = np.asarray(where["cloth"])
        shifted = np.asarray(where["body"])[loose] if len(loose) else loose
        return session, FrameCheck(job, index, shifted, body[:, loose], options), grow + lead

    def watch(self, session, check, lead, count, options, key, wanted):
        """Run a built session to its end and return the cloth of its frames.

        The frames are checked while they appear, so that a run that went wrong is stopped
        without waiting for the rest of it.
        """
        log_path = os.path.join(session.info.path, "stdout.log")
        output = os.path.join(session.info.path, "output")
        frames = np.empty((count, len(check.index), 3), np.float32)
        ready = 0  # Solver frames 0..ready-1 have been read.
        bad, bad_reason = [], ""
        reason = None
        moved = time.monotonic()
        session.start(blocking=False)
        process = session._process
        try:
            while True:
                running = process is not None and process.poll() is None
                while ready < lead + count:
                    # A frame is complete once the next one exists or the solver has ended.
                    file = os.path.join(output, f"vert_{ready}.bin")
                    following = os.path.join(output, f"vert_{ready + 1}.bin")
                    if not os.path.exists(file) or (running and not os.path.exists(following)):
                        break
                    if ready >= lead:
                        k = ready - lead
                        verts = np.fromfile(file, np.float32).reshape(-1, 3)
                        frames[k] = verts[check.index]
                        problem = check.problem(verts, k)
                        if problem:
                            bad.append(k)
                            bad_reason = problem
                    ready += 1
                    moved = time.monotonic()
                self.report(key, max(0, ready - lead - wanted))
                if not running or len(bad) >= 3:
                    break
                if time.monotonic() - moved > options["stall_seconds"]:
                    reason = "no new frame for %d seconds" % options["stall_seconds"]
                    break
                time.sleep(0.1)
        finally:
            stop_children(process)

        if len(bad) >= 3:
            raise Stuck(bad_reason, frames[: max(0, bad[0] - 6)])
        solved = max(0, ready - lead)
        if reason is None and solved == count and session.finished():
            return frames
        raise Stuck(reason or solver_error(log_path), frames[: max(0, solved - KEEP_BEFORE_STUCK)])

    # -- one segment, with rescues

    def attempt(self, first, last, options, key, wanted):
        """Return (frames, reason); reason is None when all frames were solved."""
        contact = self.job.keep is not None
        try:
            return self.run(first, last, options, contact, key, wanted), None
        except Stuck as stuck:
            return stuck.frames, str(stuck)
        except MemoryError:
            raise
        except Exception as error:
            # The solver refused the scene, or did not start.
            return np.empty((0, len(self.job.rest), 3), np.float32), describe(error)

    def solve_segment(self, begin, end):
        """Solve frames begin..end-1 and write the pieces that worked."""
        job = self.job
        ladder = list(rescues(job.options))
        level = 0
        position = begin
        while position < end:
            label, options = ladder[level]
            stop = end if level == 0 else min(end, position + job.frames(RESCUE))
            early = job.frames(SETTLE) + job.frames(BLEND)
            if options.get("slow_start"):
                early += job.frames(EARLIER)
            first = max(0, position - early)
            frames, reason = self.attempt(first, stop, options, begin, position)
            reached = first + len(frames)
            if reached > position:
                self.write_piece(position, reached, frames, first)
                self.advance(begin, reached - position)
            if reason is None:
                position, level = reached, 0
                continue
            emit("log", text=f"frames {position}-{stop - 1} ({label}): stopped at {max(reached, position)}: {reason}")
            # Go softer from the place where it stopped. A softer run that got somewhere
            # hands over to the next softer one as well, because the trouble is right there.
            position = max(position, reached)
            level += 1
            # A slower start only helps a run that did not get going.
            if level < len(ladder) and ladder[level][1].get("slow_start") and reached > first:
                level += 1
            if level == len(ladder):
                skipped = min(end, position + job.frames(SKIP))
                emit("failed", start=position, end=skipped, reason=reason)
                self.advance(begin, skipped - position)
                position, level = skipped, 0

    def write_piece(self, start, end, frames, first):
        """Save frames start..end-1, preceded by the frames that are blended with the piece before."""
        blend = min(self.job.frames(BLEND), start - first)
        path = os.path.join(self.folder, f"piece_{start}.npy")
        np.save(path + ".tmp.npy", frames[start - blend - first : end - first])
        os.replace(path + ".tmp.npy", path)
        emit("piece", file=os.path.basename(path), start=start, end=end, blend=blend)


def remove_session(app_class, name):
    """Delete what the solver stored for one run; the vertex files are large."""
    root = app_class.get_data_dirpath()
    shutil.rmtree(os.path.join(root, name), ignore_errors=True)
    for link in (name, name + ".txt"):
        try:
            os.remove(os.path.join(root, "symlinks", link))
        except OSError:
            pass


def allow_any_folder_name(script):
    """Make the start script that the solver writes on Windows work in folders with non-ASCII names.

    The script is UTF-8, but cmd reads it in the language of the system unless told otherwise,
    and it loses its place in a UTF-8 script whose lines do not end the way Windows does it.
    """
    if not os.path.exists(script):
        return
    with open(script, "rb") as handle:
        text = handle.read()
    if not text.isascii():
        with open(script, "wb") as handle:
            text = text.replace(b"@echo off", b"@echo off\nchcp 65001 >nul", 1)
            handle.write(text.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))


def solver_error(log_path):
    """Find the sentence in the solver's log that explains why it stopped."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        lines = []
    marked = [line.strip("# ") for line in lines if line.startswith("###")]
    if marked:
        return marked[-1][:300]
    return "the solver stopped without an explanation"


def describe(error):
    """Shorten an error of the solver's Python part to its useful line."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    for line in lines:
        if not re.match(r"\[\d{4}-|thread |note:", line):
            return line[:300]
    return (lines or [type(error).__name__])[0][:300]


def stop_children(process=None):
    """Stop the given process and everything below it; without one, all our children."""
    import psutil

    try:
        if process is None:
            family = psutil.Process().children(recursive=True)
        elif process.poll() is None:
            parent = psutil.Process(process.pid)
            family = [parent, *parent.children(recursive=True)]
        else:
            return
    except psutil.NoSuchProcess:
        return
    for member in family:
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(family, timeout=10)
    if process is not None:
        process.wait()


def stop_when_orphaned():
    """End this program and its solvers when the add-on closes our stdin or dies."""
    stdin = os.dup(0)
    # The solvers must not inherit the pipe: on Windows they would hang on it while starting.
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)

    def wait():
        try:
            while os.read(stdin, 64):
                pass
        except OSError:
            pass
        try:
            stop_children()
        finally:
            os._exit(3)

    threading.Thread(target=wait, daemon=True).start()


# --------------------------------------------------------------------------- commands


def split(ranges, length):
    """Cut ranges into pieces of about the given length."""
    out = []
    for a, b in ranges:
        n = max(1, round((b - a) / length))
        cuts = [round(a + (b - a) * i / n) for i in range(n + 1)]
        out += zip(cuts, cuts[1:])
    return out


def solve(app_class, request):
    app_class.set_backend(request["backend"])
    job = Job(request["job"], request["params"], request["name"])
    known = set(cloth_parameters())
    for key in [key for key in job.cloth if known and key not in known]:
        emit("log", text=f"ignored unknown cloth parameter {key!r}")
        del job.cloth[key]

    folder = request["folder"]
    runner = Runner(app_class, job, folder)
    if job.options["self_contact"]:
        name = job.name + "_check"
        try:
            job.keep = find_contact_faces(app_class.create(name), job)
        finally:
            remove_session(app_class, name)
        if job.keep is None:
            emit("log", text="the cloth cuts through itself in the rest pose; cloth against cloth is off")
        elif len(job.keep) < len(job.faces):
            emit("log", text=f"{len(job.faces) - len(job.keep)} tangled faces take no part in the contact")

    seconds = job.options["segment_seconds"]
    if not seconds:
        whole = sum(b - a for a, b in request["ranges"]) / job.fps
        seconds = min(max(whole / job.options["jobs"], SEGMENT_SECONDS[0]), SEGMENT_SECONDS[1])
    segments = split(request["ranges"], job.frames(seconds))
    runner.total = sum(b - a for a, b in segments)
    todo = collections.deque(segments)

    def work():
        while True:
            try:
                begin, end = todo.popleft()
            except IndexError:
                return
            try:
                runner.solve_segment(begin, end)
            except Exception as error:
                traceback.print_exc()
                emit("log", text=f"frames {begin}-{end - 1}: {describe(error)}")

    jobs = max(1, min(int(job.options["jobs"]), len(segments)))
    threads = [threading.Thread(target=work, daemon=True) for _ in range(jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    emit("finished")


def cloth_parameters():
    """Names of the properties a cloth object accepts in this version of the solver."""
    try:
        from frontend._param_ import object_param

        return [key for key, _ in object_param("tri").items()]
    except Exception:
        return []


def probe(app_class, names):
    """Report which backends are installed and usable."""
    found = {}
    for name in app_class.list_backends():
        if names and name not in names:
            continue
        try:
            answer = app_class.probe_backend(name)
            found[name] = {"usable": bool(answer.usable), "detail": str(answer.detail)}
        except Exception as error:
            found[name] = {"usable": False, "detail": describe(error)}
    emit("probe", backends=found)


def main(arguments):
    command, solver_dir, *rest = arguments
    stop_when_orphaned()
    sys.path.insert(0, solver_dir)
    try:
        import frontend
        from frontend import App
    except Exception as error:
        traceback.print_exc()
        emit("error", text=f"the solver's Python part does not load: {describe(error)}")
        return 2
    # The solver refuses to start next to any other one on this computer. Every run here is
    # watched through its own process, so solvers of other programs can be left alone.
    frontend.Utils.busy = staticmethod(lambda: False)
    try:
        emit("hello", data=App.get_data_dirpath())
        if command == "probe":
            probe(App, rest[0].split(",") if rest else [])
        else:
            with open(rest[0], encoding="utf-8") as handle:
                solve(App, json.load(handle))
    except Exception as error:
        traceback.print_exc()
        emit("error", text=describe(error))
        return 1
    finally:
        stop_children()
    return 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    # Do not wait for helper threads of the solver's Python part.
    os._exit(code)
