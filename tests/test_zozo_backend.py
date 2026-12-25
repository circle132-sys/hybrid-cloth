# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for zozo_backend and zozo_worker. Needs numpy only, no Blender.

    python tests/test_zozo_backend.py

The tests that really solve run when HYBRID_CLOTH_SOLVER names a solver folder;
HYBRID_CLOTH_BACKEND chooses the backend (default "cuda").
"""

import importlib.util
import os
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLVER = os.environ.get("HYBRID_CLOTH_SOLVER", "")
BACKEND = os.environ.get("HYBRID_CLOTH_BACKEND", "cuda")


def load(name):
    """Import one module without the add-on package around it, which needs bpy."""
    path = os.path.join(HERE, "..", "hybrid_cloth", name + ".py")
    spec = importlib.util.spec_from_file_location("hc_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


backend = load("zozo_backend")
worker = load("zozo_worker")


# ------------------------------------------------------------------ generated scene


def tube(rings, segments):
    """Faces of a tube with the given number of vertex rings."""
    faces = []
    for r in range(rings - 1):
        for s in range(segments):
            a, b = r * segments + s, r * segments + (s + 1) % segments
            faces += [(a, b, b + segments), (a, b + segments, a + segments)]
    return faces


def capsule(start, end, radius, segments=16, rings=14):
    """A closed capsule around the line start-end, as (verts, faces)."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = np.linalg.norm(end - start)
    axis = (end - start) / length
    side = np.cross(axis, [0, 1, 0] if abs(axis[1]) < 0.9 else [1, 0, 0])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    profile = [(-radius * np.cos(t), radius * np.sin(t)) for t in np.linspace(0, np.pi / 2, 6)[1:]]
    profile += [(h, radius) for h in np.linspace(0, length, rings)[1:-1]]
    profile += [(length + radius * np.sin(t), radius * np.cos(t)) for t in np.linspace(0, np.pi / 2, 6)[:-1]]
    angle = np.arange(segments) * 2 * np.pi / segments
    circle = np.cos(angle)[:, None] * side + np.sin(angle)[:, None] * other
    verts = [start + axis * h + circle * r for h, r in profile]
    faces = tube(len(profile), segments)
    last = len(profile) * segments
    verts += [[start - axis * radius], [end + axis * radius]]
    for s in range(segments):
        t = (s + 1) % segments
        faces += [(last, t, s), (last + 1, last - segments + s, last - segments + t)]
    return np.concatenate(verts), np.array(faces)


def rotate_x(points, pivot, angle):
    c, s = np.cos(angle), np.sin(angle)
    return (points - pivot) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + pivot


def skirt_job(frames=150, fps=30.0, rings=24, segments=64):
    """A skirt on two kicking legs, with a hand that sweeps along its side.

    In ``anim_cloth`` the skirt only follows the hips, so the legs go right through it.
    """
    hip = np.array([0, 0, 1.0])
    parts, bones = [], []
    for a, b, r in (
        ((0, 0, 1.0), (0, 0, 1.4), 0.125),
        ((0.085, 0, 0.92), (0.085, 0, 0.1), 0.065),
        ((-0.085, 0, 0.92), (-0.085, 0, 0.1), 0.065),
        ((0.2, 0, 1.35), (0.75, 0, 1.35), 0.035),
    ):
        parts.append(capsule(a, b, r))
        bones.append((a, b))
    owner = np.repeat(np.arange(4), [len(v) for v, _ in parts])
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    body = np.concatenate([v for v, _ in parts])
    body_faces = np.concatenate([f + o for (_, f), o in zip(parts, offsets)])

    height = np.linspace(0, 1, rings)
    angle = np.arange(segments) * 2 * np.pi / segments
    radius = 0.165 + 0.16 * height
    cloth = np.stack(
        [
            np.outer(radius, np.cos(angle)),
            np.outer(radius, np.sin(angle)),
            np.repeat(1.05 - 0.55 * height[:, None], segments, axis=1),
        ],
        axis=2,
    ).reshape(-1, 3)

    anim_body = np.empty((frames, len(body), 3), np.float32)
    anim_cloth = np.empty((frames, len(cloth), 3), np.float32)
    for f in range(frames):
        t = f / fps
        start = min(1.0, t)
        sway = np.array([0.06 * np.sin(2.5 * t), 0.04 * np.sin(1.7 * t), 0]) * start
        pose = body.copy()
        for leg, phase in ((1, 0.0), (2, np.pi)):
            swing = 0.75 * start * np.sin(2 * np.pi * 0.8 * t + phase)
            pose[owner == leg] = rotate_x(body[owner == leg], hip, swing)
        arm = pose[owner == 3] - (0.2, 0, 1.35)
        down = start * (1.2 + 0.15 * np.sin(3 * t))
        c, s = np.cos(down), np.sin(down)
        pose[owner == 3] = arm @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) + (0.2, 0, 1.35)
        anim_body[f] = pose + sway
        anim_cloth[f] = cloth + sway
    return {
        "rest_cloth": cloth,
        "faces_cloth": np.array(tube(rings, segments), np.int32),
        "rest_body": body,
        "faces_body": body_faces.astype(np.int32),
        "anim_cloth": anim_cloth,
        "anim_body": anim_body,
        "pin": (np.arange(len(cloth)) < 2 * segments).astype(np.float32),
        "src_vert": np.arange(len(cloth), dtype=np.int32),
        "src_faces": np.arange(1, dtype=np.int32),
        "bones": np.array(bones, float),
        "limb": owner == 3,
        "fps": fps,
        "frame_start": 1,
        "kind": "skirt",
        "simplified": False,
        "material": "default",
    }


def two_layers(job, distance=0.006):
    """The same scene with a second skirt around the first."""
    inner, count = job["rest_cloth"], len(job["rest_cloth"])
    outward = inner * (1, 1, 0)
    outward /= np.linalg.norm(outward, axis=1)[:, None]
    follow = job["anim_cloth"] - inner[None].astype(np.float32)
    outer = inner + outward * distance
    job = dict(job)
    job["rest_cloth"] = np.concatenate([inner, outer])
    job["anim_cloth"] = np.concatenate([job["anim_cloth"], (outer + follow).astype(np.float32)], axis=1)
    job["faces_cloth"] = np.concatenate([job["faces_cloth"], job["faces_cloth"] + count])
    job["pin"] = np.tile(job["pin"], 2)
    job["src_vert"] = np.arange(2 * count, dtype=np.int32)
    return job


def leg_penetration(job, verts):
    """Number of cloth vertices deeper than 2 mm in a leg, over all frames.

    The legs are capsules, so the depth follows from the distance to their middle line.
    """
    body = job["anim_body"]
    count = len(body[0]) // 4
    total = 0
    for f in range(len(verts)):
        for leg in (1, 2):
            # The last two vertices of a capsule are its poles, one radius beyond the line.
            bottom, top = body[f, count * leg + count - 2].astype(float), body[f, count * leg + count - 1].astype(float)
            axis = (top - bottom) / np.linalg.norm(top - bottom)
            a, b = bottom + axis * 0.065, top - axis * 0.065
            t = np.clip((verts[f] - a) @ axis, 0, np.linalg.norm(b - a))
            distance = np.linalg.norm(verts[f] - (a + t[:, None] * axis), axis=1)
            total += int((distance < 0.065 * np.cos(np.pi / 16) - 0.002).sum())
    return total


# ------------------------------------------------------------------ a stand-in solver

FAKE_FRONTEND = '''
"""Stand-in for the solver. FAKE_JAM lists scene frames (from the start of a run) as
"first:last"; a run that reaches one of them on its own stops there."""
import collections, os, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHILD = """
import os, sys, time
import numpy as np
folder, frames, delay, jam = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
verts = np.load(os.path.join(folder, "in.npy"))
for f in range(frames + 1):
    if f == jam:
        open(os.path.join(folder, "stdout.log"), "w").write("### jammed on purpose")
        sys.exit(1)
    (verts + f).astype("f4").tofile(os.path.join(folder, "output", "vert_%d.bin" % f))
    time.sleep(delay)
open(os.path.join(folder, "finished"), "w").close()
"""


class Utils:
    busy = None


class Param:
    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = value
        return self


class Pin:
    pull = move_by = set_allow_intersection = lambda self, *a: self


class Thing:
    def __init__(self):
        self.param = Param()

    def pin(self, index):
        return Pin()


Answer = collections.namedtuple("Answer", "usable detail")


class App:
    list_backends = staticmethod(lambda: {"cuda": "", "cpu": ""})
    probe_backend = staticmethod(lambda name: Answer(name == "cpu", "test " + name))
    set_backend = staticmethod(lambda name: None)
    get_data_dirpath = staticmethod(lambda: os.path.join(ROOT, "data"))

    @classmethod
    def create(cls, name):
        self = cls()
        self.folder = os.path.join(ROOT, "data", name)
        os.makedirs(os.path.join(self.folder, "output"), exist_ok=True)
        self.asset = self.scene = self.session = self.add = self
        self.meshes, self.objects, self.param = {}, {}, Param()
        self.info = collections.namedtuple("Info", "path")(self.folder)
        self.create = lambda *a: self
        return self

    def tri(self, name, verts, faces):
        self.meshes[name] = np.asarray(verts)

    def __call__(self, name):
        self.objects[name] = Thing()
        return self.objects[name]

    def build(self, quiet=True):
        self._map_by_name, count = {}, 0
        for name, verts in self.meshes.items():
            self._map_by_name[name] = np.arange(count, count + len(verts))
            count += len(verts)
        return self

    def start(self, blocking):
        np.save(os.path.join(self.folder, "in.npy"), np.concatenate(list(self.meshes.values())))
        jam = os.environ.get("FAKE_JAM", "-1")
        if jam.startswith("hard") and "body" in self.objects and self.objects["body"].param.values.get("young-mod"):
            jam = "-1"
        jam = jam.replace("hard", "")
        self._process = subprocess.Popen(
            [sys.executable, "-c", CHILD, self.folder, str(self.param.values["frames"]),
             os.environ.get("FAKE_DELAY", "0"), jam])

    def finished(self):
        return os.path.exists(os.path.join(self.folder, "finished"))
'''

FAKE_PSUTIL = '''
import subprocess


class NoSuchProcess(Exception):
    pass


class Process:
    def __init__(self, pid=None):
        self.pid = pid

    def children(self, recursive=False):
        return []

    def kill(self):
        import os, signal
        try:
            os.kill(self.pid, signal.SIGTERM)
        except OSError:
            raise NoSuchProcess()


def wait_procs(processes, timeout=None):
    pass
'''


def alive(pid):
    if sys.platform == "win32":
        import subprocess

        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True).stdout
        return str(pid).encode() in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class WithFakeSolver(unittest.TestCase):
    """The whole path from solve() to the result, without a solver or a graphics card."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hybrid cloth 測試 ")
        self.addCleanup(temporary.cleanup)
        self.folder = temporary.name
        self.solver = os.path.join(self.folder, "my solver 解算器")
        os.makedirs(os.path.join(self.solver, "frontend"))
        for name, text in (("frontend/__init__.py", FAKE_FRONTEND), ("psutil.py", FAKE_PSUTIL)):
            with open(os.path.join(self.solver, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        self.job = os.path.join(self.folder, "job 工作.npz")
        self.out = os.path.join(self.folder, "result 結果.npz")
        self.data = skirt_job(frames=100, rings=6, segments=12)
        np.savez(self.job, **self.data)
        for key, value in (("HYBRID_CLOTH_SOLVER_PYTHON", sys.executable), ("FAKE_JAM", None), ("FAKE_DELAY", None)):
            old = os.environ.pop(key, None)
            if value:
                os.environ[key] = value
            self.addCleanup(lambda k=key, v=old: os.environ.pop(k, None) if v is None else os.environ.update({k: v}))

    def solve(self, **options):
        options.setdefault("params", {"segment_seconds": 1.0, "self_contact": False})
        return backend.solve(self.job, self.out, self.solver, backend="cpu", **options)

    def check_clean(self):
        for name in ("out", "data"):
            folder = os.path.join(self.solver, name)
            self.assertEqual(os.listdir(folder) if os.path.isdir(folder) else [], [])

    def test_probe(self):
        answer = backend.probe(self.solver)
        self.assertTrue(answer["ok"], answer)
        self.assertEqual(answer["backends"], ["cpu"])
        self.assertIn("slow", answer["message"])

    def test_probe_explains_a_broken_solver(self):
        with open(os.path.join(self.solver, "frontend", "__init__.py"), "w") as handle:
            handle.write("raise ImportError('something is missing')")
        answer = backend.probe(self.solver)
        self.assertFalse(answer["ok"])
        self.assertIn("something is missing", answer["message"])

    def test_solves_everything(self):
        seen = []
        result = self.solve(progress=lambda fraction, message: seen.append(fraction))
        self.assertEqual(result["done_ranges"], [(0, 100)], result)
        self.assertEqual(result["failed_ranges"], [])
        self.assertEqual(seen, sorted(seen))
        with np.load(self.out) as out:
            self.assertEqual(out["verts"].shape, self.data["anim_cloth"].shape)
            self.assertTrue((out["source"] == 2).all())
        self.check_clean()

    def test_only_the_wanted_ranges(self):
        result = self.solve(ranges=[(20, 30), (30, 45), (90, 500)])
        self.assertEqual(result["done_ranges"], [(20, 45), (90, 100)])
        with np.load(self.out) as out:
            other = out["source"] == 0
            self.assertEqual(int(other.sum()), 65)
            np.testing.assert_array_equal(out["verts"][other], self.data["anim_cloth"][other])

    def test_softer_settings_rescue_a_jam(self):
        os.environ["FAKE_JAM"] = "hard60"
        # The stand-in does not move the body, so the check of its place has to be off.
        rigid = {"segment_seconds": 1.0, "self_contact": False, "arm_pull": 0.0, "max_body_shift": 1e9}
        result = self.solve(ranges=[(40, 100)], params=rigid)
        self.assertEqual(result["done_ranges"], [(40, 100)], result)
        self.assertIn("jammed on purpose", result["log"])

    def test_a_body_pushed_away_does_not_count_as_solved(self):
        os.environ["FAKE_JAM"] = "hard60"
        rigid = {"segment_seconds": 1.0, "self_contact": False, "arm_pull": 0.0}
        result = self.solve(ranges=[(40, 70)], params=rigid)
        self.assertIn("pushes the body", result["log"])
        self.assertEqual(result["failed_ranges"][-1][1], 70)

    def test_hopeless_ranges_are_reported(self):
        os.environ["FAKE_JAM"] = "12"
        result = self.solve(ranges=[(10, 40), (60, 70)])
        self.assertEqual(result["done_ranges"], [])
        self.assertEqual(result["failed_ranges"], [(10, 40), (60, 70)])
        self.assertEqual(result["status"], "failed")
        self.check_clean()

    def test_cancel_stops_every_process(self):
        os.environ["FAKE_DELAY"] = "0.2"
        run = backend.start(self.job, self.out, self.solver, {"self_contact": False}, "cpu")
        started = time.time()
        while "Solving" not in run.poll()["message"] and time.time() - started < 30:
            time.sleep(0.05)
        time.sleep(0.5)
        before = time.time()
        run.cancel()
        self.assertLess(time.time() - before, 0.1)
        result = run.wait(20)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["failed_ranges"], [(0, 100)])
        self.assertFalse(os.path.exists(self.out))
        self.check_clean()  # Fails on Windows while a process still holds a file.

    def test_time_limit_keeps_what_is_done(self):
        os.environ["FAKE_DELAY"] = "0.03"
        result = self.solve(
            params={"segment_seconds": 1.0, "jobs": 1, "self_contact": False}, timeout=5
        )
        self.assertIn("time limit", result["message"] + result["log"])
        self.assertTrue(result["done_ranges"])
        self.assertTrue(result["failed_ranges"])
        self.check_clean()

    def test_old_leftovers_of_a_crash_are_removed(self):
        for name, age in (("hc_0123456789", 100), ("hc_abcdefabcd", 1), ("other", 100)):
            os.makedirs(os.path.join(self.solver, "out", name))
            os.makedirs(os.path.join(self.solver, "data", name + "_1"))
            log = os.path.join(self.solver, "out", name, "worker.log")
            open(log, "w").close()
            os.utime(log, (time.time() - age * 3600,) * 2)
        self.solve(ranges=[(0, 5)])
        self.assertEqual(sorted(os.listdir(os.path.join(self.solver, "out"))), ["hc_abcdefabcd", "other"])
        self.assertEqual(sorted(os.listdir(os.path.join(self.solver, "data"))), ["hc_abcdefabcd_1", "other_1"])

    def test_missing_job(self):
        result = backend.solve(self.job + "x", self.out, self.solver)
        self.assertEqual(result["status"], "failed")


class Pieces(unittest.TestCase):
    def test_probe_messages(self):
        for folder, words in (("", "not set"), ("/no/such/folder", "does not exist"), (HERE, "not the folder")):
            answer = backend.probe(folder)
            self.assertFalse(answer["ok"])
            self.assertIn(words, answer["message"])

    def test_ranges(self):
        self.assertEqual(backend._normalize([(5, 9), (0, 3), (8, 12), (12, 14)], 13), [(0, 3), (5, 13)])
        self.assertEqual(backend._normalize(None, 4), [(0, 4)])
        self.assertRaises(ValueError, backend._normalize, [(3, 3)], 10)

    def test_segments_cover_the_range(self):
        parts = worker.split([(0, 600), (700, 710)], 250)
        self.assertEqual(parts, [(0, 300), (300, 600), (700, 710)])

    def test_clean_faces(self):
        faces = np.array([[0, 1, 2], [2, 1, 0], [3, 3, 4], [2, 3, 4]])
        np.testing.assert_array_equal(worker.clean_faces(faces), [[0, 1, 2], [2, 3, 4]])

    def test_parameters_win_over_kind(self):
        options, cloth = worker.settings_for({"arm_pull": 3.0, "bend": 7.0}, "coat", False)
        self.assertEqual((options["arm_pull"], options["anim_pull"], cloth["bend"]), (3.0, 0.1, 7.0))

    def test_layer_spacing(self):
        one = skirt_job(frames=2, rings=12, segments=32)
        two = two_layers(one, 0.004)
        self.assertIsNone(worker.layer_spacing(one["rest_cloth"], one["faces_cloth"]))
        spacing = worker.layer_spacing(two["rest_cloth"], two["faces_cloth"])
        if spacing is not None:  # None without scipy, which the solver ships.
            self.assertAlmostEqual(spacing, 0.004, delta=0.0005)

    def test_gap_follows_the_thickness_as_far_as_there_is_room(self):
        real, worker.layer_spacing = worker.layer_spacing, lambda *a: 0.004
        self.addCleanup(setattr, worker, "layer_spacing", real)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "job.npz")
            for extra, gap in (
                ({}, 0.0005),
                ({"layering": "soft", "thickness": 0.002}, 0.0005),
                ({"layering": "standard", "thickness": 0.0002}, 0.0005),
                ({"layering": "standard", "thickness": 0.002}, 0.002),
                ({"layering": "layered", "thickness": 0.005}, 0.0032),
            ):
                np.savez(path, **two_layers(skirt_job(frames=2, rings=12, segments=32), 0.004), **extra)
                self.assertAlmostEqual(worker.Job(path, {}, "x").cloth["contact-gap"], gap)

    def test_motion_passes_through_every_pose(self):
        poses = np.random.default_rng(1).normal(size=(9, 4, 3))
        moves = []

        class Pin:
            def move_by(self, delta, start, end):
                moves.append((delta, start, end))

        worker.add_motion(Pin(), poses, 30)
        for frame in range(9):
            at = poses[0].copy()
            for delta, start, end in moves:
                at = at + delta * np.clip((frame / 30 - start) / (end - start), 0, 1)
            np.testing.assert_allclose(at, poses[frame], atol=1e-9)

    def test_thin_body_without_bones(self):
        verts, faces = capsule((0, 0, 0), (0, 0, 1), 0.1)
        core = worker.core_of(verts, faces, np.zeros((0, 2, 3)))
        self.assertLess(np.linalg.norm(core[:, :2], axis=1).max(), 0.09)


@unittest.skipUnless(SOLVER, "set HYBRID_CLOTH_SOLVER to a solver folder")
class WithSolver(unittest.TestCase):
    def test_skirt_on_kicking_legs(self):
        job = skirt_job()
        with tempfile.TemporaryDirectory() as folder:
            path, out = os.path.join(folder, "job.npz"), os.path.join(folder, "result.npz")
            np.savez(path, **job)
            result = backend.solve(path, out, SOLVER, backend=BACKEND, progress=lambda p, m: print(m, flush=True))
            self.assertEqual(result["failed_ranges"], [], result["log"])
            with np.load(out) as data:
                before, after = leg_penetration(job, job["anim_cloth"]), leg_penetration(job, data["verts"])
        print("vertices inside the legs:", before, "->", after)
        self.assertLess(after, before / 100)


if __name__ == "__main__":
    unittest.main()
