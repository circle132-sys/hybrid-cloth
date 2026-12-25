# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole workflow in one place, shared by the operator and the command line.

``steps()`` is a generator that yields ``(fraction, message)`` often enough for a
modal operator to keep the interface alive. Reading the animation has to happen
on Blender's main thread; both solvers run in child processes.
"""

import contextlib
import importlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, is_dataclass

import bpy
import numpy as np

KEEP, BLENDER, ZOZO = "keep", "blender", "zozo"
SOURCE_NAMES = {0: "Original motion", 1: "Blender Cloth", 2: "ZOZO solver"}


class PipelineError(RuntimeError):
    """A problem the user can act on; the text is shown as is."""


class SolverUnavailable(PipelineError):
    """ZOZO was requested explicitly but cannot be used."""


class Cancelled(Exception):
    """The user asked to stop."""


@dataclass
class Settings:
    frame_start: int
    frame_end: int                      # inclusive
    material: str = "default"
    layering: str = "standard"          # soft | standard | layered
    solidify: bool = False              # add visible thickness to the garment
    backend: str = "auto"               # auto | blender | zozo
    priority: str = "quality"           # quality | fast, only matters for auto
    quality: int = 8
    solver_dir: str = ""
    solver_backend: str = "auto"        # auto | cuda | rocm | metal | cpu
    max_faces: int = 4000
    pin_group: str = ""
    body_objects: list = field(default_factory=list)    # empty: found automatically
    folder: str = ""
    force_apply: bool = False


@dataclass
class Report:
    object: str = ""
    applied: bool = False
    needed: bool = True                 # False: the original motion has no problems
    ok: bool = False
    score_before: float = 0.0
    score_after: float = 0.0
    reasons: list = field(default_factory=list)
    segments: list = field(default_factory=list)    # [first frame, last frame, source]
    notes: list = field(default_factory=list)
    seconds: float = 0.0
    folder: str = ""

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, default=_plain)


def _plain(value):
    return value.item() if hasattr(value, "item") else str(value)


def load(name):
    return importlib.import_module("." + name, __package__)


def _safe_name(name):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "object"


def default_folder(obj):
    """Next to the .blend when it is saved, otherwise the extension's user folder."""
    if bpy.data.filepath:
        base = os.path.join(os.path.dirname(bpy.data.filepath), "hybrid_cloth_cache")
    else:
        try:
            base = bpy.utils.extension_path_user(__package__, path="cache", create=True)
        except ValueError:              # running from source, not as an extension
            base = os.path.join(tempfile.gettempdir(), "hybrid_cloth_cache")
    return os.path.join(base, _safe_name(obj.name))


def resolve_solver(settings):
    """Return (usable, backend, message) for the ZOZO solver."""
    if not settings.solver_dir:
        return False, "", "ZOZO solver folder is not set"
    probe, wanted = load("zozo_backend").probe, settings.solver_backend
    # Ask for one device only where that is enough, so that a second graphics card, which
    # may be busy with something else, is not even looked at.
    info = probe(settings.solver_dir, ["cuda" if wanted == "auto" else wanted])
    if not info["ok"]:
        info = probe(settings.solver_dir)
    if not info["ok"]:
        return False, "", info["message"] or "ZOZO solver could not be started"
    available = list(info["backends"])
    if wanted == "auto":
        choice = available[0] if available else ""      # probe() lists the best one first
    else:
        choice = wanted if wanted in available else ""
    if not choice:
        return False, "", "Backend not available: %s (found: %s)" % (
            wanted, ", ".join(available) or "none")
    return True, choice, info["message"]


# ---------------------------------------------------------------- child work


class _Task:
    """Run a callable in a thread; it may report progress and must poll ``cancelled``."""

    def __init__(self, function):
        self.fraction, self.message = 0.0, ""
        self.result = self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(function,), daemon=True)
        self._thread.start()

    def _run(self, function):
        try:
            self.result = function(self.progress, self._stop.is_set)
        except BaseException as error:  # handed to the main thread
            self.error = error

    def progress(self, fraction=0.0, message="", *_extra):
        if self._stop.is_set():         # ends work that does not poll by itself
            raise Cancelled()
        with contextlib.suppress(TypeError, ValueError):
            self.fraction = min(1.0, max(0.0, float(fraction)))
        if message:
            self.message = str(message)

    def wait(self, low, high, label):
        """Yield progress between low and high until the thread ends; return its result."""
        try:
            while self._thread.is_alive():
                yield low + (high - low) * self.fraction, self.message or label
                self._thread.join(0.02)
        finally:                        # also reached when the generator is closed
            self._stop.set()
            self._thread.join(20.0)
        if self.error is not None:
            raise self.error
        return self.result


def _kill(process):
    if process.poll() is None:
        process.kill()
        process.wait()


def _blender_in_child(job_path, out_path, params, ranges, quality, progress, cancelled):
    """Run blender_backend.solve in a separate background Blender."""
    request_path = out_path + ".json"
    with open(request_path, "w", encoding="utf-8") as handle:
        json.dump({"job": job_path, "out": out_path, "params": params,
                   "ranges": ranges, "quality": quality}, handle, default=_plain)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")
    command = [bpy.app.binary_path, "--background", "--factory-startup",
               "--python-exit-code", "1", "--python", script, "--", "--worker", request_path]
    # Its own temporary folder, so that nothing is left behind when it is killed.
    scratch = tempfile.mkdtemp(prefix="blender_", dir=os.path.dirname(out_path))
    environment = dict(os.environ, TEMP=scratch, TMP=scratch, TMPDIR=scratch)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                               errors="replace", creationflags=flags,
                               env=environment)
    tail = []

    def read():
        for line in process.stdout:
            line = line.rstrip()
            if line.startswith("HC_PROGRESS "):
                _tag, fraction, message = (line + "  ").split(" ", 2)
                with contextlib.suppress(Cancelled):    # the loop below ends the process
                    progress(fraction, message.strip())
            elif line:
                tail.append(line)
                del tail[:-30]

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while process.poll() is None:
            if cancelled():
                raise Cancelled()
            time.sleep(0.05)
        reader.join(5)
        if process.returncode or not os.path.isfile(out_path):
            raise RuntimeError("Blender Cloth process failed:\n" + "\n".join(tail[-12:]))
        with np.load(out_path, allow_pickle=False) as data:
            answer = {name: [tuple(map(int, r)) for r in data[name]] if name in data else []
                      for name in ("done_ranges", "failed_ranges", "weak_ranges")}
            return dict(answer, verts=data["verts"])
    finally:
        _kill(process)
        reader.join(5)
        process.stdout.close()
        shutil.rmtree(scratch, ignore_errors=True)
        for path in (request_path, out_path):
            with contextlib.suppress(OSError):
                os.remove(path)


# ------------------------------------------------------------------ pipeline


def material_params(key, layering="standard"):
    materials = load("materials")
    if key not in materials.PRESETS:
        raise PipelineError("Unknown material: %s" % key)
    return materials.resolve(key, layering)


def apply_result(obj, job, result, folder, solidify, verdict=None):
    """Put the result on the object. ``solidify`` is a thickness in metres, 0 for none."""
    apply_pc2 = load("apply_pc2")
    options = {"solidify": solidify} if solidify else {}
    try:
        return apply_pc2.apply(obj, job, result, folder, verdict=verdict, **options)
    except apply_pc2.ApplyError as error:
        raise PipelineError(str(error)) from error


def save_npz(path, data):
    """Save a plain dict; dataclasses and None are skipped or flattened."""
    if is_dataclass(data):
        data = asdict(data)
    np.savez(path, **{k: v for k, v in data.items() if v is not None})


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: (data[k].item() if data[k].ndim == 0 else data[k]) for k in data.files}


def describe_segments(source, frame_start):
    """Turn the per-frame source array into [first, last, source] rows."""
    rows = []
    for i, s in enumerate(np.asarray(source).tolist()):
        if rows and rows[-1][2] == s:
            rows[-1][1] = frame_start + i
        else:
            rows.append([frame_start + i, frame_start + i, int(s)])
    return rows


def steps(obj, faces, settings):
    """Generator doing the whole job; its return value is a Report."""
    started = time.time()
    report = Report(object=obj.name)
    extract, hybrid, apply_pc2 = load("extract"), load("hybrid"), load("apply_pc2")
    material = material_params(settings.material, settings.layering)
    solidify = float(material.thickness) if settings.solidify else 0.0
    if settings.frame_end <= settings.frame_start:
        raise PipelineError("The frame range is empty")

    use_zozo, solver_backend = False, ""
    if settings.backend != "blender":
        yield 0.01, "Checking the ZOZO solver"
        probe = _Task(lambda _progress, _cancelled: resolve_solver(settings))
        use_zozo, solver_backend, message = yield from probe.wait(0.01, 0.03, "Checking the ZOZO solver")
        if not use_zozo:
            if settings.backend == "zozo":
                raise SolverUnavailable(message)
            report.notes.append("Blender Cloth only: " + message)

    folder = os.path.abspath(settings.folder or default_folder(obj))
    os.makedirs(folder, exist_ok=True)
    report.folder = folder

    yield 0.04, "Reading the animation"
    # An earlier result would be read as if it were the original motion.
    apply_pc2.remove(obj)
    try:
        job = extract.build_job(obj, faces, settings.body_objects or None,
                                settings.frame_start, settings.frame_end,
                                pin_group=settings.pin_group or None,
                                max_faces=settings.max_faces, material=settings.material)
    except extract.ExtractError as error:
        raise PipelineError(str(error)) from error
    report.notes += str(job.get("notes") or "").splitlines()
    count = len(job["anim_cloth"])
    # Both backends read these to choose their collision distances and steps.
    job["layering"], job["thickness"] = settings.layering, float(material.thickness)
    job["solidify"] = solidify
    job_path = os.path.join(folder, "job.npz")
    save_npz(job_path, job)

    auto = settings.backend == "auto"
    task = _Task(lambda progress, _cancelled: hybrid.triage(job, material, progress=progress))
    plan = yield from task.wait(0.12, 0.18, "Looking for problem ranges")
    # Clean frames are left alone by every backend.
    first = ZOZO if use_zozo and any(what == ZOZO for _a, _b, what in plan.ranges) else BLENDER
    if not auto:
        first = settings.backend
    plan.ranges = [(int(a), int(b), what if what == KEEP else first) for a, b, what in plan.ranges]
    trouble = [(a, b) for a, b, what in plan.ranges if what != KEEP]
    if not trouble:
        report.ok, report.needed = True, False
        report.segments = describe_segments(np.zeros(count, int), int(job["frame_start"]))
        report.seconds = time.time() - started
        yield 1.0, "Done"
        return report

    def zozo_part(ranges, low, high):
        """A solved part, or None when nothing came back."""
        zozo_backend = load("zozo_backend")
        out_path = os.path.join(folder, "zozo.npz")
        with contextlib.suppress(OSError):
            os.remove(out_path)
        task = _Task(lambda progress, cancelled: zozo_backend.solve(
            job_path, out_path, settings.solver_dir, dict(material.zozo),
            backend=solver_backend, ranges=ranges, progress=progress, cancelled=cancelled))
        answer = yield from task.wait(low, high, "Solving with ZOZO")
        done = [(int(a), int(b)) for a, b in answer["done_ranges"]]
        reason = str(answer.get("message") or "").strip()[:200]
        if not done and settings.backend == "zozo":
            raise PipelineError("ZOZO could not solve this clip. %s" % reason)
        part = dict(load_npz(out_path), source=ZOZO, done_ranges=done) if done else None
        asked = hybrid.Plan([(a, b, ZOZO) for a, b in ranges])
        lost = hybrid.leftovers(job, asked, [part] if part else [], weak=False)
        if lost:
            report.notes.append(
                ("ZOZO could not finish %d range(s); Blender Cloth took over. %s" if auto else
                 "ZOZO could not finish %d range(s). Automatic would hand them to Blender Cloth. %s")
                % (len(lost), reason))
        return part

    def blender_part(ranges, low, high):
        out_path = os.path.join(folder, "blender.npz")
        task = _Task(lambda progress, cancelled: _blender_in_child(
            job_path, out_path, dict(material.blender), ranges,
            settings.quality, progress, cancelled))
        answer = yield from task.wait(low, high, "Solving with Blender Cloth")
        if answer["failed_ranges"]:
            report.notes.append("Blender Cloth could not finish %d range(s)"
                                % len(answer["failed_ranges"]))
        return dict(answer, source=BLENDER)

    solve = {ZOZO: zozo_part, BLENDER: blender_part}
    second = BLENDER if first == ZOZO else ZOZO
    both = auto and use_zozo

    def attempt(ranges, low, high):
        """One backend tries everything, the other one gets what is left over."""
        def at(share):
            return low + (high - low) * share

        def check(low_share, high_share):
            task = _Task(lambda progress, _cancelled: hybrid.choose(job, parts, progress=progress))
            return (yield from task.wait(at(low_share), at(high_share), "Checking the result"))

        part = yield from solve[first](ranges, low, at(0.42 if both else 0.9))
        parts = [part] if part else []
        if not both:
            return (yield from check(0.9, 1.0))
        again = ranges
        if first == ZOZO or settings.priority != "quality":
            asked = hybrid.Plan([(a, b, first) for a, b in ranges])
            task = _Task(lambda _progress, _cancelled: hybrid.leftovers(job, asked, parts))
            again = yield from task.wait(at(0.42), at(0.45), "Looking for problem ranges")
        if again:
            part = yield from solve[second](again, at(0.45), at(0.8))
            parts += [part] if part else []
        found = yield from check(0.8, 0.88)
        rest = [r for r in ranges if r not in again]
        if rest and not found[1].ok:
            part = yield from solve[second](rest, at(0.88), at(0.95))
            parts += [part] if part else []
            found = yield from check(0.95, 1.0)
        return found

    result, verdict = yield from attempt(trouble, 0.18, 0.6 if both else 0.95)
    light = verdict.score_before <= hybrid.DEFAULTS.light
    if both and not verdict.ok and not light and trouble != [(0, count)]:
        # The cloth may hang too far from the original for a short transition.
        other, other_verdict = yield from attempt([(0, count)], 0.6, 0.95)
        if other_verdict.ok:
            report.notes.append("Short ranges did not pass the check, so the whole clip was simulated")
            result, verdict = other, other_verdict
    if not verdict.ok and light:
        # A handful of crossings in the whole clip; the original is the better choice.
        report.notes.append("The original motion has very little clipping and no simulation "
                            "was better, so it was kept")
        report.needed, report.ok = False, True
        result = {"verts": job["anim_cloth"], "source": np.zeros(count, np.uint8), "log": ""}
    save_npz(os.path.join(folder, "result.npz"), result)

    report.score_before, report.score_after = float(verdict.score_before), float(verdict.score_after)
    if report.needed:
        report.ok = bool(verdict.ok)
        report.reasons = [str(r) for r in verdict.reasons]
    else:
        report.score_after = report.score_before
    report.segments = describe_segments(result["source"], int(job["frame_start"]))
    if report.needed and (report.ok or settings.force_apply):
        yield 0.98, "Applying the result"
        apply_result(obj, job, result, folder, solidify, None if settings.force_apply else verdict)
        report.applied = True
    report.seconds = time.time() - started
    yield 1.0, "Done"
    return report


def apply_saved(obj, folder):
    """Apply a result that the quality check had held back."""
    job, result = (load_npz(os.path.join(folder, name)) for name in ("job.npz", "result.npz"))
    return apply_result(obj, job, result, folder, job.get("solidify", 0.0))


def run_pipeline(obj, faces, settings, progress=None):
    """Blocking version for scripts and the command line."""
    generator = steps(obj, faces, settings)
    while True:
        try:
            fraction, message = next(generator)
        except StopIteration as stop:
            return stop.value
        if progress:
            progress(fraction, message)
