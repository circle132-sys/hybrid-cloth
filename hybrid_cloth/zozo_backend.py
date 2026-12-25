# SPDX-License-Identifier: GPL-3.0-or-later
"""Run ZOZO's Contact Solver from the add-on, in a separate process.

Uses only the standard library and numpy; the solver itself is never imported. The solver runs
with the Python it ships with, through ``zozo_worker.py``.

From an operator that must not block Blender::

    run = start(job_path, out_path, solver_dir, params)
    state = run.poll()      # returns at once: state["status"], ["progress"], ["message"]
    run.cancel()            # returns at once as well; poll() until it says "cancelled"
    run.result              # the dictionary that solve() returns, once it is over

All the waiting, reading and writing is done by a thread that does not touch ``bpy``.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

EVENT = b"@HC "
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zozo_worker.py")
BACKENDS = ("cuda", "rocm", "metal", "cpu")
SOURCE_ZOZO = 2
WINDOWS = sys.platform == "win32"

RUNNING, DONE, FAILED, CANCELLED = "running", "done", "failed", "cancelled"


class SolverNotFound(Exception):
    """The folder is not a usable solver. The text is meant for the user."""


# ------------------------------------------------------------------------ the folder


def find_solver(solver_dir):
    """Return (solver folder, its Python). Raises SolverNotFound with a readable reason."""
    text = str(solver_dir or "").strip().strip('"')
    if not text:
        raise SolverNotFound("The solver folder is not set. Choose the folder of ZOZO's Contact Solver.")
    root = os.path.abspath(os.path.expanduser(text))
    if not os.path.isdir(root):
        raise SolverNotFound(f"The solver folder does not exist: {root}")
    # People often choose the folder above it or a folder inside it.
    for folder in (root, os.path.join(root, "solver"), os.path.dirname(root)):
        if os.path.isfile(os.path.join(folder, "frontend", "__init__.py")):
            root = folder
            break
    else:
        raise SolverNotFound(
            f"This is not the folder of ZOZO's Contact Solver: {root}. "
            'Choose the unpacked folder that contains "frontend" and "target".'
        )
    candidates = [
        os.environ.get("HYBRID_CLOTH_SOLVER_PYTHON", ""),
        os.path.join(root, "python", "python.exe"),
        os.path.join(root, "python", "bin", "python3"),
        os.path.join(root, ".venv", "Scripts", "python.exe"),
        os.path.join(root, ".venv", "bin", "python3"),
        os.path.join(os.path.expanduser("~"), ".local", "share", "ppf-cts", "venv", "bin", "python3"),
    ]
    for python in candidates:
        if python and os.path.isfile(python):
            return root, python
    raise SolverNotFound(
        f"The solver folder has no Python of its own: {root}. "
        "Unpack the complete download again; the source code alone is not enough."
    )


def probe(solver_dir, backends=None, timeout=120):
    """Check a solver folder.

    Returns ``ok``, ``backends`` (the usable ones, best first), ``message`` for the user and
    ``details`` (backend -> what it reported). ``backends`` limits the check to those names.
    This starts a process and takes a few seconds; do not call it while drawing the interface.
    """
    answer = {"ok": False, "backends": [], "message": "", "details": {}}
    try:
        root, python = find_solver(solver_dir)
    except SolverNotFound as error:
        answer["message"] = str(error)
        return answer
    arguments = ["probe", root] + ([",".join(backends)] if backends else [])
    process = None
    try:
        process = _Process([python, "-s", "-X", "utf8", "-B", WORKER, *arguments], root, subprocess.PIPE)
        log = _read_all(process, timeout)
    except OSError as error:
        answer["message"] = f"The solver's Python does not start: {error}"
        return answer
    except subprocess.TimeoutExpired:
        answer["message"] = f"The solver did not answer within {timeout} seconds."
        return answer
    finally:
        if process:
            process.kill()
    found = None
    for event in _events(log.splitlines()):
        if event["event"] == "probe":
            found = event["backends"]
        elif event["event"] == "error":
            answer["message"] = f"The solver cannot be used: {event['text']}"
    if found is None:
        answer["message"] = answer["message"] or "The solver folder is damaged: " + _last_line(log)
        return answer
    answer["details"] = {name: item["detail"] for name, item in found.items()}
    answer["backends"] = [name for name in BACKENDS if found.get(name, {}).get("usable")]
    answer["ok"] = bool(answer["backends"])
    if answer["ok"]:
        best = answer["backends"][0]
        answer["message"] = f"Ready: {best} ({answer['details'][best]})"
        if best == "cpu":
            answer["message"] += ". No usable graphics card was found, so solving will be very slow."
    else:
        reasons = "; ".join(f"{name}: {text}" for name, text in answer["details"].items())
        answer["message"] = f"The solver was found, but no device can run it. {reasons or 'It has no backend.'}"
    return answer


# ------------------------------------------------------------------------ processes


class _Process:
    """A child process that never outlives us, with a way to stop everything below it."""

    def __init__(self, command, folder, output):
        environment = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "CARGO_TARGET_DIR")}
        environment["PYTHONIOENCODING"] = "utf-8"
        flags = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
        self.group = None
        self.popen = subprocess.Popen(
            command,
            cwd=folder,
            env=environment,
            # The worker stops when this pipe closes, which happens even if Blender crashes.
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        if WINDOWS:
            self.group = _windows_job(self.popen)

    def kill(self):
        """Stop the process and all its descendants, and nothing else."""
        if WINDOWS:
            if self.group:
                _kernel32().TerminateJobObject(self.group, 1)
                _kernel32().CloseHandle(self.group)
                self.group = None
            elif self.popen.poll() is None:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(self.popen.pid)],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        elif self.popen.poll() is None:
            _kill_family(self.popen.pid)
        try:
            self.popen.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
        for pipe in (self.popen.stdin, self.popen.stdout):
            if pipe:
                try:
                    pipe.close()
                except OSError:
                    pass


def _read_all(process, timeout):
    # Popen.communicate() closes stdin first, which would end the worker before it can answer.
    reader = {}
    thread = threading.Thread(target=lambda: reader.update(log=process.popen.stdout.read()), daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise subprocess.TimeoutExpired("probe", timeout)
    return reader["log"]


def _kill_family(pid):
    """Stop a process tree on Linux and macOS.

    The solver runs in a session of its own, so a signal to the process group does not reach it.
    Every process is frozen before its children are listed; it cannot start new ones meanwhile.
    """
    try:
        os.kill(pid, signal.SIGSTOP)
    except (ProcessLookupError, PermissionError):
        return
    for child in _children(pid):
        _kill_family(child)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _children(pid):
    listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
    pairs = [line.split() for line in listing.splitlines()]
    return [int(p[0]) for p in pairs if len(p) == 2 and int(p[1]) == pid]


def _kernel32():
    import ctypes
    from ctypes import wintypes

    library = ctypes.WinDLL("kernel32", use_last_error=True)
    library.CreateJobObjectW.restype = wintypes.HANDLE
    library.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    library.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    library.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    library.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    library.CloseHandle.argtypes = [wintypes.HANDLE]
    return library


def _windows_job(popen):
    """Put a new process into a job object: its descendants join it and die with it.

    The worker needs far longer to load than this takes, so no descendant exists yet.
    Returns None when Windows refuses; the process tree is then stopped with taskkill.
    """
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", Basic),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    library = _kernel32()
    group = library.CreateJobObjectW(None, None)
    if not group:
        return None
    limits = Extended()
    limits.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    extended_limit_information = 9
    if not library.SetInformationJobObject(
        group, extended_limit_information, ctypes.byref(limits), ctypes.sizeof(limits)
    ) or not library.AssignProcessToJobObject(group, int(popen._handle)):
        library.CloseHandle(group)
        return None
    return group


def _events(lines):
    for line in lines:
        at = line.find(EVENT)
        if at >= 0:
            try:
                yield json.loads(line[at + len(EVENT) :].decode("utf-8"))
            except ValueError:
                pass


def _last_line(log):
    lines = [line for line in log.decode("utf-8", "replace").splitlines() if line.strip()]
    return lines[-1].strip()[:300] if lines else "it ended without a message"


# ------------------------------------------------------------------------ ranges


def _normalize(ranges, count):
    """Sort, clip and join ranges. None means every frame."""
    if ranges is None:
        return [(0, count)] if count else []
    marks = np.zeros(count, bool)
    for a, b in ranges:
        if b <= a:
            raise ValueError(f"empty frame range: ({a}, {b})")
        marks[max(0, int(a)) : max(0, int(b))] = True
    return _runs(marks)


def _runs(marks):
    """[(first, end)] of the True stretches."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], marks.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


# ------------------------------------------------------------------------ a run


class SolveRun:
    """One solve in the background. Create it with ``start()``."""

    def __init__(self, job_path, out_path, solver_dir, params, backend, ranges, timeout):
        self.job_path = os.path.abspath(job_path)
        self.out_path = os.path.abspath(out_path)
        self.solver_dir = solver_dir
        self.params = dict(params or {})
        self.backend = backend
        self.ranges = ranges
        self.timeout = timeout
        self.name = f"hc_{uuid.uuid4().hex[:10]}"
        self.result = None
        self._lines = []
        self._status = RUNNING
        self._progress = 0.0
        self._message = "Starting the solver"
        self._cancel = threading.Event()
        self._pieces = []
        self._error = ""
        self._sessions = None
        self._thread = threading.Thread(target=self._main, name=self.name, daemon=True)
        self._thread.start()

    # -- for the caller; none of these wait

    def poll(self):
        """Return status ("running", "done", "failed" or "cancelled"), progress 0..1 and message.

        "done" can still mean that some ranges failed; look at ``result``. "failed" means that
        nothing at all was solved.
        """
        return {"status": self._status, "progress": self._progress, "message": self._message}

    def cancel(self):
        """Ask the run to stop. It takes effect within a fraction of a second."""
        self._cancel.set()

    def wait(self, timeout=None):
        """Wait for the end; returns the result, or None when the time is up."""
        self._thread.join(timeout)
        return self.result

    # -- in the thread

    def _main(self):
        wanted = []
        try:
            with np.load(self.job_path, allow_pickle=False) as job:
                anim = job["anim_cloth"]
            wanted = _normalize(self.ranges, len(anim))
            status = DONE if not wanted else self._run(wanted)
        except SolverNotFound as error:
            status, self._error = FAILED, str(error)
        except Exception as error:
            status, self._error = FAILED, f"{type(error).__name__}: {error}"
        if self._error:
            self._lines.append(self._error)

        done = []
        if status != CANCELLED:
            try:
                verts, source = self._assemble(anim)
                done = _runs(source == SOURCE_ZOZO)
                self._save(verts, source)
            except Exception as error:
                done, self._error = [], self._error or f"The result could not be saved: {error}"
                self._lines.append(self._error)
        self._clean()

        if not wanted:
            wanted = [tuple(r) for r in self.ranges or []]
        failed = self._missing(wanted, done)
        if status != CANCELLED and wanted:
            status = DONE if done else FAILED
        messages = {
            CANCELLED: "Cancelled",
            FAILED: self._error or "The solver could not solve any frame",
            DONE: "Finished" + (f", {len(failed)} ranges could not be solved" if failed else ""),
        }
        if status == CANCELLED:
            self._lines.append("cancelled")
        self.result = {
            "done_ranges": done,
            "failed_ranges": failed,
            "log": "\n".join(self._lines),
            "status": status,
            "message": messages[status],
        }
        self._message = messages[status]
        if status == DONE:
            self._progress = 1.0
        self._status = status  # Last, so that whoever sees it also finds the result.

    @staticmethod
    def _missing(wanted, done):
        marks = np.zeros(max([b for _, b in wanted], default=0), bool)
        for a, b in wanted:
            marks[a:b] = True
        for a, b in done:
            marks[a:b] = False
        return _runs(marks)

    def _run(self, wanted):
        """Run the worker and follow its messages. Returns the status."""
        root, python = find_solver(self.solver_dir)
        backend = self.backend
        if backend in (None, "", "auto"):
            self._message = "Looking for a graphics card"
            answer = probe(root)
            if not answer["ok"]:
                raise SolverNotFound(answer["message"])
            backend = answer["backends"][0]
        if backend not in BACKENDS:
            raise SolverNotFound(f'Unknown backend "{backend}". Choose one of: {", ".join(BACKENDS)}.')
        # A packaged solver may only write inside its own folder.
        self._folder = os.path.join(root, "out", self.name)
        try:
            os.makedirs(self._folder)
        except OSError as error:
            raise SolverNotFound(
                f"The solver folder is not writable: {error}. Move it to a place such as your user folder."
            ) from error
        request = {
            "name": self.name,
            "job": self.job_path,
            "folder": self._folder,
            "backend": backend,
            "ranges": wanted,
            "params": self.params,
        }
        request_path = os.path.join(self._folder, "request.json")
        with open(request_path, "w", encoding="utf-8") as handle:
            json.dump(request, handle, default=lambda v: v.item())

        log_path = os.path.join(self._folder, "worker.log")
        deadline = time.monotonic() + self.timeout if self.timeout else None
        with open(log_path, "wb") as log:
            process = _Process([python, "-s", "-X", "utf8", "-B", WORKER, "solve", root, request_path], root, log)
        finished = False
        rest = b""
        try:
            with open(log_path, "rb") as reader:
                while True:
                    over = process.popen.poll() is not None
                    # Read after asking, so that the last words of the worker are not missed.
                    *lines, rest = (rest + reader.read()).split(b"\n")
                    for event in _events(lines):
                        finished |= self._handle(event)
                    if self._cancel.is_set():
                        return CANCELLED
                    if over:
                        break
                    if deadline and time.monotonic() > deadline:
                        self._error = f"Stopped: the time limit of {self.timeout:g} seconds was reached"
                        break
                    self._cancel.wait(0.1)
        finally:
            process.kill()
        if not finished and not self._error:
            with open(log_path, "rb") as reader:
                self._error = "The solver process ended unexpectedly: " + _last_line(reader.read())
        return DONE

    def _handle(self, event):
        kind = event["event"]
        if kind == "hello":
            self._sessions = event["data"]
            self._message = "Preparing the cloth"
        elif kind == "progress":
            self._progress = event["done"] / max(1, event["total"])
            self._message = f"Solving: {event['done']} of {event['total']} frames"
        elif kind == "piece":
            self._pieces.append(event)
        elif kind == "log":
            self._lines.append(event["text"])
        elif kind == "failed":
            self._lines.append(f"frames {event['start']}-{event['end'] - 1} failed: {event['reason']}")
        elif kind == "error":
            self._error = event["text"]
        return kind == "finished"

    def _assemble(self, anim):
        """Put the pieces over the original motion, blending where two pieces overlap."""
        verts = np.array(anim, np.float32)
        source = np.zeros(len(anim), np.uint8)
        for piece in sorted(self._pieces, key=lambda p: p["start"]):
            start, end, blend = piece["start"], piece["end"], piece["blend"]
            frames = np.load(os.path.join(self._folder, os.path.basename(piece["file"])))
            if blend and (source[start - blend : start] == SOURCE_ZOZO).all():
                t = np.linspace(0, 1, blend + 2)[1:-1, None, None]
                t = (t * t * (3 - 2 * t)).astype(np.float32)
                verts[start - blend : start] += (frames[:blend] - verts[start - blend : start]) * t
            verts[start:end] = frames[blend:]
            source[start:end] = SOURCE_ZOZO
        return verts, source

    def _save(self, verts, source):
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
        part = f"{self.out_path}.{self.name}.part"
        try:
            with open(part, "wb") as handle:
                np.savez(handle, verts=verts, source=source, log="\n".join(self._lines))
            os.replace(part, self.out_path)
        finally:
            if os.path.exists(part):
                os.remove(part)

    def _clean(self):
        """Remove what this run left in the solver folder, and what crashed runs left long ago."""
        folder = getattr(self, "_folder", None)
        if not folder:
            return
        _remove_run(self.name, os.path.dirname(folder), self._sessions)
        if self._sessions:
            for name in _abandoned(os.path.dirname(folder)):
                _remove_run(name, os.path.dirname(folder), self._sessions)


def _abandoned(folder, age=24 * 3600):
    """Names of our own runs that were never cleaned up because Blender or the computer went down."""
    names = []
    for name in os.listdir(folder):
        path = os.path.join(folder, name, "worker.log")
        try:
            if re.fullmatch(r"hc_[0-9a-f]{10}", name) and time.time() - os.path.getmtime(path) > age:
                names.append(name)
        except OSError:
            pass
    return names


def _remove_run(name, results, sessions):
    """Delete the files of one run, recognised by its unique name."""
    leftovers = [os.path.join(results, name)]
    for folder in (sessions, os.path.join(sessions, "symlinks")) if sessions else ():
        if os.path.isdir(folder):
            leftovers += [os.path.join(folder, n) for n in os.listdir(folder) if n.startswith(name + "_")]
    for path in leftovers:
        for _ in range(20):  # Windows frees the files of a stopped process a little later.
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.lexists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            if not os.path.lexists(path):
                break
            time.sleep(0.1)


def start(job_path, out_path, solver_dir, params=None, backend="cuda", ranges=None, timeout=None):
    """Start solving in the background and return a SolveRun at once.

    params   solver properties of the cloth and settings of the worker (``OPTIONS`` there)
    backend  "cuda", "rocm", "metal", "cpu", or "auto" for the first usable one
    ranges   [(first, end)] with end excluded; None solves everything
    timeout  seconds; what was solved by then is kept, the rest counts as failed
    """
    return SolveRun(job_path, out_path, solver_dir, params, backend, ranges, timeout)


def solve(
    job_path, out_path, solver_dir, params=None, backend="cuda", ranges=None, progress=None, cancelled=None, timeout=None
):
    """Solve and wait. Returns done_ranges, failed_ranges, log, status and message.

    ``progress(fraction, message)`` is called when something changed. ``cancelled()`` returning
    True stops the run. Problems are reported in the result; nothing is raised for them.
    """
    run = start(job_path, out_path, solver_dir, params, backend, ranges, timeout)
    shown = None
    try:
        while run.result is None:
            if cancelled and cancelled():
                run.cancel()
            state = run.poll()
            now = (state["progress"], state["message"])
            if progress and now != shown:
                progress(*now)
                shown = now
            run.wait(0.1)
    except BaseException:
        run.cancel()
        run.wait(30)
        raise
    return run.result
