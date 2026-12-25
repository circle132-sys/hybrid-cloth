# SPDX-License-Identifier: GPL-3.0-or-later
"""Add-on glue tests: pipeline decisions, operators and registration.

    blender -b --factory-startup --python-exit-code 1 -P tests/test_addon.py

The solver modules are replaced with small fakes, so this only covers how the
pieces are connected. Set HC_REAL=1 to add one full Blender Cloth run.
"""

import json
import os
import sys
import tempfile
import time
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import hybrid_cloth  # noqa: E402
import scene  # noqa: E402
from hybrid_cloth import ops, pipeline, props  # noqa: E402

FRAMES = 40


@dataclass
class Material:
    key: str = "default"
    label: str = "Default"
    density: float = 0.3
    thickness: float = 0.001
    blender: dict = field(default_factory=dict)
    zozo: dict = field(default_factory=dict)


class Fakes:
    """Stand-ins with the signatures of the other modules."""

    def __init__(self):
        self.calls, self.applied = [], []
        self.plan = [(0, 10, "keep"), (10, 30, "blender"), (30, FRAMES, "keep")]
        self.zozo_failed, self.zozo_error, self.weak = [], None, []
        self.probe_result = {"ok": True, "backends": ["cuda", "cpu"], "message": "fake"}
        self.verdict_ok, self.zozo_seconds, self.score = True, 0.0, 5.0
        space = types.SimpleNamespace
        self.modules = {
            "materials": space(PRESETS={"default": Material(), "cotton": Material("cotton", "Cotton")},
                               resolve=self.resolve, guess=lambda names: "cotton" if "cotton" in " ".join(names).lower() else "default"),
            "extract": space(detect=self.detect, build_job=self.build_job, ExtractError=ValueError),
            "hybrid": space(triage=lambda job, material, progress: space(ranges=self.plan, stats={}),
                            Plan=lambda ranges: space(ranges=ranges, stats={}),
                            leftovers=self.leftovers, choose=self.choose,
                            DEFAULTS=space(light=1.0)),
            "zozo_backend": space(probe=self.probe, solve=self.zozo),
            "apply_pc2": space(apply=self.apply,
                               remove=lambda obj: self.calls.append(("remove", obj.name)),
                               ApplyError=RuntimeError),
        }

    def load(self, name):
        return self.modules[name]

    def resolve(self, key, layering):
        return Material(key, thickness={"soft": 0.001, "standard": 0.002, "layered": 0.004}[layering])

    def apply(self, obj, job, result, folder, verdict=None, solidify=0.0):
        self.applied.append(obj.name)
        self.apply_options = (verdict, solidify, job["layering"], job["thickness"])

    def detect(self, obj):
        slot = np.zeros(len(obj.data.polygons), np.int32)
        obj.data.polygons.foreach_get("material_index", slot)
        faces = np.nonzero(slot == 1)[0]
        return [types.SimpleNamespace(faces=faces, kind="skirt", score=0.9, reason="fake")]

    def build_job(self, obj, faces, body_objs, f0, f1, pin_group=None, max_faces=4000, material="default"):
        n = f1 - f0 + 1
        return {"anim_cloth": np.zeros((n, 5, 3), np.float32), "frame_start": f0,
                "fps": 30.0, "kind": "skirt", "simplified": False, "material": material}

    def zozo(self, job_path, out_path, solver_dir, params, backend="cuda", ranges=None,
             progress=None, cancelled=None):
        self.calls.append(("zozo", backend, list(ranges)))
        end = time.time() + self.zozo_seconds
        while time.time() < end and not cancelled():
            time.sleep(0.01)
        if cancelled():
            self.calls.append(("zozo stopped",))
        if self.zozo_error:
            return {"done_ranges": [], "failed_ranges": ranges, "log": "", "message": self.zozo_error}
        progress(1.0, "fake")
        np.savez(out_path, verts=np.zeros((FRAMES, 5, 3), np.float32))
        return {"done_ranges": [r for r in ranges if r not in self.zozo_failed],
                "failed_ranges": self.zozo_failed, "log": ""}

    def blender(self, job_path, out_path, params, ranges, quality, progress, cancelled):
        self.calls.append(("blender", list(ranges)))
        return {"verts": np.zeros((FRAMES, 5, 3), np.float32), "done_ranges": ranges,
                "failed_ranges": [], "weak_ranges": self.weak}

    def probe(self, folder, backends=None):
        self.calls.append(("probe", backends))
        found = [b for b in self.probe_result["backends"] if not backends or b in backends]
        return dict(self.probe_result, backends=found, ok=bool(found))

    def leftovers(self, job, plan, parts, weak=True):
        done = [r for part in parts for r in part["done_ranges"]]
        lost = [(a, b) for a, b, what in plan.ranges if what != "keep" and (a, b) not in done]
        return lost + (self.weak if weak else [])

    def choose(self, job, parts, progress):
        source = np.zeros(FRAMES, np.uint8)
        for part in parts:
            for a, b in part["done_ranges"]:
                source[a:b] = {"blender": 1, "zozo": 2}[part["source"]]
        result = {"verts": np.zeros((FRAMES, 5, 3), np.float32), "source": source, "log": ""}
        return result, types.SimpleNamespace(
            ok=self.accept(source), score_before=self.score, score_after=0.1, reasons=["fake"])

    def accept(self, source):
        return self.verdict_ok

    def solved(self):
        return [c for c in self.calls if c[0] in ("zozo", "blender")]


class AddonTest(unittest.TestCase):
    def setUp(self):
        self.obj = scene.build(FRAMES)
        self.fakes = Fakes()
        self.folder = tempfile.TemporaryDirectory()
        for patch in (mock.patch.object(pipeline, "load", self.fakes.load),
                      mock.patch.object(pipeline, "_blender_in_child", self.fakes.blender),
                      mock.patch.object(pipeline, "default_folder", lambda obj: self.folder.name),
                      mock.patch.dict(sys.modules, {"hybrid_cloth.materials": self.fakes.modules["materials"]})):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.folder.cleanup)
        hybrid_cloth.register()
        self.addCleanup(hybrid_cloth.unregister)

    def run_steps(self, **changes):
        options = dict(frame_start=1, frame_end=FRAMES, solver_dir="somewhere")
        options.update(changes)
        return pipeline.run_pipeline(self.obj, np.arange(3), pipeline.Settings(**options))

    def layered(self):
        self.fakes.plan = [(0, 10, "keep"), (10, 30, "zozo"), (30, FRAMES, "keep")]

    def test_quality_first_solves_with_both(self):
        report = self.run_steps()
        self.assertEqual(self.fakes.solved(), [("blender", [(10, 30)]), ("zozo", "cuda", [(10, 30)])])
        self.assertEqual(report.segments, [[1, 10, 0], [11, 30, 2], [31, 40, 0]])
        self.assertTrue(report.applied)

    def test_fast_hands_over_only_weak_ranges(self):
        self.run_steps(priority="fast")
        self.assertEqual(self.fakes.solved(), [("blender", [(10, 30)])])
        self.fakes.calls, self.fakes.weak = [], [(15, 25)]
        report = self.run_steps(priority="fast")
        self.assertEqual(self.fakes.solved(), [("blender", [(10, 30)]), ("zozo", "cuda", [(15, 25)])])
        self.assertEqual(report.segments, [[1, 10, 0], [11, 15, 1], [16, 25, 2], [26, 30, 1], [31, 40, 0]])

    def test_layered_garment_starts_with_zozo(self):
        self.layered()
        self.run_steps()
        self.assertEqual(self.fakes.solved(), [("zozo", "cuda", [(10, 30)])])
        self.fakes.calls, self.fakes.weak = [], [(15, 25)]
        self.run_steps()
        self.assertEqual(self.fakes.solved()[1:], [("blender", [(15, 25)])])

    def test_only_the_needed_device_is_probed(self):
        def probed():
            found = [c[1] for c in self.fakes.calls if c[0] == "probe"]
            self.fakes.calls = []
            return found
        self.run_steps()
        self.assertEqual(probed(), [["cuda"]])
        self.run_steps(solver_backend="cpu")
        self.assertEqual(probed(), [["cpu"]])
        self.fakes.probe_result["backends"] = ["cpu"]
        self.run_steps()
        self.assertEqual(probed(), [["cuda"], None])

    def test_layering_and_thickness_reach_every_stage(self):
        self.run_steps()
        verdict, *options = self.fakes.apply_options
        self.assertTrue(verdict.ok)
        self.assertEqual(options, [0.0, "standard", 0.002])
        self.run_steps(layering="layered", solidify=True, force_apply=True)
        self.assertEqual(self.fakes.apply_options, (None, 0.004, "layered", 0.004))
        saved = pipeline.load_npz(os.path.join(self.folder.name, "job.npz"))
        self.assertEqual((saved["layering"], saved["thickness"]), ("layered", 0.004))

    def test_auto_without_solver_uses_blender(self):
        report = self.run_steps(solver_dir="")
        self.assertEqual(self.fakes.solved(), [("blender", [(10, 30)])])
        self.assertIn("not set", report.notes[0])

    def test_forced_backends_take_every_problem_range(self):
        self.run_steps(backend="blender")
        self.run_steps(backend="zozo", solver_backend="cpu")
        self.assertEqual(self.fakes.solved(), [("blender", [(10, 30)]), ("zozo", "cpu", [(10, 30)])])

    def test_forced_zozo_without_solver_is_an_error(self):
        with self.assertRaises(pipeline.SolverUnavailable):
            self.run_steps(backend="zozo", solver_dir="")
        self.fakes.probe_result = {"ok": False, "backends": [], "message": "broken"}
        with self.assertRaises(pipeline.SolverUnavailable):
            self.run_steps(backend="zozo")

    def test_failed_ranges_go_to_blender(self):
        self.layered()
        self.fakes.zozo_failed = [(10, 30)]
        self.run_steps()
        self.assertEqual(self.fakes.solved()[-1], ("blender", [(10, 30)]))

    def test_solver_crash_goes_to_blender(self):
        self.layered()
        self.fakes.zozo_error = "boom"
        report = self.run_steps()
        self.assertEqual(self.fakes.solved()[-1], ("blender", [(10, 30)]))
        self.assertIn("boom", report.notes[0])

    def test_solver_crash_keeps_the_blender_part(self):
        self.fakes.zozo_error = "boom"
        report = self.run_steps()
        self.assertEqual(report.segments, [[1, 10, 0], [11, 30, 1], [31, 40, 0]])
        self.assertTrue(report.applied)

    def test_rejected_layered_result_is_tried_with_blender(self):
        self.layered()
        self.fakes.accept = lambda source: 1 in source
        report = self.run_steps()
        self.assertEqual(self.fakes.solved(), [("zozo", "cuda", [(10, 30)]), ("blender", [(10, 30)])])
        self.assertTrue(report.applied)

    def test_rejected_ranges_are_tried_as_a_whole_clip(self):
        self.fakes.accept = lambda source: bool(source.all())
        report = self.run_steps()
        self.assertEqual(self.fakes.solved()[2:], [("blender", [(0, FRAMES)]), ("zozo", "cuda", [(0, FRAMES)])])
        self.assertTrue(report.applied)
        self.assertIn("whole clip", report.notes[-1])

    def test_little_clipping_is_left_alone(self):
        self.fakes.verdict_ok, self.fakes.score = False, 0.5
        report = self.run_steps()
        self.assertEqual((report.ok, report.needed, report.applied), (True, False, False))
        self.assertEqual(report.segments, [[1, FRAMES, 0]])
        self.assertEqual(report.score_after, report.score_before)

    def test_forced_zozo_does_not_fall_back(self):
        self.fakes.zozo_error = "boom"
        with self.assertRaisesRegex(pipeline.PipelineError, "boom"):
            self.run_steps(backend="zozo")
        self.assertEqual(len(self.fakes.solved()), 1)

    def test_nothing_to_do(self):
        self.fakes.plan = [(0, FRAMES, "keep")]
        for backend in ("auto", "blender", "zozo"):
            report = self.run_steps(backend=backend)
            self.assertEqual(report.segments, [[1, FRAMES, 0]])
            self.assertEqual((report.ok, report.needed, report.applied), (True, False, False))
        self.assertEqual(self.fakes.solved(), [])

    def test_closing_the_generator_stops_the_solver(self):
        self.layered()
        self.fakes.zozo_seconds = 30
        settings = pipeline.Settings(1, FRAMES, solver_dir="x")
        generator = pipeline.steps(self.obj, np.arange(3), settings)
        while not self.fakes.solved():
            next(generator)
        started = time.time()
        generator.close()
        self.assertLess(time.time() - started, 2)
        self.assertIn(("zozo stopped",), self.fakes.calls)

    def test_operators(self):
        ui = bpy.context.scene.hybrid_cloth
        self.assertEqual(bpy.ops.hybrid_cloth.detect(), {"FINISHED"})
        self.assertEqual(ui.material, "cotton")
        self.assertEqual(ui.garments[0].count, scene.SKIRT_RINGS * scene.SKIRT_SEGMENTS)
        self.assertEqual(bpy.ops.hybrid_cloth.run(), {"FINISHED"})
        self.assertEqual(self.fakes.applied, [self.obj.name])
        self.assertTrue(json.loads(ui.report)[0]["applied"])
        self.assertIsNone(ops.RUN)
        self.assertEqual(bpy.ops.hybrid_cloth.remove(), {"FINISHED"})
        self.assertEqual(ui.report, "")

    def test_rejected_result_can_be_applied_by_hand(self):
        self.fakes.verdict_ok = False
        bpy.ops.hybrid_cloth.detect()
        bpy.ops.hybrid_cloth.run()
        self.assertEqual(self.fakes.applied, [])
        self.assertEqual(bpy.ops.hybrid_cloth.apply_anyway(), {"FINISHED"})
        self.assertEqual(self.fakes.applied, [self.obj.name])

    def test_armature_selection(self):
        rig = self.obj.find_armature()
        bpy.context.view_layer.objects.active = rig
        bpy.ops.hybrid_cloth.detect()
        self.assertEqual(bpy.context.scene.hybrid_cloth.garments[0].object, self.obj)

    def test_changed_mesh_is_refused(self):
        bpy.ops.hybrid_cloth.detect()
        self.obj.data.vertices.add(1)
        with self.assertRaises(RuntimeError):
            bpy.ops.hybrid_cloth.run()
        self.assertIsNone(ops.RUN)

    def test_register_twice(self):
        for _ in range(2):
            hybrid_cloth.unregister()
            self.assertFalse(hasattr(bpy.types.Scene, "hybrid_cloth"))
            hybrid_cloth.register()

    def test_faces_round_trip(self):
        faces = np.array([5, 1, 70000])
        self.assertEqual(props.unpack_faces(props.pack_faces(faces)).tolist(), faces.tolist())


@unittest.skipUnless(os.environ.get("HC_REAL"), "set HC_REAL=1")
class RealRunTest(unittest.TestCase):
    def test_blender_only(self):
        obj = scene.build(FRAMES)
        found = ops.detect_garments(obj)
        with tempfile.TemporaryDirectory() as folder:
            settings = pipeline.Settings(1, FRAMES, backend="blender", folder=folder, force_apply=True)
            report = pipeline.run_pipeline(obj, np.asarray(found[0][1].faces), settings)
            self.assertTrue(report.applied)
            pipeline.load("apply_pc2").remove(obj)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
