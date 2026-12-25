# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators. Long work runs as a generator driven by a modal timer."""

import json
import traceback

import bpy
import numpy as np

from . import pipeline, props


class RunState:
    """What the panel shows while a run is active."""

    def __init__(self):
        self.fraction = 0.0
        self.message = ""
        self.cancel = False


RUN = None              # RunState while the modal operator is active
_generator = None


def stop_running():
    """Close the active run, if any; its child processes are ended too."""
    global RUN, _generator
    generator, _generator, RUN = _generator, None, None
    if generator is not None:
        generator.close()


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "PREFERENCES"}:
                area.tag_redraw()


def character_meshes(obj):
    """The mesh itself, or every mesh deformed by the selected armature."""
    if obj is None:
        return []
    if obj.type == "MESH":
        return [obj]
    if obj.type == "ARMATURE":
        return [o for o in bpy.context.scene.objects
                if o.type == "MESH" and o.find_armature() == obj and o.visible_get()]
    return []


def material_names(obj, faces):
    """Material and image names used by the given faces, most used first."""
    if not obj.material_slots or not len(faces):
        return [obj.name]
    index = np.zeros(len(obj.data.polygons), np.int32)
    obj.data.polygons.foreach_get("material_index", index)
    counts = np.bincount(index[faces], minlength=len(obj.material_slots))
    names = []
    for i in np.argsort(-counts):
        material = obj.material_slots[i].material if counts[i] and i < len(obj.material_slots) else None
        if material is None:
            continue
        names.append(material.name)
        if material.node_tree:
            names += [n.image.name for n in material.node_tree.nodes
                      if n.type == "TEX_IMAGE" and n.image]
    return names + [obj.name]


def detect_garments(obj):
    """Return [(object, candidate)] for a mesh or an armature, best first."""
    extract = pipeline.load("extract")
    found = [(mesh, c) for mesh in character_meshes(obj) for c in extract.detect(mesh)]
    return sorted(found, key=lambda pair: -pair[1].score)


def guess_material(found):
    names = [n for mesh, c in found[:1] for n in material_names(mesh, np.asarray(c.faces, int))]
    materials = pipeline.load("materials")
    key = materials.guess(names)
    return key if key in materials.PRESETS else "default"


class HYBRIDCLOTH_OT_detect(bpy.types.Operator):
    bl_idname = "hybrid_cloth.detect"
    bl_label = "Detect Clothing"
    bl_description = "Find skirts, coats and similar cloth on the selected character"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if RUN is not None:
            return False
        if context.object is None or context.object.type not in {"MESH", "ARMATURE"}:
            cls.poll_message_set("Select a character mesh or its armature")
            return False
        return True

    def execute(self, context):
        settings = context.scene.hybrid_cloth
        settings.garments.clear()
        found = detect_garments(context.object)
        for i, (mesh, candidate) in enumerate(found):
            item = settings.garments.add()
            item.object, item.kind, item.score = mesh, candidate.kind, candidate.score
            item.name = "%s: %s" % (mesh.name, candidate.kind)
            item.reason = str(candidate.reason)
            item.count = len(candidate.faces)
            item.vertex_total = len(mesh.data.vertices)
            item.faces = props.pack_faces(candidate.faces)
            item.use = i == 0
        settings.garment_index = 0
        if not found:
            self.report({"WARNING"}, "No clothing found. Select its faces in Edit Mode, "
                                     "then press Use Selected Faces under Advanced")
            return {"CANCELLED"}
        settings.material = guess_material(found)
        return {"FINISHED"}


class HYBRIDCLOTH_OT_use_selection(bpy.types.Operator):
    bl_idname = "hybrid_cloth.use_selection"
    bl_label = "Use Selected Faces"
    bl_description = ("Add the faces selected in Edit Mode as a garment. "
                      "With none selected, the whole mesh is used")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return RUN is None and context.object is not None and context.object.type == "MESH"

    def execute(self, context):
        obj = context.object
        if obj.mode == "EDIT":
            obj.update_from_editmode()
        selected = np.zeros(len(obj.data.polygons), bool)
        obj.data.polygons.foreach_get("select", selected)
        faces = np.nonzero(selected)[0]
        if not len(faces) or obj.mode != "EDIT":
            faces = np.arange(len(selected))
        settings = context.scene.hybrid_cloth
        for other in settings.garments:
            other.use = False
        item = settings.garments.add()
        item.object, item.kind, item.score = obj, "generic", 1.0
        item.name = "%s: %s" % (obj.name, "selection")
        item.reason, item.count = "Chosen by hand", len(faces)
        item.vertex_total = len(obj.data.vertices)
        item.faces = props.pack_faces(faces)
        settings.garment_index = len(settings.garments) - 1
        return {"FINISHED"}


def collect_work(settings):
    """Group ticked garments by object: [(object, face indices)]."""
    work = {}
    for item in settings.garments:
        if not item.use:
            continue
        if item.object is None or len(item.object.data.vertices) != item.vertex_total:
            raise pipeline.PipelineError("The mesh changed after detection. Run Detect again")
        work.setdefault(item.object, []).append(props.unpack_faces(item.faces))
    return [(obj, np.unique(np.concatenate(faces))) for obj, faces in work.items()]


def make_settings(context, cloth_object):
    ui, prefs = context.scene.hybrid_cloth, props.preferences(context)
    quality, max_faces = props.QUALITY[ui.quality]
    whole = ui.use_scene_range
    bodies = []
    if ui.body:
        found = pipeline.load("extract").find_body(cloth_object)
        bodies = found + [ui.body] * (ui.body not in found)
    return pipeline.Settings(
        frame_start=context.scene.frame_start if whole else ui.frame_start,
        frame_end=context.scene.frame_end if whole else ui.frame_end,
        material=ui.material, layering=ui.layering, solidify=ui.solidify, backend=ui.backend,
        priority=ui.priority, quality=quality, max_faces=max_faces,
        solver_dir=bpy.path.abspath(prefs.solver_dir) if prefs else "",
        solver_backend=prefs.solver_backend if prefs else "auto",
        pin_group=ui.pin_group, body_objects=bodies)


def _run_all(context, work, reports):
    """Chain one pipeline per object, scaling the progress."""
    for i, (obj, faces) in enumerate(work):
        generator = pipeline.steps(obj, faces, make_settings(context, obj))
        try:
            while True:
                try:
                    fraction, message = next(generator)
                except StopIteration as stop:
                    reports.append(stop.value)
                    break
                yield (i + fraction) / len(work), message
        finally:
            generator.close()


class HYBRIDCLOTH_OT_run(bpy.types.Operator):
    bl_idname = "hybrid_cloth.run"
    bl_label = "Start"
    bl_description = "Simulate the ticked clothing and put the result on the character"

    _timer = None

    @classmethod
    def poll(cls, context):
        if RUN is not None:
            return False
        if not any(item.use for item in context.scene.hybrid_cloth.garments):
            cls.poll_message_set("Detect the clothing first and tick at least one garment")
            return False
        return True

    def _begin(self, context):
        global RUN, _generator
        settings = context.scene.hybrid_cloth
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        work = collect_work(settings)
        settings.report = ""
        self._reports, self._scene = [], context.scene
        _generator, RUN = _run_all(context, work, self._reports), RunState()

    def _finish(self, context):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            context.window_manager.progress_end()
            self._timer = None
        stop_running()
        _redraw()

    def _step(self):
        """Advance the generator once. Returns None to continue, or an operator result."""
        try:
            RUN.fraction, RUN.message = next(_generator)
            return None
        except StopIteration:
            pass
        except pipeline.PipelineError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        except Exception as error:
            traceback.print_exc()
            self.report({"ERROR"}, "Hybrid Cloth failed: %s" % error)
            return {"CANCELLED"}
        self._scene.hybrid_cloth.report = "[%s]" % ",".join(r.to_json() for r in self._reports)
        if not any(r.needed for r in self._reports):
            self.report({"INFO"}, "The original motion has no clipping to fix")
        elif all(r.applied or not r.needed for r in self._reports):
            self.report({"INFO"}, "Hybrid Cloth finished")
        else:
            self.report({"WARNING"}, "The result did not pass the quality check and was not applied")
        return {"FINISHED"}

    def execute(self, context):
        """Blocking run, for scripts and background mode."""
        try:
            self._begin(context)
        except pipeline.PipelineError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        try:
            while True:
                outcome = self._step()
                if outcome:
                    return outcome
        finally:
            self._finish(context)

    def invoke(self, context, _event):
        try:
            self._begin(context)
        except pipeline.PipelineError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        manager = context.window_manager
        self._timer = manager.event_timer_add(0.1, window=context.window)
        manager.progress_begin(0, 100)
        manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if RUN is None:                 # the add-on was disabled or another file was loaded
            self._finish(context)
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if RUN.cancel:
            self._finish(context)
            self.report({"INFO"}, "Hybrid Cloth cancelled")
            return {"CANCELLED"}
        outcome = self._step()
        if outcome:
            self._finish(context)
            return outcome
        context.window_manager.progress_update(int(RUN.fraction * 100))
        _redraw()
        return {"PASS_THROUGH"}

    def cancel(self, context):
        self._finish(context)


class HYBRIDCLOTH_OT_cancel(bpy.types.Operator):
    bl_idname = "hybrid_cloth.cancel"
    bl_label = "Cancel"
    bl_description = "Stop the running simulation"

    @classmethod
    def poll(cls, _context):
        return RUN is not None

    def execute(self, _context):
        RUN.cancel, RUN.message = True, "Stopping"
        return {"FINISHED"}


class HYBRIDCLOTH_OT_remove(bpy.types.Operator):
    bl_idname = "hybrid_cloth.remove"
    bl_label = "Remove Result"
    bl_description = "Take the simulated cloth off and return to the original motion"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return RUN is None and bool(context.scene.hybrid_cloth.report or context.object)

    def execute(self, context):
        settings = context.scene.hybrid_cloth
        names = {r["object"] for r in json.loads(settings.report or "[]")}
        objects = {bpy.data.objects.get(n) for n in names} | set(character_meshes(context.object))
        for obj in objects - {None}:
            pipeline.load("apply_pc2").remove(obj)
        settings.report = ""
        return {"FINISHED"}


class HYBRIDCLOTH_OT_apply_anyway(bpy.types.Operator):
    bl_idname = "hybrid_cloth.apply_anyway"
    bl_label = "Apply Anyway"
    bl_description = "Use the result although it did not pass the quality check"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return RUN is None and bool(context.scene.hybrid_cloth.report)

    def execute(self, context):
        settings = context.scene.hybrid_cloth
        reports = json.loads(settings.report)
        for report in reports:
            obj = bpy.data.objects.get(report["object"])
            if report["applied"] or not report["needed"] or obj is None:
                continue
            try:
                pipeline.apply_saved(obj, report["folder"])
            except (pipeline.PipelineError, OSError, ValueError, KeyError) as error:
                self.report({"ERROR"}, "Could not apply the saved result: %s" % error)
                return {"CANCELLED"}
            report["applied"] = True
        settings.report = json.dumps(reports, ensure_ascii=False)
        return {"FINISHED"}


class HYBRIDCLOTH_OT_test_solver(bpy.types.Operator):
    bl_idname = "hybrid_cloth.test_solver"
    bl_label = "Test Solver"
    bl_description = "Check that the solver folder works and which devices it can use"

    def execute(self, context):
        prefs = props.preferences(context)
        if prefs is None:
            return {"CANCELLED"}
        if not prefs.solver_dir:
            prefs.test_ok, prefs.test_message = False, "Choose the solver folder first"
            return {"CANCELLED"}
        try:
            info = pipeline.load("zozo_backend").probe(bpy.path.abspath(prefs.solver_dir))
        except Exception as error:
            info = {"ok": False, "backends": [], "message": str(error)}
        prefs.test_ok = bool(info["ok"])
        devices = ", ".join(info["backends"])
        prefs.test_message = ("OK: " + devices + "\n" if prefs.test_ok else "") + str(info["message"])
        _redraw()
        return {"FINISHED"}


CLASSES = (HYBRIDCLOTH_OT_detect, HYBRIDCLOTH_OT_use_selection, HYBRIDCLOTH_OT_run,
           HYBRIDCLOTH_OT_cancel, HYBRIDCLOTH_OT_remove, HYBRIDCLOTH_OT_apply_anyway,
           HYBRIDCLOTH_OT_test_solver)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
