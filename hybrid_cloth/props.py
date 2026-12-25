# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene settings and add-on preferences."""

import base64
import importlib
import zlib

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, PointerProperty, StringProperty)

from .i18n import CONTEXT

QUALITY = {"DRAFT": (5, 2000), "NORMAL": (8, 4000), "HIGH": (12, 8000)}

_material_items = []    # Blender needs a live reference to callback items


def pack_faces(faces):
    raw = np.asarray(faces, dtype=np.int32).tobytes()
    return base64.b85encode(zlib.compress(raw)).decode("ascii")


def unpack_faces(text):
    return np.frombuffer(zlib.decompress(base64.b85decode(text)), dtype=np.int32).copy()


def material_items(_self, _context):
    presets = importlib.import_module(".materials", __package__).PRESETS
    keys = sorted(presets, key=lambda k: k != "default")
    _material_items[:] = [(k, presets[k].label, "", i) for i, k in enumerate(keys)]
    return _material_items


def _is_mesh(_self, obj):
    return obj.type == "MESH"


class HC_Garment(bpy.types.PropertyGroup):
    """One piece of clothing found by Detect."""

    use: BoolProperty(name="Simulate", description="Simulate this garment", default=True)
    object: PointerProperty(type=bpy.types.Object)
    kind: StringProperty()
    score: FloatProperty()
    reason: StringProperty()
    count: IntProperty()
    vertex_total: IntProperty()
    faces: StringProperty()


class HC_Settings(bpy.types.PropertyGroup):
    garments: CollectionProperty(type=HC_Garment)
    garment_index: IntProperty()
    material: EnumProperty(
        name="Fabric", description="Fabric preset; Detect fills in a guess", items=material_items,
        translation_context=CONTEXT)
    layering: EnumProperty(
        name="Layering", default="standard", translation_context=CONTEXT,
        description="How much body folds and stacked layers have",
        items=[("soft", "Soft", "Thinner and limper, folds lie flat"),
               ("standard", "Standard", "The fabric as it is"),
               ("layered", "Thick Layers", "Thicker and firmer, folds stay apart. Slower")])
    solidify: BoolProperty(
        name="Real Thickness", default=False,
        description="Add a Solidify modifier to the garment, using the fabric's thickness")
    backend: EnumProperty(
        name="Solver", default="auto",
        items=[("auto", "Automatic", "Blender Cloth and ZOZO, whichever does better in each range"),
               ("blender", "Blender Cloth only", "Needs no extra download"),
               ("zozo", "ZOZO only", "Simulate every problem range with ZOZO's Contact Solver")])
    priority: EnumProperty(
        name="Priority", default="quality", description="How Automatic uses the two solvers",
        items=[("quality", "Quality First", "Solve problem ranges with both and keep the better one"),
               ("fast", "Fast", "Use the second solver only where the first one falls short")])
    use_scene_range: BoolProperty(
        name="Whole Scene Range", description="Use the scene's start and end frames", default=True)
    frame_start: IntProperty(name="Start", default=1)
    frame_end: IntProperty(name="End", default=250)
    quality: EnumProperty(
        name="Quality", default="NORMAL",
        items=[("DRAFT", "Draft", "Fast preview"),
               ("NORMAL", "Normal", "Good for most characters"),
               ("HIGH", "High", "More steps and a denser cloth mesh, slower")])
    body: PointerProperty(
        name="Body", type=bpy.types.Object, poll=_is_mesh,
        description="Extra collision mesh. Leave empty to use every mesh on the same armature")
    pin_group: StringProperty(
        name="Pin Group", description="Optional vertex group that keeps following the original motion")
    report: StringProperty()            # JSON list of pipeline.Report


class HC_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    solver_dir: StringProperty(
        name="ZOZO Solver Folder", subtype="DIR_PATH",
        description="Folder of an unpacked ZOZO's Contact Solver release. Optional")
    solver_backend: EnumProperty(
        name="ZOZO Device", default="auto",
        items=[("auto", "Automatic", "Best device the solver reports"),
               ("cuda", "NVIDIA (CUDA)", ""), ("rocm", "AMD (ROCm)", ""),
               ("metal", "Apple (Metal)", ""), ("cpu", "CPU", "Slow")])
    test_message: StringProperty(options={"SKIP_SAVE"})
    test_ok: BoolProperty(options={"SKIP_SAVE"})

    def draw(self, _context):
        draw_solver_settings(self.layout, self)


def draw_solver_settings(layout, prefs):
    column = layout.column()
    column.prop(prefs, "solver_dir")
    column.prop(prefs, "solver_backend")
    column.operator("hybrid_cloth.test_solver", icon="CHECKMARK")
    if prefs.test_message:
        for i, line in enumerate(prefs.test_message.splitlines()[:4]):
            icon = ("CHECKMARK" if prefs.test_ok else "ERROR") if i == 0 else "BLANK1"
            column.label(text=line, icon=icon)
    elif not prefs.solver_dir:
        column.label(text="Optional: works without it, using Blender Cloth", icon="INFO")


def preferences(context):
    addon = context.preferences.addons.get(__package__)
    return addon.preferences if addon else None


CLASSES = (HC_Garment, HC_Settings, HC_Preferences)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.hybrid_cloth = PointerProperty(type=HC_Settings)


def unregister():
    del bpy.types.Scene.hybrid_cloth
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
