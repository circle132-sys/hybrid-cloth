# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar panel in the 3D View."""

import json

import bpy
from bpy.app.translations import pgettext_iface as _

from . import i18n, ops, pipeline, props


class HYBRIDCLOTH_UL_garments(bpy.types.UIList):
    def draw_item(self, _context, layout, _data, item, _icon, _active, _property, _index):
        row = layout.row(align=True)
        row.prop(item, "use", text="")
        name = item.object.name if item.object else item.name
        row.label(text="%s: %s" % (name, _(item.kind)), translate=False)
        row.label(text=_("%d faces") % item.count, translate=False)


class _Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Hybrid Cloth"


def _wrap(layout, text, width, icon="NONE"):
    """Draw text over several labels; Blender labels do not wrap by themselves."""
    limit = max(16, int((width - 60) / 7))
    line, first = "", True
    for char in str(text) + "\n":
        wide = sum(2 if ord(c) > 0x2E80 else 1 for c in line)
        if char == "\n" or wide >= limit and (char == " " or ord(char) > 0x2E80):
            if line.strip():
                layout.label(text=line.strip(), icon=icon if first else "BLANK1", translate=False)
                first = False
            line = "" if char in " \n" else char
        else:
            line += char


class HYBRIDCLOTH_PT_main(_Panel, bpy.types.Panel):
    bl_idname = "HYBRIDCLOTH_PT_main"
    bl_label = "Hybrid Cloth (Beta)"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.hybrid_cloth
        width = context.region.width / context.preferences.system.ui_scale
        busy = ops.RUN is not None

        column = layout.column()
        column.enabled = not busy
        column.label(text="1. Select the character")
        column.operator("hybrid_cloth.detect", icon="VIEWZOOM")
        if settings.garments:
            column.template_list("HYBRIDCLOTH_UL_garments", "", settings, "garments",
                                 settings, "garment_index", rows=2, maxrows=4)
            item = settings.garments[min(settings.garment_index, len(settings.garments) - 1)]
            if item.reason:
                _wrap(column, i18n.message(item.reason), width, "INFO")

        column = layout.column()
        column.enabled = not busy and bool(settings.garments)
        column.label(text="2. Choose the fabric")
        column.prop(settings, "material", text="")
        column.row(align=True).prop(settings, "layering", expand=True)
        column.prop(settings, "solidify")

        column = layout.column()
        column.label(text="3. Start")
        if busy:
            column.progress(factor=ops.RUN.fraction, type="BAR",
                            text="%d%%  %s" % (ops.RUN.fraction * 100, _(ops.RUN.message)))
            column.operator("hybrid_cloth.cancel", icon="CANCEL")
        else:
            row = column.row()
            row.scale_y = 1.5
            row.operator("hybrid_cloth.run", icon="PLAY")

        prefs = props.preferences(context)
        if not busy and prefs and not prefs.solver_dir and settings.backend != "blender":
            text = ("ZOZO solver not set: Start will report an error" if settings.backend == "zozo"
                    else "ZOZO solver not set: Blender Cloth does all the work")
            _wrap(layout, _(text), width, "INFO")
        if settings.report and not busy:
            self._draw_reports(layout, json.loads(settings.report), width)

    @staticmethod
    def _draw_reports(layout, reports, width):
        for report in reports:
            box = layout.box()
            if not report["needed"]:
                _wrap(box, _("The original motion has no clipping to fix"), width, "CHECKMARK")
                continue
            title = _("Passed the quality check") if report["ok"] else _("Did not pass the quality check")
            box.label(text=title, icon="CHECKMARK" if report["ok"] else "ERROR", translate=False)
            box.label(text=_("Problem score: %.4g → %.4g") % (
                report["score_before"], report["score_after"]), translate=False)
            for text in report["reasons"] + report["notes"]:
                _wrap(box, i18n.message(text), width)
            column = box.column(align=True)
            for first, last, source in report["segments"][:12]:
                column.label(text="%d–%d  %s" % (first, last, _(pipeline.SOURCE_NAMES[source])),
                             translate=False)
            if len(report["segments"]) > 12:
                column.label(text="…")
            if not report["applied"] and report["needed"]:
                box.operator("hybrid_cloth.apply_anyway")
        layout.operator("hybrid_cloth.remove", icon="TRASH")


class HYBRIDCLOTH_PT_advanced(_Panel, bpy.types.Panel):
    bl_idname = "HYBRIDCLOTH_PT_advanced"
    bl_parent_id = "HYBRIDCLOTH_PT_main"
    bl_label = "Advanced"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.enabled = ops.RUN is None
        settings = context.scene.hybrid_cloth
        layout.prop(settings, "backend")
        if settings.backend == "auto":
            layout.prop(settings, "priority")
        layout.prop(settings, "quality")
        layout.prop(settings, "use_scene_range")
        if not settings.use_scene_range:
            column = layout.column(align=True)
            column.prop(settings, "frame_start")
            column.prop(settings, "frame_end")
        layout.prop(settings, "body")
        if context.object and context.object.type == "MESH":
            layout.prop_search(settings, "pin_group", context.object, "vertex_groups")
        layout.operator("hybrid_cloth.use_selection", icon="FACESEL")
        prefs = props.preferences(context)
        if prefs:
            props.draw_solver_settings(layout, prefs)


CLASSES = (HYBRIDCLOTH_UL_garments, HYBRIDCLOTH_PT_main, HYBRIDCLOTH_PT_advanced)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
