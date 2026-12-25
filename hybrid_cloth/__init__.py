# SPDX-License-Identifier: GPL-3.0-or-later
"""Hybrid Cloth: automatic cloth cleanup mixing Blender Cloth and ZOZO's Contact Solver.

Unofficial project. The solver is not included; see NOTICE.
"""


def register():
    from . import i18n, ops, props, ui
    props.register()
    ops.register()
    ui.register()
    i18n.register()


def unregister():
    from . import i18n, ops, props, ui
    ops.stop_running()
    i18n.unregister()
    ui.unregister()
    ops.unregister()
    props.unregister()
