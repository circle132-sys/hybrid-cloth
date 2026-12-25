# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure how the material presets drape in Blender Cloth and in ZOZO's Contact Solver.

Three small tests are run for every variant (about 1000 triangles each):

* ``cantilever``  a strip clamped along one edge sags under gravity -> bending stiffness
* ``drape``       a round sheet falls over a ball -> the look of the folds
* ``swing``       a hanging sheet is moved sideways and stopped -> damping

With the environment variable HC_TEST=layers a fourth test runs instead: a smaller sheet
on top of a larger one over the ball, at every ``layering`` of the stackable presets.
HC_THIN=1 repeats it without the fabric thickness between the layers.

Usage::

    blender -b --factory-startup -P calibrate_materials.py -- blender OUT.npz [VARIANTS.json]
    SOLVER_PYTHON calibrate_materials.py zozo OUT.npz SOLVER_DIR [cuda|cpu] [VARIANTS.json]
    PYTHON calibrate_materials.py report BLENDER.npz ZOZO.npz [PICTURE.png]

Without VARIANTS.json the shipped presets are measured. VARIANTS.json is a dict
``{name: {parameter: value}}`` and is how the sweeps behind the presets were made.
The solver's Python may only write inside its own folder, so in ``zozo`` mode OUT.npz
has to be a path below SOLVER_DIR/out.
"""

import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np

FPS = 30
FRAMES = 90
STEPS_PER_SECOND = 60
# Blender Cloth ignores the scene frame rate: with time_scale 1 a free fall advances
# about 1/31.6 s per frame at 24, 30 and 60 fps alike. Undo that so both sides use real time.
BLENDER_NATIVE_FPS = 1000**0.5
FINE = int(os.environ.get("HC_FINE", "1"))  # 2 halves the triangle size
EDGE = 0.025 / FINE
SPACING = 2.0
BALL_RADIUS = 0.12
DISC_RADIUS = 0.325
BALL_GAP = 0.008
LAYERS = os.environ.get("HC_TEST") == "layers"
TESTS = ("layers",) if LAYERS else ("cantilever", "drape", "swing")
LAYER_START = 0.010
LAYER_MATERIALS = ("cotton", "denim", "leather", "wool_coat", "silk", "chiffon")
HERE = os.path.dirname(os.path.abspath(__file__))


def grid(nx, ny):
    """Return a flat triangle grid with alternating diagonals, in units of cells."""
    x, y = np.meshgrid(np.arange(nx + 1.0), np.arange(ny + 1.0), indexing="ij")
    verts = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    faces = []
    for i in range(nx):
        for j in range(ny):
            a = i * (ny + 1) + j
            b, c, d = a + ny + 1, a + ny + 2, a + 1
            faces += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    return verts, np.array(faces, dtype=np.int64)


def disc(radius, rings):
    """Return a round sheet with evenly sized triangles (6 * ring vertices per ring)."""
    verts, start = [(0.0, 0.0, 0.0)], [0]
    faces = []
    for ring in range(1, rings + 1):
        start.append(len(verts))
        for j in range(6 * ring):
            p = 2 * np.pi * j / (6 * ring)
            verts.append((np.cos(p) * radius * ring / rings, np.sin(p) * radius * ring / rings, 0.0))
        inner, outer = max(6 * (ring - 1), 1), 6 * ring
        for side in range(6):
            for j in range(ring):
                a = start[ring] + side * ring + j
                b = start[ring] + (side * ring + j + 1) % outer
                c = start[ring - 1] + (side * (ring - 1) + j) % inner
                faces.append((a, b, c))
                if j < ring - 1:
                    faces.append((c, b, start[ring - 1] + (side * (ring - 1) + j + 1) % inner))
    return np.array(verts), np.array(faces, dtype=np.int64)


def ball(radius, rings=24, segments=48):
    """Return a closed triangle sphere centred on the origin."""
    verts = [(0.0, 0.0, radius)]
    for i in range(1, rings):
        t = np.pi * i / rings
        for j in range(segments):
            p = 2 * np.pi * j / segments
            verts.append((np.sin(t) * np.cos(p) * radius, np.sin(t) * np.sin(p) * radius, np.cos(t) * radius))
    verts.append((0.0, 0.0, -radius))
    last = len(verts) - 1
    faces = []
    for j in range(segments):
        k = (j + 1) % segments
        faces.append((0, 1 + j, 1 + k))
        for i in range(rings - 2):
            a, b = 1 + i * segments + j, 1 + i * segments + k
            faces += [(a, a + segments, b + segments), (a, b + segments, b)]
        base = 1 + (rings - 2) * segments
        faces.append((base + j, last, base + k))
    return np.array(verts), np.array(faces, dtype=np.int64)


def sheet(test):
    """Return (verts, faces, pinned vertex indices) of one test cloth."""
    if test == "cantilever":
        verts, faces = grid(14 * FINE, 6 * FINE)
        verts[:, 0] -= 2 * FINE
        verts *= EDGE
        pinned = np.nonzero(verts[:, 0] < 1e-6)[0]
    elif test == "drape":
        verts, faces = disc(DISC_RADIUS, 13 * FINE)
        pinned = np.array([0])
    elif test == "layers":
        verts, faces = disc(DISC_RADIUS, 13 * FINE)
        upper, more = disc(DISC_RADIUS * 10 / 13, 10 * FINE)
        pinned = np.array([0, len(verts)])
        faces = np.concatenate([faces, more + len(verts)])
        verts = np.concatenate([verts, upper + (0, 0, LAYER_START)])
    else:
        verts, faces = grid(16 * FINE, 20 * FINE)
        verts = verts[:, [0, 2, 1]] * EDGE
        verts[:, 0] -= 0.2
        verts[:, 2] -= 0.5
        pinned = np.nonzero(verts[:, 2] > -1e-6)[0]
    return verts, faces, pinned


def swing_offset(frame):
    """Sideways position of the clamp in the swing test (metres)."""
    u = np.clip((frame - 5) / 10.0, 0, 1)
    return 0.25 * u * u * (3 - 2 * u)


def shipped(side):
    """Load the presets without importing the add-on package (it needs bpy)."""
    path = os.path.join(HERE, "..", "hybrid_cloth", "materials.py")
    spec = importlib.util.spec_from_file_location("hc_materials", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not LAYERS:
        return {key: getattr(m, side) for key, m in module.PRESETS.items()}
    table = {}
    for key in LAYER_MATERIALS:
        for layering in module.LAYERINGS:
            material = module.resolve(key, layering)
            gap = 5e-4 if os.environ.get("HC_THIN") else material.thickness
            values = dict(getattr(material, side))
            if side == "zozo":
                values["contact-gap"] = gap
            else:
                values["SELF_DISTANCE"] = gap
            table[f"{key}/{layering}"] = values
    return table


def variants(args, side):
    if args:
        with open(args[0], encoding="utf-8") as handle:
            return json.load(handle)
    return shipped(side)


def save(path, names, result, seconds):
    data = {f"{t}/{n}": np.asarray(result[t, n], np.float32) for t in TESTS for n in names}
    np.savez_compressed(path, names=np.array(names), seconds=seconds, **data)


def run_blender(out, table, frames=FRAMES, quality=8):
    import bpy

    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 1, frames + 1
    objects = {}
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj)

    def add(name, verts, faces, location):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts.tolist(), [], faces.tolist())
        obj = bpy.data.objects.new(name, mesh)
        obj.location = location
        scene.collection.objects.link(obj)
        return obj

    for k, (name, values) in enumerate(table.items()):
        for t, test in enumerate(TESTS):
            verts, faces, pinned = sheet(test)
            obj = add(f"{test}_{name}", verts, faces, (k * SPACING, t * SPACING, 0))
            obj.vertex_groups.new(name="pin").add(pinned.tolist(), 1.0, "REPLACE")
            if test in ("drape", "layers"):
                body = add(f"ball_{name}", *ball(BALL_RADIUS), (k * SPACING, t * SPACING, -BALL_RADIUS - BALL_GAP))
                body.modifiers.new("Collision", "COLLISION")
                body.collision.thickness_outer = 0.005
                body.collision.cloth_friction = 5.0
            if test == "swing":
                obj.shape_key_add(name="Basis")
                key = obj.shape_key_add(name="move")
                for v in key.data:
                    v.co.y += 0.25
                for f in range(frames + 1):
                    key.value = swing_offset(f) / 0.25
                    key.keyframe_insert("value", frame=f + 1)
            modifier = obj.modifiers.new("Cloth", "CLOTH")
            settings = modifier.settings
            settings.vertex_group_mass = "pin"
            settings.quality = quality
            settings.time_scale = BLENDER_NATIVE_FPS / FPS
            values = dict(values)
            self_distance = values.pop("SELF_DISTANCE", 0.002)
            for attribute, value in values.items():
                setattr(settings, attribute, value)
            modifier.collision_settings.use_collision = test != "swing" and test != "cantilever"
            modifier.collision_settings.distance_min = 0.003
            modifier.collision_settings.use_self_collision = test in ("drape", "layers")
            modifier.collision_settings.self_distance_min = self_distance
            modifier.point_cache.frame_start = 1
            modifier.point_cache.frame_end = frames + 1
            objects[test, name] = obj
    result = {key: [] for key in objects}
    start = time.time()
    for f in range(1, frames + 2):
        scene.frame_set(f)
        graph = bpy.context.evaluated_depsgraph_get()
        for key, obj in objects.items():
            mesh = obj.evaluated_get(graph).data
            co = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", co)
            result[key].append(co.reshape(-1, 3))
    save(out, list(table), result, time.time() - start)


def run_zozo(out, solver_dir, backend, table, frames=FRAMES):
    sys.path.insert(0, solver_dir)
    from frontend import App
    import frontend
    import psutil

    # Only look at our own children, so other solver runs are left alone.
    frontend.Utils.busy = staticmethod(
        lambda: any("ppf-contact" in c.name() for c in psutil.Process().children(recursive=True))
    )
    App.set_backend(backend)
    name = f"hc_mat_{os.getpid()}"
    app = App.create(name)
    for test in TESTS:
        verts, faces, _ = sheet(test)
        app.asset.add.tri(test, verts, faces.astype(np.uint32))
    verts, faces = ball(BALL_RADIUS)
    app.asset.add.tri("ball", verts, faces.astype(np.uint32))
    scene = app.scene.create()
    for k, (label, values) in enumerate(table.items()):
        for t, test in enumerate(TESTS):
            obj = scene.add(test, f"{test}_{label}").at(k * SPACING, t * SPACING, 0)
            for key, value in values.items():
                obj.param.set(key, value)
            pin = obj.pin(sheet(test)[2].tolist())
            if test == "swing":
                for f in range(5, 15):
                    step = float(swing_offset(f + 1) - swing_offset(f))
                    pin.move_by([0, step, 0], f / FPS, (f + 1) / FPS)
            if test in ("drape", "layers"):
                body = scene.add("ball", f"ball_{label}")
                body.at(k * SPACING, t * SPACING, -BALL_RADIUS - BALL_GAP).pin()
                body.param.set("contact-gap", 5e-3).set("friction", values.get("friction", 0.2))
    built = scene.build(quiet=True)
    session = app.session.create(built)
    session.param.set("dt", 1 / STEPS_PER_SECOND).set("frames", frames).set("fps", FPS)
    session.param.set("gravity", [0, 0, -9.8])
    session = session.build()
    folder = session.info.path
    start = time.time()
    try:
        session.start(blocking=True)
        files = [os.path.join(folder, "output", f"vert_{i}.bin") for i in range(frames + 1)]
        done = [f for f in files if os.path.exists(f)]
        if len(done) != len(files):
            raise RuntimeError(f"solver stopped after {len(done)} of {len(files)} frames")
        every = np.array([np.fromfile(f, np.float32).reshape(-1, 3) for f in files])
        result = {}
        for k, label in enumerate(table):
            for t, test in enumerate(TESTS):
                index = np.asarray(built._map_by_name[f"{test}_{label}"])
                result[test, label] = every[:, index] - np.array([k * SPACING, t * SPACING, 0], np.float32)
        save(out, list(table), result, time.time() - start)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        while os.path.basename(folder) and os.path.basename(folder) != name:
            folder = os.path.dirname(folder)
        if os.path.basename(folder) == name:
            shutil.rmtree(folder, ignore_errors=True)


def measure(data, name):
    """Return the numbers that describe one variant."""
    row = {}
    if LAYERS:
        return measure_layers(data[f"layers/{name}"][-1])
    verts, _, _ = sheet("cantilever")
    end = data[f"cantilever/{name}"][-30:].mean(0)
    tip = verts[:, 0] > verts[:, 0].max() - 1e-6
    row["sag"] = float(-end[tip, 2].mean() / 0.30)
    row["reach"] = float(end[tip, 0].mean() / 0.30)

    verts, faces, _ = sheet("drape")
    end = data[f"drape/{name}"][-10:].mean(0)
    rim = np.linalg.norm(verts[:, :2], axis=1) > DISC_RADIUS - 1e-6
    row["rim_drop"] = float(-end[rim, 2].mean())
    row["rim_wave"] = float(end[rim, 2].std())
    row["shadow"] = float(shadow(end, faces) / (np.pi * DISC_RADIUS**2))

    verts, faces, _ = sheet("swing")
    move = data[f"swing/{name}"]
    hem = verts[:, 2] < verts[:, 2].min() + 1e-6
    path = move[:, hem, 1].mean(1) - np.array([swing_offset(f) for f in range(len(move))])
    row["swing_lag"] = float(np.abs(path[:20]).max())
    late = np.abs(path - path[-15:].mean())
    row["overshoot"] = float(np.abs(path[20:]).max())
    row["tail"] = float(late[45:].max())
    over = np.nonzero(late > 0.02)[0]
    row["settle"] = float((over[-1] + 1 - 15) / FPS) if len(over) else 0.0
    upper = np.nonzero(np.abs(verts[:, 2] + EDGE) < 1e-6)[0]
    clamp = np.nonzero(verts[:, 2] > -1e-6)[0]
    length = np.linalg.norm(move[-30:, upper] - move[-30:, clamp], axis=2).mean()
    row["stretch"] = float(length / EDGE - 1)
    return row


def measure_layers(end):
    """Numbers for the two sheet test: gap between the sheets, spread, crossings."""
    count = len(disc(DISC_RADIUS, 13 * FINE)[0])
    faces = sheet("layers")[1]
    low, high = faces[faces[:, 0] < count], faces[faces[:, 0] >= count]
    weights = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]) / 4
    points = np.einsum("wk,fkc->fwc", weights, end[low]).reshape(-1, 3)
    upper = end[count:]
    gap = np.array([np.linalg.norm(points - p, axis=1).min() for p in upper])
    crossings = count_crossings(end, high, low) + count_crossings(end, low, high)
    rim = np.linalg.norm(sheet("layers")[0][:, :2], axis=1)
    lower_rim = np.nonzero((rim > DISC_RADIUS - 1e-6))[0]
    return {
        "gap_mm": float(gap[1:].mean() * 1000),
        "crossings": float(crossings),
        "rim_drop": float(-end[lower_rim, 2].mean()),
        "rim_wave": float(end[lower_rim, 2].std()),
        "shadow": float(shadow(end, low) / (np.pi * DISC_RADIUS**2)),
        "top_shadow": float(shadow(end, high) / (np.pi * (DISC_RADIUS * 10 / 13) ** 2)),
    }


def count_crossings(verts, faces, others):
    """How many edges of ``faces`` pass through a triangle of ``others``."""
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    a, b, c = (verts[others[:, i]] for i in range(3))
    u, v = b - a, c - a
    total = 0
    for p, q in verts[edges]:
        d = q - p
        h = np.cross(d, v)
        det = np.einsum("ij,ij->i", u, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = p - a
            x = np.einsum("ij,ij->i", s, h) / det
            k = np.cross(s, u)
            y = k @ d / det
            t = np.einsum("ij,ij->i", v, k) / det
            total += int(((x >= 0) & (y >= 0) & (x + y <= 1) & (t >= 0) & (t <= 1)).any())
    return total


def shadow(verts, faces, cells=240):
    """Area covered when looking straight down, by sampling points on the faces."""
    size = 1.0 / cells
    n = 8
    points = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            a, b = i / n, j / n
            points.append(verts[faces[:, 0], :2] * (1 - a - b) + verts[faces[:, 1], :2] * a + verts[faces[:, 2], :2] * b)
    cell = np.floor(np.concatenate(points) / size).astype(int)
    return len(np.unique(cell, axis=0)) * size * size


COLUMNS = ("sag", "reach", "rim_drop", "rim_wave", "shadow", "swing_lag", "overshoot", "tail", "settle", "stretch")
if LAYERS:
    COLUMNS = ("gap_mm", "crossings", "rim_drop", "rim_wave", "shadow", "top_shadow")


def table_of(path):
    data = np.load(path)
    names = [str(n) for n in data["names"]]
    return data, {n: measure(data, n) for n in names}


def print_table(title, rows):
    print(title)
    print(f"{'':14s}" + "".join(f"{c:>12s}" for c in COLUMNS))
    for name, row in rows.items():
        print(f"{name:14s}" + "".join(f"{row[c]:12.3f}" for c in COLUMNS))


def picture(path, sources):
    """Shaded side view of the drape test plus the cantilever outline, one column per material."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    names = [str(n) for n in sources[0][1]["names"]]
    figure = plt.figure(figsize=(2.6 * len(names), 2.7 * len(sources) + 3.2))
    rows = len(sources) + 1
    faces = sheet("drape")[1]
    light = np.array([0.4, -0.7, 0.6]) / np.linalg.norm([0.4, -0.7, 0.6])
    for r, (title, data) in enumerate(sources):
        for c, name in enumerate(names):
            axis = figure.add_subplot(rows, len(names), r * len(names) + c + 1, projection="3d")
            tri = data[f"drape/{name}"][-1][faces]
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
            shade = 0.25 + 0.7 * np.abs(normal @ light)
            colour = np.outer(shade, [0.55, 0.72, 0.95]).clip(0, 1)
            axis.add_collection3d(Poly3DCollection(tri, facecolors=colour, edgecolors=colour, linewidth=0.3))
            axis.set(xlim=(-0.2, 0.2), ylim=(-0.2, 0.2), zlim=(-0.33, 0.07))
            axis.view_init(15, -65)
            axis.set_axis_off()
            axis.set_title(f"{name}\n{title}", fontsize=10)
    for c, name in enumerate(names):
        axis = figure.add_subplot(rows, len(names), (rows - 1) * len(names) + c + 1)
        verts = sheet("cantilever")[0]
        middle = np.abs(verts[:, 1] - 0.075) < 1e-6
        for (title, data), style in zip(sources, ("-", "--")):
            line = data[f"cantilever/{name}"][-30:].mean(0)[middle]
            axis.plot(line[:, 0], line[:, 2], style, label=title)
        axis.set(xlim=(-0.06, 0.32), ylim=(-0.36, 0.04), aspect="equal")
        axis.set_title("strip, side view", fontsize=8)
        axis.tick_params(labelsize=6)
        if not c:
            axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=80)


def picture_layers(path, sources):
    """Both sheets in two colours; rows are solver and fabric group, columns are layerings."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    names = [str(n) for n in sources[0][1]["names"]]
    count = len(disc(DISC_RADIUS, 13 * FINE)[0])
    faces = sheet("layers")[1]
    tint = np.where(faces[:, :1] < count, [[0.95, 0.62, 0.45]], [[0.5, 0.7, 0.95]])
    light = np.array([0.4, -0.7, 0.6]) / np.linalg.norm([0.4, -0.7, 0.6])
    columns = 6
    rows = len(names) // columns * len(sources)
    figure = plt.figure(figsize=(3 * columns, 2.4 * rows))
    for k, name in enumerate(names):
        for s, (title, data) in enumerate(sources):
            place = (k // columns * len(sources) + s) * columns + k % columns + 1
            axis = figure.add_subplot(rows, columns, place, projection="3d")
            tri = data[f"layers/{name}"][-1][faces]
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
            colour = (tint * (0.25 + 0.75 * np.abs(normal @ light))[:, None]).clip(0, 1)
            axis.add_collection3d(Poly3DCollection(tri, facecolors=colour, edgecolors=colour, linewidth=0.3))
            axis.set(xlim=(-0.17, 0.17), ylim=(-0.17, 0.17), zlim=(-0.28, 0.06))
            axis.view_init(8, -65)
            axis.set_axis_off()
            axis.set_title(f"{name}  {title}", fontsize=10, y=0.92)
    figure.subplots_adjust(0, 0, 1, 0.98, 0, 0)
    figure.savefig(path, dpi=80)


def main(args):
    mode = args[0]
    if mode == "blender":
        run_blender(args[1], variants(args[2:], "blender"))
        print_table("Blender Cloth", table_of(args[1])[1])
    elif mode == "zozo":
        backend = args[3] if len(args) > 3 else "cuda"
        run_zozo(args[1], args[2], backend, variants(args[4:], "zozo"))
        print_table("ZOZO", table_of(args[1])[1])
    else:
        blender, rows_b = table_of(args[1])
        zozo, rows_z = table_of(args[2])
        print_table("Blender Cloth", rows_b)
        print_table("ZOZO", rows_z)
        if len(args) > 3:
            (picture_layers if LAYERS else picture)(args[3], [("Blender", blender), ("ZOZO", zozo)])


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
