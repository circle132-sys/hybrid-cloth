# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line entry point; the add-on does not have to be installed.

    blender -b file.blend -P hybrid_cloth/cli.py -- --object NAME [options]

Exit codes: 0 applied or nothing to fix, 1 failed, 2 wrong arguments or object, 3 the quality check
held the result back, 4 ZOZO was requested but is not usable.
"""

import argparse
import importlib.util
import json
import os
import sys
import traceback

OK, FAILED, USAGE, REJECTED, NO_SOLVER = 0, 1, 2, 3, 4


def _load_package():
    """Import the folder containing this file as a package, installed or not."""
    folder = os.path.dirname(os.path.abspath(__file__))
    name = "hybrid_cloth"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(folder, "__init__.py"), submodule_search_locations=[folder])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + ".pipeline")


def _worker(request_path):
    """Internal: solve ranges with Blender Cloth in this disposable process."""
    import numpy as np
    _load_package()
    backend = importlib.import_module("hybrid_cloth.blender_backend")
    pipeline = importlib.import_module("hybrid_cloth.pipeline")
    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)

    def progress(fraction=0.0, message="", *_extra):
        print("HC_PROGRESS %s %s" % (fraction, str(message).replace("\n", " ")), flush=True)

    answer = backend.solve(pipeline.load_npz(request["job"]), request["params"],
                           ranges=[tuple(r) for r in request["ranges"]],
                           quality=request["quality"], progress=progress)
    np.savez(request["out"], verts=answer["verts"],
             done_ranges=np.array(answer["done_ranges"], int).reshape(-1, 2),
             failed_ranges=np.array(answer["failed_ranges"], int).reshape(-1, 2),
             weak_ranges=np.array(answer.get("weak_ranges") or [], int).reshape(-1, 2))


def _parser():
    parser = argparse.ArgumentParser(prog="hybrid_cloth", description="Simulate clothing on a character")
    parser.add_argument("--object", help="character mesh or armature (default: the largest skinned mesh)")
    parser.add_argument("--start", type=int, help="first frame (default: scene start)")
    parser.add_argument("--end", type=int, help="last frame, included (default: scene end)")
    parser.add_argument("--material", default="auto", help="fabric preset key, or auto")
    parser.add_argument("--layering", choices=("soft", "standard", "layered"), default="standard",
                        help="how much body folds and stacked layers have")
    parser.add_argument("--solidify", action="store_true",
                        help="add a Solidify modifier with the fabric's thickness")
    parser.add_argument("--backend", choices=("auto", "blender", "zozo"), default="auto")
    parser.add_argument("--priority", choices=("quality", "fast"), default="quality",
                        help="auto: solve problem ranges with both solvers and keep the better "
                             "one, or use the second solver only where the first falls short")
    parser.add_argument("--solver", default="", help="folder of ZOZO's Contact Solver")
    parser.add_argument("--device", choices=("auto", "cuda", "rocm", "metal", "cpu"), default="auto")
    parser.add_argument("--quality", type=int, default=8, help="Blender Cloth steps (default: 8)")
    parser.add_argument("--max-faces", type=int, default=4000)
    parser.add_argument("--pin-group", default="")
    parser.add_argument("--all", action="store_true", help="simulate every detected garment, not only the best")
    parser.add_argument("--force", action="store_true", help="apply even if the quality check fails")
    parser.add_argument("--out", help="a .blend to save the result in, or a folder for the cache only")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    return parser


def _main_character(objects):
    """The skinned mesh with the most vertices, used when --object is left out."""
    skinned = [o for o in objects if o.type == "MESH" and o.find_armature()]
    return max(skinned, key=lambda o: len(o.data.vertices), default=None)


def main(argv):
    args = _parser().parse_args(argv)
    if args.worker:
        _worker(args.worker)
        return OK

    import bpy
    import numpy as np
    pipeline = _load_package()
    ops = importlib.import_module("hybrid_cloth.ops")

    root = bpy.data.objects.get(args.object) if args.object else _main_character(bpy.data.objects)
    if root is None or root.type not in {"MESH", "ARMATURE"}:
        names = [o.name for o in bpy.data.objects
                 if o.type == "ARMATURE" or (o.type == "MESH" and o.find_armature())]
        meshes = ", ".join(names[:20]) or "none with an armature"
        print("Object not found: %s. Available: %s" % (args.object, meshes), file=sys.stderr)
        return USAGE
    presets = pipeline.load("materials").PRESETS
    if args.material not in presets and args.material != "auto":
        print("Unknown material. Choose from: " + ", ".join(presets), file=sys.stderr)
        return USAGE

    found = ops.detect_garments(root)
    if not found:
        print("No clothing found on " + root.name, file=sys.stderr)
        return USAGE
    for mesh, candidate in found:
        print("Found %s on %s: %d faces, score %.2f, %s" % (
            candidate.kind, mesh.name, len(candidate.faces), candidate.score, candidate.reason))
    material = args.material if args.material != "auto" else ops.guess_material(found)
    print("Material: " + material)

    work = {}
    for mesh, candidate in found if args.all else found[:1]:
        work.setdefault(mesh, []).append(np.asarray(candidate.faces, int))

    scene = bpy.context.scene
    out = os.path.abspath(args.out) if args.out else ""
    is_blend = out.lower().endswith(".blend")
    cache = os.path.splitext(out)[0] + "_cache" if is_blend else out
    last = [None]

    def progress(fraction, message):
        now = (int(fraction * 10), message.split(":")[0])
        if now != last[0]:
            print("%3d%% %s" % (fraction * 100, message), flush=True)
            last[0] = now

    applied = True
    for mesh, faces in work.items():
        settings = pipeline.Settings(
            frame_start=scene.frame_start if args.start is None else args.start,
            frame_end=scene.frame_end if args.end is None else args.end,
            material=material, layering=args.layering, solidify=args.solidify,
            backend=args.backend, priority=args.priority, quality=args.quality,
            solver_dir=args.solver, solver_backend=args.device, max_faces=args.max_faces,
            pin_group=args.pin_group, force_apply=args.force,
            folder=os.path.join(cache, pipeline._safe_name(mesh.name)) if cache else "")
        report = pipeline.run_pipeline(mesh, np.unique(np.concatenate(faces)), settings, progress)
        applied = applied and (report.applied or not report.needed)
        print("REPORT " + report.to_json(), flush=True)
    if is_blend:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=out)
        for mesh in work:               # cache paths can be relative now that the file exists
            pipeline.load("apply_pc2").make_relative(mesh)
        bpy.ops.wm.save_as_mainfile(filepath=out)
    return OK if applied else REJECTED


def _run():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    try:
        code = main(argv)
    except SystemExit as stop:          # argparse
        code = stop.code or 0
    except Exception as error:
        kind = type(error).__name__
        if kind in {"PipelineError", "SolverUnavailable"}:
            print("Error: %s" % error, file=sys.stderr)
        else:
            traceback.print_exc()
        code = NO_SOLVER if kind == "SolverUnavailable" else FAILED
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(code)


if __name__ == "__main__":
    _run()
