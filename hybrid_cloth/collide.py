# SPDX-License-Identifier: GPL-3.0-or-later
"""Collision queries between triangle meshes, for many frames at once.

``backend()`` names the implementation in use.  "native" is the optional compiled module
``hybrid_cloth_native``, which must offer the same three functions; without it everything
runs on Blender's own BVH trees ("python").

    count_body(verts_cloth, faces_cloth, verts_body, faces_body) -> (N,) intersecting pairs
    count_self(verts, faces) -> (N,) intersecting pairs without a common vertex
    closest(points, verts, faces) -> (face_index, point, signed_distance), (P,) (P, 3) (P,)

Vertex arrays are (N, V, 3) for the counts and (V, 3) for closest(); faces are (F, 3).
The distance is negative behind the closest face.  Without any faces the face index is -1
and the distance is infinite.
"""

import importlib
import os

import numpy as np

_FUNCTIONS = ("count_body", "count_self", "closest")
_native = None
_checked = False


def _load():
    global _native, _checked
    if not _checked:
        _checked = True
        # HYBRID_CLOTH_BACKEND=python switches the compiled module off, e.g. to compare.
        if os.environ.get("HYBRID_CLOTH_BACKEND", "").lower() != "python":
            try:
                module = importlib.import_module("hybrid_cloth_native")
                if all(callable(getattr(module, name, None)) for name in _FUNCTIONS):
                    _native = module
            except Exception:       # missing, or built for another system
                _native = None
    return _native


def backend():
    """"native" or "python"."""
    return "native" if _load() else "python"


def _verts(array):
    return np.ascontiguousarray(array, dtype=np.float32)


def _faces(array):
    return np.ascontiguousarray(array, dtype=np.int32).reshape(-1, 3)


def count_body(verts_cloth, faces_cloth, verts_body, faces_body):
    """Number of intersecting cloth/body triangle pairs in every frame."""
    cloth, body = _verts(verts_cloth), _verts(verts_body)
    faces_cloth, faces_body = _faces(faces_cloth), _faces(faces_body)
    if len(cloth) != len(body):
        raise ValueError("Cloth and body need the same number of frames")
    if not len(cloth) or not len(faces_cloth) or not len(faces_body):
        return np.zeros(len(cloth), np.int64)
    native = _load()
    run = native.count_body if native else _count_body
    return np.asarray(run(cloth, faces_cloth, body, faces_body), np.int64)


def count_self(verts, faces):
    """Number of intersecting triangle pairs that share no vertex, in every frame."""
    verts, faces = _verts(verts), _faces(faces)
    if not len(verts) or not len(faces):
        return np.zeros(len(verts), np.int64)
    native = _load()
    return np.asarray((native.count_self if native else _count_self)(verts, faces), np.int64)


def self_pairs(verts, faces):
    """The face pairs behind count_self(), for one frame: (K, 2) (Python only)."""
    faces = _faces(faces)
    tree = bvh(_verts(verts), faces.tolist())
    return _without_neighbours(tree.overlap(tree), faces)


def closest(points, verts, faces):
    """Closest surface point, its face, and the signed distance, for every point."""
    points, verts, faces = _verts(points).reshape(-1, 3), _verts(verts), _faces(faces)
    if not len(points) or not len(faces):
        return (np.full(len(points), -1, np.int64), np.full((len(points), 3), np.nan),
                np.full(len(points), np.inf))
    native = _load()
    face, spot, distance = (native.closest if native else _closest)(points, verts, faces)
    return np.asarray(face, np.int64), np.asarray(spot, float), np.asarray(distance, float)


# ---------------------------------------------------------------- Blender's BVH


def bvh(verts, face_list):
    """Blender BVH tree of one frame."""
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(np.asarray(verts).tolist(), face_list)


def _count_body(cloth, faces_cloth, body, faces_body):
    faces_cloth, faces_body = faces_cloth.tolist(), faces_body.tolist()
    return [len(bvh(c, faces_cloth).overlap(bvh(b, faces_body)))
            for c, b in zip(cloth, body)]


def _count_self(verts, faces):
    face_list = faces.tolist()
    out = []
    for frame in verts:
        tree = bvh(frame, face_list)
        out.append(len(_without_neighbours(tree.overlap(tree), faces)))
    return out


def _without_neighbours(pairs, faces):
    pairs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    a, b = faces[pairs[:, 0]], faces[pairs[:, 1]]
    return pairs[~(a[:, :, None] == b[:, None, :]).any(axis=(1, 2))]


def _closest(points, verts, faces):
    tree = bvh(verts, faces.tolist())
    count = len(points)
    face, spot = np.full(count, -1, np.int64), np.full((count, 3), np.nan)
    signed, normals = np.full(count, np.inf), np.zeros((count, 3))
    for i, co in enumerate(points.tolist()):
        where, normal, index, distance = tree.find_nearest(co)
        if where is None:
            continue
        face[i], spot[i], signed[i], normals[i] = index, where, distance, normal
    behind = np.einsum("ij,ij->i", points - np.nan_to_num(spot), normals) < 0
    signed[behind] *= -1
    return face, spot, signed
