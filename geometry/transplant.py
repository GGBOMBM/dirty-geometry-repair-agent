"""Transplant an original surface region into a repaired result.

The visual review of a repair can reject a region that no longer matches the input
(a cap that blocks a designed opening, a rebuilt sheet that smears a feature).  Such
a region is measured as a face-level diff: faces only in the result ("added") and
faces only in the original ("removed").  This module swaps one such result region
back to the original faces, welding vertices that share coordinates so the patch
joins the untouched surrounding surface.  The result is returned with the measured
counts of the swap (boundary match, welded vertices) and is still validated by the
normal inspect pipeline, since original input seams may reintroduce non-manifold edges.
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh, edges


def _boundary_keys(mesh: Mesh, face_ids) -> dict:
    region = set(int(face) for face in face_ids)
    out = {}
    for (a, b), items in edges(mesh.faces).items():
        if sum(1 for face, _ in items if face in region) == 1:
            first = tuple(np.round(mesh.points[a], 6))
            second = tuple(np.round(mesh.points[b], 6))
            out[tuple(sorted((first, second)))] = [int(a), int(b), [int(face) for face, _ in items]]
    return out


def transplant_regions(current: Mesh, original: Mesh, current_face_ids, original_face_ids) -> tuple[Mesh, dict]:
    """Remove ``current_face_ids`` from ``current`` and add ``original_face_ids`` from ``original``."""
    current_face_ids = [int(face) for face in dict.fromkeys(current_face_ids)]
    original_face_ids = [int(face) for face in dict.fromkeys(original_face_ids)]
    if not current_face_ids or not original_face_ids:
        raise ValueError("Both the current and the original region need at least one face")
    if min(current_face_ids) < 0 or max(current_face_ids) >= len(current.faces):
        raise ValueError("Current region face id is outside the mesh")
    if min(original_face_ids) < 0 or max(original_face_ids) >= len(original.faces):
        raise ValueError("Original region face id is outside the original mesh")
    span = max(float(np.ptp(current.points, axis=0).max()),
               float(np.ptp(original.points, axis=0).max()), 1e-300)
    quantum = max(span * 1e-6, 1e-15)

    def key(point):
        return tuple(np.rint(np.asarray(point, dtype=float) / quantum).astype(np.int64))

    points = [np.asarray(point, dtype=float) for point in current.points]
    lookup: dict[tuple, int] = {}
    for index, point in enumerate(points):
        lookup.setdefault(key(point), index)
    removed = set(current_face_ids)
    faces = [np.asarray(face, dtype=np.int64) for index, face in enumerate(current.faces)
             if index not in removed]
    welded_reused = 0
    appended = 0
    for face_id in original_face_ids:
        triangle = []
        for vertex in original.faces[face_id]:
            vertex_key = key(original.points[vertex])
            if vertex_key not in lookup:
                lookup[vertex_key] = len(points)
                points.append(np.asarray(original.points[vertex], dtype=float))
                appended += 1
            else:
                welded_reused += 1
            triangle.append(lookup[vertex_key])
        faces.append(np.asarray(triangle, dtype=np.int64))
    points_array = np.asarray(points, dtype=float)
    faces_array = np.asarray(faces, dtype=np.int64)
    unused = np.setdiff1d(np.arange(len(points_array)), np.unique(faces_array))
    if len(unused):
        used_mask = np.ones(len(points_array), dtype=bool)
        used_mask[unused] = False
        remap = -np.ones(len(points_array), dtype=np.int64)
        remap[used_mask] = np.arange(int(used_mask.sum()))
        points_array = points_array[used_mask]
        faces_array = remap[faces_array]
    current_boundary = _boundary_keys(current, current_face_ids)
    original_boundary = _boundary_keys(original, original_face_ids)
    matched = len(set(current_boundary) & set(original_boundary))
    stats = {
        "removed_faces": len(current_face_ids),
        "added_faces": len(original_face_ids),
        "current_boundary_edges": len(current_boundary),
        "original_boundary_edges": len(original_boundary),
        "matched_boundary_edges": matched,
        "unmatched_current_boundary_edges": len(set(current_boundary) - set(original_boundary)),
        "unmatched_original_boundary_edges": len(set(original_boundary) - set(current_boundary)),
        "new_vertices": appended,
        "reused_vertex_references": welded_reused,
        "unused_vertices_removed": int(len(unused)),
        "vertices": int(len(points_array)),
        "faces": int(len(faces_array)),
    }
    return Mesh(points_array, faces_array), stats
