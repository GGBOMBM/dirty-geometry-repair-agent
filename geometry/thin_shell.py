"""Measured evidence for thin-shell gaps.

A surface extracted from a tetrahedralization (or one that went through a
collapse) can lose a thin patch while staying watertight: the two layers of the
thin wall are still there, joined around the missing patch by a short rim wall.
This module measures the thin-shell signature so the planner can decide whether
to write a tool that removes the rim wall and covers each layer:

* paired_face_fraction / median_thickness: how many faces have an opposite-normal
  parallel partner within one thickness (layers and rim walls of thin sheets);
* sharp_paired_edge_count: edges between two thin paired faces at a strong angle
  (the rim wall meets the layers there);
* rim_loop_candidates: connected sharp-edge clusters with their vertex ids, rim
  face ids, surrounding normals and thickness - the places where a thin wall is
  interrupted.

Nothing here modifies the mesh; it is evidence, not a repair recipe.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .localize import face_normals
from .mesh import Mesh, edges


def thin_shell_evidence(mesh: Mesh, max_candidates: int = 4, *, radius_scale: float = 0.01,
                        thickness_scale: float = 0.004, max_rim_faces: int = 96) -> dict:
    points, faces = mesh.points, mesh.faces
    if not len(faces):
        return {"status": "empty"}
    triangles = points[faces]
    centroids = triangles.mean(axis=1)
    normals = face_normals(points, faces)
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                         triangles[:, 2] - triangles[:, 0]), axis=1)
    span = max(float(np.ptp(points, axis=0).max()), 1e-300)
    radius = radius_scale * span
    thickness_limit = thickness_scale * span
    tree = cKDTree(centroids)
    thickness = np.full(len(faces), np.inf)
    twin = np.full(len(faces), -1, dtype=np.int64)
    # Vectorised twin search: all face pairs closer than the thickness band, then
    # keep opposite-normal pairs and the smallest plane distance per face.  The
    # per-face Python loop over query_ball_point was ~80 s on a 346k-face mesh.
    candidate_radius = max(thickness_limit * 1.25, radius)
    pairs = tree.query_pairs(candidate_radius, output_type="ndarray")
    if len(pairs):
        first, second = pairs[:, 0], pairs[:, 1]
        opposite = np.einsum("ij,ij->i", normals[first], normals[second]) < -0.95
        first, second = first[opposite], second[opposite]
        if len(first):
            distance = np.abs(np.einsum("ij,ij->i", centroids[second] - centroids[first], normals[first]))
            keep = (distance <= thickness_limit) & (areas[first] > 0) & (areas[second] > 0)
            first, second, distance = first[keep], second[keep], distance[keep]
            for side in (first, second):
                other = second if side is first else first
                order = np.lexsort((distance, side))
                ordered_side, ordered_other = side[order], other[order]
                chosen, index = np.unique(ordered_side, return_index=True)
                free = twin[chosen] < 0
                twin[chosen[free]] = ordered_other[index[free]]
                thickness[chosen[free]] = distance[order][index[free]]
    paired = np.flatnonzero(twin >= 0)
    measured = thickness[paired] if len(paired) else np.array([])
    evidence = {
        "paired_face_count": int(len(paired)),
        "paired_face_fraction": round(float(len(paired) / len(faces)), 4),
        "median_thickness": round(float(np.median(measured)), 8) if len(measured) else None,
        "thickness_limit": round(float(thickness_limit), 8),
        "paired_face_ids": [int(i) for i in paired[:32]],
        "sharp_paired_edge_count": 0,
        "rim_loop_candidates": [],
        "note": "Rim candidates are thin paired faces around sharp paired edges; a thin-shell gap "
                "is one such rim around an uncovered patch between two layers about one thickness apart.",
    }
    paired_set = set(int(i) for i in paired)
    adjacency = {}
    rim_faces = {}
    incident = edges(faces)
    for (a, b), items in incident.items():
        if len(items) != 2:
            continue
        (first, _), (second, _) = items
        if first not in paired_set or second not in paired_set:
            continue
        if float(normals[first] @ normals[second]) > 0.4:
            continue
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
        rim_faces.setdefault(a, set()).update((first, second))
        rim_faces.setdefault(b, set()).update((first, second))
    evidence["sharp_paired_edge_count"] = int(sum(len(v) for v in adjacency.values()) // 2)
    seen = set()
    components = []
    for start in adjacency:
        if start in seen:
            continue
        stack, component = [start], []
        seen.add(start)
        while stack:
            vertex = stack.pop()
            component.append(vertex)
            for neighbour in adjacency[vertex]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        components.append(component)
    components.sort(key=len, reverse=True)
    for component in components[:max_candidates]:
        if len(component) < 4:
            continue
        face_ids = sorted({face for vertex in component for face in rim_faces.get(vertex, ())})
        if len(face_ids) > max_rim_faces:
            continue
        vertices = np.asarray(component, dtype=np.int64)
        component_points = points[vertices]
        layer_faces = set(face_ids)
        for face in face_ids:
            twin_face = int(twin[face])
            if twin_face >= 0:
                layer_faces.add(twin_face)
        face_ids = sorted(layer_faces)
        component_normals = normals[face_ids]
        evidence["rim_loop_candidates"].append({
            "vertex_ids": [int(i) for i in vertices],
            "vertex_count": int(len(vertices)),
            "closed_loop": all(len(adjacency[v]) == 2 for v in component),
            "centroid": [round(float(c), 8) for c in component_points.mean(axis=0)],
            "bbox_diagonal": round(float(np.ptp(component_points, axis=0).max()), 8),
            "face_ids": face_ids[:max_rim_faces],
            "layer_normal": [round(float(c), 6) for c in np.median(component_normals, axis=0)],
            "thickness": round(float(np.median(thickness[face_ids])), 8),
        })
    return evidence
