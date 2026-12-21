"""Face-level difference between two snapshots (added / removed faces, clustered).

Used when a visual review rejects an otherwise acceptable result: the planner
needs to know which faces the repair actually added or removed so it can scope a
source tool to those exact faces instead of guessing from the renders.
"""

from __future__ import annotations

import numpy as np

from .localize import face_normals
from .mesh import Mesh, edges


def _face_key_list(mesh: Mesh, quantum: float) -> list[tuple[int, ...]]:
    rounded = np.rint(mesh.points / quantum).astype(np.int64)
    triangles = rounded[mesh.faces]
    order = np.lexsort((triangles[:, :, 2], triangles[:, :, 1], triangles[:, :, 0]), axis=1)
    sorted_triangles = np.take_along_axis(triangles, order[:, :, None], axis=1)
    return list(map(tuple, sorted_triangles.reshape(len(mesh.faces), 9).tolist()))


def _clusters(mesh: Mesh, mask: np.ndarray, max_regions: int, max_face_ids: int) -> list[dict]:
    face_ids = np.flatnonzero(mask)
    if not len(face_ids):
        return []
    local = {int(face): index for index, face in enumerate(face_ids)}
    parent = list(range(len(face_ids)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        a, b = find(first), find(second)
        if a != b:
            parent[b] = a

    for items in edges(mesh.faces).values():
        members = [local[item[0]] for item in items if item[0] in local]
        for other in members[1:]:
            union(members[0], other)
    groups: dict[int, list[int]] = {}
    for index, face in enumerate(face_ids):
        groups.setdefault(find(index), []).append(int(face))
    normals = face_normals(mesh.points, mesh.faces)
    triangles = mesh.points[mesh.faces[face_ids]]
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                         triangles[:, 2] - triangles[:, 0]), axis=1)
    area_of = {int(face): float(area) for face, area in zip(face_ids, areas, strict=True)}
    regions = []
    for members in groups.values():
        member_triangles = mesh.points[mesh.faces[members]]
        regions.append({
            "face_count": len(members),
            "face_ids": members[:max_face_ids],
            "area": round(float(sum(area_of[face] for face in members)), 10),
            "centroid": [round(float(c), 8) for c in member_triangles.mean(axis=(0, 1))],
            "bbox_diagonal": round(float(np.ptp(member_triangles.reshape(-1, 3), axis=0).max()), 8),
            "mean_normal": [round(float(c), 6) for c in normals[members].mean(axis=0)],
        })
    regions.sort(key=lambda item: (-item["area"], -item["face_count"]))
    for region in regions:
        region["face_ids_truncated"] = region.get("face_count", 0) > len(region.get("face_ids", []))
    return regions[:max_regions]


def changed_face_regions(before: Mesh, after: Mesh, *, max_regions: int = 4,
                         max_face_ids: int = 512) -> dict:
    """Report faces present only in ``after`` (added) or only in ``before`` (removed)."""
    span = max(float(np.ptp(before.points, axis=0).max()),
               float(np.ptp(after.points, axis=0).max()), 1e-300)
    quantum = max(span * 1e-6, 1e-15)
    before_keys = set(_face_key_list(before, quantum))
    after_keys = set(_face_key_list(after, quantum))
    after_list = _face_key_list(after, quantum)
    before_list = _face_key_list(before, quantum)
    added_mask = np.array([key not in before_keys for key in after_list], dtype=bool)
    removed_mask = np.array([key not in after_keys for key in before_list], dtype=bool)
    return {
        "face_counts": {"before": int(len(before.faces)), "after": int(len(after.faces)),
                        "matched": int(len(before_keys & after_keys)),
                        "added": int(added_mask.sum()), "removed": int(removed_mask.sum())},
        "added_regions": _clusters(after, added_mask, max_regions, max_face_ids),
        "removed_regions": _clusters(before, removed_mask, max_regions, max_face_ids),
    }


def region_evidence(mesh: Mesh, face_ids, *, max_face_ids: int = 256,
                    max_sample_faces: int = 4, max_boundary_edges: int = 16) -> dict:
    """Compact description of one region: faces, boundary edges, neighbours, samples.

    A whole visual-diff region can be much larger than the 48-face neighborhood limit,
    so it is described directly instead of through the generic neighborhood tool.
    """
    ids = sorted({int(face) for face in face_ids})
    region = set(ids)
    normals = face_normals(mesh.points, mesh.faces)
    triangles = mesh.points[mesh.faces[ids]] if ids else np.zeros((0, 3, 3))
    areas = (0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                           triangles[:, 2] - triangles[:, 0]), axis=1)
             if ids else np.zeros(0))
    boundary = []
    outside: set[int] = set()
    for (first, second), items in edges(mesh.faces).items():
        inside = [face for face, _ in items if face in region]
        if len(inside) == 1:
            boundary.append([int(first), int(second)])
        if inside and len(inside) < len(items):
            outside.update(face for face, _ in items if face not in region)
    samples = [{"face_id": face, "vertex_ids": [int(v) for v in mesh.faces[face]],
                "points": [[round(float(c), 8) for c in point] for point in mesh.points[mesh.faces[face]]],
                "normal": [round(float(c), 6) for c in normals[face]],
                "area": round(float(area), 10)}
               for face, area in zip(ids[:max_sample_faces], areas[:max_sample_faces], strict=True)]
    return {
        "face_count": len(ids),
        "face_ids": ids[:max_face_ids],
        "face_ids_truncated": len(ids) > max_face_ids,
        "boundary_edge_count": len(boundary),
        "boundary_edges": boundary[:max_boundary_edges],
        "boundary_edges_truncated": len(boundary) > max_boundary_edges,
        "adjacent_outside_face_count": len(outside),
        "adjacent_outside_face_ids": sorted(outside)[:16],
        "sample_faces": samples,
    }
