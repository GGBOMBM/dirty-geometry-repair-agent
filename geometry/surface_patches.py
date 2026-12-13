"""Find connected coplanar patches and measure valid local replacement evidence."""

from dataclasses import dataclass

import numpy as np

from .mesh import EPS, Mesh, degenerate_mask, edges, inspect
from .planar_caps import oriented_patch_rim, retriangulate
from .topology import components


@dataclass(frozen=True)
class Patch:
    faces: list[int]
    normal: tuple[float, float, float]

    def coordinates(self, points):
        axis = int(np.argmax(np.abs(self.normal)))
        order = [index for index in range(3) if index != axis] + [axis]
        return points[:, order]


def orientation(normal):
    z = abs(normal[2])
    if z >= 1 - EPS:
        return 'horizontal'
    return 'vertical' if z <= EPS else 'oblique'


def coplanar_patches(mesh: Mesh, points, incidence, pairs, direction, limit):
    triangles = points[mesh.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    valid = ~degenerate_mask(points, mesh.faces)
    lengths = np.linalg.norm(normals, axis=1)
    np.divide(normals, lengths[:, None], out=normals, where=valid[:, None])
    touched = {face for pair in pairs for face in pair}
    if not touched:
        return []
    # Build the dual graph across consistently wound manifold edges only.
    adjacent = np.asarray([(items[0][0], items[1][0]) for items in incidence.values()
                           if len(items) == 2 and items[0][1] != items[1][1]], dtype=np.intp).reshape(-1, 2)
    a, b = adjacent.T
    parallel = np.abs(np.einsum('ij,ij->i', normals[a], normals[b])) >= 1 - EPS
    close = np.abs(np.einsum('ijk,ik->ij', triangles[b] - triangles[a, :1], normals[a])).max(axis=1) <= EPS
    links = adjacent[valid[a] & valid[b] & parallel & close]
    groups = components(np.flatnonzero(valid).tolist(), links.tolist())
    eligible = []
    for group in groups:
        overlap = touched.intersection(group)
        if len(group) < 2 or not overlap:
            continue
        normal = normals[group[0]]
        if direction != 'any' and orientation(normal) != direction:
            continue
        patch_triangles = triangles[group]
        if np.max(np.abs((patch_triangles - patch_triangles[0, 0]) @ normal)) > EPS:
            continue
        eligible.append((-len(overlap), group[0], Patch(group, tuple(float(value) for value in normal))))
    return [entry[2] for entry in sorted(eligible)[:limit]]


def patch_evidence(mesh: Mesh, pairs, limit=4):
    points = mesh.normalized()
    incidence = edges(mesh.faces)
    verified = []
    for rank, patch in enumerate(coplanar_patches(mesh, points, incidence, pairs, 'any', 8), 1):
        old = mesh.faces[patch.faces]
        rim = oriented_patch_rim(old, incidence)
        if rim is None or retriangulate(patch.coordinates(points), old, rim) is None:
            continue
        ids = set(patch.faces)
        verified.append({'orientation': orientation(patch.normal), 'normal': list(patch.normal),
                         'face_ids': patch.faces[:12], 'face_count': len(ids), 'rim_edges': len(rim),
                         'minimum_patches': rank,
                         'intersection_pairs_sampled': sum(a in ids or b in ids for a, b in pairs)})
        if len(verified) == limit:
            break
    return verified


def intersection_pairs(mesh):
    pairs = []
    inspect(mesh, intersection_pairs=pairs)
    return pairs
