"""Volume-style kernel fallback: rebuild a closed oriented surface from a winding field.

Used when surface-level repair cannot close an open, inconsistently wound shell. The
mesh is resampled (not stitched), so it is a reshaping action: the caller allows it
only under the reshaping deviation limit. Extraction is marching tetrahedra on a
voxel grid, using each shell's own |winding| (summed) so overlapping opposite sheets
do not cancel, and keeps raw input coordinates.
"""

from __future__ import annotations

import igl
import numpy as np

from .mesh import Mesh, degenerate_mask, edges
from .topology import face_components

_TETS = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=int)


def voxel_rebuild(mesh: Mesh, *, cells: int = 48, threshold: float = 0.5) -> Mesh:
    """Resample the surface into a watertight, consistently oriented manifold."""
    raw = np.asarray(mesh.points, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if not len(faces):
        return mesh
    magnitude = max(float(np.abs(raw).max()), np.finfo(float).tiny)
    scaled = raw / magnitude
    low = scaled.min(axis=0)
    span = max(float(np.ptp(scaled, axis=0).max()), 1e-300)
    points = (scaled - low) / span
    height = 1.0 / cells
    pad = 3 * height
    axes = [np.arange(low_axis - pad + 0.5 * height, high_axis + pad + height, height)
            for low_axis, high_axis in zip(points.min(axis=0), points.max(axis=0), strict=True)]
    nx, ny, nz = (len(axis) for axis in axes)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    field = np.zeros(len(grid))
    for component in face_components(edges(faces), range(len(faces))):
        shell = faces[np.asarray(sorted(component), dtype=np.int64)]
        field += np.abs(igl.fast_winding_number(points, shell, grid))
    inside = field > threshold

    def vertex_index(i, j, k):
        return (i * ny + j) * nz + k

    cache, new_points, output = {}, [], []

    def crossing(a, b):
        key = (a, b) if a < b else (b, a)
        if key in cache:
            return cache[key]
        fa, fb = field[a], field[b]
        t = (threshold - fa) / (fb - fa) if fb != fa else 0.5
        t = min(max(t, 0.0), 1.0)
        cache[key] = len(new_points)
        new_points.append(grid[a] + t * (grid[b] - grid[a]))
        return cache[key]

    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                ids = [vertex_index(i + dx, j + dy, k + dz) for dx, dy, dz in _CORNERS]
                if all(inside[ids]) or not any(inside[ids]):
                    continue
                for tet in _TETS:
                    inside_tet = [inside[ids[c]] for c in tet]
                    count = sum(inside_tet)
                    if count in (0, 4):
                        continue
                    ins = [ids[tet[c]] for c in range(4) if inside_tet[c]]
                    outs = [ids[tet[c]] for c in range(4) if not inside_tet[c]]
                    if count == 1:
                        triangles = [[crossing(ins[0], b) for b in outs]]
                    elif count == 3:
                        triangles = [[crossing(outs[0], b) for b in ins]]
                    else:
                        e00, e01 = crossing(ins[0], outs[0]), crossing(ins[0], outs[1])
                        e10, e11 = crossing(ins[1], outs[0]), crossing(ins[1], outs[1])
                        triangles = [[e00, e01, e11], [e00, e11, e10]]
                    center = np.mean([grid[v] for v in ins], axis=0)
                    for a, b, c in triangles:
                        normal = np.cross(new_points[b] - new_points[a], new_points[c] - new_points[a])
                        if np.dot(normal, center - new_points[a]) > 0:
                            a, c = c, a
                        output.append((a, b, c))
    if not output:
        return mesh
    norm_points = np.array(new_points, dtype=np.float64)
    out_faces = np.array(output, dtype=np.int64)
    tri = norm_points[out_faces]
    volume = float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)
    if volume < 0:
        out_faces = out_faces[:, ::-1]
    rebuilt = Mesh(((norm_points * span) + low) * magnitude, out_faces)
    normalized = rebuilt.normalized()
    keep = ~degenerate_mask(normalized, out_faces)
    keys = np.sort(out_faces[keep], axis=1)
    _, first = np.unique(keys, axis=0, return_index=True)
    out_faces = out_faces[keep][np.sort(first)]
    return Mesh(rebuilt.points, out_faces)
