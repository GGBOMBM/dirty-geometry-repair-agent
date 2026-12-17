"""Surface mesh I/O, content-addressed snapshots, and acceptance checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import mapbox_earcut
import meshio
import numpy as np
from igl.predicates import find_self_intersections
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon


@dataclass(frozen=True)
class Mesh:
    points: np.ndarray
    faces: np.ndarray

    def normalized(self) -> np.ndarray:
        points = self.points / max(float(np.abs(self.points).max()), np.finfo(float).tiny)
        return (points - points.min(axis=0)) / max(float(np.ptp(points, axis=0).max()), 1e-300)


def read_mesh(path: Path) -> tuple[Mesh, list[str]]:
    try:
        source = meshio.read(path)
    except SystemExit as exc:
        raise ValueError(f"meshio could not read {path}") from exc
    points = np.asarray(source.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite 2D or 3D coordinates")
    if points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(len(points))))
    faces, warnings = [], []
    for block in source.cells:
        if block.type in ("vertex", "line"):
            warnings.append(f"Ignored {block.type} cells")
            continue
        if block.type not in ("triangle", "quad", "polygon"):
            raise ValueError(f"Unsupported surface cell type: {block.type}")
        if block.type == "triangle":
            if np.any(block.data < 0) or np.any(block.data >= len(points)):
                raise ValueError("Invalid face indices")
            faces.extend(block.data)
            continue
        for face in block.data:
            if len(face) < 3 or np.any(face < 0) or np.any(face >= len(points)):
                raise ValueError("Invalid face indices")
            if len(face) == 3:
                faces.append(face)
                continue
            polygon = points[face]
            local = polygon / max(float(np.abs(polygon).max()), np.finfo(float).tiny)
            local -= local[0].copy()
            normal = np.cross(local, np.roll(local, -1, axis=0)).sum(axis=0)
            projected = np.delete(local, int(np.argmax(np.abs(normal))), axis=1)
            if not Polygon(projected).is_valid or not Polygon(projected).area:
                raise ValueError("Cannot triangulate a degenerate or self-crossing polygon")
            indices = mapbox_earcut.triangulate_float64(
                np.ascontiguousarray(projected), np.array([len(face)], dtype=np.uint32)
            ).reshape(-1, 3)
            for indices_in_face in indices:
                a, b, c = local[indices_in_face]
                if np.dot(np.cross(b - a, c - a), normal) < 0:
                    indices_in_face = indices_in_face[::-1]
                faces.append(np.asarray(face)[indices_in_face])
            warnings.append("Triangulated polygonal faces")
    if not faces:
        raise ValueError("Input has no surface faces")
    if any((source.point_data, source.cell_data, source.field_data, source.point_sets, source.cell_sets)):
        warnings.append("Output preserves geometry only. Source mesh attributes were not transferred.")
    return Mesh(points, np.asarray(faces, dtype=np.int64)), sorted(set(warnings))


def edges(faces: np.ndarray) -> dict[tuple[int, int], list[tuple[int, bool]]]:
    result = {}
    for index, (a, b, c) in enumerate(faces.tolist()):
        for start, end in ((a, b), (b, c), (c, a)):
            key = (min(start, end), max(start, end))
            result.setdefault(key, []).append((index, start < end))
    return result


def edge_groups(faces: np.ndarray):
    """Group the three half-edges of every face by undirected vertex pair.

    Returns group keys, group starts and counts, the owning face and direction of
    every half-edge, and the stride that encodes a vertex pair as one integer.
    Group G covers the half-edge slice ``starts[G]:starts[G] + counts[G]`` of
    ``incident`` and ``direction``, ordered by face index. The vectorized form
    replaces the per-face Python loop of :func:`edges` on the hot acceptance and
    localization paths.
    """
    if not len(faces):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty, np.empty(0, dtype=bool), 1
    source = faces.reshape(-1)
    target = np.roll(faces, -1, axis=1).reshape(-1)
    forward = source < target
    low = np.where(forward, source, target)
    high = np.where(forward, target, source)
    stride = int(faces.max()) + 1
    # A stable sort keeps each group in ascending face order, matching edges().
    order = np.argsort(low * stride + high, kind="stable")
    keys = (low * stride + high)[order]
    incident = np.repeat(np.arange(len(faces), dtype=np.int64), 3)[order]
    direction = forward[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])
    return keys[starts], starts, counts, incident, direction, stride


def nonmanifold_vertex_count(faces: np.ndarray) -> int:
    """Count vertices whose incident triangle fan is not connected.

    An edge-manifold mesh can still be non-manifold at a vertex when two sheets
    touch only there (a bowtie). Each face corner is a node; corners of faces that
    share an edge are linked at both edge endpoints. A vertex with more than one
    resulting component is non-manifold.
    """
    if len(faces) < 2:
        return 0
    keys, starts, counts, incident, _, stride = edge_groups(faces)
    shared = np.flatnonzero(counts == 2)
    first = incident[starts[shared]]
    second = incident[starts[shared] + 1]
    low = keys[shared] // stride
    high = keys[shared] % stride

    def corner(face: np.ndarray, vertex: np.ndarray) -> np.ndarray:
        return 3 * face + (faces[face] == vertex[:, None]).argmax(axis=1)

    a1, a2 = corner(first, low), corner(second, low)
    b1, b2 = corner(first, high), corner(second, high)
    total = 3 * len(faces)
    rows = np.concatenate((a1, a2, b1, b2))
    cols = np.concatenate((a2, a1, b2, b1))
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(total, total))
    _, labels = connected_components(graph, directed=False)
    per_vertex = np.unique(np.column_stack((faces.reshape(-1), labels)), axis=0)
    _, fans = np.unique(per_vertex[:, 0], return_counts=True)
    return int((fans > 1).sum())


def degenerate_mask(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) <= 1e-14


EPS = 1e-10
INTERSECTION_SAMPLE_LIMIT = 128


def intersections(points, faces, *, sample=None, evidence=None) -> int:
    if len(faces) < 2:
        return 0
    _, pairs, coplanar = find_self_intersections(np.ascontiguousarray(points, dtype=np.float64),
                                                np.ascontiguousarray(faces, dtype=np.int64))
    if len(pairs):
        left, right = faces[pairs].transpose(1, 0, 2)
        common = left[:, :, None] == right[:, None, :]
        left_shared, right_shared = common.any(axis=2), common.any(axis=1)
        shared_edge = left_shared.sum(axis=1) == 2
        # Tier 1 allows multiple incident faces and treats their shared edge as contact.
        test = shared_edge & coplanar.ravel().astype(bool)
        endpoints = points[left[test][left_shared[test]]].reshape(-1, 2, 3)
        axis = endpoints[:, 1] - endpoints[:, 0]
        a = points[left[test][~left_shared[test]]] - endpoints[:, 0]
        b = points[right[test][~right_shared[test]]] - endpoints[:, 0]
        keep = ~shared_edge
        keep[test] = np.einsum('ij,ij->i', np.cross(axis, a), np.cross(axis, b)) > 0
        pairs = pairs[keep]
    if sample is not None and len(pairs):
        ordered = np.sort(pairs, axis=1)
        order = np.lexsort((ordered[:, 1], ordered[:, 0]))[:INTERSECTION_SAMPLE_LIMIT]
        sample.extend(map(tuple, ordered[order].tolist()))
    if evidence is not None:
        evidence(pairs)
    return len(pairs)


@dataclass(frozen=True)
class Diagnostics:
    vertices: int
    faces: int
    degenerate_faces: int
    duplicate_faces: int
    open_edges: int
    reversed_edges: int
    nonmanifold_edges: int
    self_intersections: int
    nonmanifold_vertices: int = 0

    @property
    def tier(self) -> int:
        if not self.faces or any((self.degenerate_faces, self.duplicate_faces, self.open_edges,
                                  self.reversed_edges, self.self_intersections)):
            return 0
        return 1 if self.nonmanifold_edges or self.nonmanifold_vertices else 2

    def report(self) -> dict:
        return {**asdict(self), "tier": self.tier, "watertight": self.faces > 0 and self.open_edges == 0}


def inspect(mesh: Mesh, *, intersection_pairs=None, intersection_evidence=None) -> Diagnostics:
    if (mesh.points.ndim != 2 or mesh.points.shape[1] != 3 or not np.isfinite(mesh.points).all()
            or mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3 or mesh.faces.dtype.kind not in "iu"
            or np.any(mesh.faces < 0) or np.any(mesh.faces >= len(mesh.points))):
        raise ValueError("Invalid triangle mesh coordinates or indices")
    if not len(mesh.faces):
        return Diagnostics(len(mesh.points), 0, 0, 0, 0, 0, 0, 0)
    points = mesh.normalized()
    degenerate = degenerate_mask(points, mesh.faces)
    valid_faces = mesh.faces[~degenerate]
    sample = [] if intersection_pairs is not None else None
    indices = np.flatnonzero(~degenerate) if intersection_pairs is not None or intersection_evidence else None

    def report_evidence(pairs):
        intersection_evidence(points, indices[pairs])

    count = intersections(points, valid_faces, sample=sample,
                          evidence=report_evidence if intersection_evidence is not None else None)
    if intersection_pairs is not None:
        intersection_pairs.extend((int(indices[a]), int(indices[b])) for a, b in sample)
    _, starts, counts, _, direction, _ = edge_groups(valid_faces)
    shared = counts == 2
    conflicting = direction[starts[shared]] == direction[starts[shared] + 1]
    return Diagnostics(
        len(mesh.points), len(mesh.faces), int(degenerate.sum()),
        len(mesh.faces) - len(np.unique(np.sort(mesh.faces, axis=1), axis=0)),
        int((counts == 1).sum()), int(conflicting.sum()), int((counts > 2).sum()),
        count, nonmanifold_vertex_count(valid_faces),
    )
