from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
import hashlib
import os
import re
import tempfile

import mapbox_earcut
import meshio
import numpy as np
from shapely.geometry import LineString, Point, Polygon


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


class Snapshots:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, mesh: Mesh) -> str:
        points = np.asarray(mesh.points, dtype="<f8", order="C")
        faces = np.asarray(mesh.faces, dtype="<i8", order="C")
        digest = hashlib.sha256(f"mesh-v1:{points.shape}:{faces.shape}:".encode())
        digest.update(memoryview(points).cast("B") if points.size else b"")
        digest.update(memoryview(faces).cast("B") if faces.size else b"")
        artifact = digest.hexdigest()
        path = self.root / f"{artifact}.npz"
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    np.savez(handle, points=points, faces=faces)
                except BaseException:
                    handle.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return artifact

    def load(self, artifact: str) -> Mesh:
        if not re.fullmatch(r"[a-f0-9]{64}", artifact):
            raise ValueError("Invalid artifact ID")
        with np.load(self.root / f"{artifact}.npz", allow_pickle=False) as data:
            return Mesh(data["points"], data["faces"])


def edges(faces: np.ndarray) -> dict[tuple[int, int], list[tuple[int, bool]]]:
    result = {}
    for index, (a, b, c) in enumerate(faces.tolist()):
        for start, end in ((a, b), (b, c), (c, a)):
            key = (min(start, end), max(start, end))
            result.setdefault(key, []).append((index, start < end))
    return result


def degenerate_mask(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) <= 1e-14


EPS = 1e-10


def _plane_cut(triangle, distances):
    hits = [point for point, distance in zip(triangle, distances) if abs(distance) <= EPS]
    for a, b in combinations(range(3), 2):
        da, db = distances[a], distances[b]
        if (da < -EPS and db > EPS) or (db < -EPS and da > EPS):
            hits.append(triangle[a] + (triangle[b] - triangle[a]) * (da / (da - db)))
    return np.asarray(hits)


def _intersects(a, b, na, nb, shared):
    da = (a - b[0]) @ nb
    db = (b - a[0]) @ na
    if any(np.all(d > EPS) or np.all(d < -EPS) for d in (da, db)):
        return False
    if np.max(np.abs(da)) <= EPS and np.max(np.abs(db)) <= EPS:
        axis = int(np.argmax(np.abs(na)))
        hit = Polygon(np.delete(a, axis, axis=1)).intersection(Polygon(np.delete(b, axis, axis=1)))
        if hit.is_empty or not len(shared):
            return not hit.is_empty
        common = np.delete(shared, axis, axis=1)
        expected = Point(common[0]) if len(common) == 1 else LineString(common)
        return not expected.buffer(EPS).covers(hit)
    line = np.cross(na, nb)
    length = np.linalg.norm(line)
    if not length:
        return False
    direction = line / length
    cut_a, cut_b = _plane_cut(a, da), _plane_cut(b, db)
    if not len(cut_a) or not len(cut_b):
        return False
    ia, ib = cut_a @ direction, cut_b @ direction
    lo, hi = max(ia.min(), ib.min()), min(ia.max(), ib.max())
    if lo > hi + EPS:
        return False
    if not len(shared):
        return True
    allowed = shared @ direction
    return lo < allowed.min() - EPS or hi > allowed.max() + EPS


def intersections(points, faces) -> int:
    triangles = points[faces]
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    axis = int(np.argmax(np.ptp(points, axis=0)))
    active, count = [], 0
    for j in np.argsort(lower[:, axis], kind="stable"):
        active = [i for i in active if upper[i, axis] + EPS >= lower[j, axis]]
        for i in active:
            if np.any(upper[i] + EPS < lower[j]) or np.any(upper[j] + EPS < lower[i]):
                continue
            shared = points[np.intersect1d(faces[i], faces[j], assume_unique=True)]
            if len(shared) == 3 or _intersects(triangles[i], triangles[j], normals[i], normals[j], shared):
                count += 1
        active.append(j)
    return count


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

    @property
    def tier(self) -> int:
        if not self.faces or any((self.degenerate_faces, self.duplicate_faces, self.open_edges,
                                  self.reversed_edges, self.self_intersections)):
            return 0
        return 1 if self.nonmanifold_edges else 2

    def report(self) -> dict:
        return {**asdict(self), "tier": self.tier, "watertight": self.faces > 0 and self.open_edges == 0}


def inspect(mesh: Mesh) -> Diagnostics:
    if (mesh.points.ndim != 2 or mesh.points.shape[1] != 3 or not np.isfinite(mesh.points).all()
            or mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3 or mesh.faces.dtype.kind not in "iu"
            or np.any(mesh.faces < 0) or np.any(mesh.faces >= len(mesh.points))):
        raise ValueError("Invalid triangle mesh coordinates or indices")
    if not len(mesh.faces):
        return Diagnostics(len(mesh.points), 0, 0, 0, 0, 0, 0, 0)
    points = mesh.normalized()
    degenerate = degenerate_mask(points, mesh.faces)
    incidence = edges(mesh.faces[~degenerate])
    return Diagnostics(
        len(mesh.points), len(mesh.faces), int(degenerate.sum()),
        len(mesh.faces) - len(np.unique(np.sort(mesh.faces, axis=1), axis=0)),
        sum(len(items) == 1 for items in incidence.values()),
        sum(len(items) == 2 and items[0][1] == items[1][1] for items in incidence.values()),
        sum(len(items) > 2 for items in incidence.values()),
        intersections(points, mesh.faces[~degenerate]),
    )
