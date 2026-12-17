"""Deterministic synthetic defect meshes for kernel regression tests.

The generators build small, known base surfaces and inject one defect family at a
time, so an operator can be tested against ``inspect`` signatures without any model
calls or real-world captures.  They are development and regression input only; they
never enter a repair run themselves.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from .mesh import Mesh

# A deterministic generator registry: name -> zero-argument builder.
# Families deliberately overlap with real defect classes seen in Thingi10K runs:
# open boundaries, winding conflicts, duplicate faces, non-manifold edges/vertices,
# detached patches (near-coincident seams), crossing sheets and multi-shell inputs.


def _outward_faces(points, faces) -> np.ndarray:
    """Orient the faces of a convex point set away from its centroid."""
    points = np.asarray(points, dtype=float)
    faces = np.asarray(faces, dtype=np.int64).copy()
    centre = points.mean(axis=0)
    for index, (a, b, c) in enumerate(faces):
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        middle = (points[a] + points[b] + points[c]) / 3.0
        if float(normal @ (middle - centre)) < 0:
            faces[index] = faces[index, ::-1]
    return faces


def _hull(points) -> Mesh:
    points = np.asarray(points, dtype=float)
    hull = ConvexHull(points)
    faces = _outward_faces(points, hull.simplices)
    mesh = Mesh(points, faces)
    return mesh


def tetrahedron() -> Mesh:
    return _hull([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


def cube() -> Mesh:
    corners = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    return _hull(corners)


def octahedron() -> Mesh:
    return _hull([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


def sphere(level: int = 1) -> Mesh:
    """Subdivided octahedron projected to the unit sphere (faces = 8 * 4**level)."""
    mesh = octahedron()
    for _ in range(level):
        points = [tuple(p) for p in mesh.points]
        index = {tuple(p): i for i, p in enumerate(points)}
        faces = []
        for a, b, c in mesh.faces:
            mids = []
            for u, v in ((a, b), (b, c), (c, a)):
                middle = (mesh.points[u] + mesh.points[v]) / 2.0
                middle = middle / np.linalg.norm(middle)
                key = tuple(middle)
                if key not in index:
                    index[key] = len(points)
                    points.append(key)
                mids.append(index[key])
            faces += [[a, mids[0], mids[2]], [b, mids[1], mids[0]], [c, mids[2], mids[1]],
                      [mids[0], mids[1], mids[2]]]
        mesh = Mesh(np.asarray(points, dtype=float), np.asarray(faces, dtype=np.int64))
    return mesh


def torus(rings: int = 8, sides: int = 6, radius: float = 1.0, tube: float = 0.35) -> Mesh:
    """Closed torus with outward winding from the analytic parametrisation."""
    points = []
    for i in range(rings):
        u = 2 * np.pi * i / rings
        for j in range(sides):
            v = 2 * np.pi * j / sides
            points.append([(radius + tube * np.cos(v)) * np.cos(u),
                           (radius + tube * np.cos(v)) * np.sin(u),
                           tube * np.sin(v)])
    def index(i, j):
        return (i % rings) * sides + (j % sides)
    faces = []
    for i in range(rings):
        for j in range(sides):
            a, b = index(i, j), index(i + 1, j)
            c, d = index(i + 1, j + 1), index(i, j + 1)
            faces += [[a, b, c], [a, c, d]]
    return Mesh(np.asarray(points, dtype=float), np.asarray(faces, dtype=np.int64))


def two_disjoint_shells() -> Mesh:
    left = cube()
    right = cube()
    points = np.vstack((left.points, right.points + np.array([4.0, 0.0, 0.0])))
    faces = np.vstack((left.faces, right.faces + len(left.points)))
    return Mesh(points, faces)


def overlapping_shells() -> Mesh:
    left = cube()
    right = cube()
    points = np.vstack((left.points, right.points + np.array([0.6, 0.0, 0.0])))
    faces = np.vstack((left.faces, right.faces + len(left.points)))
    return Mesh(points, faces)


def crossing_sheets() -> Mesh:
    """Two flat sheets crossing each other, with no shared vertices."""
    a = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], dtype=float)
    b = np.array([[0, -2, -2], [0, 2, -2], [0, 2, 2], [0, -2, 2]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    return Mesh(np.vstack((a, b)), faces)


def bowtie() -> Mesh:
    """Two closed tetrahedra around the origin meeting at exactly one shared vertex."""
    first_points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    second_points = [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    first_faces = _outward_faces(first_points, ConvexHull(first_points).simplices)
    second_faces = _outward_faces(second_points, ConvexHull(second_points).simplices)
    points = np.vstack((np.asarray(first_points, dtype=float),
                        np.asarray(second_points, dtype=float)[1:]))
    remap = np.array([0, 4, 5, 6], dtype=np.int64)
    faces = np.vstack((first_faces, remap[second_faces]))
    return Mesh(points, faces)


def flip_faces(mesh: Mesh, faces=(0,)) -> Mesh:
    faces_out = mesh.faces.copy()
    for face in faces:
        faces_out[face] = faces_out[face, ::-1]
    return Mesh(mesh.points.copy(), faces_out)


def remove_faces(mesh: Mesh, faces=(0,)) -> Mesh:
    faces_out = np.delete(mesh.faces, list(faces), axis=0)
    return Mesh(mesh.points.copy(), faces_out)


def duplicate_faces(mesh: Mesh, faces=(0,)) -> Mesh:
    extra = mesh.faces[list(faces)]
    return Mesh(mesh.points.copy(), np.vstack((mesh.faces, extra)))


def nonmanifold_flap(mesh: Mesh, face: int = 0) -> Mesh:
    """Attach one triangle along an existing edge, giving that edge three faces."""
    a, b = (int(v) for v in mesh.faces[face][:2])
    edge = mesh.points[b] - mesh.points[a]
    middle = (mesh.points[a] + mesh.points[b]) / 2.0
    across = mesh.points[int(mesh.faces[face][2])] - middle
    normal = np.cross(edge, across)
    norm = np.linalg.norm(normal)
    offset = normal / norm * 0.2 if norm else np.array([0.0, 0.0, 0.2])
    point = middle + offset
    points = np.vstack((mesh.points, point))
    faces = np.vstack((mesh.faces, [[a, b, len(points) - 1]]))
    return Mesh(points, faces)


def detached_patch(mesh: Mesh, face: int = 0, offset: float = 0.0) -> Mesh:
    """Detach one triangle into a seam of near-coincident, separate vertices."""
    vertex = mesh.faces[face]
    points = np.vstack((mesh.points, mesh.points[vertex] + offset))
    new_ids = np.arange(len(mesh.points), len(mesh.points) + len(vertex), dtype=np.int64)
    faces = mesh.faces.copy()
    faces[face] = new_ids
    return Mesh(points, faces)


def mobius(segments: int = 12, width: float = 0.4, radius: float = 1.0) -> Mesh:
    """Open, non-orientable Möbius band: no assignment satisfies all edge constraints."""
    points = []
    for i in range(segments):
        u = 2 * np.pi * i / segments
        for side in (1.0, -1.0):
            s = side * width
            points.append([(radius + s * np.cos(u / 2)) * np.cos(u),
                           (radius + s * np.cos(u / 2)) * np.sin(u),
                           s * np.sin(u / 2)])
    def vertex(i, side):
        i %= segments
        if i == 0 and side < 0:
            return 2 * i + 1
        if i == 0 and side > 0:
            return 2 * i
        return 2 * i + (0 if side > 0 else 1)
    faces = []
    for i in range(segments):
        if i < segments - 1:
            a, b, c, d = vertex(i, 1), vertex(i, -1), vertex(i + 1, -1), vertex(i + 1, 1)
        else:
            # twisted wrap: the two sides exchange at u = 2*pi
            a, b, c, d = vertex(i, 1), vertex(i, -1), vertex(0, 1), vertex(0, -1)
        faces += [[a, b, c], [a, c, d]]
    return Mesh(np.asarray(points, dtype=float), np.asarray(faces, dtype=np.int64))


# Builders that inject a defect into a clean closed sphere.
DEFECT_FAMILIES = {
    "clean": lambda: sphere(1),
    "hole_removed_face": lambda: remove_faces(sphere(1), [0]),
    "flipped_faces": lambda: flip_faces(sphere(1), [0, 5, 9]),
    "duplicate_faces": lambda: duplicate_faces(sphere(1), [0, 1]),
    "nonmanifold_edge": lambda: nonmanifold_flap(sphere(1), 0),
    "nonmanifold_vertex": bowtie,
    "detached_patch": lambda: detached_patch(sphere(1), 0),
    "crossing_sheets": crossing_sheets,
    "two_shells": two_disjoint_shells,
    "overlapping_shells": overlapping_shells,
    "torus": torus,
    "mobius": mobius,
}


def build_family(name: str) -> Mesh:
    if name not in DEFECT_FAMILIES:
        raise KeyError(f"unknown synthetic family {name!r}")
    return DEFECT_FAMILIES[name]()
