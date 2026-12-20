"""Normal-aware opening caps.

``cap_openings`` fills simple, consistently wound boundary loops with a patch that
continues the surrounding surface.  Both the normals of the faces that border the
loop and their *trend* (a local linear/quadratic fit of the surrounding surface in
the loop plane) shape the patch: a planar hole gets a planar cap, a hole in a
curved sheet gets a cap whose interior vertices sit on the fitted local surface.
Folded seam caps are refused and designed planar openings (windows, portholes,
doorways: the whole neighbourhood is coplanar with the loop) are left untouched.
"""

from __future__ import annotations

import mapbox_earcut
import numpy as np

from .localize import face_normals
from .mesh import Mesh, edges


def _boundary_loops(faces):
    adjacency = {}
    incidence = edges(faces)
    for key, items in incidence.items():
        if len(items) == 1:
            a, b = key
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
    seen = set()
    for start in sorted(adjacency):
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
        if len(component) < 3 or any(len(adjacency[v]) != 2 for v in component):
            continue
        loop = [component[0]]
        previous, current = None, component[0]
        while True:
            following = next(v for v in adjacency[current] if v != previous)
            if following == loop[0]:
                break
            loop.append(following)
            previous, current = current, following
        if len(loop) != len(component):
            continue
        forward = []
        for index in range(len(loop)):
            a, b = loop[index], loop[(index + 1) % len(loop)]
            key = (a, b) if a < b else (b, a)
            direction = incidence[key][0][1]
            forward.append(direction if a < b else not direction)
        if not (all(forward) or not any(forward)):
            continue
        yield loop, forward, incidence


def _local_surface(samples, origin, e1, e2, normal):
    """Fit h(u,w) = c0 + c1 u + c2 w + c3 u^2 + c4 u w + c5 w^2 to sample points."""
    uv = np.column_stack(((samples - origin) @ e1, (samples - origin) @ e2))
    heights = (samples - origin) @ normal
    design = np.column_stack((np.ones(len(samples)), uv[:, 0], uv[:, 1],
                              uv[:, 0] ** 2, uv[:, 0] * uv[:, 1], uv[:, 1] ** 2))
    coefficients, *_ = np.linalg.lstsq(design, heights, rcond=None)
    return coefficients


def _evaluate(coefficients, u, w):
    c0, c1, c2, c3, c4, c5 = coefficients
    height = c0 + c1 * u + c2 * w + c3 * u * u + c4 * u * w + c5 * w * w
    slope_u = c1 + 2 * c3 * u + c4 * w
    slope_w = c2 + c4 * u + 2 * c5 * w
    return height, slope_u, slope_w


def cap_openings(mesh: Mesh) -> Mesh:
    """Cap boundary loops with normal- and trend-aware patches; keep designed openings."""
    faces = mesh.faces
    if not len(faces):
        return mesh
    points = mesh.points
    normals = face_normals(points, faces)
    span = max(float(np.ptp(points, axis=0).max()), 1e-300)
    added_points = []
    added_faces = []
    for loop, forward, incidence in _boundary_loops(faces):
        loop_points = points[loop]
        normal = np.zeros(3)
        for index in range(len(loop)):
            a, b = loop_points[index], loop_points[(index + 1) % len(loop)]
            normal += np.array([(a[1] - b[1]) * (a[2] + b[2]),
                                (a[2] - b[2]) * (a[0] + b[0]),
                                (a[0] - b[0]) * (a[1] + b[1])])
        length = float(np.linalg.norm(normal))
        if length <= 1e-12:
            continue
        normal /= length
        adjacent_faces = []
        for index in range(len(loop)):
            a, b = loop[index], loop[(index + 1) % len(loop)]
            key = (a, b) if a < b else (b, a)
            adjacent_faces.append(incidence[key][0][0])
        adjacent = normals[adjacent_faces]
        reverse = all(forward)
        cap_normal = -normal if reverse else normal
        agreement = float(np.mean(adjacent @ cap_normal))
        if agreement < -0.5:
            continue  # a folded-back cap, not a hole fill
        # Designed planar opening: loop and its whole neighbourhood are coplanar.
        loop_planar = float(np.abs((loop_points - loop_points[0]) @ normal).max()) <= 1e-6 * span
        flat_surround = loop_planar
        if flat_surround:
            for face in adjacent_faces:
                vertices = points[faces[face]]
                if float(np.abs((vertices - loop_points[0]) @ normal).max()) > 1e-6 * span:
                    flat_surround = False
                    break
                if abs(float(normals[face] @ normal)) < 0.999:
                    flat_surround = False
                    break
        if flat_surround:
            continue  # window / porthole / doorway: a normal feature, leave it open
        axis = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(normal, axis)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(normal, e1)
        origin = loop_points.mean(axis=0)
        coordinates = np.column_stack(((loop_points - origin) @ e1, (loop_points - origin) @ e2))
        try:
            triangles = mapbox_earcut.triangulate_float64(
                coordinates.astype(np.float64), np.array([len(loop)], dtype=np.uint32)).reshape(-1, 3)
        except (ValueError, RuntimeError):
            continue
        if not len(triangles):
            continue
        existing_edges = {tuple(sorted((int(a), int(b)))) for a, b in edges(faces)}
        loop_edges = {tuple(sorted((loop[i], loop[(i + 1) % len(loop)]))) for i in range(len(loop))}
        valid = True
        for triangle in triangles:
            for i in range(3):
                edge = tuple(sorted((loop[int(triangle[i])], loop[int(triangle[(i + 1) % 3])])))
                if edge not in loop_edges and edge in existing_edges:
                    valid = False
                    break
            if not valid:
                break
        if not valid:
            continue
        # Surrounding sample points: the vertices of the faces that border the loop
        # (the loop vertices plus their neighbours in the sheet).  They define the
        # local surface and its normal trend.
        sample_ids = np.unique(faces[adjacent_faces])
        samples = points[sample_ids]
        coefficients = _local_surface(samples, origin, e1, e2, cap_normal)
        local_points = []
        local_faces = []
        for triangle in triangles:
            base = [loop[int(index)] for index in triangle]
            if reverse:
                base = base[::-1]
            triangle_points = points[base]
            centre = triangle_points.mean(axis=0)
            u = float((centre - origin) @ e1)
            w = float((centre - origin) @ e2)
            height, slope_u, slope_w = _evaluate(coefficients, u, w)
            middle = origin + u * e1 + w * e2 + height * cap_normal
            middle_index = len(points) + len(added_points) + len(local_points)
            local_points.append(middle)
            local_faces.extend(((base[0], base[1], middle_index),
                                (base[1], base[2], middle_index),
                                (base[2], base[0], middle_index)))
            # Normal of the fitted surface at this spot must agree with the new faces.
            fitted = cap_normal - slope_u * e1 - slope_w * e2
            fitted /= max(float(np.linalg.norm(fitted)), 1e-30)
            face_normal = np.cross(points[base[1]] - points[base[0]],
                                   points[base[2]] - points[base[0]])
            face_normal /= max(float(np.linalg.norm(face_normal)), 1e-30)
            if float(face_normal @ fitted) < 0.0:
                valid = False
                break
        if not valid:
            continue
        added_points.extend(local_points)
        added_faces.extend(local_faces)
    if not added_faces:
        return mesh
    all_points = np.vstack((points, np.asarray(added_points, dtype=np.float64))) if added_points else points
    return Mesh(all_points, np.vstack((faces, np.asarray(added_faces, dtype=np.int64))))
