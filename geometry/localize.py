"""Locate repair evidence in snapshot-local face and vertex index space."""

from collections import Counter, defaultdict
from heapq import nsmallest

import numpy as np

from .mesh import Mesh, degenerate_mask
from .seams import find_seam_splits, surface_incidence
from .topology import components, face_components


def _region(points, mesh, kind, face_ids, **evidence):
    ids = sorted(set(face_ids))
    vertices = np.unique(mesh.faces[ids])
    patch = points[vertices]
    return {
        "kind": kind, "face_count": len(ids), "face_ids": ids[:32],
        "bounds_normalized": [patch.min(axis=0).tolist(), patch.max(axis=0).tolist()],
        **evidence,
    }


def boundary_regions(incidence, points, vertex_keys=None):
    """Summarize each boundary loop. Callers that already deduplicated the point
    array pass ``vertex_keys`` to avoid repeating the same lexicographic sort."""
    if vertex_keys is None:
        _, vertex_keys = np.unique(points, axis=0, return_inverse=True)
    graph = defaultdict(set)
    coincident = defaultdict(int)
    for (a, b), adjacent in incidence.items():
        if len(adjacent) == 1:
            graph[a].add(b)
            graph[b].add(a)
            coincident[tuple(sorted((vertex_keys[a], vertex_keys[b])))] += 1
    links = ((a, b) for a, adjacent in graph.items() for b in adjacent if a < b)
    for vertices in components(sorted(graph), links):
        border = [(a, b) for a in vertices for b in graph[a] if a < b]
        neighbors = [incidence[edge][0] for edge in border]
        outgoing = defaultdict(int)
        for (a, b), (_, forward) in zip(border, neighbors, strict=False):
            outgoing[a if forward else b] += 1
        closed = all(len(graph[v]) == 2 for v in vertices)
        directed = closed and all(outgoing[v] == 1 for v in vertices)
        matching_edges = 0
        for a, b in border:
            key = tuple(sorted((vertex_keys[a], vertex_keys[b])))
            matching_edges += coincident[key] > 1
        yield frozenset(vertices), [face for face, _ in neighbors], {
            "edge_count": len(border), "vertex_count": len(vertices), "closed_loop": closed,
            "consistent_winding": directed, "coincident_boundary_edges": matching_edges,
            "edge_vertex_ids": sorted(border)[:32],
        }


def is_small_hole(evidence: dict) -> bool:
    return (evidence["consistent_winding"] and evidence["vertex_count"] in (3, 4)
            and evidence["coincident_boundary_edges"] == 0)


# A boundary loop CGAL can triangulate. The 64-edge ceiling it used to carry was our
# own guard, not a library limit: PMP::triangulate_hole handles large loops and the
# result is re-validated afterwards. Keep only a sanity cap against absurd fills.
MAX_CGAL_HOLE_EDGES = 4096

# A crossing shorter than this (in units of the bounding-box diagonal) is a vertex
# contact: the two faces meet at a point, typically because two vertices ended up a
# few ulps apart. Labelling it separately keeps the planner from treating it as an
# interpenetration that has to be cut out.
CONTACT_EPSILON = 1e-6


def is_cgal_hole(evidence: dict) -> bool:
    return (evidence["consistent_winding"] and 3 <= evidence["vertex_count"] <= MAX_CGAL_HOLE_EDGES
            and evidence["coincident_boundary_edges"] == 0)


def _clip_line(triangle, normal, origin, direction):
    """The interval of t where origin + t*direction lies inside a triangle."""
    low, high = -np.inf, np.inf
    for index in range(3):
        start, end = triangle[index], triangle[(index + 1) % 3]
        edge = end - start
        offset = float(np.cross(edge, origin - start) @ normal)
        slope = float(np.cross(edge, direction) @ normal)
        if abs(slope) <= 1e-14:
            if offset < -1e-12:
                return None
            continue
        bound = -offset / slope
        if slope > 0:
            low = max(low, bound)
        else:
            high = min(high, bound)
    return None if high < low else (low, high)


def intersection_segment(points, first, second):
    """Where two triangles cross, in the coordinates the caller passes.

    Returns (start, end, first_offsets, second_offsets): the segment's endpoints and,
    for each triangle, the signed distances of its three vertices from the other
    triangle's plane. Returns None for parallel or coplanar triangles, which are not
    a transversal crossing. The evidence is normalised by the caller, so both the
    endpoints and the offsets share the unit of the region's bounds.
    """
    a, b = points[first], points[second]
    normal_a = np.cross(a[1] - a[0], a[2] - a[0])
    normal_b = np.cross(b[1] - b[0], b[2] - b[0])
    scale_a, scale_b = float(np.linalg.norm(normal_a)), float(np.linalg.norm(normal_b))
    if scale_a <= 1e-15 or scale_b <= 1e-15:
        return None
    normal_a, normal_b = normal_a / scale_a, normal_b / scale_b
    direction = np.cross(normal_a, normal_b)
    span = float(np.linalg.norm(direction))
    if span <= 1e-12:
        return None
    direction = direction / span
    height_a, height_b = float(normal_a @ a[0]), float(normal_b @ b[0])
    # With a unit direction, n_a · (n_b x direction) is |n_a x n_b|, not 1; the
    # plane equations only hold when the point is divided by that span.
    origin = (height_a * np.cross(normal_b, direction) + height_b * np.cross(direction, normal_a)) / span
    first_span = _clip_line(a, normal_a, origin, direction)
    second_span = _clip_line(b, normal_b, origin, direction)
    if first_span is None or second_span is None:
        return None
    low, high = max(first_span[0], second_span[0]), min(first_span[1], second_span[1])
    if high < low - 1e-12:
        return None
    return (origin + low * direction, origin + high * direction,
            a @ normal_b - height_b, b @ normal_a - height_a)


def localize(mesh: Mesh, intersection_pairs, total_intersections: int, *,
             kind_filter: str | None = None, region_ids: tuple[str, ...] = (),
             offset: int = 0, limit: int = 24) -> dict:
    if not len(mesh.faces):
        return {"regions": [], "total_regions": 0, "fillable_boundary_count": 0,
                "boundary_count": 0, "cgal_fillable_boundary_count": 0,
                "sampled_intersections": 0, "total_intersections": total_intersections,
                "seam_split_count": 0, "face_components": 0, "cross_component_pairs": 0,
                "same_component_pairs": 0, "region_counts": {}, "matched_regions": 0,
                "junction_candidates": []}
    points = mesh.normalized()
    degenerate = degenerate_mask(points, mesh.faces)
    incidence = surface_incidence(mesh.faces, points, degenerate=degenerate)
    groups = face_components(incidence)
    component = {face: index for index, group in enumerate(groups) for face in group}
    cross = 0
    seams = find_seam_splits(points, incidence)
    seam_starts = defaultdict(int)
    for seam in seams:
        seam_starts[seam.start] += 3
    _, vertex_keys = np.unique(mesh.points, axis=0, return_inverse=True)
    regions, total, fillable, boundary_count, cgal_fillable = [], 0, 0, 0, 0
    counts = Counter()
    matched = 0
    requested = set(region_ids)

    def add(kind, face_ids, **evidence):
        nonlocal total, matched
        total += 1
        counts[kind] += 1
        region_id = f"R{total}"
        if (kind_filter is not None and kind != kind_filter) or (requested and region_id not in requested):
            return
        matched += 1
        if matched > offset and len(regions) < limit:
            regions.append(_region(points, mesh, kind, face_ids, region_id=region_id, **evidence))

    for seam in seams:
        add("t_junction_seam", [seam.face, *seam.opposing_faces],
            long_edge=[seam.start, seam.end], split_vertex=seam.split_vertex,
            long_edge_face=seam.face, opposing_faces=seam.opposing_faces,
            normalized_offset=seam.normalized_offset, segment_fraction=seam.segment_fraction)

    for vertices, ids, evidence in boundary_regions(incidence, mesh.points, vertex_keys):
        fillable += is_small_hole(evidence)
        cgal_fillable += is_cgal_hole(evidence)
        boundary_count += 1
        add("boundary", ids, t_junction_edge_count=sum(seam_starts[v] for v in vertices), **evidence)

    boundary_faces = {items[0][0] for items in incidence.values() if len(items) == 1}
    crossing_faces = {face for pair in intersection_pairs for face in pair}
    junctions = nsmallest(3, (
        (-sum(face in boundary_faces for face, _ in adjacent),
         -sum(face in crossing_faces for face, _ in adjacent), edge, adjacent)
        for edge, adjacent in incidence.items()
        if len(adjacent) > 2 and any(face in boundary_faces or face in crossing_faces for face, _ in adjacent)
    ))
    for kind, match in (
        ("nonmanifold", lambda incident: len(incident) > 2),
        ("winding_conflict", lambda incident: len(incident) == 2 and incident[0][1] == incident[1][1]),
    ):
        for edge, adjacent in incidence.items():
            if match(adjacent):
                add(kind, [face for face, _ in adjacent], edge_vertex_ids=[edge])
    duplicate = defaultdict(list)
    for index, face in enumerate(mesh.faces.tolist()):
        duplicate[tuple(sorted(face))].append(index)
    for ids in duplicate.values():
        if len(ids) > 1:
            add("duplicate_faces", ids)
    for face in np.flatnonzero(degenerate).tolist():
        add("degenerate_face", [face])
    for a, b in intersection_pairs:
        coincident_faces = sorted(vertex_keys[mesh.faces[a]]) == sorted(vertex_keys[mesh.faces[b]])
        different_shell = component[a] != component[b]
        cross += different_shell
        evidence = {"exact_coincidence": coincident_faces,
                    "face_components": [component[a], component[b]],
                    "cross_component": different_shell}
        vertices_a, vertices_b = mesh.faces[a].tolist(), mesh.faces[b].tolist()
        shared = sorted(set(vertices_a) & set(vertices_b))
        evidence["shared_vertex_count"] = len(shared)
        evidence["shared_vertex_ids"] = shared
        # Vertex incidence and the exact nearest pair are what separate a point
        # contact at a shared vertex from a near-coincident pair of vertices that
        # only looks coincident at the rounded precision of the segment endpoints.
        evidence["a_vertex_ids"] = vertices_a
        evidence["b_vertex_ids"] = vertices_b
        gaps = np.linalg.norm(points[vertices_a][:, None, :] - points[vertices_b][None, :, :], axis=2)
        first, second = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
        evidence["nearest_vertex_pair"] = {
            "a_vertex": vertices_a[first],
            "b_vertex": vertices_b[second],
            "distance_normalized": float(gaps[first, second]),
            "a_position_normalized": [float(value) for value in points[vertices_a[first]]],
            "b_position_normalized": [float(value) for value in points[vertices_b[second]]],
        }
        segment = intersection_segment(points, mesh.faces[a], mesh.faces[b])
        if segment is None:
            evidence["intersection_kind"] = "coplanar"
        else:
            start, end, first_offsets, second_offsets = segment
            length = float(np.linalg.norm(end - start))
            evidence["intersection_kind"] = "crossing" if length > CONTACT_EPSILON else "point"
            evidence["segment_length_normalized"] = round(length, 9)
            evidence["segment_normalized"] = [[round(float(value), 6) for value in start],
                                              [round(float(value), 6) for value in end]]
            evidence["a_vertices_to_b_plane"] = [round(float(value), 6) for value in first_offsets]
            evidence["b_vertices_to_a_plane"] = [round(float(value), 6) for value in second_offsets]
        add("intersection", [a, b], **evidence)
    return {
        "regions": regions, "total_regions": total, "fillable_boundary_count": fillable,
        "boundary_count": boundary_count, "cgal_fillable_boundary_count": cgal_fillable,
        "seam_split_count": len(seams),
        "sampled_intersections": len(intersection_pairs), "total_intersections": total_intersections,
        "face_components": len(groups), "cross_component_pairs": cross,
        "same_component_pairs": len(intersection_pairs) - cross,
        "region_counts": dict(counts), "matched_regions": matched,
        "junction_candidates": [{"edge": list(edge), "incident_face_count": len(adjacent),
                                 "faces_touching_open_edges": -boundary, "faces_in_sampled_intersections": -crossing}
                                for boundary, crossing, edge, adjacent in junctions],
    }
