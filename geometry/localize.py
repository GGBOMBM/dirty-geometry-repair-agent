"""Locate repair evidence in snapshot-local face and vertex index space."""

from collections import Counter, defaultdict
from heapq import nsmallest

import numpy as np
from igl import tri_tri_intersection_test_3d
from shapely.geometry import Polygon

from .fidelity import source_transform
from .mesh import Mesh, degenerate_mask, nonmanifold_vertex_count
from .repair_evidence import winding_cycles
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


def face_normals(points, faces):
    """Unit normal per triangle (zero for degenerate triangles)."""
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    return normals / lengths[:, None]


def boundary_regions(incidence, points, vertex_keys=None, face_normals=None, faces=None):
    """Summarize each boundary loop. Callers that already deduplicated the point
    array pass ``vertex_keys`` to avoid repeating the same lexicographic sort.
    With ``face_normals`` (unit normal per face) every closed, consistently wound,
    simple loop also reports its oriented cap normal, how that normal agrees with
    the faces that border the loop, how the surrounding normals vary along the loop
    (spread and a linear normal-trend fit), and whether the whole neighbourhood is
    coplanar with the loop (``design_like``: a designed planar opening such as a
    window or porthole that must not be closed)."""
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
        evidence = {
            "edge_count": len(border), "vertex_count": len(vertices), "closed_loop": closed,
            "consistent_winding": directed, "coincident_boundary_edges": matching_edges,
            "edge_vertex_ids": sorted(border)[:32],
        }
        if face_normals is not None and closed and directed and len(border) == len(vertices):
            start = min(vertices)
            loop = [start]
            previous, current = None, start
            while True:
                following = next(vertex for vertex in graph[current] if vertex != previous)
                if following == start:
                    break
                loop.append(following)
                previous, current = current, following
            if len(loop) == len(vertices):
                loop_points = points[loop]
                normal = np.zeros(3)
                for index in range(len(loop)):
                    a, b = loop_points[index], loop_points[(index + 1) % len(loop)]
                    normal += np.array([(a[1] - b[1]) * (a[2] + b[2]),
                                        (a[2] - b[2]) * (a[0] + b[0]),
                                        (a[0] - b[0]) * (a[1] + b[1])])
                length = float(np.linalg.norm(normal))
                if length > 1e-12:
                    normal /= length
                    flags = []
                    adjacent = []
                    for index in range(len(loop)):
                        a, b = loop[index], loop[(index + 1) % len(loop)]
                        key = (a, b) if a < b else (b, a)
                        face, direction = incidence[key][0]
                        flags.append(direction if a < b else not direction)
                        adjacent.append(face_normals[face])
                    if all(flags) or not any(flags):
                        # Same orientation rule as close_boundary_loops: the cap normal
                        # is -Newell when the boundary edges follow the loop order.
                        cap = -normal if all(flags) else normal
                        dots = np.asarray(adjacent) @ cap
                        adjacent_faces = []
                        for index in range(len(loop)):
                            a, b = loop[index], loop[(index + 1) % len(loop)]
                            key = (a, b) if a < b else (b, a)
                            adjacent_faces.append(incidence[key][0][0])
                        stats = {
                            "cap_normal": [round(float(value), 4) for value in cap],
                            "normal_agreement_mean": round(float(dots.mean()), 3),
                            "normal_agreement_min": round(float(dots.min()), 3),
                        }
                        normal_array = np.asarray(adjacent)
                        cosine = normal_array @ normal_array.T
                        stats["normal_spread_deg"] = round(
                            float(np.degrees(np.arccos(np.clip(cosine.min(), -1.0, 1.0)))), 2)
                        if faces is not None:
                            span = max(float(np.ptp(points, axis=0).max()), 1e-300)
                            loop_flat = float(np.abs((loop_points - loop_points[0]) @ normal).max())
                            flat_faces = True
                            for face in adjacent_faces:
                                vertices3 = points[faces[face]]
                                if float(np.abs((vertices3 - loop_points[0]) @ normal).max()) > 1e-6 * span:
                                    flat_faces = False
                                    break
                                if abs(float(face_normals[face] @ normal)) < 0.999:
                                    flat_faces = False
                                    break
                            stats["loop_planar"] = bool(loop_flat <= 1e-6 * span)
                            stats["planar_surround"] = bool(flat_faces and stats["loop_planar"])
                            stats["design_like"] = bool(stats["planar_surround"])
                            if len(adjacent_faces) >= 3:
                                centroids = np.asarray([points[faces[face]].mean(axis=0)
                                                        for face in adjacent_faces])
                                offset = centroids - centroids.mean(axis=0)
                                target = normal_array - normal_array.mean(axis=0)
                                gradient, *_ = np.linalg.lstsq(offset, target, rcond=None)
                                predicted = normal_array.mean(axis=0) + offset @ gradient
                                residual = float(np.sqrt(np.mean(np.sum((normal_array - predicted) ** 2, axis=1))))
                                diameter = float(np.linalg.norm(loop_points.max(axis=0) - loop_points.min(axis=0)))
                                stats["normal_trend_slope_deg"] = round(
                                    float(np.degrees(np.linalg.norm(gradient, ord="fro") * diameter)), 2)
                                stats["normal_trend_residual_deg"] = round(float(np.degrees(residual)), 2)
                                direction = loop_points.mean(axis=0) - centroids.mean(axis=0)
                                ahead = normal_array.mean(axis=0) + direction @ gradient
                                ahead_length = float(np.linalg.norm(ahead))
                                if ahead_length > 1e-12:
                                    stats["normal_trend_prediction_cos"] = round(
                                        float(cap @ (ahead / ahead_length)), 3)
                        evidence.update(stats)
        yield frozenset(vertices), [face for face, _ in neighbors], evidence


def _cap_allowed(evidence: dict) -> bool:
    """The protection the fillers apply, so evidence and tools agree.

    Only designed planar openings are excluded here; the normal agreement is
    reported as evidence for the Planner, not used as a hard gate, because a
    legitimate cap on a shallow convex corner also faces away from its neighbours."""
    return not evidence.get("design_like", False)


def is_small_hole(evidence: dict) -> bool:
    return (evidence["consistent_winding"] and evidence["vertex_count"] in (3, 4)
            and evidence["coincident_boundary_edges"] == 0 and _cap_allowed(evidence))


# A boundary loop CGAL can triangulate. The 64-edge ceiling it used to carry was our
# own guard, not a library limit: PMP::triangulate_hole handles large loops and the
# result is re-validated afterwards. Keep only a sanity cap against absurd fills.
MAX_CGAL_HOLE_EDGES = 4096

# Keep point contacts and very short segments separate from substantial crossings.
# The threshold is relative to the maximum extent of the mesh.
CONTACT_EPSILON = 1e-6


def is_cgal_hole(evidence: dict) -> bool:
    return (evidence["consistent_winding"] and 3 <= evidence["vertex_count"] <= MAX_CGAL_HOLE_EDGES
            and evidence["coincident_boundary_edges"] == 0 and _cap_allowed(evidence))


def intersection_geometry(points, first, second, *, normalize=None):
    """Classify the contact before normalization can perturb near-coincident vertices."""
    a, b = points[first], points[second]
    hit, coplanar, start, end = tri_tri_intersection_test_3d(
        *(vertex[None, :] for vertex in (*a, *b))
    )
    if not hit or coplanar:
        return ("coplanar" if hit else "unresolved"), None
    start, end = start.reshape(3), end.reshape(3)
    if not np.isfinite([start, end]).all():
        return "unresolved", None
    if normalize is not None:
        a, b, start, end = map(normalize, (a, b, start, end))
    normal_a = np.cross(a[1] - a[0], a[2] - a[0])
    normal_b = np.cross(b[1] - b[0], b[2] - b[0])
    scale_a, scale_b = np.linalg.norm(normal_a), np.linalg.norm(normal_b)
    if min(scale_a, scale_b) <= 1e-15:
        return "unresolved", None
    normal_a, normal_b = normal_a / scale_a, normal_b / scale_b
    length = float(np.linalg.norm(end - start))
    kind = "crossing" if length > CONTACT_EPSILON else "point"
    return kind, (start, end, (a - b[0]) @ normal_b, (b - a[0]) @ normal_a)


def intersection_groups(evidence):
    """Summarize groups of pairs linked by shared intersecting triangles."""
    links = [tuple(item["face_ids"]) for item in evidence]
    groups = components((face for pair in links for face in pair), links)
    owners = {face: index for index, group in enumerate(groups) for face in group}
    grouped = [[] for _ in groups]
    for item in evidence:
        grouped[owners[item["face_ids"][0]]].append(item)
    result = []
    for group in grouped:
        longest = max(group, key=lambda item: item["segment_length_normalized"])
        result.append({
            "region_id": longest["region_id"], "face_ids": longest["face_ids"],
            "pair_count": len(group),
            "kinds": dict(Counter(item["intersection_kind"] for item in group)),
            "longest_segment_normalized": longest["segment_length_normalized"],
        })
    return sorted(result, key=lambda item: (-item["longest_segment_normalized"], -item["pair_count"]))[:8]


def describe_intersection_pair(mesh: Mesh, points, normalize, first, second):
    left, right = mesh.faces[[first, second]]
    kind, segment = intersection_geometry(mesh.points, left, right, normalize=normalize)
    result = {"face_ids": [first, second], "kind": kind,
              "shared_vertex_ids": sorted(set(left.tolist()) & set(right.tolist()))}
    if segment is not None:
        start, end, *_ = segment
        result["segment_length_normalized"] = float(np.linalg.norm(end - start))
    if kind == "coplanar":
        a, b = points[left], points[right]
        normal = np.cross(a[1] - a[0], a[2] - a[0])
        axis = int(np.argmax(np.abs(normal)))
        if normal[axis] != 0:
            overlap = Polygon(np.delete(a, axis, axis=1)).intersection(Polygon(np.delete(b, axis, axis=1)))
            result["contact_dimension"] = (2 if overlap.area > 0 else 1 if overlap.length > 0
                                           else -1 if overlap.is_empty else 0)
            result["overlap_area_normalized"] = float(overlap.area * np.linalg.norm(normal) / abs(normal[axis]))
    return result


def component_summary(mesh, points, incidence, groups, owner, pairs):
    summaries = []
    if len(groups) < 2:
        return summaries
    topology = defaultdict(Counter)
    for adjacent in incidence.values():
        stats = topology[owner[adjacent[0][0]]]
        if len(adjacent) == 1:
            stats["open_edges"] += 1
        elif len(adjacent) > 2:
            stats["nonmanifold_edges"] += 1
        elif adjacent[0][1] == adjacent[1][1]:
            stats["reversed_edges"] += 1
    within, between = Counter(), Counter()
    for a, b in pairs:
        first, second = owner[a], owner[b]
        if first == second:
            within[first] += 1
        else:
            between.update((first, second))
    vertex_groups = Counter()
    for group in groups:
        vertex_groups.update(np.unique(mesh.faces[group]).tolist())
    largest = nsmallest(8, enumerate(groups), key=lambda item: (-len(item[1]), item[0]))
    for index, group in largest:
        faces = mesh.faces[group]
        vertices = np.unique(faces)
        bounds = points[vertices]
        stats = topology[index]
        summaries.append({
            "component": index, "seed_face": group[0], "face_count": len(group),
            "open_edges": stats["open_edges"], "nonmanifold_edges": stats["nonmanifold_edges"],
            "reversed_edges": stats["reversed_edges"],
            "nonmanifold_vertices_within_component": nonmanifold_vertex_count(faces),
            "vertices_shared_with_other_components": sum(vertex_groups[v] > 1 for v in vertices),
            "sampled_same_component_pairs": within[index], "sampled_cross_component_pairs": between[index],
            "bounds_normalized": [bounds.min(axis=0).tolist(), bounds.max(axis=0).tolist()],
        })
    return summaries


def localize(mesh: Mesh, intersection_pairs, total_intersections: int, *,
             kind_filter: str | None = None, region_ids: tuple[str, ...] = (),
             offset: int = 0, limit: int = 24) -> dict:
    if not len(mesh.faces):
        return {"regions": [], "total_regions": 0, "fillable_boundary_count": 0,
                "boundary_count": 0, "cgal_fillable_boundary_count": 0,
                "design_like_boundary_count": 0,
                "sampled_intersections": 0, "total_intersections": total_intersections,
                "seam_split_count": 0, "face_components": 0, "cross_component_pairs": 0,
                "same_component_pairs": 0, "region_counts": {}, "matched_regions": 0,
                "junction_candidates": [], "intersection_groups": [], "component_summary": [],
                "winding_cycles": []}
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
    design_like = 0
    counts = Counter()
    matched = 0
    requested = set(region_ids)
    normalize = source_transform(mesh) if len(intersection_pairs) else None

    def add(kind, face_ids, **evidence):
        nonlocal total, matched
        total += 1
        counts[kind] += 1
        region_id = f"R{total}"
        if (kind_filter is not None and kind != kind_filter) or (requested and region_id not in requested):
            return region_id
        matched += 1
        if matched > offset and len(regions) < limit:
            regions.append(_region(points, mesh, kind, face_ids, region_id=region_id, **evidence))
        return region_id

    for seam in seams:
        add("t_junction_seam", [seam.face, *seam.opposing_faces],
            long_edge=[seam.start, seam.end], split_vertex=seam.split_vertex,
            long_edge_face=seam.face, opposing_faces=seam.opposing_faces,
            normalized_offset=seam.normalized_offset, segment_fraction=seam.segment_fraction)

    for vertices, ids, evidence in boundary_regions(incidence, mesh.points, vertex_keys,
                                                    face_normals(mesh.points, mesh.faces), mesh.faces):
        fillable += is_small_hole(evidence)
        cgal_fillable += is_cgal_hole(evidence)
        design_like += bool(evidence.get("design_like", False))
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
    intersection_evidence = []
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
        kind, segment = intersection_geometry(mesh.points, mesh.faces[a], mesh.faces[b], normalize=normalize)
        evidence["intersection_kind"] = kind
        length = 0.0
        if segment is not None:
            start, end, first_offsets, second_offsets = segment
            length = float(np.linalg.norm(end - start))
            evidence["segment_length_normalized"] = round(length, 9)
            evidence["segment_normalized"] = [[round(float(value), 6) for value in start],
                                              [round(float(value), 6) for value in end]]
            evidence["a_vertices_to_b_plane"] = [round(float(value), 6) for value in first_offsets]
            evidence["b_vertices_to_a_plane"] = [round(float(value), 6) for value in second_offsets]
        region_id = add("intersection", [a, b], **evidence)
        intersection_evidence.append({"region_id": region_id, "face_ids": [a, b],
                                      "intersection_kind": kind, "segment_length_normalized": length})
    return {
        "regions": regions, "total_regions": total, "fillable_boundary_count": fillable,
        "boundary_count": boundary_count, "cgal_fillable_boundary_count": cgal_fillable,
        "design_like_boundary_count": design_like,
        "seam_split_count": len(seams),
        "sampled_intersections": len(intersection_pairs), "total_intersections": total_intersections,
        "face_components": len(groups), "cross_component_pairs": cross,
        "component_summary": component_summary(mesh, points, incidence, groups, component, intersection_pairs),
        "same_component_pairs": len(intersection_pairs) - cross,
        "intersection_groups": intersection_groups(intersection_evidence),
        "winding_cycles": winding_cycles(incidence) if counts["winding_conflict"] else [],
        "region_counts": dict(counts), "matched_regions": matched,
        "junction_candidates": [{"edge": list(edge), "incident_face_count": len(adjacent),
                                 "faces_touching_open_edges": -boundary, "faces_in_sampled_intersections": -crossing}
                                for boundary, crossing, edge, adjacent in junctions],
    }
