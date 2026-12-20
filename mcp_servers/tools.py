from __future__ import annotations

from collections import defaultdict
from importlib.metadata import version

import numpy as np
from trimesh import Trimesh, repair

from geometry.localize import boundary_regions, face_normals, is_small_hole
from geometry.mesh import Mesh, degenerate_mask, edges
from geometry.openings import cap_openings
from geometry.rebuild import voxel_rebuild
from geometry.seams import find_seam_splits, surface_incidence
from geometry.topology import face_components


def cleanup(mesh: Mesh) -> Mesh:
    _, first, remap = np.unique(mesh.points, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    inverse_order = np.argsort(order)
    points = mesh.points[first[order]]
    faces = inverse_order[remap][mesh.faces]
    faces = faces[~degenerate_mask(Mesh(points, faces).normalized(), faces)]
    surface = Trimesh(vertices=points, faces=faces, process=False)
    surface.update_faces(surface.unique_faces())
    surface.remove_unreferenced_vertices()
    return Mesh(np.asarray(surface.vertices), np.asarray(surface.faces))


class WindingConflict(ValueError):
    pass


def orient(mesh: Mesh) -> Mesh:
    surface = Trimesh(vertices=mesh.points, faces=mesh.faces.copy(), process=False)
    repair.fix_winding(surface)
    faces = np.asarray(surface.faces)
    if any(len(items) == 2 and items[0][1] == items[1][1] for items in edges(faces).values()):
        raise WindingConflict("Surface has contradictory orientation constraints")
    return Mesh(mesh.points, faces)


def orient_components(mesh: Mesh) -> Mesh:
    """Reorient edge-connected components independently, keeping conflicting ones intact."""
    incidence = edges(mesh.faces)
    conflicts = {items[0][0] for items in incidence.values() if len(items) == 2 and items[0][1] == items[1][1]}
    faces = mesh.faces.copy()
    for group in face_components(incidence, range(len(faces))):
        if conflicts.isdisjoint(group):
            continue
        used, remap = np.unique(faces[group], return_inverse=True)
        try:
            repaired = orient(Mesh(mesh.points[used], remap.reshape(-1, 3)))
        except WindingConflict:
            continue
        faces[group] = used[repaired.faces]
    return Mesh(mesh.points, faces)


def orient_min_conflict(mesh: Mesh) -> Mesh:
    """Flip faces to minimize conflicting shared-edge winding constraints.

    The mesh may be non-orientable or contain contradictory constraints: unlike
    ``orient`` this never raises.  It solves the parity constraint on a spanning
    forest and then greedily flips single faces while that decreases the number of
    conflicting shared edges, so the result is a deterministic local optimum and can
    never have more conflicts than the input.
    """
    count = len(mesh.faces)
    if not count:
        return mesh
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(count)]
    for items in edges(mesh.faces).values():
        if len(items) != 2:
            continue
        (first, first_direction), (second, second_direction) = items
        if first == second:
            continue
        parity = int(first_direction == second_direction)
        adjacency[first].append((second, parity))
        adjacency[second].append((first, parity))
    flips = [-1] * count
    for start in range(count):
        if flips[start] != -1:
            continue
        flips[start] = 0
        stack = [start]
        while stack:
            current = stack.pop()
            for other, parity in adjacency[current]:
                if flips[other] == -1:
                    flips[other] = flips[current] ^ parity
                    stack.append(other)
    for _ in range(100):
        changed = False
        for face in range(count):
            gain = 0
            for other, parity in adjacency[face]:
                before = (flips[face] ^ flips[other]) != parity
                after = ((flips[face] ^ 1) ^ flips[other]) != parity
                gain += int(before) - int(after)
            if gain > 0:
                flips[face] ^= 1
                changed = True
        if not changed:
            break
    faces = mesh.faces.copy()
    flipped = np.asarray(flips, dtype=bool)
    faces[flipped] = faces[flipped][:, ::-1]
    return Mesh(mesh.points.copy(), faces)


def align_t_junction_seams(mesh: Mesh) -> Mesh:
    if not len(mesh.faces):
        return mesh
    points = mesh.normalized()
    splits = find_seam_splits(points, surface_incidence(mesh.faces, points))
    if not splits:
        return mesh
    patches = defaultdict(list)
    for split in splits:
        if split.face not in patches:
            patches[split.face].append(mesh.faces[split.face].tolist())
        triangles = patches[split.face]
        for index, triangle in enumerate(triangles):
            for i in range(3):
                a, b, c = triangle[i:] + triangle[:i]
                if (a, b) == (split.start, split.end):
                    triangles[index] = [a, split.split_vertex, c]
                    triangles.append([split.split_vertex, b, c])
                    break
            else:
                continue
            break
        else:
            raise ValueError("Expected open edge was not found in its incident face")
    faces = mesh.faces.copy()
    extra = []
    for index, triangles in patches.items():
        faces[index] = triangles[0]
        extra.extend(triangles[1:])
    result = np.vstack((faces, extra))
    if np.any(degenerate_mask(points, np.asarray([t for patch in patches.values() for t in patch]))):
        raise ValueError("Seam alignment would produce a degenerate triangle")
    return Mesh(mesh.points, result)


def close_boundary_loops(mesh: Mesh) -> Mesh:
    """Cap every simple, consistently wound boundary loop, whatever its length.

    ``fill_small_holes`` caps 3-4 vertex loops only and CGAL hole filling is all-or-nothing
    (one unusable loop rejects the whole call). This operator caps each usable loop on its
    own with a planar projection + earcut; branched loops, loops with coincident border
    edges and loops whose boundary directions are inconsistent are left untouched so no
    new winding conflict is introduced. Added caps keep the existing surface, so the
    one-sided acceptance agreement is unaffected.
    """
    import mapbox_earcut

    points = mesh.normalized()
    faces = mesh.faces
    if not len(faces):
        return mesh
    surface_normals = face_normals(mesh.points, faces)
    incidence = edges(faces)
    adjacency = defaultdict(set)
    for (a, b), items in incidence.items():
        if len(items) == 1:
            adjacency[a].add(b)
            adjacency[b].add(a)
    seen = set()
    caps = []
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
        loop_points = points[loop]
        normal = np.zeros(3)
        for index in range(len(loop)):
            a, b = loop_points[index], loop_points[(index + 1) % len(loop)]
            normal += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]),
                                (a[0] - b[0]) * (a[1] + b[1])])
        length = float(np.linalg.norm(normal))
        if length <= 1e-12:
            continue
        normal /= length
        span = max(float(np.ptp(points, axis=0).max()), 1e-300)
        if float(np.abs((loop_points - loop_points[0]) @ normal).max()) > 1e-6 * span:
            continue  # a non-planar loop would fold a projected cap; leave it for a seam/closure kernel
        surrounding = []
        for index in range(len(loop)):
            a, b = loop[index], loop[(index + 1) % len(loop)]
            key = (a, b) if a < b else (b, a)
            surrounding.append(incidence[key][0][0])
        if all(float(np.abs((points[faces[face]] - loop_points[0]) @ normal).max()) <= 1e-6 * span
               and abs(float(surface_normals[face] @ normal)) >= 0.999 for face in surrounding):
            # The whole neighbourhood is coplanar with the loop: a designed planar
            # opening (window, porthole, doorway). Filling it would erase a normal
            # feature; leave it open.
            continue
        loop_edges = {tuple(sorted((loop[i], loop[(i + 1) % len(loop)]))) for i in range(len(loop))}
        existing = {tuple(sorted((int(a), int(b)))) for a, b in edges(faces)}
        axis = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(normal, axis)
        u /= np.linalg.norm(u)
        w = np.cross(normal, u)
        local = loop_points - loop_points[0]
        coordinates = np.column_stack((local @ u, local @ w)).astype(np.float64)
        try:
            triangles = mapbox_earcut.triangulate_float64(
                coordinates, np.array([len(loop)], dtype=np.uint32)).reshape(-1, 3)
        except (ValueError, RuntimeError):
            continue
        if not len(triangles):
            continue
        cap_edges = set()
        valid = True
        for triangle in triangles:
            for i in range(3):
                edge = tuple(sorted((loop[int(triangle[i])], loop[int(triangle[(i + 1) % 3])])))
                if edge not in loop_edges and edge in existing:
                    valid = False
                    break
                cap_edges.add(edge)
            if not valid:
                break
        if not valid:
            continue  # the cap would reuse an interior edge and create a nonmanifold edge
        reverse = all(forward)
        oriented = []
        for triangle in triangles:
            patch = [loop[index] for index in triangle]
            oriented.append(patch[::-1] if reverse else patch)
        # Cap normal compared with the faces around the loop: a cap that points
        # against the surrounding sheet folds the surface back instead of filling
        # the hole. Convex corners (box/tetra holes) legitimately score near zero
        # or slightly negative; only a strongly opposed cap is refused.
        cap_points = mesh.points[np.asarray(oriented)]
        cap_normal = np.cross(cap_points[:, 1] - cap_points[:, 0],
                              cap_points[:, 2] - cap_points[:, 0]).sum(axis=0)
        cap_length = float(np.linalg.norm(cap_normal))
        if cap_length > 0:
            adjacent = []
            for index in range(len(loop)):
                a, b = loop[index], loop[(index + 1) % len(loop)]
                key = (a, b) if a < b else (b, a)
                adjacent.append(surface_normals[incidence[key][0][0]])
            agreement = float(np.mean(np.asarray(adjacent) @ (cap_normal / cap_length)))
            if agreement < -0.5:
                continue
        caps.extend(oriented)
    if not caps:
        return mesh
    return Mesh(mesh.points, np.vstack((faces, np.asarray(caps, dtype=np.int64))))


def fill_small_holes(mesh: Mesh) -> Mesh:
    valid = ~degenerate_mask(mesh.normalized(), mesh.faces)
    valid_faces = mesh.faces[valid]
    incidence = edges(valid_faces)
    surface_normals = face_normals(mesh.points, valid_faces)
    eligible = {vertices for vertices, _, evidence in boundary_regions(
                    incidence, mesh.points, face_normals=surface_normals, faces=valid_faces)
                if is_small_hole(evidence) and evidence.get("normal_agreement_mean", 0.0) >= -0.5
                and not evidence.get("design_like", False)}
    if not eligible:
        return mesh
    surface = Trimesh(vertices=mesh.points, faces=mesh.faces[valid].copy(), process=False)
    original_count = len(surface.faces)
    repair.fill_holes(surface)
    owner = {vertex: ring for ring in eligible for vertex in ring}
    patches = [face for face in surface.faces[original_count:]
               if (ring := owner.get(int(face[0]))) and all(int(v) in ring for v in face)]
    return Mesh(mesh.points, np.vstack((mesh.faces, patches))) if patches else mesh


def remove_flaps(mesh: Mesh) -> Mesh:
    incidence = edges(mesh.faces)
    boundary_counts = np.zeros(len(mesh.faces), dtype=int)
    overloaded = set()
    for items in incidence.values():
        if len(items) == 1:
            boundary_counts[items[0][0]] += 1
        elif len(items) > 2:
            overloaded.update(face for face, _ in items)
    remove = [face for face in overloaded if boundary_counts[face] == 2]
    keep = np.ones(len(mesh.faces), dtype=bool)
    keep[remove] = False
    return Mesh(mesh.points, mesh.faces[keep])


def remove_flat_shells(mesh: Mesh) -> Mesh:
    """Drop flat sliver shells that sit among real (non-flat) surface.

    Isolated two-sided flat strips are common leftovers of split CAD/scan layers. They
    overlap each other and the solid and can account for most intersection pairs even
    though they carry only a few percent of the area. A sliver shell is removed when it
    is planar (zero thickness), its area is at most 1% of the total surface, and
    non-flat shells own at least half of the area (so a flat sheet model is untouched).
    The acceptance guard ignores disappeared source shells under 1% area, so this does
    not weaken fidelity for the real object.
    """
    points = mesh.normalized()
    faces = mesh.faces
    if not len(faces):
        return mesh
    components = list(face_components(edges(faces), range(len(faces))))
    if len(components) < 2:
        return mesh
    triangles = points[faces]
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                          triangles[:, 2] - triangles[:, 0]), axis=1)
    total = float(areas.sum())
    if total <= 0:
        return mesh
    span = max(float(np.ptp(points, axis=0).max()), 1e-300)
    shells = []
    non_flat_area = 0.0
    for component in components:
        group = np.asarray(sorted(component), dtype=np.int64)
        vertices = np.unique(faces[group])
        if len(vertices) <= 2:
            flat = True
        else:
            centered = points[vertices] - points[vertices].mean(axis=0)
            _, _, vectors = np.linalg.svd(centered, full_matrices=False)
            flat = float(np.abs(centered @ vectors[-1]).max()) <= 1e-9 * span
        area = float(areas[group].sum())
        shells.append((group, flat, area))
        if not flat:
            non_flat_area += area
    if non_flat_area < 0.5 * total:
        return mesh
    keep = np.ones(len(faces), dtype=bool)
    removed = 0
    for group, flat, area in shells:
        if flat and 0 < area <= 0.01 * total:
            keep[group] = False
            removed += len(group)
    if not removed:
        return mesh
    return Mesh(mesh.points, faces[keep])


def manifold_merge(mesh: Mesh) -> Mesh:
    import manifold3d as m

    source = m.Mesh64(np.ascontiguousarray(mesh.points, dtype=np.float64),
                      np.ascontiguousarray(mesh.faces, dtype=np.uint64))
    source.merge()
    solid = m.Manifold(source)
    if solid.status() != m.Error.NoError or solid.is_empty():
        raise ValueError(f"Manifold rejected mesh: {solid.status()}")
    result = solid.to_mesh64()
    return Mesh(result.vert_properties[:, :3], result.tri_verts)


def manifold_union_components(mesh: Mesh) -> Mesh:
    """Union the closed shells of a multi-component mesh into one solid.

    Real models showed that most "self-intersections" can be between separate closed
    shells of one object, not local folds: hundreds of pairs at once.  Unions remove
    those whole overlaps in one step and drop hidden interior surface (accepted when
    the remaining surface lies on the input).  Before the closure test, degenerate and
    exact duplicate faces are dropped because they distort per-shell edge incidence.
    Then per shell:

    * a flat shell (zero thickness) cannot bound a solid and is skipped;
    * a non-flat open or inconsistently wound shell is an error, not silently dropped:
      the caller must clean it up or close its seams first;
    * an inward-wound shell (negative signed volume) is flipped outward;
    * a shell Manifold rejects is an error.

    The remaining solids are added together.
    """
    import manifold3d as m

    normalized = mesh.normalized()
    valid = ~degenerate_mask(normalized, mesh.faces)
    faces = mesh.faces[valid]
    keys = np.sort(faces, axis=1)
    _, keep = np.unique(keys, axis=0, return_index=True)
    faces = faces[np.sort(keep)]
    span = max(float(np.ptp(normalized, axis=0).max()), 1e-300)
    solids = []
    for component in face_components(edges(faces), range(len(faces))):
        group = np.asarray(sorted(component), dtype=np.int64)
        shell = faces[group]
        points = normalized[np.unique(shell)]
        if len(points) <= 2:
            continue  # a few collinear points cannot bound a solid
        centered = points - points.mean(axis=0)
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
        if float(np.abs(centered @ vectors[-1]).max()) <= 1e-9 * span:
            continue  # flat shell, zero thickness
        local = edges(shell)
        if any(len(items) != 2 or items[0][1] == items[1][1] for items in local.values()):
            raise ValueError(
                f"Component union requires closed, consistently wound shells; a shell of {len(shell)} "
                "faces is open or non-manifold (clean up degenerate/duplicate faces or close seams first)")
        triangles = normalized[shell]
        signed = float(np.einsum("ij,ij->", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6.0)
        if abs(signed) <= 1e-12:
            continue
        if signed < 0:
            shell = shell[:, ::-1]
        used, remap = np.unique(shell, return_inverse=True)
        shell = remap.reshape(-1, 3)
        solid = m.Manifold(m.Mesh64(np.ascontiguousarray(mesh.points[used], dtype=np.float64),
                                    np.ascontiguousarray(shell, dtype=np.uint64)))
        if solid.status() != m.Error.NoError or solid.is_empty():
            raise ValueError(f"Manifold rejected a shell of {len(shell)} faces: {solid.status()}")
        solids.append(solid)
    if len(solids) < 2:
        raise ValueError("Union requires at least two closed shells")
    result = m.Manifold.batch_boolean(solids, m.OpType.Add)
    if result.status() != m.Error.NoError or result.is_empty():
        raise ValueError(f"Manifold union failed: {result.status()}")
    output = result.to_mesh64()
    return Mesh(output.vert_properties[:, :3], output.tri_verts)

TOOLS = {
    "cleanup": (cleanup, "trimesh"),
    "orient": (orient, "trimesh"),
    "orient_components": (orient_components, "trimesh"),
    "orient_min_conflict": (orient_min_conflict, "numpy"),
    "remove_flaps": (remove_flaps, "numpy"),
    "fill_small_holes": (fill_small_holes, "trimesh"),
    "close_boundary_loops": (close_boundary_loops, "numpy"),
    "cap_openings": (cap_openings, "mapbox_earcut"),
    "align_t_junction_seams": (align_t_junction_seams, "numpy"),
    "manifold_merge": (manifold_merge, "manifold3d"),
    "remove_flat_shells": (remove_flat_shells, "numpy"),
    "manifold_union_components": (manifold_union_components, "manifold3d"),
    "voxel_rebuild": (voxel_rebuild, "numpy"),
}


def tool_versions() -> dict[str, str]:
    return {name: f"{2 if name == 'fill_small_holes' else 1}:{library}:{version(library)}"
            for name, (_, library) in TOOLS.items()}
