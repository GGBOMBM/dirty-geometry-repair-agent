from __future__ import annotations

from collections import defaultdict
from importlib.metadata import version

import numpy as np
from trimesh import Trimesh, repair

from geometry.localize import boundary_regions, is_small_hole
from geometry.mesh import Mesh, degenerate_mask, edges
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


def fill_small_holes(mesh: Mesh) -> Mesh:
    valid = ~degenerate_mask(mesh.normalized(), mesh.faces)
    incidence = edges(mesh.faces[valid])
    eligible = {vertices for vertices, _, evidence in boundary_regions(incidence, mesh.points)
                if is_small_hole(evidence)}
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
    import manifold3d as m

    incidence = edges(mesh.faces)
    if any(len(items) != 2 or items[0][1] == items[1][1] for items in incidence.values()):
        raise ValueError("Union requires closed, consistently oriented components")
    solids = []
    for component in face_components(incidence, range(len(mesh.faces))):
        faces = mesh.faces[component]
        used, remap = np.unique(faces, return_inverse=True)
        points = mesh.points[used]
        faces = remap.reshape(-1, 3)
        a, b, c = Mesh(points, faces).normalized()[faces].transpose(1, 0, 2)
        if np.einsum("ij,ij->", a, np.cross(b, c)) <= 0:
            raise ValueError("Union requires outward-oriented component solids")
        solid = m.Manifold(m.Mesh64(np.ascontiguousarray(points, dtype=np.float64),
                                    np.ascontiguousarray(faces, dtype=np.uint64)))
        if solid.status() != m.Error.NoError or solid.is_empty():
            raise ValueError(f"Manifold rejected component: {solid.status()}")
        solids.append(solid)
    if len(solids) < 2:
        raise ValueError("Union requires multiple components")
    result = m.Manifold.batch_boolean(solids, m.OpType.Add)
    if result.status() != m.Error.NoError or result.is_empty():
        raise ValueError(f"Manifold union failed: {result.status()}")
    output = result.to_mesh64()
    return Mesh(output.vert_properties[:, :3], output.tri_verts)


TOOLS = {
    "cleanup": (cleanup, "trimesh"),
    "orient": (orient, "trimesh"),
    "orient_components": (orient_components, "trimesh"),
    "remove_flaps": (remove_flaps, "numpy"),
    "fill_small_holes": (fill_small_holes, "trimesh"),
    "align_t_junction_seams": (align_t_junction_seams, "numpy"),
    "manifold_merge": (manifold_merge, "manifold3d"),
    "manifold_union_components": (manifold_union_components, "manifold3d"),
}


def tool_versions() -> dict[str, str]:
    return {name: f"{2 if name == 'fill_small_holes' else 1}:{library}:{version(library)}"
            for name, (_, library) in TOOLS.items()}
