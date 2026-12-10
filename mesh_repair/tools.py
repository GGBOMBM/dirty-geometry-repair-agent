from __future__ import annotations

from collections import defaultdict, deque
from importlib.metadata import version

import numpy as np

from .geometry import Mesh, degenerate_mask, edges


def cleanup(mesh: Mesh) -> Mesh:
    _, first, remap = np.unique(mesh.points, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    inverse_order = np.argsort(order)
    points = mesh.points[first[order]]
    faces = inverse_order[remap][mesh.faces]
    faces = faces[~degenerate_mask(Mesh(points, faces).normalized(), faces)]
    _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(keep)]
    used, indices = np.unique(faces, return_inverse=True)
    return Mesh(points[used], indices.reshape(-1, 3))


def orient(mesh: Mesh) -> Mesh:
    adjacent = [[] for _ in mesh.faces]
    for items in edges(mesh.faces).values():
        if len(items) == 2:
            (a, left), (b, right) = items
            adjacent[a].append((b, left == right))
            adjacent[b].append((a, left == right))
    flips = {}
    for start in range(len(mesh.faces)):
        if start in flips:
            continue
        flips[start] = False
        queue = deque([start])
        while queue:
            face = queue.popleft()
            for neighbor, opposite in adjacent[face]:
                desired = flips[face] ^ opposite
                if neighbor not in flips:
                    flips[neighbor] = desired
                    queue.append(neighbor)
                elif flips[neighbor] != desired:
                    raise ValueError("Surface has contradictory orientation constraints")
    faces = mesh.faces.copy()
    mask = np.array([flips[index] for index in range(len(faces))], dtype=bool)
    faces[mask] = faces[mask, ::-1]
    return Mesh(mesh.points, faces)


def fill_small_holes(mesh: Mesh) -> Mesh:
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for (a, b), items in edges(mesh.faces).items():
        if len(items) == 1:
            start, end = (b, a) if items[0][1] else (a, b)
            outgoing[start].append(end)
            incoming[end].append(start)
    patches, visited = [], set()
    for start in outgoing:
        loop, vertex = [], start
        while vertex not in visited and len(outgoing.get(vertex, ())) == len(incoming.get(vertex, ())) == 1:
            visited.add(vertex)
            loop.append(vertex)
            vertex = outgoing[vertex][0]
        if vertex == start and len(loop) in (3, 4):
            patches.append(loop[:3])
            if len(loop) == 4:
                patches.append([loop[0], loop[2], loop[3]])
    if not patches:
        return mesh
    return Mesh(mesh.points, np.vstack((mesh.faces, patches)))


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

    neighbors = [[] for _ in mesh.faces]
    for items in edges(mesh.faces).values():
        if len(items) != 2 or items[0][1] == items[1][1]:
            raise ValueError("Union requires closed, consistently oriented components")
        a, b = items[0][0], items[1][0]
        neighbors[a].append(b)
        neighbors[b].append(a)
    remaining = set(range(len(mesh.faces)))
    solids = []
    for start in range(len(mesh.faces)):
        if start not in remaining:
            continue
        remaining.remove(start)
        component = [start]
        for face in component:
            for neighbor in neighbors[face]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.append(neighbor)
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
    "cleanup": (cleanup, "numpy"),
    "orient": (orient, "numpy"),
    "remove_flaps": (remove_flaps, "numpy"),
    "fill_small_holes": (fill_small_holes, "numpy"),
    "manifold_merge": (manifold_merge, "manifold3d"),
    "manifold_union_components": (manifold_union_components, "manifold3d"),
}


def tool_versions() -> dict[str, str]:
    return {name: f"1:{library}:{version(library)}" for name, (_, library) in TOOLS.items()}
