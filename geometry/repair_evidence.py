"""Read-only evidence for bounded repairs on dense or inconsistent surfaces."""

from collections import Counter, defaultdict, deque

import numpy as np

# At most three neighbors per face on an edge-manifold mesh. Leave room for a
# complete one-ring halo within the 48-face trial limit.
ZONE_FACE_LIMIT = 12
ZONE_LIMIT = 8
ZONE_GRID_SIZE = 8


def intersection_partitions(points, faces, pairs):
    """Group validated pairs spatially and select a bounded core for each group."""
    if len(pairs) == 0:
        return []
    triangles = points[faces]
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    lower = np.maximum(low[pairs[:, 0]], low[pairs[:, 1]])
    upper = np.minimum(high[pairs[:, 0]], high[pairs[:, 1]])
    midpoints = (lower + upper) * .5
    bins = np.clip((midpoints * ZONE_GRID_SIZE).astype(int), 0, ZONE_GRID_SIZE - 1)
    cells = np.ravel_multi_index(bins.T, (ZONE_GRID_SIZE,) * 3)
    counts = np.bincount(cells, minlength=ZONE_GRID_SIZE ** 3)
    leading = sorted(np.flatnonzero(counts), key=lambda cell: (-counts[cell], cell))[:ZONE_LIMIT]

    degree = np.bincount(pairs.ravel(), minlength=len(faces))
    partitions = []
    for cell in leading:
        group = pairs[cells == cell].tolist()
        local_degree = Counter(face for pair in group for face in pair)
        ordered = sorted(local_degree, key=lambda face: (-local_degree[face], face))
        core = set(ordered[:ZONE_FACE_LIMIT])
        # Keep both sides of at least one crossing in the editable core.
        representative = max(group, key=lambda pair: (sum(local_degree[f] for f in pair), -pair[0], -pair[1]))
        fixed = set(representative)
        if not fixed <= core:
            core = set([*representative, *(face for face in ordered if face not in fixed)][:ZONE_FACE_LIMIT])
        inside = [pair for pair in group if core.issuperset(pair)]
        incident = pairs[np.isin(pairs[:, 0], list(core)) | np.isin(pairs[:, 1], list(core))]
        involved = int(sum(degree[face] for face in core) - len(incident))
        vertices = triangles[sorted(core)].reshape(-1, 3)
        partitions.append({
            "zone_id": f"Z{cell}",
            "bounds_normalized": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
            "pair_count": len(group), "face_count": len(local_degree),
            "core_face_ids": sorted(core),
            "representative_pair": representative,
            "pairs_inside_core": involved,
            "pairs_leaving_core": len(incident) - involved,
            "representative_pairs": [representative, *(pair for pair in inside if pair != representative)][:8],
        })
    return partitions


def winding_cycles(incidence, limit=4):
    """Find inconsistent parity cycles in the two-face edge constraints."""
    links = defaultdict(list)
    for edge, owners in incidence.items():
        if len(owners) != 2:
            continue
        (a, first), (b, second) = owners
        flip = first == second
        links[a].append((b, flip, edge))
        links[b].append((a, flip, edge))

    parity, parents = {}, {}
    cycles, reported = [], set()
    for seed in links:
        if seed in parity:
            continue
        parity[seed], parents[seed] = False, None
        waiting = deque([seed])
        while waiting:
            face = waiting.popleft()
            for other, flip, edge in links[face]:
                expected = parity[face] ^ flip
                if other not in parity:
                    parity[other], parents[other] = expected, face
                    waiting.append(other)
                elif parity[other] != expected and edge not in reported:
                    first, second = [], []
                    a, b = face, other
                    while a is not None:
                        first.append(a)
                        a = parents[a]
                    path_positions = {node: index for index, node in enumerate(first)}
                    while b not in path_positions:
                        second.append(b)
                        b = parents[b]
                    loop = first[:path_positions[b] + 1] + second[::-1]
                    cycles.append({"edge": list(edge), "face_ids": [face, other],
                                   "cycle_length": len(loop), "cycle_preview": loop[:12]})
                    reported.add(edge)
                    if len(cycles) == limit:
                        return cycles
    return cycles
