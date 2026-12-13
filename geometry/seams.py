"""Find near T-junction seams supported by matching boundary topology."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .mesh import degenerate_mask, edge_groups

MAX_NORMALIZED_OFFSET = 2e-5
MAX_SHORT_EDGE_FRACTION = 0.02


@dataclass(frozen=True)
class SeamSplit:
    start: int
    end: int
    split_vertex: int
    face: int
    opposing_faces: tuple[int, int]
    normalized_offset: float
    segment_fraction: float

    @property
    def edge_keys(self):
        a, b, v = self.start, self.end, self.split_vertex
        return tuple(tuple(sorted(pair)) for pair in ((a, b), (a, v), (v, b)))


def find_seam_splits(points, incidence) -> list[SeamSplit]:
    """Match a directed open edge against two oppositely directed short open edges."""
    boundary = {}
    outgoing, incoming = defaultdict(set), defaultdict(set)
    for (a, b), adjacent in incidence.items():
        if len(adjacent) != 1:
            continue
        face, forward = adjacent[0]
        start, end = (a, b) if forward else (b, a)
        if start != end:
            boundary[start, end] = face
            outgoing[start].add(end)
            incoming[end].add(start)

    candidates = []
    for (a, b), face in sorted(boundary.items()):
        direction = points[b] - points[a]
        squared_length = float(direction @ direction)
        if not squared_length:
            continue
        for v in sorted(outgoing[b] & incoming[a]):
            opposing = (boundary[v, a], boundary[b, v])
            if len({face, *opposing}) != 3:
                continue
            delta = points[v] - points[a]
            fraction = float(delta @ direction) / squared_length
            if not 0 < fraction < 1:
                continue
            offset = float(np.linalg.norm(delta - fraction * direction))
            shortest = min(fraction, 1 - fraction) * squared_length**.5
            if offset <= min(MAX_NORMALIZED_OFFSET, MAX_SHORT_EDGE_FRACTION * shortest):
                candidates.append(SeamSplit(a, b, v, face, opposing, offset, fraction))

    # Do not guess if two proposed operations claim the same edge.
    claims = Counter(edge for split in candidates for edge in split.edge_keys)
    return [split for split in candidates if all(claims[edge] == 1 for edge in split.edge_keys)]


def surface_incidence(faces, normalized, *, degenerate=None):
    if degenerate is None:
        degenerate = degenerate_mask(normalized, faces)
    valid = np.flatnonzero(~degenerate)
    if not len(valid):
        return {}
    keys, starts, _, incident, direction, stride = edge_groups(faces[valid])
    owners = valid[incident].tolist()
    forwards = direction.tolist()
    ends = np.r_[starts[1:], len(incident)].tolist()
    return {(key // stride, key % stride): list(zip(owners[start:end], forwards[start:end], strict=False))
            for key, start, end in zip(keys.tolist(), starts.tolist(), ends, strict=False)}
