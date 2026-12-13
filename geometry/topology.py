"""Sparse graph connectivity for indexed mesh topology."""

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def components(nodes, links):
    ids = list(dict.fromkeys(nodes))
    if not ids:
        return []
    index = {item: i for i, item in enumerate(ids)}
    pairs = np.asarray([(index[a], index[b]) for a, b in links], dtype=np.intp).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(ids), len(ids))).tocsr()
    _, labels = connected_components(graph, directed=False)
    groups = defaultdict(list)
    for item, label in zip(ids, labels, strict=True):
        groups[label].append(item)
    return list(groups.values())


def face_components(incidence, nodes=None):
    if nodes is None:
        nodes = (face for adjacent in incidence.values() for face, _ in adjacent)
    links = ((adjacent[0][0], face) for adjacent in incidence.values() for face, _ in adjacent[1:])
    return components(nodes, links)
