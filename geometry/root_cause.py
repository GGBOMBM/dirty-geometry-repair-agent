"""Root-cause summary for the Planner: all intersection pairs grouped by shell.

The sampled evidence the Planner already receives (up to 128 pairs) hides scale: a
model with 80,000 cross-shell pairs and one with 3,000 look similar.  This summary
uses every detected pair and the shell structure (closed / open / flat / inward) so
the Planner can name the dominant cause and choose an operation that removes it in
bulk instead of patching local symptoms.
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh, degenerate_mask, edges
from .topology import face_components

FLAT_SURFACE_EPS = 1e-9
VOLUME_EPS = 1e-12
TOP_SHELL_PAIRS = 4
TOP_SHELLS = 4


def _shell_info(points: np.ndarray, faces: np.ndarray, span: float) -> dict:
    """Flatness, closure and signed volume of one shell (normalized coordinates)."""
    vertices = np.unique(faces)
    if len(vertices) <= 2:
        flat = True
    else:
        centered = points[vertices] - points[vertices].mean(axis=0)
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
        flat = float(np.abs(centered @ vectors[-1]).max()) <= FLAT_SURFACE_EPS * span
    local = edges(faces)
    open_edges = sum(1 for items in local.values() if len(items) == 1)
    reversed_edges = sum(1 for items in local.values() if len(items) == 2 and items[0][1] == items[1][1])
    nonmanifold_edges = sum(1 for items in local.values() if len(items) > 2)
    closed = open_edges == 0 and reversed_edges == 0 and nonmanifold_edges == 0
    triangles = points[faces]
    volume = float(np.einsum("ij,ij->", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6.0)
    if flat:
        state = "flat"
    elif not closed:
        state = "open" if open_edges or nonmanifold_edges else "inconsistent"
    elif volume < -VOLUME_EPS:
        state = "closed_inward"
    else:
        state = "closed_outward"
    return {"faces": len(faces), "state": state, "volume": volume,
            "inward": abs(volume) > VOLUME_EPS and volume < 0,
            "open_edges": open_edges, "reversed_edges": reversed_edges,
            "nonmanifold_edges": nonmanifold_edges}


def root_cause_summary(mesh: Mesh, pairs, diagnostics=None) -> dict:
    """Summarize shell structure and every intersection pair by shell membership."""
    points = mesh.normalized()
    faces = mesh.faces
    if not len(faces):
        return {"dominant": "empty_mesh", "shells": {"total": 0}, "intersection_pairs": {"total": 0},
                "summary": "The mesh has no faces."}
    # The same preprocessing as the component union: degenerate and exact duplicate
    # faces distort per-shell edge incidence, so they must not decide shell closure.
    valid = ~degenerate_mask(points, faces)
    kept, kept_global = faces[valid], np.flatnonzero(valid)
    if len(kept):
        _, first = np.unique(np.sort(kept, axis=1), axis=0, return_index=True)
        order = np.sort(first)
        kept, kept_global = kept[order], kept_global[order]
    components = list(face_components(edges(kept), range(len(kept)))) if len(kept) else []
    owner = np.full(len(faces), -1, dtype=np.int64)
    for label, group in enumerate(components):
        owner[kept_global[np.asarray(group, dtype=np.int64)]] = label
    span = max(float(np.ptp(points, axis=0).max()), 1e-300)
    infos = []
    for group in components:
        shell = kept[np.asarray(sorted(group), dtype=np.int64)]
        infos.append(_shell_info(points, shell, span))
    counts = {state: sum(info["state"] == state for info in infos)
              for state in ("closed_outward", "closed_inward", "open", "inconsistent", "flat")}
    largest = sorted(({"faces": info["faces"], "state": info["state"], "open_edges": info["open_edges"],
                       "reversed_edges": info["reversed_edges"]} for info in infos),
                     key=lambda item: -item["faces"])[:TOP_SHELLS]
    largest_open = sorted(({"faces": info["faces"], "open_edges": info["open_edges"],
                            "reversed_edges": info["reversed_edges"]}
                           for info in infos if info["state"] in ("open", "inconsistent")),
                          key=lambda item: -item["faces"])[:2]
    pair_array = np.asarray(pairs, dtype=np.int64)
    pair_array = pair_array.reshape(-1, 2) if pair_array.size else np.zeros((0, 2), dtype=np.int64)
    total = int(len(pair_array))
    left, right = owner[pair_array[:, 0]], owner[pair_array[:, 1]]
    usable = (left >= 0) & (right >= 0)
    left, right = left[usable], right[usable]
    cross_mask = left != right
    cross, same = int(cross_mask.sum()), int((~cross_mask).sum())
    classified = cross + same
    flat = np.array([info["state"] == "flat" for info in infos], dtype=bool)
    flat_pairs = int((flat[left] | flat[right]).sum()) if classified else 0
    top = []
    if cross:
        keys = np.sort(np.stack((left[cross_mask], right[cross_mask]), axis=1), axis=1)
        unique, counts_by_pair = np.unique(keys, axis=0, return_counts=True)
        for index in np.argsort(-counts_by_pair)[:TOP_SHELL_PAIRS]:
            first, second = (int(value) for value in unique[index])
            top.append({"shell_faces": [int(infos[first]["faces"]), int(infos[second]["faces"])],
                        "pairs": int(counts_by_pair[index])})
    if classified:
        share = cross / classified
        dominant = "cross_shell_overlap" if cross >= same else "same_shell_self_intersection"
    else:
        share = 0.0
        def number(name):
            return int(getattr(diagnostics, name, 0) or 0) if diagnostics is not None else 0
        if number("open_edges"):
            dominant = "open_boundary"
        elif number("reversed_edges"):
            dominant = "winding_conflict"
        elif number("nonmanifold_edges") or number("nonmanifold_vertices"):
            dominant = "nonmanifold_topology"
        elif number("degenerate_faces") or number("duplicate_faces"):
            dominant = "degenerate_or_duplicate_faces"
        else:
            dominant = "no_dominant_defect"
    if dominant == "cross_shell_overlap":
        summary = (f"{cross} of {total} intersection pairs ({share:.1%}) are between distinct shells; "
                   f"shells: {counts['closed_outward']} closed outward, {counts['closed_inward']} closed inward, "
                   f"{counts['open']} open, {counts['inconsistent']} inconsistently wound, {counts['flat']} flat. "
                   "This is one bulk cause: resolve the shell overlap (for example union closed shells or remove "
                   "hidden layers) before local patching.")
        if largest_open:
            blockers = ", ".join(f"{item['faces']} faces with {item['open_edges']} open edges"
                                 + (f" and {item['reversed_edges']} reversed edges" if item["reversed_edges"] else "")
                                 for item in largest_open)
            summary += (f" A component union needs closed, consistently wound shells, but the largest open "
                        f"shells are {blockers}: close or split those boundaries (and resolve their winding) "
                        "first, or the overlap cannot be removed in bulk.")
        if flat_pairs and flat_pairs / max(classified, 1) >= 0.25:
            summary += (f" {flat_pairs} of {classified} classified pairs ({flat_pairs / classified:.1%}) involve "
                        "flat shells; remove_flat_shells drops that sliver batch without touching the non-flat surface.")
    elif dominant == "same_shell_self_intersection":
        summary = (f"{same} of {total} intersection pairs ({1 - share:.1%}) are within a single shell "
                   f"({cross} cross-shell); a same-shell intersection is not an overlap between distinct shells.")
    else:
        summary = f"Dominant defect class: {dominant}; {total} intersection pairs, {counts['open']} open shells."
    return {
        "dominant": dominant,
        "shells": {"total": len(components), "closed_outward": counts["closed_outward"],
                   "closed_inward": counts["closed_inward"], "open": counts["open"],
                   "inconsistent": counts["inconsistent"], "flat": counts["flat"],
                   "largest": largest, "largest_open": largest_open},
        "intersection_pairs": {"total": total, "cross_shell": cross, "same_shell": same,
                               "cross_shell_share": round(share, 3), "flat_shell_pairs": flat_pairs,
                               "top_shell_pairs": top},
        "summary": summary,
    }
