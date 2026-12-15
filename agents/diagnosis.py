"""Explain localized defects using observed evidence and qualified hypotheses."""

import json

from storage.journal import case_profile

from .extensions import DEFECTS


def tool_profile(diagnostics, analysis: dict, *, legacy: bool = False) -> str:
    profile = [case_profile(analysis), [bool(getattr(diagnostics, field)) for field in DEFECTS]]
    if not legacy:
        patterns = set()
        for region in analysis["regions"]:
            kind = region["kind"]
            if kind == "intersection":
                patterns.add((kind, region.get("intersection_kind", "unknown"),
                              region.get("shared_vertex_count", 0), bool(region.get("cross_component"))))
            elif kind == "nonmanifold":
                patterns.add((kind, region["face_count"]))
            elif kind == "boundary":
                patterns.add((kind, region["closed_loop"], region["consistent_winding"],
                              bool(region["coincident_boundary_edges"]), min(5, region["vertex_count"])))
        profile.append(sorted(patterns))
    return json.dumps(profile, separators=(",", ":"))


def analyze_causes(localization: dict) -> dict:
    findings = []
    for region in localization["regions"]:
        kind = region["kind"]
        confidence = "hypothesis"
        if kind == "t_junction_seam":
            cause, confidence = "boundary_edge_segmentation_mismatch", "supported"
        elif kind == "boundary":
            if region["t_junction_edge_count"] == region["edge_count"]:
                cause, confidence = "boundary_edge_segmentation_mismatch", "supported"
            elif region["coincident_boundary_edges"]:
                cause = "unwelded_seam"
                confidence = "supported"
            elif region["closed_loop"]:
                cause = "missing_faces_or_intended_boundary"
            else:
                cause = "branched_or_incomplete_boundary"
        elif kind == "intersection":
            if region["exact_coincidence"]:
                cause, confidence = "coincident_triangles", "confirmed_geometry"
            elif region.get("cross_component"):
                cause, confidence = "intersecting_distinct_components", "confirmed_geometry"
            else:
                cause, confidence = "same_component_self_intersection", "confirmed_geometry"
        else:
            cause = {
                "nonmanifold": "more_than_two_faces_share_edge",
                "winding_conflict": "adjacent_faces_traverse_shared_edge_in_same_direction",
                "duplicate_faces": "triangles_share_all_vertex_indices",
                "degenerate_face": "triangle_area_below_tolerance",
            }[kind]
            confidence = "confirmed_geometry"
        findings.append({"region_id": region["region_id"], "cause": cause, "confidence": confidence})
    return {
        **localization,
        "findings": findings,
        "regions_truncated": localization["total_regions"] > len(localization["regions"]),
        "intersection_sample_truncated": (
            localization["sampled_intersections"] < localization["total_intersections"]
        ),
    }
