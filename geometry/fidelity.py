"""Geometric deviation between a repaired surface and its source.

The acceptance tiers judge topology only, so a repair that resamples or voxelises
the input can reach tier 2 while no longer describing the same object. This module
measures how far the repaired surface moved, in units of the source bounding-box
diagonal, so callers can refuse a topologically valid but geometrically broken
result.
"""

from __future__ import annotations

import igl
import numpy as np

from .mesh import Mesh

DEFAULT_SAMPLES = 20_000

# Calibrated on real repairs: reconnect/orient/refill score around 1e-12, the
# coarsest tolerated snapping (OCCT sewing at 2e-6 of the bounding box) stays far
# below this, while rounding vertices to 1/20 of the box already reaches 5e-4.
DEFAULT_TOLERANCE = 1e-4


def source_transform(source: Mesh):
    """The normalisation :meth:`Mesh.normalized` applies, reusable on other points."""
    magnitude = max(float(np.abs(source.points).max()), np.finfo(float).tiny)
    scaled = source.points / magnitude
    low = scaled.min(axis=0)
    span = max(float(np.ptp(scaled, axis=0).max()), 1e-300)
    return lambda points: (np.asarray(points) / magnitude - low) / span


def sample_surface(mesh: Mesh, count: int = DEFAULT_SAMPLES, seed: int = 1) -> np.ndarray:
    """Area-weighted points on the surface, deterministic for a given seed."""
    if not len(mesh.faces) or count <= 0:
        return np.empty((0, 3))
    triangles = mesh.points[mesh.faces]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(first, second), axis=1)
    total = float(areas.sum())
    if not np.isfinite(total) or total <= 0:
        return mesh.points.copy()
    generator = np.random.default_rng(seed)
    chosen = generator.choice(len(triangles), size=count, p=areas / total)
    barycentric = generator.random((count, 2))
    outside = barycentric.sum(axis=1) > 1
    barycentric[outside] = 1 - barycentric[outside]
    a, b = first[chosen], second[chosen]
    return triangles[chosen, 0] + barycentric[:, :1] * a + barycentric[:, 1:] * b

def _squared_distances(samples: np.ndarray, target: Mesh) -> np.ndarray:
    """Exact distance from each sample to the target surface, not to its samples.

    Nearest-sample distance carries a noise floor of roughly sqrt(area / count),
    which swamps the small differences a legitimate repair makes. Point-to-triangle
    distance is zero when a point lies on the surface regardless of sampling.
    """
    squared, _, _ = igl.point_mesh_squared_distance(
        np.ascontiguousarray(samples, dtype=np.float64),
        np.ascontiguousarray(target.points, dtype=np.float64),
        np.ascontiguousarray(target.faces, dtype=np.int64),
    )
    return np.sqrt(np.maximum(squared, 0.0))


def surface_deviation(source: Mesh, repaired: Mesh, *, samples: int = DEFAULT_SAMPLES) -> dict:
    """Symmetric sampled distance between two surfaces.

    Distances are expressed as a fraction of the source bounding-box diagonal, so a
    tolerance means the same thing on a sprinkler head and on a building. A repair
    that only reconnects or refills the existing triangles scores near zero; one
    that rebuilds the surface from a volume scores in the percent range.
    """
    transform = source_transform(source)
    left = Mesh(transform(source.points), source.faces)
    right = Mesh(transform(repaired.points), repaired.faces)
    forward = sample_surface(left, samples, seed=11)
    backward = sample_surface(right, samples, seed=29)
    if not len(forward) or not len(backward):
        return {"status": "unavailable", "samples": 0}
    to_repaired = _squared_distances(forward, right)
    to_source = _squared_distances(backward, left)
    combined = np.concatenate((to_repaired, to_source))
    # Each direction grows on its own for a legitimate repair: filling holes adds
    # surface (the repaired->source side), a component union drops interior surface
    # (the source->repaired side). A rebuild replaces the surface, so both grow at
    # once; the smaller of the two is what separates the two situations.
    agreement = min(float(to_repaired.max()), float(to_source.max()))
    return {
        "status": "measured",
        "samples": int(samples),
        "source_to_repaired_max": float(to_repaired.max()),
        "source_to_repaired_p99": float(np.percentile(to_repaired, 99)),
        "repaired_to_source_max": float(to_source.max()),
        "repaired_to_source_p99": float(np.percentile(to_source, 99)),
        "symmetric_max": float(combined.max()),
        "symmetric_p99": float(np.percentile(combined, 99)),
        "agreement_max": agreement,
    }
