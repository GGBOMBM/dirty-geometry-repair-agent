"""Discovery and invocation of local compiled geometry workers."""

import hashlib
import io
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry.fidelity import DEFAULT_TOLERANCE, surface_deviation
from geometry.localize import MAX_CGAL_HOLE_EDGES, boundary_regions, is_cgal_hole
from geometry.mesh import Mesh, edges, inspect

DEFAULT_NATIVE_DIR = Path(__file__).resolve().parents[1] / ".mesh-repair" / "native" / "bin"
MAGIC = b"mesh-repair-v1"
PATCH_REBUILD = "cgal_rebuild_intersection_patch"
PATCH_SEED_FACE = "cgal_patch_seed_face"
PATCH_ISOLATED = "cgal_rebuild_isolated_patch"
# Match kMaxPairs in native/cgal_patch.cpp. The Python validator's pair count
# is used to screen planner candidates before starting the native worker.
PATCH_MAX_PAIRS = 4096
PatchOptions = tuple[int, int] | tuple[int, int, int]


def patch_protection_counts(message: str) -> dict[str, int]:
    match = re.search(
        r"Local reconstruction violated protection \(open_border=(\d+), patch_perimeter=(\d+), "
        r"sharp_edge=(\d+), outside_faces=(\d+)\)", message,
    )
    return dict(zip(("open_border", "patch_perimeter", "sharp_edge", "outside_faces"),
                    map(int, match.groups()), strict=True)) if match else {}


@dataclass(frozen=True)
class NativeAction:
    backend: str
    description: str
    requires_advertisement: bool = False


REMOVE_SELF_PASSES = 3

NATIVE_SPECS = {
    "cgal_repair_soup": NativeAction("cgal", "Polygon-soup cleanup, orientation and exact border stitching."),
    "cgal_orient_soup": NativeAction(
        "cgal",
        "Orient a triangle soup without welding coincident vertices or filling holes. "
        "May duplicate topology at nonmanifold joins. Use on winding conflicts before a later stitch.",
        requires_advertisement=True,
    ),
    "cgal_stitch_borders": NativeAction(
        "cgal",
        "Stitch exactly coincident opposing borders in a consistently oriented polygon mesh. "
        "Preserve positions and faces. Leaves genuine holes and near-but-distinct borders alone. "
        "Fails when border pairs contradict each other's orientation.",
        requires_advertisement=True,
    ),
    "cgal_fill_holes": NativeAction(
        "cgal", "Triangulate separate, consistently wound boundary loops without coincident seams. "
        "Rejects branched or shared-vertex boundaries, loops longer than 4096 edges and "
        "boundaries with coincident seams; compare native_composition.boundary_loops against "
        "cgal_fillable_loops before proposing it.",
    ),
    "cgal_duplicate_nonmanifold": NativeAction(
        "cgal", "Split shared edges and vertices so each sheet owns a copy. Preserves coordinates and may create openings.",
    ),
    "cgal_remove_self_intersections": NativeAction(
        "cgal", "Cut and rebuild self-intersecting patches, including non-coplanar crossings. "
        "Repeated on its own output while the measured intersection count keeps falling "
        f"(at most {REMOVE_SELF_PASSES} sweeps). Prefer a closed, edge-manifold, consistently "
        "oriented input. May change surface geometry.",
    ),
    PATCH_REBUILD: NativeAction(
        "cgal_patch", "Rebuild a bounded neighborhood of intersecting faces in an oriented edge-manifold mesh. "
        "Checks sharp edges and the patch perimeter and rejects changes outside the region. "
        "A recipe can set rings (0–3, default 2) and sharp_angle (20–80 degrees, default 60). "
        "Requires a consistently oriented edge-manifold input without reversed, nonmanifold, "
        "duplicate or degenerate faces. Its input is limited to 4096 intersection "
        "pairs even with a seed_face. A seed_face must be a sampled intersecting face, and "
        "the step is rejected unless reconstruction reduces the intersection count and leaves "
        "protected borders and sharp edges unchanged.",
        requires_advertisement=True,
    ),
    "geogram_repair": NativeAction("geogram", "Weld close vertices, remove duplicate facets and repair local topology."),
    "occ_sew_faces": NativeAction("occt", "Sew triangular BRep faces across close coincident seams."),
    "occ_shape_fix": NativeAction(
        "occt", "Heal sewn BRep wires, unify coplanar regions and tessellate changed face topology within a "
        "tight two-way fidelity bound. Use on seams that simple OCCT sewing cannot export as triangles.",
        requires_advertisement=True,
    ),
}
NATIVE_ACTIONS = {name: spec.backend for name, spec in NATIVE_SPECS.items()}
NATIVE_DESCRIPTIONS = {name: spec.description for name, spec in NATIVE_SPECS.items()}


def _ordered_surface(mesh: Mesh):
    points, remap = np.unique(mesh.points, axis=0, return_inverse=True)
    if len(points) != len(mesh.points):
        return None
    faces = remap[mesh.faces]
    start = faces.argmin(axis=1)[:, None]
    faces = np.take_along_axis(faces, (start + np.arange(3)) % 3, axis=1)
    return points, np.unique(faces, axis=0, return_counts=True)


def _only_reindexed(before: Mesh, after: Mesh) -> bool:
    if before.points.shape != after.points.shape or before.faces.shape != after.faces.shape:
        return False
    if np.array_equal(before.points, after.points) and np.array_equal(before.faces, after.faces):
        return True
    first, second = _ordered_surface(before), _ordered_surface(after)
    if first is None or second is None:
        return False
    vertices, (faces, counts) = first
    other_vertices, (other_faces, other_counts) = second
    return (np.array_equal(vertices, other_vertices) and np.array_equal(faces, other_faces)
            and np.array_equal(counts, other_counts))


def _repeat_remove_self_intersections(run, mesh: Mesh, *, max_passes: int = REMOVE_SELF_PASSES) -> Mesh:
    """Apply a self-intersection removal step repeatedly while the count falls.

    Dense meshes often improve in several sweeps (one pass removed roughly 20,000
    pairs in an early dense case); stopping at the first pass wastes model turns.
    """
    result = mesh
    for pass_index in range(max_passes):
        candidate = run(result)
        if _only_reindexed(result, candidate):
            break
        if pass_index and inspect(candidate).self_intersections >= inspect(result).self_intersections:
            break
        result = candidate
    return mesh if _only_reindexed(mesh, result) else result


@dataclass(frozen=True)
class NativeTool:
    action: str
    command: tuple[str, ...]
    version: str
    timeout: float
    capabilities: frozenset[str] = frozenset()

    def __call__(self, mesh: Mesh, *, patch_options: PatchOptions | None = None) -> Mesh:
        if not (0 < len(mesh.points) <= 10_000_000 and 0 < len(mesh.faces) <= 20_000_000):
            raise ValueError("Mesh size is outside the native worker limits")
        if self.action == PATCH_REBUILD and len(mesh.faces) > 100_000:
            raise ValueError("Local reconstruction is limited to 100000 input faces")
        if self.action == "cgal_fill_holes":
            rings = [info for _, _, info in boundary_regions(edges(mesh.faces), mesh.points)]
            if not rings or not all(map(is_cgal_hole, rings)):
                raise ValueError(
                    "CGAL hole filling requires separate, consistently wound boundary loops "
                    f"of at most {MAX_CGAL_HOLE_EDGES} edges without coincident seams")
        if self.action == "cgal_remove_self_intersections":
            return _repeat_remove_self_intersections(lambda current: self._invoke(current, None), mesh)
        result = self._invoke(mesh, patch_options)
        return mesh if _only_reindexed(mesh, result) else result

    def _invoke(self, mesh: Mesh, patch_options: PatchOptions | None) -> Mesh:
        magnitude = max(float(np.abs(mesh.points).max()), np.finfo(float).tiny)
        scaled = mesh.points / magnitude
        origin = scaled.min(axis=0)
        span = float(np.ptp(scaled, axis=0).max())
        if not span:
            raise ValueError("Native repair requires a nonzero mesh extent")
        normalized = (scaled - origin) / span
        stream = io.BytesIO()
        stream.write(MAGIC + f" {len(mesh.points)} {len(mesh.faces)}\n".encode())
        np.savetxt(stream, normalized, fmt="%.17g")
        np.savetxt(stream, mesh.faces, fmt="%d")
        options = [str(value) for value in patch_options] if patch_options is not None else []
        try:
            result = subprocess.run([*self.command, self.action, *options], input=stream.getvalue(),
                                    capture_output=True, timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{self.action} timed out after {self.timeout:g} seconds") from exc
        if result.returncode:
            message = (result.stderr or result.stdout).decode(errors="replace").strip()[-1500:]
            raise RuntimeError(f"{self.action} exited with {result.returncode}: {message}")
        start = result.stdout.rfind(MAGIC + b" ")
        if start < 0:
            raise ValueError("Native worker did not return a mesh")
        output = io.BytesIO(result.stdout[start:])
        header = output.readline().split()
        if len(header) != 3:
            raise ValueError("Invalid native mesh header")
        vertices, faces = map(int, header[1:])
        if not (0 < vertices <= 10_000_000 and 0 < faces <= 20_000_000):
            raise ValueError("Invalid native mesh dimensions")
        points = np.loadtxt(output, max_rows=vertices, ndmin=2)
        triangles = np.loadtxt(output, max_rows=faces, dtype=np.int64, ndmin=2)
        if (points.shape != (vertices, 3) or triangles.shape != (faces, 3)
                or not np.isfinite(points).all() or np.any(triangles < 0)
                or np.any(triangles >= len(points)) or output.read().strip()):
            raise ValueError("Invalid native mesh data")
        restored = (points * span + origin) * magnitude
        lookup = {tuple(p): original for p, original in zip(normalized, mesh.points, strict=False)}
        for index, p in enumerate(points):
            match = lookup.get(tuple(p))
            if match is not None:
                restored[index] = match
        if not np.isfinite(restored).all():
            raise ValueError("Native mesh has non-finite output coordinates")
        candidate = Mesh(restored, triangles)
        if self.action == "occ_shape_fix":
            deviation = surface_deviation(mesh, candidate)
            if deviation.get("status") != "measured" or deviation["symmetric_max"] > DEFAULT_TOLERANCE:
                raise ValueError("OCCT ShapeFix tessellation exceeded the two-way surface deviation limit")
        return candidate


def _advertised_actions(command: tuple[str, ...]) -> frozenset[str]:
    try:
        result = subprocess.run([*command, "--capabilities"], stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return frozenset()
    return frozenset(result.stdout.decode("ascii", errors="ignore").split()) if result.returncode == 0 else frozenset()


def discover_native(directory: Path, wsl_distribution: str | None, timeout: float) -> dict[str, NativeTool]:
    directory = directory.resolve()
    backends = {}
    advertised = {}
    probed_backends = {spec.backend for spec in NATIVE_SPECS.values() if spec.requires_advertisement}
    for backend in dict.fromkeys(NATIVE_ACTIONS.values()):
        name = f"mesh_repair_{backend}"
        path = directory / (name + ".exe" if sys.platform == "win32" else name)
        command = (str(path),)
        if not path.is_file() and sys.platform == "win32":
            path = directory / name
            wsl = shutil.which("wsl.exe")
            if wsl and path.is_file() and path.drive and len(path.drive) == 2:
                mounted = f"/mnt/{path.drive[0].lower()}/{path.relative_to(path.anchor).as_posix()}"
                distro = ("--distribution", wsl_distribution) if wsl_distribution else ()
                command = (wsl, *distro, "--exec", mounted)
            else:
                continue
        if not path.is_file():
            continue
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        backends[backend] = (command, f"1:{backend}:{digest}")
        if backend in probed_backends:
            advertised[backend] = _advertised_actions(command)
    return {
        action: NativeTool(action, *backends[spec.backend], timeout, advertised.get(spec.backend, frozenset()))
        for action, spec in NATIVE_SPECS.items()
        if spec.backend in backends
        and (not spec.requires_advertisement or action in advertised[spec.backend])
    }
