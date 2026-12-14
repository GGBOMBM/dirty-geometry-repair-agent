"""Discovery and invocation of local compiled geometry workers."""

import hashlib
import io
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry.fidelity import DEFAULT_TOLERANCE, surface_deviation
from geometry.localize import MAX_CGAL_HOLE_EDGES, boundary_regions, is_cgal_hole
from geometry.mesh import Mesh, edges

DEFAULT_NATIVE_DIR = Path(__file__).resolve().parents[1] / ".mesh-repair" / "native" / "bin"
NATIVE_ACTIONS = {
    "cgal_repair_soup": "cgal",
    "cgal_fill_holes": "cgal",
    "cgal_duplicate_nonmanifold": "cgal",
    "cgal_remove_self_intersections": "cgal",
    "geogram_repair": "geogram",
    "occ_sew_faces": "occt",
    "occ_shape_fix": "occt",
}
MAGIC = b"mesh-repair-v1"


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


@dataclass(frozen=True)
class NativeTool:
    action: str
    command: tuple[str, ...]
    version: str
    timeout: float

    def __call__(self, mesh: Mesh) -> Mesh:
        if not (0 < len(mesh.points) <= 10_000_000 and 0 < len(mesh.faces) <= 20_000_000):
            raise ValueError("Mesh size is outside the native worker limits")
        if self.action == "cgal_fill_holes":
            rings = [info for _, _, info in boundary_regions(edges(mesh.faces), mesh.points)]
            if not rings or not all(map(is_cgal_hole, rings)):
                raise ValueError(
                    "CGAL hole filling requires separate, consistently wound boundary loops "
                    f"of at most {MAX_CGAL_HOLE_EDGES} edges without coincident seams")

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
        try:
            result = subprocess.run([*self.command, self.action], input=stream.getvalue(),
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
        return mesh if _only_reindexed(mesh, candidate) else candidate


def _occt_supports_shape_fix(command) -> bool:
    try:
        result = subprocess.run([*command, "--capabilities"], stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and b"occ_shape_fix" in result.stdout.split()


def discover_native(directory: Path, wsl_distribution: str | None, timeout: float) -> dict[str, NativeTool]:
    directory = directory.resolve()
    backends = {}
    for _action, backend in NATIVE_ACTIONS.items():
        if backend not in backends:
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
    tools = {action: NativeTool(action, *backends[backend], timeout)
             for action, backend in NATIVE_ACTIONS.items() if backend in backends}
    shape_fix = tools.get("occ_shape_fix")
    if shape_fix and not _occt_supports_shape_fix(shape_fix.command):
        del tools["occ_shape_fix"]
    return tools
