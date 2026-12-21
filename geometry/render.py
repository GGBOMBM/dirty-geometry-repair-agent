"""Small dependency-free software renderer for visual review of a repair.

Orthographic shaded views written as PNG (grayscale, z-buffer).  No PIL / OpenGL /
matplotlib is required: the PNG is written directly with ``zlib`` and ``struct``.
``render_face_buffer`` returns the aligned per-pixel face ID and depth buffers so a
reviewer can map a pixel of a rendered view back to the face that is visible there.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from .mesh import Mesh

# view name -> (horizontal axis, vertical axis, depth axis)
VIEWS = {"side": (1, 2, 0), "front": (0, 2, 1), "top": (0, 1, 2)}


def _write_png(path: Path, gray: np.ndarray) -> None:
    height, width = gray.shape
    raw = b"".join(b"\x00" + gray[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _rasterize(mesh: Mesh, view: str, size: int, center, radius, light):
    horizontal, vertical, depth_axis = VIEWS[view]
    points = mesh.points.astype(np.float64)
    faces = mesh.faces.astype(np.int64)
    image = np.full((size, size), 255, dtype=np.uint8)
    face_buffer = np.full((size, size), -1, dtype=np.int32)
    depth_buffer = np.full((size, size), np.inf)
    if not len(faces):
        return image, face_buffer, depth_buffer
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals = normals / lengths[:, None]
    light_vector = np.asarray(light, dtype=float)
    light_vector /= max(float(np.linalg.norm(light_vector)), 1e-30)
    shade = 0.2 + 0.8 * np.clip(np.abs(normals @ light_vector), 0, 1)
    if center is not None and radius is not None and radius > 0:
        low = np.asarray(center, dtype=float) - radius
        span = 2.0 * radius
    else:
        low = points.min(axis=0)
        span = max(float(np.ptp(points, axis=0).max()), 1e-300)
    u = (points[:, horizontal] - low[horizontal]) / span * (size - 30) + 15
    v = (points[:, vertical] - low[vertical]) / span * (size - 30) + 15
    depth = points[:, depth_axis]
    window = ((u[faces].max(axis=1) >= 0) & (u[faces].min(axis=1) < size)
              & (v[faces].max(axis=1) >= 0) & (v[faces].min(axis=1) < size))
    face_order = np.argsort(-(depth[faces].mean(axis=1)))
    for face in face_order:
        if not window[face]:
            continue
        a, b, c = faces[face]
        x0, x1, x2 = u[a], u[b], u[c]
        y0, y1, y2 = v[a], v[b], v[c]
        min_x = max(int(np.floor(min(x0, x1, x2))), 0)
        max_x = min(int(np.ceil(max(x0, x1, x2))), size - 1)
        min_y = max(int(np.floor(min(y0, y1, y2))), 0)
        max_y = min(int(np.ceil(max(y0, y1, y2))), size - 1)
        if max_x < min_x or max_y < min_y:
            continue
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-14:
            continue
        grid_x, grid_y = np.meshgrid(np.arange(min_x, max_x + 1) + 0.5,
                                     np.arange(min_y, max_y + 1) + 0.5)
        w0 = ((y1 - y2) * (grid_x - x2) + (x2 - x1) * (grid_y - y2)) / denominator
        w1 = ((y2 - y0) * (grid_x - x2) + (x0 - x2) * (grid_y - y2)) / denominator
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * depth[a] + w1 * depth[b] + w2 * depth[c]
        sub_depth = depth_buffer[min_y:max_y + 1, min_x:max_x + 1]
        closer = inside & (z < sub_depth)
        if closer.any():
            sub_depth[closer] = z[closer]
            image[min_y:max_y + 1, min_x:max_x + 1][closer] = np.uint8(255 * (1 - shade[face]) * 0.9 + 25)
            face_buffer[min_y:max_y + 1, min_x:max_x + 1][closer] = int(face)
    return image, face_buffer, depth_buffer


def render_view(mesh: Mesh, path: Path, view: str = "side", *, size: int = 640,
                center: tuple[float, float, float] | None = None,
                radius: float | None = None,
                light: tuple[float, float, float] = (0.3, -0.5, 0.8)) -> Path:
    """Render one shaded orthographic view (or a zoomed window) to ``path``."""
    image, _, _ = _rasterize(mesh, view, size, center, radius, light)
    _write_png(Path(path), image)
    return Path(path)


def render_face_buffer(mesh: Mesh, view: str = "side", *, size: int = 480,
                       center: tuple[float, float, float] | None = None,
                       radius: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel visible face ID (``-1`` for background) and depth, same framing as render_view."""
    _, face_buffer, depth_buffer = _rasterize(mesh, view, size, center, radius, (0.3, -0.5, 0.8))
    return face_buffer, depth_buffer


def render_views(mesh: Mesh, out_dir: Path, prefix: str, *, views: tuple[str, ...] = ("side", "front", "top"),
                 size: int = 640,
                 center: tuple[float, float, float] | None = None,
                 radius: float | None = None) -> list[Path]:
    """Render the requested full-model views into ``out_dir`` and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [render_view(mesh, out_dir / f"{prefix}-{view}.png", view, size=size,
                        center=center, radius=radius) for view in views]


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .mesh import read_mesh

    parser = argparse.ArgumentParser(description="Render shaded PNG views of a mesh for visual checks.")
    parser.add_argument("mesh", type=Path)
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--views", default="side,front,top")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--center", default=None, help="x,y,z center of a zoomed window")
    parser.add_argument("--radius", type=float, default=None)
    args = parser.parse_args(argv)
    mesh, _ = read_mesh(args.mesh)
    prefix = args.prefix or args.mesh.stem
    args.out.mkdir(parents=True, exist_ok=True)
    paths = []
    center = tuple(float(part) for part in args.center.split(",")) if args.center else None
    for view in args.views.split(","):
        view = view.strip()
        if view not in VIEWS:
            parser.error(f"unknown view {view!r}; choose from {sorted(VIEWS)}")
        target = args.out / f"{prefix}-{view}{'-zoom' if center else ''}.png"
        render_view(mesh, target, view, size=args.size, center=center, radius=args.radius)
        paths.append(target)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
