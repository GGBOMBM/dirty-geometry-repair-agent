"""Content-addressed local storage for mesh snapshots."""

import hashlib
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from geometry.mesh import Mesh


class Snapshots:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, mesh: Mesh) -> str:
        points = np.asarray(mesh.points, dtype="<f8", order="C")
        faces = np.asarray(mesh.faces, dtype="<i8", order="C")
        digest = hashlib.sha256(f"mesh-v1:{points.shape}:{faces.shape}:".encode())
        digest.update(memoryview(points).cast("B") if points.size else b"")
        digest.update(memoryview(faces).cast("B") if faces.size else b"")
        artifact = digest.hexdigest()
        path = self.root / f"{artifact}.npz"
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    np.savez(handle, points=points, faces=faces)
                except BaseException:
                    handle.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return artifact

    def load(self, artifact: str) -> Mesh:
        if not re.fullmatch(r"[a-f0-9]{64}", artifact):
            raise ValueError("Invalid artifact ID")
        with np.load(self.root / f"{artifact}.npz", allow_pickle=False) as data:
            return Mesh(data["points"], data["faces"])
