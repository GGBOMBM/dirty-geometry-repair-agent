"""TetGen acceptance for tier-three surface meshes."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

from .mesh import Mesh


def run_tetgen(mesh: Mesh, executable: str, timeout: float) -> dict:
    command = shutil.which(executable)
    if command is None:
        return {"status": "unavailable", "error": f"TetGen executable not found: {executable}"}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.smesh"
        with path.open("w", encoding="ascii") as file:
            file.write(f"{len(mesh.points)} 3 0 0\n")
            for index, point in enumerate(mesh.points, 1):
                file.write(f"{index} " + " ".join(format(x, ".17g") for x in point) + "\n")
            file.write(f"{len(mesh.faces)} 0\n")
            for face in mesh.faces:
                file.write("3 " + " ".join(str(i + 1) for i in face) + "\n")
            file.write("0\n0\n")
        try:
            result = subprocess.run([command, "-p", path.name], cwd=directory, capture_output=True,
                                    text=True, errors="replace", timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"status": "error", "error": str(exc)}
        tetrahedra = 0
        element_file = path.with_suffix(".1.ele")
        if result.returncode == 0 and element_file.is_file():
            try:
                with element_file.open(encoding="ascii") as file:
                    tetrahedra = int(file.readline().split()[0])
            except (IndexError, ValueError):
                pass
        with Path(command).open("rb") as file:
            binary_hash = hashlib.file_digest(file, "sha256").hexdigest()
        return {
            "status": "passed" if result.returncode == 0 and tetrahedra > 0 else "rejected",
            "arguments": ["-p"], "binary": command, "binary_sha256": binary_hash,
            "returncode": result.returncode, "tetrahedra": tetrahedra,
            "stdout": result.stdout[-12000:], "stderr": result.stderr[-12000:],
        }
