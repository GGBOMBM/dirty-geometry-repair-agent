"""Container-only entry point for a source repair proposal."""

import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def run_python(code, points, faces):
    namespace = {"__name__": "generated_repair"}
    with contextlib.redirect_stdout(sys.stderr):
        exec(compile(code, "<generated-repair>", "exec"), namespace)
        return namespace["repair"](points, faces)


def run_cpp(code, points, faces):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "repair.cpp").write_text(code, encoding="utf-8")
        (path / "main.cpp").write_text(
            '#include "protocol.hpp"\n#include "repair.cpp"\nint main() { write_mesh(repair(read_mesh())); }\n',
            encoding="utf-8",
        )
        compiler = ["g++", "-std=c++17", "-O1", f"-I{Path(__file__).resolve().parent}"]
        flags = shlex.split(os.environ.get("MESH_SOURCE_CPP_FLAGS", ""))
        subprocess.run([*compiler, str(path / "main.cpp"), "-o", str(path / "repair"), *flags], check=True)
        wire = io.StringIO()
        wire.write(f"mesh-repair-v1 {len(points)} {len(faces)}\n")
        np.savetxt(wire, points, fmt="%.17g")
        np.savetxt(wire, faces, fmt="%d")
        completed = subprocess.run([str(path / "repair")], input=wire.getvalue().encode(),
                                   stdout=subprocess.PIPE, check=True)
        stream = io.BytesIO(completed.stdout)
        magic, point_count, face_count = stream.readline().split()
        point_count, face_count = int(point_count), int(face_count)
        if magic != b"mesh-repair-v1" or not (0 < point_count <= 500000 and 0 < face_count <= 500000):
            raise ValueError("Invalid C++ mesh response header")
        vertices = np.loadtxt(stream, max_rows=point_count, ndmin=2)
        triangles = np.loadtxt(stream, max_rows=face_count, ndmin=2, dtype=np.int64)
        if len(vertices) != point_count or len(triangles) != face_count or stream.read().strip():
            raise ValueError("C++ mesh response did not match its header")
        return vertices, triangles


def main():
    request = json.load(sys.stdin)
    points = np.asarray(request["points"], dtype=float)
    faces = np.asarray(request["faces"], dtype=np.int64)
    operation = {"python": run_python, "cpp": run_cpp}[request["language"]]
    new_points, new_faces = operation(request["code"], points, faces)
    json.dump({"points": np.asarray(new_points).tolist(), "faces": np.asarray(new_faces).tolist()},
              sys.stdout, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
