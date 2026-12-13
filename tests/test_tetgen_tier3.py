"""Third-tier acceptance against a real TetGen binary.

TetGen is an optional external executable, so this module skips unless the
``TETGEN`` environment variable names an existing binary. Run it with:

    $env:TETGEN = 'D:\\coding\\python\\anaconda\\envs\\tetgen\\Library\\bin\\tetgen.exe'
    .\\.venv\\Scripts\\python -m unittest tests.test_tetgen_tier3 -v
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import meshio
import numpy as np

from geometry.mesh import Mesh
from geometry.tetgen import run_tetgen

TETGEN = os.environ.get("TETGEN", "").strip()
POINTS = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


@unittest.skipUnless(TETGEN and Path(TETGEN).is_file(),
                     "TETGEN is not set to an existing TetGen executable")
class TetgenTierThreeTests(unittest.TestCase):
    def test_a_closed_surface_produces_tetrahedra(self):
        result = run_tetgen(Mesh(POINTS, FACES), TETGEN, 60)
        self.assertEqual(result["status"], "passed")
        self.assertGreater(result["tetrahedra"], 0)
        self.assertEqual(result["arguments"], ["-p"])
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(len(result["binary_sha256"]), 64)

    def test_an_open_surface_is_rejected(self):
        result = run_tetgen(Mesh(POINTS, FACES[:-1]), TETGEN, 60)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["tetrahedra"], 0)

    def test_the_cli_reaches_tier_three(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = base / "config.toml"
            config.touch()
            source, output = base / "input.ply", base / "output.ply"
            meshio.write(source, meshio.Mesh(POINTS, [("triangle", FACES)]))
            run = subprocess.run(
                [sys.executable, "-m", "mesh_repair", str(source), "--out", str(output),
                 "--target", "3", "--tetgen", TETGEN,
                 "--store", str(base / "audit"), "--log-dir", str(base / "logs"),
                 "--config", str(config), "--native-dir", str(base / "no-native")],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads(run.stdout)
            self.assertEqual(report["status"], "accepted")
            self.assertEqual(report["achieved_tier"], 3)
            self.assertEqual(report["validation"]["tetgen"]["status"], "passed")
            self.assertTrue(output.is_file())

    def test_an_unreachable_target_does_not_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = base / "config.toml"
            config.touch()
            source, output = base / "input.ply", base / "output.ply"
            # Two faces missing: no rule-only repair can close this surface.
            meshio.write(source, meshio.Mesh(POINTS, [("triangle", FACES[:2])]))
            run = subprocess.run(
                [sys.executable, "-m", "mesh_repair", str(source), "--out", str(output),
                 "--target", "3", "--tetgen", TETGEN,
                 "--store", str(base / "audit"), "--log-dir", str(base / "logs"),
                 "--config", str(config), "--native-dir", str(base / "no-native")],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
            self.assertFalse(output.exists())
            report = json.loads(run.stdout)
            self.assertEqual(report["status"], "needs_review")
            self.assertLess(report["achieved_tier"], 3)


if __name__ == "__main__":
    unittest.main()
