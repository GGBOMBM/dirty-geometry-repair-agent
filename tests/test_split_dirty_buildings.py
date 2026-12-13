import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from split_dirty_buildings import face_groups, read_obj, split_source, terrain_signature


class SplitBuildingsTests(unittest.TestCase):
    def test_uv_seam_does_not_split_original_vertex_connectivity(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'uv-seam.obj'
            source.write_text('v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n'
                              'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 0.5 0.5\n'
                              'f 1/1 2/2 3/3\nf 1/5 3/3 4/4\n', encoding='ascii')
            mesh = read_obj(source)
            self.assertEqual(face_groups(mesh), [[0, 1]])
            self.assertEqual(len(mesh.vertices), 4)
            self.assertEqual((mesh.faces[0][0], mesh.faces[1][0]), ((0, 0), (0, 4)))

    def test_connected_components_use_original_vertex_indices_and_keep_polygons(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "city.obj"
            file.write_text(
                "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
                "f 1/1/1 2/2/1 3/3/1 4/4/1\nf -4 -3 -2 -1\n",
                encoding="ascii",
            )
            result = split_source(file, root, {})
            self.assertEqual(result["status"], "split")
            self.assertEqual([e["faces"] for e in result["exports"]], [1, 1])
            first, second = [read_obj(root / e["file"]) for e in result["exports"]]
            self.assertEqual(first.vertices, second.vertices)
            self.assertEqual([ref[0] for ref in first.faces[0]], [0, 1, 2, 3])
            self.assertEqual([ref[0] for ref in second.faces[0]], [0, 1, 2, 3])
            self.assertEqual(len(first.texcoords), 4)
            self.assertEqual(len(first.normals), 1)

    def test_building_scope_and_identical_terrain_filter(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "po.obj"
            file.write_text(
                "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                "v 2 0 0\nv 3 0 0\nv 2 1 0\n"
                "v 4 0 0\nv 5 0 0\nv 4 1 0\n"
                "o portland.osm_roads_primary\nf 1 2 3\n"
                "o portland.osm_buildings\nf 4 5 6\nf 7 8 9\n", encoding="ascii",
            )
            mesh = read_obj(file, b"portland.osm_buildings")
            terrain = {1: {terrain_signature(mesh, [0]): "terrain.obj"}}
            result = split_source(file, root, terrain)
            self.assertEqual(face_groups(mesh), [[0], [1]])
            self.assertEqual(result["excluded_object_faces"], 1)
            self.assertEqual(result["terrain"], [{"reference": "terrain.obj", "faces": 1}])
            self.assertEqual(result["status"], "single_component")
