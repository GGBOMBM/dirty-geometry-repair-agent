"""Extract buildings from dirty_mesh by shared-vertex connected components."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path

import meshio
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


ROOT = Path(__file__).resolve().parents[1]
TERRAIN_FILES = {"terrain.obj", "terrain_m.obj"}
FUSED_FILES = {"merged_boolean_surface.obj"}
BUILDING_OBJECTS = {"po.obj": b"portland.osm_buildings"}


@dataclass
class Surface:
    vertices: list[bytes] = field(default_factory=list)
    texcoords: list[bytes] = field(default_factory=list)
    normals: list[bytes] = field(default_factory=list)
    faces: list[tuple[tuple[int, ...], ...]] = field(default_factory=list)
    materials: list[bytes] = field(default_factory=list)
    libraries: list[bytes] = field(default_factory=list)
    face_count: int = 0


def read_obj(path: Path, building_object: bytes | None = None) -> Surface:
    mesh = Surface()
    attributes = {b"v": mesh.vertices, b"vt": mesh.texcoords, b"vn": mesh.normals}
    current_object = current_material = b""
    with path.open("rb") as source:
        for number, line in enumerate(source, 1):
            parts = line.partition(b"#")[0].strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            field_name, payload = parts
            if field_name in attributes:
                attributes[field_name].append(payload)
            elif field_name == b"o":
                current_object = payload
            elif field_name == b"usemtl":
                current_material = payload
            elif field_name == b"mtllib":
                mesh.libraries.extend(payload.split())
            elif field_name == b"f":
                mesh.face_count += 1
                if building_object is not None and current_object != building_object:
                    continue
                if b"/" not in payload:
                    indices = [int(token) for token in payload.split()]
                    if 0 in indices:
                        raise ValueError(f"Zero vertex index on line {number}")
                    face = tuple((index - 1 if index > 0 else len(mesh.vertices) + index,)
                                 for index in indices)
                else:
                    references = []
                    counts = (len(mesh.vertices), len(mesh.texcoords), len(mesh.normals))
                    for word in payload.split():
                        reference = []
                        for slot, token in enumerate(word.split(b"/")):
                            if not token:
                                reference.append(-1)
                                continue
                            index = int(token)
                            if not index or slot >= 3:
                                raise ValueError(f"Invalid OBJ index on line {number}")
                            resolved = index - 1 if index > 0 else counts[slot] + index
                            if resolved < 0:
                                raise ValueError(f"Out-of-range relative OBJ index on line {number}")
                            reference.append(resolved)
                        references.append(tuple(reference))
                    face = tuple(references)
                if len(face) < 3 or any(not 0 <= ref[0] < len(mesh.vertices) for ref in face):
                    raise ValueError(f"Invalid face on line {number}")
                for ref in face:
                    if len(ref) > 1 and any(index >= len(pool) for index, pool in
                                            zip(ref[1:], (mesh.texcoords, mesh.normals))):
                        raise ValueError(f"Out-of-range texture or normal index on line {number}")
                mesh.faces.append(face)
                if current_material or mesh.materials:
                    if not mesh.materials:
                        mesh.materials.extend([b""] * (len(mesh.faces) - 1))
                    mesh.materials.append(current_material)
    return mesh


def read_stl(path: Path) -> Surface:
    mesh = meshio.read(path)
    faces = [tuple((int(v),) for v in face) for cell in mesh.cells
             if cell.type == "triangle" for face in cell.data]
    return Surface(vertices=[" ".join(format(value, ".17g") for value in p).encode("ascii")
                             for p in mesh.points], faces=faces, face_count=len(faces))


def face_groups(mesh: Surface) -> list[list[int]]:
    if not mesh.faces:
        return []
    first = np.fromiter((f[0][0] for f in mesh.faces), dtype=np.int32)
    sizes = np.fromiter((len(f) - 1 for f in mesh.faces), dtype=np.int32)
    left = np.repeat(first, sizes)
    right = np.fromiter((ref[0] for f in mesh.faces for ref in f[1:]), dtype=np.int32)
    size = len(mesh.vertices)
    graph = coo_matrix((np.ones(len(right), dtype=np.bool_), (left, right)), shape=(size, size)).tocsr()
    _, labels = connected_components(graph, directed=False)
    groups = {}
    for face, label in enumerate(labels[first]):
        groups.setdefault(int(label), []).append(face)
    return list(groups.values())


def terrain_signature(mesh: Surface, face_ids: list[int]) -> str | None:
    if any(len(mesh.faces[i]) != 3 for i in face_ids):
        return None
    faces = np.asarray([[ref[0] for ref in mesh.faces[i]] for i in face_ids])
    used, remap = np.unique(faces, return_inverse=True)
    points = np.asarray([list(map(float, mesh.vertices[i].split()[:3])) for i in used])
    points[points == 0] = 0
    points, point_map = np.unique(points, axis=0, return_inverse=True)
    triangles = np.sort(point_map[remap].reshape(-1, 3), axis=1)
    order = np.lexsort((triangles[:, 2], triangles[:, 1], triangles[:, 0]))
    digest = hashlib.sha256(points.astype("<f8", copy=False).tobytes())
    digest.update(triangles[order].astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def write_component(mesh: Surface, face_ids: list[int], source: Path, target: Path):
    slots = ({}, {}, {})
    rows = []
    material = b""
    for i in face_ids:
        refs = []
        for old in mesh.faces[i]:
            refs.append(b"/".join(b"" if index < 0 else str(slots[slot].setdefault(
                index, len(slots[slot]) + 1)).encode("ascii") for slot, index in enumerate(old)))
        if mesh.materials and mesh.materials[i] != material:
            material = mesh.materials[i]
            if material:
                rows.append(b"usemtl " + material + b"\n")
        rows.append(b"f " + b" ".join(refs) + b"\n")
    header = [b"# Source: " + source.name.encode("utf-8") + b"\n"]
    for library in mesh.libraries:
        path = source.parent / os.fsdecode(library)
        if path.is_file():
            relative = Path(os.path.relpath(path, target.parent)).as_posix()
            header.append(b"mtllib " + os.fsencode(relative) + b"\n")
    header.append(b"o " + target.stem.encode("ascii") + b"\n")
    for prefix, indices, data in zip((b"v ", b"vt ", b"vn "), slots,
                                     (mesh.vertices, mesh.texcoords, mesh.normals)):
        header.extend(prefix + data[index] + b"\n" for index in indices)
    with target.open("xb") as file:
        file.writelines(header)
        file.writelines(rows)
    return len(slots[0])


def split_source(source: Path, output: Path, known_terrain: dict) -> dict:
    if source.name.casefold() in FUSED_FILES:
        return {"source": source.name, "status": "skipped_fused_scene",
                "reason": "The fused building/terrain surface does not have standalone building components."}
    scope = BUILDING_OBJECTS.get(source.name.casefold())
    mesh = read_stl(source) if source.suffix.casefold() == ".stl" else read_obj(source, scope)
    groups = face_groups(mesh)
    record = {
        "source": source.name, "input_faces": mesh.face_count, "selected_faces": len(mesh.faces),
        "components": len(groups), "building_object": scope.decode() if scope else None,
        "excluded_object_faces": mesh.face_count - len(mesh.faces), "terrain": [], "exports": [],
        "missing_material_libraries": [os.fsdecode(name) for name in mesh.libraries
                                       if not (source.parent / os.fsdecode(name)).is_file()],
    }
    if source.name.casefold() in TERRAIN_FILES:
        record["status"] = "skipped_terrain_source"
        return record
    candidates = []
    for ids in groups:
        possible = known_terrain.get(len(ids), {})
        terrain = possible.get(terrain_signature(mesh, ids)) if possible else None
        if terrain:
            record["terrain"].append({"reference": terrain, "faces": len(ids)})
        else:
            candidates.append(ids)
    if len(candidates) < 2:
        record["status"] = "single_component" if candidates else "no_buildings"
        return record
    directory = output / source.stem
    directory.mkdir()
    review = directory / "_review"
    for number, ids in enumerate(candidates, 1):
        needs_review = len(ids) < 4
        if needs_review:
            review.mkdir(exist_ok=True)
        target = (review if needs_review else directory) / f"building_{number:05}.obj"
        vertices = write_component(mesh, ids, source, target)
        record["exports"].append({"file": target.relative_to(output).as_posix(),
                                  "faces": len(ids), "vertices": vertices,
                                  "first_source_face": ids[0] + 1, "review": needs_review})
    if sum(item["faces"] for item in record["terrain"] + record["exports"]) != len(mesh.faces):
        raise RuntimeError(f"Face accounting failed for {source.name}")
    record["status"] = "split"
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "dirty_mesh")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    inputs = args.input_dir.resolve()
    if not inputs.is_dir():
        parser.error(f"Input directory does not exist: {inputs}")
    sources = sorted(path for path in inputs.iterdir() if path.is_file() and
                     path.suffix.casefold() in {".obj", ".stl"})
    if not sources:
        parser.error("Input directory has no OBJ or STL files")
    output = (args.output_dir or inputs / "split_buildings").resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    terrain = {}
    for source in sources:
        if source.name.casefold() in TERRAIN_FILES:
            mesh = read_obj(source)
            fingerprint = terrain_signature(mesh, list(range(len(mesh.faces))))
            terrain.setdefault(len(mesh.faces), {})[fingerprint] = source.name
    output.mkdir(parents=True)
    manifest = {"input_dir": str(inputs), "method": "shared_original_vertex_index", "sources": []}
    errors = 0
    for source in sources:
        try:
            record = split_source(source, output, terrain)
        except (ValueError, OSError, meshio.ReadError, SystemExit) as exc:
            record = {"source": source.name, "status": "failed", "error": str(exc)}
            errors += 1
        manifest["sources"].append(record)
        print(f"{source.name}: {record['status']}, {len(record.get('exports', []))} components", flush=True)
    with (output / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Manifest: {output / 'manifest.json'}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
