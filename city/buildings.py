"""Build and audit a city building mesh before terrain and Boolean union."""

import json
from pathlib import Path

import trimesh

from city.coverage import building_source_ids
from city.standalone import StandaloneGeometry


def _mesh(vertices, faces):
    if not len(vertices) or not len(faces):
        raise ValueError("Empty building mesh")
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _accepted(state):
    return not state["open_edges"] and not state["overused_edges"] and state["winding_consistent"]


def build_city_buildings(osm: Path, output: Path) -> Path:
    osm, output = osm.resolve(), output.resolve()
    expected = building_source_ids(osm)
    if not expected:
        raise ValueError(f"No OSM building sources found in {osm}")
    output.mkdir(parents=True, exist_ok=True)
    mesh_path = output / "building.obj"
    report_path = output / "building_report.json"
    if mesh_path.exists() or report_path.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    report = {"osm": str(osm), "source_features": len(expected), "status": "failed"}
    try:
        adapter = StandaloneGeometry(osm, output)
        from repair import topology

        primary, parsed, represented, stats = adapter.build_primary()
        missing = sorted((expected & parsed) - represented)
        report.update(
            parsed_features=len(parsed & expected),
            missing_after_parse=sorted(expected - parsed),
            missing_after_primary=missing,
            primary_merge=stats,
            projection_center=primary["projection_center"],
            fallback_recovered=[],
            unresolved=[],
        )
        meshes = [_mesh(primary["vertices"], primary["faces"])]
        for source_id in missing:
            try:
                vertices, faces, details = adapter.recover(source_id)
                mesh = _mesh(vertices, faces)
                state, _ = topology(mesh.vertices, mesh.faces)
                if not _accepted(state):
                    raise ValueError(f"Fallback mesh failed topology checks: {state}")
                meshes.append(mesh)
                report["fallback_recovered"].append({"source_id": source_id, **details})
            except Exception as error:
                report["unresolved"].append({"source_id": source_id, "error": str(error)})
        combined = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        state, _ = topology(combined.vertices, combined.faces)
        report["final_topology"] = state
        if report["missing_after_parse"] or report["unresolved"] or not _accepted(state):
            raise RuntimeError(f"Building coverage or topology checks failed. See {report_path}")
        temporary = output / "building.part.obj"
        combined.export(temporary)
        temporary.replace(mesh_path)
        report["status"] = "accepted"
        return mesh_path
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
