"""Bridge to the reference standalone geometry implementation."""

from pathlib import Path
import sys

from city.coverage import base_source_id


REFERENCE_ROOT = (
    Path(__file__).resolve().parents[1]
    / "original-code" / "city_workflow_standalone" / "city_workflow_standalone"
)


class StandaloneGeometry:
    def __init__(self, osm: Path, output: Path):
        if not (REFERENCE_ROOT / "vendor" / "ui" / "controller.py").is_file():
            raise FileNotFoundError(f"Standalone geometry source missing: {REFERENCE_ROOT}")
        for path in (REFERENCE_ROOT, REFERENCE_ROOT / "vendor"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from PySide6.QtCore import QCoreApplication
        from building.actions.merge_close_buildings import MergeCloseBuildingsAction
        from ui.controller import BuildingGeneratorThread, MockApp

        class BuildingWorker(BuildingGeneratorThread):
            def _extract_composite_shell_mesh(self, composites, app=None):
                if app is not None:
                    app.non_manifold_buildings_dir = str(output / "diagnostics")
                return super()._extract_composite_shell_mesh(composites, app=app)

        self.application = QCoreApplication.instance() or QCoreApplication([])
        self.worker_class = BuildingWorker
        self.app_class = MockApp
        self.action = MergeCloseBuildingsAction(MockApp())
        self.osm = osm
        self.output = output

    def build_primary(self):
        worker = self.worker_class(str(self.osm))
        results, errors = [], []
        worker.finished.connect(results.append)
        worker.error.connect(errors.append)
        worker.run()
        if errors or not results:
            raise RuntimeError("\n".join(errors) or "Building worker returned no result")
        if not hasattr(worker, "workflow_composites") or results[0].get("buildings"):
            raise RuntimeError("Primary worker did not provide auditable composite coverage")
        self.parser = worker.workflow_osm_parser
        parsed = {
            self.action._element_source_id(element)
            for element in self.action._collect_source_elements(self.parser)
        }
        represented = self._represented(worker.workflow_composites)
        return results[0], parsed, represented, worker.workflow_merge_stats

    @staticmethod
    def _represented(composites):
        return {
            base_source_id(source_id)
            for composite in composites
            for source_id in composite.source_feature_ids
        }

    def recover(self, source_id: str):
        from repair import repair_mesh

        composites, stats = self.action.run_source_ids(self.parser, [source_id])
        if source_id not in self._represented(composites):
            raise ValueError("No composite represents this OSM source")
        worker = self.worker_class(str(self.osm))
        app = self.app_class()
        app.non_manifold_buildings_dir = str(self.output / "diagnostics")
        vertices, faces = worker._extract_composite_shell_mesh(composites, app=app)
        vertices, faces, report = repair_mesh(vertices, faces)
        return vertices, faces, {"merge": stats, "repair": report}
