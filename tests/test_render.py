"""Rendered visual review: PNG views and multimodal message plumbing."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agents.planner import ChatModel, PlannerConfig
from geometry.mesh import Mesh
from geometry.render import render_view, render_views


class RenderTests(unittest.TestCase):
    def cube(self):
        corners = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
        faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return Mesh(corners, faces)

    def test_views_are_valid_deterministic_pngs(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = render_views(self.cube(), Path(directory), "cube", views=("side", "front"), size=96)
            self.assertEqual(len(paths), 2)
            for path in paths:
                data = path.read_bytes()
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(data), 80)
            again = render_view(self.cube(), Path(directory) / "again.png", "side", size=96)
            self.assertEqual(again.read_bytes(), paths[0].read_bytes())

    def test_zoom_render_still_produces_a_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = render_view(self.cube(), Path(directory) / "zoom.png", "side", size=64,
                               center=(0.5, 0.5, 0.5), radius=0.3)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


class VisualReviewTests(unittest.TestCase):
    def model(self):
        config = PlannerConfig("http://localhost:1/v1", "vision-model", "test-key")
        model = ChatModel(config)
        model.usage_role = "planner"
        captured = {}

        class FakeClient:
            def invoke(self, messages, config=None, **options):
                captured["messages"] = messages
                captured["options"] = options
                return SimpleNamespace(content=json.dumps(
                    {"looks_correct": False, "issues": ["the hole on the sail is still open"], "notes": "ok"}))

        model.client = FakeClient()
        return model, captured

    def test_review_images_sends_image_parts_and_parses_verdict(self):
        model, captured = self.model()
        with tempfile.TemporaryDirectory() as directory:
            image = render_view(
                Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float),
                     np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])),
                Path(directory) / "before.png", "side", size=32)
            verdict = model.review_images("compare", [image])
        self.assertEqual(verdict["looks_correct"], False)
        self.assertEqual(verdict["issues"], ["the hole on the sail is still open"])
        human = captured["messages"][1][1]
        self.assertIsInstance(human, list)
        self.assertEqual(human[0]["type"], "text")
        self.assertEqual(human[1]["type"], "image_url")
        self.assertTrue(human[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_plain_completion_still_sends_text(self):
        model, captured = self.model()
        reply = model.complete("system", {"hello": 1})
        self.assertEqual(reply["looks_correct"], False)
        self.assertIsInstance(captured["messages"][1][1], str)


class InspectNormalizationTests(unittest.TestCase):
    def test_pixel_dict_and_float_coordinates_are_normalized(self):
        from agents.planner import ChatPlanner, PlannerConfig
        planner = ChatPlanner(PlannerConfig("http://localhost:1/v1", "vision-model", "test-key"))
        planner.complete = lambda prompt, context, images=None: {
            "inspect": {"image": "result zoom 0 view", "pixel": {"x": 293.0, "y": 252.0}, "rings": 7}}
        actions, reason, diagnosis, request = planner._plan([], {"inspection_available": ["visual"]}, dual=True)
        self.assertEqual(actions, [])
        self.assertEqual(request.image, "result zoom 0")
        self.assertEqual(request.pixel, [293, 252])
        self.assertEqual(request.rings, 1)


class PlannerVisualRequestTests(unittest.TestCase):
    def test_planner_passes_visual_images_to_the_model_call(self):
        from agents.planner import ChatPlanner
        planner = ChatPlanner(PlannerConfig("http://localhost:1/v1", "vision-model", "test-key"))
        captured = {}

        def fake_complete(prompt, context, images=None):
            captured["images"] = images
            return {"actions": [], "reason": "look", "diagnosis": "d", "root_cause": "r"}

        planner.complete = fake_complete
        planner._plan([], {"visual_images": ["before-side.png"]}, dual=True)
        self.assertEqual(captured["images"], ["before-side.png"])


if __name__ == "__main__":
    unittest.main()
