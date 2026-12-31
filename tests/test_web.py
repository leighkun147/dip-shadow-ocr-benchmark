import importlib
import json
import re
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as app_main


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"


class WebAssetTests(unittest.TestCase):
    def test_assets_exist_and_are_nonempty(self):
        for filename in ("index.html", "style.css", "app.js"):
            with self.subTest(filename=filename):
                asset = WEB_DIR / filename
                self.assertTrue(asset.is_file())
                self.assertGreater(asset.stat().st_size, 0)

    def test_html_references_font_stylesheet_and_script_without_bundler(self):
        html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("Noto+Sans+Ethiopic", html)
        self.assertIn('href="/style.css"', html)
        self.assertIn('src="/app.js"', html)
        for artifact in ("vite", "webpack", "react", "tailwind", "type=\"module\""):
            with self.subTest(artifact=artifact):
                self.assertNotIn(artifact, html.lower())

    def test_javascript_uses_api_routes_and_safe_text_rendering(self):
        script = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        self.assertIn('fetch("/api/health")', script)
        self.assertIn('fetch("/api/process"', script)
        self.assertIn("hybrid_cascade", script)
        self.assertIn("outputContent.textContent", script)
        self.assertNotRegex(script, re.compile(r"\.innerHTML\s*="))
        self.assertNotIn("insertAdjacentHTML", script)


class StaticAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api_module = importlib.reload(app_main)
        cls.client = TestClient(cls.api_module.app)

    def test_static_root_assets_and_api_are_served(self):
        root_response = self.client.get("/")
        self.assertEqual(root_response.status_code, 200)
        self.assertIn("ShadowDoc AI", root_response.text)

        self.assertEqual(self.client.get("/style.css").status_code, 200)
        self.assertEqual(self.client.get("/app.js").status_code, 200)

        health_response = self.client.get("/api/health")
        self.assertEqual(health_response.status_code, 200)
        self.assertEqual(health_response.json()["status"], "ok")
        self.assertEqual(health_response.headers["content-type"].split(";")[0], "application/json")

    def test_openapi_api_routes_remain_available(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        paths = response.json()["paths"]
        self.assertIn("/api/health", paths)
        self.assertIn("/api/process", paths)


if __name__ == "__main__":
    unittest.main()
