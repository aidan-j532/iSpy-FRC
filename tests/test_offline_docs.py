import re
import unittest

from iSpy.config.iSpyConfig import iSpyConfig
from iSpy.core import performance
from iSpy.web.Backend.WebApp import create_app


class TestOfflineDocs(unittest.TestCase):
    def setUp(self):
        self.original_level = performance.get_level()
        self.web_app = create_app(cameras=[], config=iSpyConfig())
        self.client = self.web_app.flask_app.test_client()

    def tearDown(self):
        performance.set_level_for_run(self.original_level)

    def test_available_at_smooth_and_full_features(self):
        for level in (3, 4):
            with self.subTest(level=level):
                performance.set_level_for_run(level)
                response = self.client.get("/offline-docs")
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"iSpy FRC", response.data)
                self.assertEqual(
                    self.client.get("/offline-docs/docs/intro").status_code, 200
                )
                match = re.search(
                    r"/offline-docs/assets/css/[A-Za-z0-9._-]+",
                    response.get_data(as_text=True),
                )
                self.assertIsNotNone(match)
                self.assertEqual(self.client.get(match.group(0)).status_code, 200)

    def test_hidden_on_lower_performance_levels(self):
        for level in (0, 1, 2):
            with self.subTest(level=level):
                performance.set_level_for_run(level)
                self.assertEqual(self.client.get("/offline-docs").status_code, 404)
                self.assertEqual(
                    self.client.get("/offline-docs/docs/intro").status_code, 404
                )

    def test_sidebar_docs_link_follows_availability(self):
        online = 'href="https://aidan-j532.github.io/iSpy-FRC/"'

        performance.set_level_for_run(4)
        html = self.client.get("/dashboard").get_data(as_text=True)
        self.assertIn('href="/offline-docs"', html)
        self.assertNotIn(online, html)
        self.assertIn(">Docs</a", html)

        performance.set_level_for_run(2)
        html = self.client.get("/dashboard").get_data(as_text=True)
        self.assertIn(online, html)
        self.assertNotIn('href="/offline-docs"', html)

    def test_about_page_no_longer_links_docs(self):
        performance.set_level_for_run(4)
        html = self.client.get("/settings?tab=about").get_data(as_text=True)
        self.assertNotIn(">Documentation<", html)
        # The only docs link left is the sidebar item.
        self.assertEqual(html.count('href="/offline-docs"'), 1)


if __name__ == "__main__":
    unittest.main()
