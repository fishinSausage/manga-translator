"""Popularity shelf order, cached covers and no-history startup behavior."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QBuffer, QIODevice
from PyQt6.QtGui import QImage, QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from native_app.catalog import DevelopmentCatalog
from native_app.library_ui import LibraryPage
from native_app.server_catalog import ServerCatalog
from native_app.settings import APP

LIGHTGCN = "/v1/mangas/recommendations?limit=20&model=lightgcn"
BIPN = "/v1/mangas/recommendations?limit=20&model=bipn"


class PopularRecommendationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary_root = APP / "output/test-workspaces"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.requests = []
        self.credentials = {}
        self.status = 200
        self.body = {"items": [dict(id=1000 + index, title=f"Popular {index}",
                         cover_url="/v1/mangas/1000/cover" if index == 0 else None,
                         cover_version=1 if index == 0 else 0) for index in range(20)]}
        image = QImage(20, 30, QImage.Format.Format_RGB32)
        image.fill(QColor("#263146"))
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "PNG")
        png = bytes(buffer.data())
        fixture = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                fixture.requests.append(self.path)
                fixture.credentials[self.path] = self.headers.get("Authorization")
                if self.path.startswith("/v1/mangas/recommendations?"):
                    status, data, mime = fixture.status, json.dumps(fixture.body).encode(), "application/json"
                elif self.path == "/v1/mangas/1000/cover":
                    status, data, mime = 200, png, "image/png"
                else:
                    status, data, mime = 404, b"", "text/plain"
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.catalog = ServerCatalog(f"http://127.0.0.1:{self.server.server_port}", Path(self.temporary.name))
        self.page = None

    def tearDown(self):
        if self.page is not None:
            self.page.deleteLater()
        self.catalog.cancel_search()
        self.app.processEvents()
        self.catalog.deleteLater()
        self.app.processEvents()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def wait_until(self, predicate):
        deadline = time.monotonic() + 4
        while not predicate() and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertTrue(predicate())

    def test_new_user_receives_20_titles_in_server_order_and_covers_update_in_place(self):
        self.page = LibraryPage(self.catalog)
        self.wait_until(lambda: self.page.recommendations.gallery.count() == 20)
        self.assertEqual(self.page.history.gallery.count(), 0)
        self.assertEqual([title.id for title in self.catalog.recommendations], [str(1000 + index) for index in range(20)])
        self.assertIn("인기순", self.page.recommendations.heading.text())
        self.assertEqual(self.page.recommendations.gallery.item(0).text(), "Popular 0")
        self.wait_until(lambda: bool(self.catalog.get("1000").cover))
        self.assertEqual(self.page.recommendations.gallery.count(), 20)
        self.catalog.load_recommendations()
        self.assertEqual(self.requests.count(BIPN), 1)

    def test_switching_catalog_ignores_late_popularity_and_cover_results(self):
        self.page = LibraryPage(self.catalog)
        fixture_catalog = DevelopmentCatalog()
        self.page.set_catalog(fixture_catalog)
        self.wait_until(lambda: self.catalog._recommendations_loaded)
        self.assertEqual(self.page.recommendations.gallery.count(), len(fixture_catalog.titles))

    def test_retry_recovers_after_server_is_available_without_reopening_library(self):
        self.status = 503
        self.page = LibraryPage(self.catalog)
        self.wait_until(lambda: not self.page.recommendations_retry.isHidden())
        self.assertEqual(self.page.recommendations.gallery.count(), 0)
        self.assertFalse(self.catalog._recommendations_loaded)
        self.status = 200
        self.page.recommendations_retry.click()
        self.assertTrue(self.page.recommendations_retry.isHidden())
        self.wait_until(lambda: self.page.recommendations.gallery.count() == 20)
        self.assertTrue(self.page.recommendations_retry.isHidden())
        self.assertEqual(self.requests.count(BIPN), 2)

    def test_missing_endpoint_reports_error_and_empty_list_is_distinct(self):
        self.status = 404
        errors = []
        self.catalog.recommendationsFailed.connect(errors.append)
        self.page = LibraryPage(self.catalog)
        self.wait_until(lambda: bool(errors))
        self.assertIn("restart", self.page.recommendations.empty.text())
        self.assertEqual(self.page.recommendations.gallery.count(), 0)
        self.status, self.body = 200, {"items": []}
        self.catalog.load_recommendations()
        self.wait_until(lambda: self.catalog._recommendations_loaded)
        self.assertIn("No popular manga", self.page.recommendations.empty.text())

    def test_app_credential_goes_only_to_recommendations_and_lightgcn_shelf_is_labelled(self):
        self.catalog.token = "t" * 43
        self.body["basis"] = "lightgcn"
        self.page = LibraryPage(self.catalog)
        self.wait_until(lambda: self.page.recommendations.gallery.count() == 20)
        self.assertIn("맞춤 추천", self.page.recommendations.heading.text())
        self.assertIn("LightGCN", self.page.recommendations.heading.toolTip())
        self.wait_until(lambda: bool(self.catalog.get("1000").cover))
        self.assertEqual(self.credentials[BIPN], "Bearer " + "t" * 43)
        self.assertIsNone(self.credentials["/v1/mangas/1000/cover"])
        self.body["basis"] = "popularity"
        self.catalog.reload_recommendations()
        self.wait_until(lambda: "인기순" in self.page.recommendations.heading.text())
        self.assertEqual(self.requests.count(BIPN), 2)

    def test_mode_buttons_are_hidden_until_enabled_and_mark_the_model_in_use(self):
        self.page = LibraryPage(self.catalog)
        self.body["basis"] = "bipn"
        self.wait_until(lambda: self.page.recommendations.gallery.count() == 20)
        self.assertTrue(all(button.isHidden() for button in self.page.recommender_buttons.values()))
        self.assertEqual(self.requests, [BIPN])  # BIPN without any button
        self.assertIn("맞춤 추천 · BIPN", self.page.recommendations.heading.text())
        self.page.recommender_enabled = True  # as in demo mode
        self.page.set_catalog(self.catalog)
        lightgcn, bipn = (self.page.recommender_buttons[model] for model in ("lightgcn", "bipn"))
        self.assertFalse(bipn.isHidden())
        self.assertEqual((bipn.isChecked(), bipn.text()), (True, "● BIPN · on"))
        self.assertEqual((lightgcn.isChecked(), lightgcn.text()), (False, "LightGCN"))
        chosen = []
        def switch(model):
            chosen.append(model)
            self.catalog.recommender = model
            self.catalog.reload_recommendations()
        self.page.recommenderChanged.connect(switch)
        self.body["basis"] = "lightgcn"
        lightgcn.click()
        self.assertEqual(chosen, ["lightgcn"])
        self.assertEqual((lightgcn.isChecked(), lightgcn.text(), bipn.isChecked(), bipn.text()),
                         (True, "● LightGCN · on", False, "BIPN"))
        self.wait_until(lambda: "LightGCN" in self.page.recommendations.heading.text())
        self.assertEqual(self.requests.count(LIGHTGCN), 1)
        lightgcn.click()  # already in use: no second request
        self.assertEqual(chosen, ["lightgcn"])
        self.body.pop("basis")
        self.catalog.reload_recommendations()
        self.wait_until(lambda: "인기순" in self.page.recommendations.heading.text())
        self.assertIn("LightGCN", self.page.recommendations.heading.toolTip())
        self.assertTrue(lightgcn.isChecked())

    def test_more_than_20_titles_are_rejected_and_grid_mode_fits_10_per_row(self):
        self.body["items"] += [dict(id=2000, title="Extra", cover_url=None, cover_version=0)]
        errors = []
        self.catalog.recommendationsFailed.connect(errors.append)
        self.page = LibraryPage(self.catalog)
        self.wait_until(lambda: bool(errors))
        self.assertIn("invalid", errors[0])
        shelf = self.page.recommendations
        shelf.set_columns(10)   # demo mode
        shelf.set_entries((str(index), f"Title {index}", "", "") for index in range(20))
        self.assertTrue(all(arrow.isHidden() for arrow in shelf.arrows))
        for width in (1900, 1100):
            self.page.resize(width, 980)
            self.page.show()
            self.app.processEvents()
            tops = [shelf.gallery.visualItemRect(shelf.gallery.item(index)).top() for index in range(20)]
            self.assertEqual([tops.count(top) for top in sorted(set(tops))], [10, 10])
            self.assertTrue(shelf.gallery.viewport().rect().contains(shelf.gallery.visualItemRect(shelf.gallery.item(19))))
        shelf.set_columns(None)
        self.assertFalse(shelf.gallery.isWrapping())
        self.assertFalse(any(arrow.isHidden() for arrow in shelf.arrows))

    def test_development_catalog_hides_mode_buttons(self):
        self.page = LibraryPage(DevelopmentCatalog())
        self.assertTrue(all(button.isHidden() for button in self.page.recommender_buttons.values()))


if __name__ == "__main__":
    unittest.main()
