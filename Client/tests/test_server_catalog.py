"""Client contract checks against a local HTTP fixture, without model requests."""
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QBuffer, QIODevice, QTimer, Qt
from PyQt6.QtGui import QImage, QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from native_app.library_ui import TitleSelectionDialog
from native_app.server_catalog import ServerCatalog
from native_app.session import SessionStore
from native_app.settings import DEFAULTS
from native_app.window import MainWindow


class ServerCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="catalog-client-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.requests = []
        self.version = 1
        self.cover_status = 200
        self.bad_cover = False
        self.cover_delay = 0
        self.old_cover_started = threading.Event()
        self.old_cover_release = threading.Event()
        self.hold_first_cover = False
        image = QImage(30, 40, QImage.Format.Format_RGB32)
        image.fill(QColor("red"))
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        self.assertTrue(image.save(buffer, "PNG"))
        self.png = bytes(buffer.data())
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                parsed = urlsplit(self.path)
                fixture.requests.append(self.path)
                if parsed.path == "/v1/mangas":
                    query = parse_qs(parsed.query)["search"][0]
                    if query == "slow":
                        time.sleep(0.35)
                    if query == "unavailable":
                        status, body = 503, {"error": {"code": "service_unavailable", "message": "fixture"}}
                    elif query == "rejected":
                        status, body = 400, {"error": {"code": "invalid_request", "message": "fixture invalid search"}}
                    elif query == "server-error":
                        status, body = 500, {"error": {"code": "internal_error", "message": "fixture failure"}}
                    elif query == "invalid":
                        status, body = 200, {"items": [{"id": "wrong"}]}
                    elif query == "empty":
                        status, body = 200, {"items": []}
                    else:
                        status, body = 200, {"items": [
                            {"id": 30013, "title": query, "cover_url": "/v1/mangas/30013/cover",
                             "cover_version": fixture.version},
                            {"id": 2, "title": "No cover", "cover_url": None, "cover_version": 0}]}
                    data, mime = json.dumps(body).encode(), "application/json"
                elif parsed.path == "/v1/mangas/30013/cover":
                    if fixture.hold_first_cover:
                        fixture.hold_first_cover = False
                        fixture.old_cover_started.set()
                        fixture.old_cover_release.wait(3)
                    time.sleep(fixture.cover_delay)
                    status, data, mime = fixture.cover_status, b"broken" if fixture.bad_cover else fixture.png, "image/png"
                else:
                    status, data, mime = 404, b"", "text/plain"
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.catalogs, self.dialogs, self.windows = [], [], []
        self.catalog = self.catalog_at(self.origin)

    def tearDown(self):
        self.old_cover_release.set()
        for dialog in self.dialogs:
            dialog.reject()
            dialog.deleteLater()
        for window in self.windows:
            window.close()
            window.timer.stop()
            window.save_timer.stop()
            window.deleteLater()
        for catalog in self.catalogs:
            catalog.cancel_search()
            catalog.deleteLater()
        self.app.processEvents()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def catalog_at(self, origin):
        catalog = ServerCatalog(origin, self.directory / "cache")
        self.catalogs.append(catalog)
        return catalog

    def wait_until(self, predicate, timeout=3000):
        stopped = time.monotonic() + timeout / 1000
        while not predicate() and time.monotonic() < stopped:
            QTest.qWait(10)
        self.assertTrue(predicate(), "Timed out waiting for Qt network activity")

    def search(self, query, catalog=None):
        catalog = catalog or self.catalog
        results = []
        slot = lambda text, items: results.append(items)
        catalog.searchFinished.connect(slot)
        catalog.search(query)
        self.wait_until(lambda: bool(results))
        catalog.searchFinished.disconnect(slot)
        return results[0]

    def cover_requests(self):
        return Counter(urlsplit(path).path for path in self.requests)["/v1/mangas/30013/cover"]

    def dialog(self):
        dialog = TitleSelectionDialog(self.catalog)
        self.dialogs.append(dialog)
        return dialog

    def test_search_encoding_order_stable_id_and_missing_cover(self):
        results = self.search("원피스 + & One")
        self.assertEqual([title.id for title in results], ["30013", "2"])
        self.assertEqual(results[0].title, "원피스 + & One")
        self.assertEqual(results[0].metadata()["cover_version"], 1)
        self.assertEqual(results[1].cover, "")
        query = parse_qs(urlsplit(self.requests[0]).query)
        self.assertEqual(query, {"search": ["원피스 + & One"], "limit": ["10"]})
        self.wait_until(lambda: bool(self.catalog.get("30013").cover))
        self.assertEqual(self.cover_requests(), 1)

    def test_disk_cache_reused_and_changed_version_downloaded(self):
        self.search("one")
        self.wait_until(lambda: bool(self.catalog.get("30013").cover))
        first = self.catalog.get("30013").cover
        second = self.catalog_at(self.origin + "/v1/")
        results = self.search("one", second)
        self.assertEqual(results[0].cover, first)
        self.assertEqual(self.cover_requests(), 1)
        self.version = 2
        results = self.search("one", second)
        self.assertFalse(results[0].cover)
        self.wait_until(lambda: bool(second.get("30013").cover))
        self.assertNotEqual(first, second.get("30013").cover)
        self.assertEqual(self.cover_requests(), 2)

    def test_late_old_cover_does_not_replace_newer_version(self):
        self.hold_first_cover = True
        self.search("one")
        self.wait_until(self.old_cover_started.is_set)
        self.version = 2
        self.search("one")
        self.wait_until(lambda: bool(self.catalog.get("30013").cover))
        self.old_cover_release.set()
        self.wait_until(lambda: not self.catalog._covers)
        self.assertEqual(self.catalog.get("30013").cover_version, 2)
        self.assertTrue(self.catalog.get("30013").cover.endswith("30013-2.img"))

    def test_debounce_selection_and_errors_are_distinct_from_no_matches(self):
        dialog = self.dialog()
        dialog.search.setText("on")
        QTest.qWait(100)
        dialog.search.setText("one")
        self.assertFalse(self.requests)
        self.wait_until(lambda: dialog.results.count() == 2)
        dialog.results.setCurrentRow(0)
        self.assertTrue(dialog.choose.isEnabled())
        dialog.search.setText("empty")
        self.assertFalse(dialog.choose.isEnabled())
        self.wait_until(lambda: "No matching title" in dialog.status.text())
        dialog.search.setText("unavailable")
        self.wait_until(lambda: "temporarily unavailable" in dialog.status.text())
        self.assertEqual(dialog.results.count(), 0)
        dialog.search.setText("invalid")
        self.wait_until(lambda: "invalid response" in dialog.status.text())
        dialog.search.setText("rejected")
        self.wait_until(lambda: "Search rejected: fixture invalid search" in dialog.status.text())
        dialog.search.setText("server-error")
        self.wait_until(lambda: "could not complete" in dialog.status.text())
        dialog.search.clear()
        self.assertIsNone(dialog.selected_title)

    def test_in_flight_old_search_cannot_repopulate_after_query_change(self):
        dialog = self.dialog()
        dialog.search.setText("slow")
        self.wait_until(lambda: any("search=slow" in request for request in self.requests))
        dialog.search.setText("new")
        self.wait_until(lambda: dialog.results.count() == 2)
        QTest.qWait(400)
        self.assertEqual(dialog.results.item(0).text(), "new")
        self.assertFalse(dialog.choose.isEnabled())

    def test_failed_or_invalid_cover_keeps_title_selectable(self):
        for status, bad in ((404, False), (200, True)):
            with self.subTest(status=status):
                self.cover_status, self.bad_cover = status, bad
                dialog = self.dialog()
                dialog.search.setText("one")
                self.wait_until(lambda: dialog.results.count() == 2)
                self.wait_until(lambda: not self.catalog._covers)
                dialog.results.setCurrentRow(0)
                self.assertTrue(dialog.choose.isEnabled())
                self.assertFalse(dialog.selected_title.cover)
                dialog.reject()
                self.dialogs.remove(dialog)
                dialog.deleteLater()

    def test_unreachable_server_reports_error_without_blocking_ui(self):
        unavailable = self.catalog_at("http://127.0.0.1:1")
        errors = []
        unavailable.searchFailed.connect(lambda query, message: errors.append(message))
        ticks = []
        QTimer.singleShot(0, lambda: ticks.append(True))
        unavailable.search("one")
        self.wait_until(lambda: bool(errors) and bool(ticks), timeout=8000)
        self.assertIn("Cannot reach", errors[0])

    def test_invalid_server_configuration_is_reported_without_crashing(self):
        for address in ("http://[invalid", "http://localhost:bad", "not-a-url"):
            with self.subTest(address=address):
                catalog = self.catalog_at(address)
                errors = []
                catalog.searchFailed.connect(lambda query, message: errors.append(message))
                catalog.search("one")
                self.assertIn("MANGA_CATALOG_URL", errors[0])

    def test_server_selection_survives_batch_save_and_history_restore(self):
        self.hold_first_cover = True
        title = self.search("One Piece")[0]
        self.wait_until(self.old_cover_started.is_set)
        image = self.directory / "page.png"
        image.write_bytes(self.png)
        store = SessionStore(self.directory / "workspace/session.json")
        window = MainWindow(dict(DEFAULTS), session_store=store, catalog=self.catalog)
        self.windows.append(window)
        self.assertEqual(window.recommendation_page.recommendations.gallery.count(), 0)
        self.assertTrue(window.start_manga_batch(title, [image]))
        self.assertEqual(window.batch.manga["id"], "30013")
        self.assertEqual(window.batch.manga["source"], "server")
        self.assertEqual(window.batch.manga["cover_version"], 1)
        window.show_manga_details(title.id)
        self.assertFalse(window.workspace_header._identity[1])
        self.old_cover_release.set()
        self.wait_until(lambda: bool(window.workspace_header._identity[1]))
        self.assertEqual(window.workspace_header._identity[1], window.details_page.header._identity[1])
        self.assertEqual(window.workspace_header._identity[1], self.catalog.get(title.id).cover)
        window.save_session()
        restored_catalog = self.catalog_at(self.origin)
        restored = MainWindow(dict(DEFAULTS), session_store=store, catalog=restored_catalog)
        self.windows.append(restored)
        restored.show_manga_details("30013")
        self.assertEqual(restored.details_page.manga.id, "30013")
        self.assertEqual(restored.details_page.manga.cover, self.catalog.get("30013").cover)
        self.assertEqual(restored.details_page.manga.source, "server")
        self.assertEqual(restored.history_entries()[0].cover, restored.details_page.manga.cover)

    def test_runtime_default_uses_server_and_does_not_load_sample_recommendations(self):
        with patch.dict(os.environ, {"MANGA_CATALOG_URL": self.origin}):
            window = MainWindow(dict(DEFAULTS), session_store=SessionStore(self.directory / "runtime/session.json"))
        self.windows.append(window)
        self.assertIsInstance(window.catalog, ServerCatalog)
        self.assertEqual(window.catalog.origin, self.origin)
        self.assertEqual(window.recommendation_page.recommendations.gallery.count(), 0)


if __name__ == "__main__":
    unittest.main()
