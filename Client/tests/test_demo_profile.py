"""The demo library syncs under the one shared demo profile; no real server or model calls."""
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

from PyQt6.QtGui import QColor, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from native_app import demo_history
from native_app.catalog import MangaTitle
from native_app.demo_mode import DEMO_PROFILE
from native_app.library_store import LibraryStore
from native_app.session import SessionStore
from native_app.settings import APP, DEFAULTS
from native_app.window import MainWindow


class DemoProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = APP / "output/test-workspaces"
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="demo-profile-", dir=root)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.profiles = {}      # credential -> registration body
        self.saved = []         # (credential, media_id, body)
        self.recommended = []   # credential sent with each recommendations request
        self.models = []        # model asked for by each recommendations request
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, payload, status=200):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def body(self):
                return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

            def do_POST(self):
                body = self.body()
                fixture.profiles[self.headers["Authorization"]] = body
                self.send(dict(user_id=1000000000000 + len(fixture.profiles), app_id=body["app_id"]))

            def do_PUT(self):
                body = self.body()
                fixture.saved.append((self.headers["Authorization"], self.path.rsplit("/", 1)[1], body))
                self.send(dict(media_id=int(self.path.rsplit("/", 1)[1]), revision=body["revision"]))

            def do_GET(self):
                if self.path == "/v1/activity":
                    self.send(dict(items=[]))
                elif self.path.startswith("/v1/mangas/recommendations"):
                    credential = self.headers.get("Authorization")
                    fixture.recommended.append(credential)
                    fixture.models.append(parse_qs(urlsplit(self.path).query).get("model", [None])[0])
                    demo = fixture.profiles.get(credential, {}).get("demo", False)
                    self.send(dict(items=[dict(id=30002 if demo else 30013, title="Berserk" if demo else "One Piece",
                                               cover_url=None, cover_version=0)],
                                   basis="lightgcn" if demo else "popularity"))
                else:
                    self.send({}, 404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        origin = f"http://127.0.0.1:{self.server.server_port}"
        with patch.dict(os.environ, {"MANGA_CATALOG_URL": origin}):
            self.window = MainWindow(dict(DEFAULTS), session_store=SessionStore(self.directory / "session.json"))

    def tearDown(self):
        window = self.window
        syncs = [window.activity_sync, window.demo_mode.profile_sync]
        window.close()
        window.timer.stop()
        window.save_timer.stop()
        for sync in syncs:
            if sync is not None:
                sync.timer.stop()
                if sync.reply is not None:
                    sync.reply.abort()
        window.deleteLater()
        QTest.qWait(20)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def wait_until(self, predicate, seconds=10):
        deadline = time.monotonic() + seconds
        while not predicate() and time.monotonic() < deadline:
            QTest.qWait(20)
        self.assertTrue(predicate())

    def test_demo_registers_its_own_demo_profile_and_gets_its_recommendations(self):
        window = self.window
        normal = "Bearer " + window.activity_sync.token
        self.wait_until(lambda: normal in self.profiles)
        self.assertNotIn("demo", self.profiles[normal])
        self.wait_until(lambda: bool(self.models))
        self.assertEqual(set(self.models), {"bipn"})  # the normal library always asks for BIPN
        # An empty History is below the cut-off: popularity, without the credential.
        self.assertEqual(set(self.recommended), {None})
        self.assertTrue(all(button.isHidden() for button in window.recommendation_page.recommender_buttons.values()))
        self.assertTrue(window.demo_mode.enter())
        demo_sync = window.library_store.activity_sync
        self.assertIsNotNone(demo_sync)
        self.assertIsNot(demo_sync, window.activity_sync)
        self.assertTrue(demo_sync.profile_path.is_relative_to(window.demo_mode.root / "workspace"))
        # Every computer uses the same demo profile, not a credential of its own.
        self.assertEqual((demo_sync.profile["app_id"], demo_sync.token), DEMO_PROFILE)
        self.assertNotIn("protected_token", demo_sync.profile)
        demo = "Bearer " + demo_sync.token
        self.assertNotEqual(demo, normal)
        self.wait_until(lambda: self.profiles.get(demo, {}).get("demo") is True)
        # The sample syncs to the demo profile with its exact AniList scores.
        self.wait_until(lambda: not demo_sync.state["pending"] and demo_sync.ready)
        scores = {media_id: body.get("score_100") for credential, media_id, body in self.saved if credential == demo}
        self.assertEqual(len(scores), len(demo_history.TITLES))
        self.assertEqual(scores["33009"], 92)
        self.assertEqual(scores["30054"], 65)
        self.assertIsNone(scores["46765"])
        statuses = {media_id: body.get("status") for credential, media_id, body in self.saved if credential == demo}
        self.assertEqual(statuses["105778"], "CURRENT")
        self.assertFalse(any(credential == normal for credential, _media_id, _body in self.saved))
        # The shelf is shown in demo and follows the demo profile.
        page = window.recommendation_page
        buttons = page.recommender_buttons
        self.wait_until(lambda: page.recommendations.gallery.count() == 1 and "맞춤 추천" in page.recommendations.heading.text())
        self.assertEqual(self.recommended[-1], demo)
        self.assertEqual(page.recommendations.gallery.item(0).text(), "Berserk")
        # Only the demo shows the model buttons; it starts on the saved choice, BIPN by default.
        self.assertEqual(self.models[-1], "bipn")
        self.assertFalse(buttons["bipn"].isHidden())
        self.assertEqual(buttons["bipn"].text(), "● BIPN · on")
        with patch("native_app.window.save_preferences") as save:
            buttons["lightgcn"].click()
        self.assertEqual(save.call_args.args[0]["recommender"], "lightgcn")
        self.wait_until(lambda: self.models[-1] == "lightgcn" and self.recommended[-1] == demo)
        window.demo_mode.exit_demo()
        self.wait_until(lambda: self.recommended[-1] is None and "인기순" in page.recommendations.heading.text())
        self.assertEqual(self.models[-1], "bipn")
        # One History title reaches the cut-off and the shelf asks with the normal profile.
        image = QImage(20, 30, QImage.Format.Format_RGB32)
        image.fill(QColor("#263146"))
        self.assertTrue(image.save(str(self.directory / "page.png")))
        window.start_manga_batch(MangaTitle("30013", "One Piece", source="server"), [self.directory / "page.png"])
        window.save_session()
        window.show_page(1)
        self.wait_until(lambda: self.recommended[-1] == normal)
        self.assertTrue(all(button.isHidden() for button in buttons.values()))
        self.assertIs(window.library_store.activity_sync, window.activity_sync)


class FakeSync:
    """The part of ActivitySync the sample seeding uses: a journal path and its records."""
    def __init__(self, path):
        self.path = path
        self.records = {}

    def values(self, media_id):
        return self.records.get(str(media_id), {})

    def change(self, media_id, **fields):
        self.records[str(media_id)] = {**self.values(media_id), **fields}


class SampleJournalTests(unittest.TestCase):
    def test_each_new_journal_receives_the_sample_once(self):
        root = APP / "output/test-workspaces"
        root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="demo-journal-", dir=root)
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        store = LibraryStore(directory)
        store.activity_sync = FakeSync(directory / "activity-first.json")
        self.assertTrue(demo_history.seed_demo_history(store))
        self.assertEqual(store.activity_sync.values("33009")["score_100"], 92)
        store.set_rating("30002", 3)  # the user changed Berserk's rating
        # Another computer or server address: the same library, a journal of its own.
        store.activity_sync = second = FakeSync(directory / "activity-second.json")
        self.assertFalse(demo_history.seed_demo_history(store))
        self.assertEqual(len(second.records), len(demo_history.TITLES))
        self.assertEqual(second.values("105778")["status"], "CURRENT")   # unrated titles too
        self.assertNotIn("score_100", second.values("105778"))
        self.assertEqual(second.values("33009")["score_100"], 92)         # exact, not 90
        self.assertNotIn("score_100", second.values("30002"))             # the profile seed sends 30
        # Once per journal.
        second.records.clear()
        self.assertFalse(demo_history.seed_demo_history(store))
        self.assertEqual(second.records, {})


if __name__ == "__main__":
    unittest.main()
