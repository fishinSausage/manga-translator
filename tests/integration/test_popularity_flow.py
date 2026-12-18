"""Real Server HTTP to native Client flow, using a disposable catalog fixture."""
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Server"))
import api
from popularity import save_snapshot
from PIL import Image
import uvicorn


class PopularityFlowTests(unittest.TestCase):
    def test_top_100_api_order_covers_and_empty_history_reach_native_library(self):
        with tempfile.TemporaryDirectory(prefix="popularity-integration-") as temporary:
            directory = Path(temporary)
            snapshot = dict(version=1, source="AniList", items=[
                dict(id=1000 + index, popularity=1000 - index) for index in range(100)])
            path = directory / "popular.json"
            save_snapshot(snapshot, path)
            image = BytesIO()
            Image.new("RGB", (20, 30), "navy").save(image, format="PNG")
            png = image.getvalue()
            rows = [(1000 + index, f"Fixture manga {index}", 1 if index == 0 else 0, index == 0)
                    for index in reversed(range(100))]
            queries = []
            class Cursor:
                def __init__(self, values):
                    self.values = values
                def fetchall(self):
                    return self.values
                def fetchone(self):
                    return self.values[0]
            class Connection:
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def execute(self, query, parameters):
                    queries.append((query, parameters))
                    if "m.id = ANY(%s)" in query:
                        return Cursor(rows)
                    if "SELECT image_bytes" in query:
                        return Cursor([(png, "image/png")])
                    raise AssertionError("Unexpected database operation")
            app = api.create_app(Connection, path)
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 4
                while not server.started and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(server.started)
                code = """
import json,sys,time
from pathlib import Path
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from native_app.library_ui import LibraryPage
from native_app.server_catalog import ServerCatalog
app=QApplication([])
catalog=ServerCatalog(sys.argv[1],Path(sys.argv[2])/'covers')
page=LibraryPage(catalog)
deadline=time.monotonic()+8
while time.monotonic()<deadline:
    QTest.qWait(10)
    if page.recommendations.gallery.count()==100 and catalog.get('1000') and catalog.get('1000').cover:
        break
print(json.dumps(dict(count=page.recommendations.gallery.count(),history=page.history.gallery.count(),
                     ids=[title.id for title in catalog.recommendations],
                     cover=bool(catalog.get('1000') and catalog.get('1000').cover))))
page.deleteLater()
app.processEvents()
"""
                environment = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8")
                result = subprocess.run([str(ROOT / "Client/runtime/python.exe"), "-B", "-c", code,
                                         origin, str(directory)], env=environment, capture_output=True,
                                        text=True, encoding="utf-8", timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                received = json.loads(result.stdout)
                self.assertEqual(received["count"], 100)
                self.assertEqual(received["history"], 0)
                self.assertEqual(received["ids"], [str(1000 + index) for index in range(100)])
                self.assertTrue(received["cover"])
                self.assertEqual(len(queries[0][1][0]), 100)
            finally:
                server.should_exit = True
                thread.join(5)
                listener.close()


if __name__ == "__main__":
    unittest.main()
