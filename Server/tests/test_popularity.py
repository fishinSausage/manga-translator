"""Bounded top-100 fetch and database-backed popularity endpoint checks."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

from fastapi.testclient import TestClient

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "scripts"))
import api
import popularity
import refresh_popular


def fixture_snapshot():
    return dict(version=1, source="AniList", fetched_at="2026-12-05T00:00:00+00:00", items=[
        dict(id=1000 + index, title=f"Manga {index}", popularity=1000 - index) for index in range(100)])


class PopularityFetchTests(unittest.TestCase):
    def test_only_two_pages_of_50_are_fetched_and_no_catalog_scan_occurs(self):
        items = fixture_snapshot()["items"]
        client = Mock()
        client.request.side_effect = [dict(Page=dict(media=[dict(item, title={"english": item["title"]})
                                                          for item in items[start:start + 50]]))
                                     for start in (0, 50)]
        snapshot = popularity.fetch_top_100(client)
        self.assertEqual(len(snapshot["items"]), 100)
        self.assertEqual([call.args[1] for call in client.request.call_args_list], [{"page": 1}, {"page": 2}])
        for call in client.request.call_args_list:
            self.assertIn("POPULARITY_DESC", call.args[0])
            self.assertIn("perPage: 50", call.args[0])
            self.assertIn("format: MANGA", call.args[0])
            self.assertNotIn("staff", call.args[0])
            self.assertNotIn("coverImage", call.args[0])

    def test_duplicate_bad_counts_and_incomplete_source_pages_are_rejected(self):
        items = fixture_snapshot()["items"]
        pages = [[dict(item, title={"romaji": item["title"]}) for item in items[start:start + 50]] for start in (0, 50)]
        for bad_second in (pages[1][:49], [pages[0][0], *pages[1][1:]], [dict(pages[1][0], popularity=True), *pages[1][1:]]):
            client = Mock()
            client.request.side_effect = [dict(Page=dict(media=pages[0])), dict(Page=dict(media=bad_second))]
            with self.assertRaises(ValueError):
                popularity.fetch_top_100(client)

    def test_cache_validation_and_atomic_refresh_preserve_previous_snapshot(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "popular.json"
            popularity.save_snapshot(fixture_snapshot(), path)
            before = path.read_bytes()
            bad = fixture_snapshot()
            bad["items"][0]["popularity"] = -1
            with self.assertRaises(ValueError):
                popularity.save_snapshot(bad, path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(popularity.load_snapshot(path)), 100)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])
            with patch.object(refresh_popular, "fetch_top_100", side_effect=ValueError("fixture failure")):
                self.assertEqual(refresh_popular.main(["--output", str(path)]), 1)
            self.assertEqual(path.read_bytes(), before)


class PopularityAPITests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "popular.json"
        self.snapshot = fixture_snapshot()
        popularity.save_snapshot(self.snapshot, self.path)
        self.connection = MagicMock()
        self.connection.__enter__.return_value = self.connection
        self.connect = Mock(return_value=self.connection)
        self.rows = [(item["id"], item["title"], 1, True) for item in reversed(self.snapshot["items"])]
        self.connection.execute.return_value.fetchall.return_value = self.rows
        self.client = TestClient(api.create_app(self.connect, self.path), raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def test_ranking_order_and_existing_cover_contract_are_preserved(self):
        response = self.client.get("/v1/mangas/recommendations?limit=100")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/json")
        items = response.json()["items"]
        ids = [item["id"] for item in self.snapshot["items"]]
        self.assertEqual([item["id"] for item in items], ids)
        self.assertEqual(items[0]["cover_url"], "/v1/mangas/1000/cover")
        self.assertEqual(self.connection.execute.call_args.args[1], (ids,))
        self.assertIn("m.id = ANY(%s)", self.connection.execute.call_args.args[0])
        self.assertEqual(len(self.client.get("/v1/mangas/recommendations").json()["items"]), 10)

    def test_unimported_titles_are_skipped_without_losing_ranking_order(self):
        self.connection.execute.return_value.fetchall.return_value = [(1002, "Third", 0, False), (1000, "First", 1, True)]
        items = self.client.get("/v1/mangas/recommendations?limit=100").json()["items"]
        self.assertEqual([item["id"] for item in items], [1000, 1002])
        self.assertEqual(items[1]["cover_version"], 0)
        self.assertIsNone(items[1]["cover_url"])

    def test_invalid_limits_and_missing_snapshot_do_not_access_database(self):
        for value in ("0", "101", "1.0", "abc", "-1"):
            response = self.client.get("/v1/mangas/recommendations", params={"limit": value})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["error"]["code"], "invalid_request")
        self.path.unlink()
        self.assertEqual(self.client.get("/v1/mangas/recommendations").json(), {"items": [], "basis": "popularity"})
        self.connect.assert_not_called()

    def test_invalid_snapshot_returns_503_and_refresh_is_visible_without_restart(self):
        self.path.write_text("{}", encoding="utf-8")
        response = self.client.get("/v1/mangas/recommendations")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "service_unavailable")
        self.connect.assert_not_called()
        popularity.save_snapshot(self.snapshot, self.path)
        self.assertEqual(len(self.client.get("/v1/mangas/recommendations").json()["items"]), 10)


if __name__ == "__main__":
    unittest.main()
