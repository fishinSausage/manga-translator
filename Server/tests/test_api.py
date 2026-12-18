"""HTTP contract checks and optional importer-to-API PostgreSQL checks."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient
import psycopg
from psycopg import sql

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api
from test_import_anilist import fixture_cover, fixture_manga, importer


class HTTPContractTests(unittest.TestCase):
    def setUp(self):
        self.connect = Mock(side_effect=AssertionError("Invalid requests must not access the database"))
        self.client = TestClient(api.create_app(self.connect), raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(response.json()["error"]["code"], code)
        self.assertIsInstance(response.json()["error"]["message"], str)

    def test_missing_and_blank_search_return_contract_error(self):
        for parameters in ({}, {"search": ""}, {"search": " \t "}):
            with self.subTest(parameters=parameters):
                self.assert_error(self.client.get("/v1/mangas", params=parameters), 400, "invalid_request")
        self.connect.assert_not_called()

    def test_invalid_limits_return_400_before_database_access(self):
        for limit in ("0", "51", "-1", "1.0", "1.5", "abc", ""):
            with self.subTest(limit=limit):
                self.assert_error(self.client.get("/v1/mangas", params={"search": "One", "limit": limit}),
                                  400, "invalid_request")
        self.connect.assert_not_called()

    def test_malformed_cover_ids_return_400(self):
        for manga_id in ("0", "-1", "abc", "1.0", "1.5", "1e2"):
            with self.subTest(manga_id=manga_id):
                self.assert_error(self.client.get(f"/v1/mangas/{manga_id}/cover"), 400, "invalid_request")
        self.connect.assert_not_called()

    def test_positive_id_outside_database_range_is_not_found(self):
        self.assert_error(self.client.get("/v1/mangas/999999999999999999999/cover"), 404, "cover_not_found")
        self.connect.assert_not_called()

    def test_database_unavailability_returns_503_without_diagnostics(self):
        for error in (psycopg.OperationalError, psycopg.InterfaceError):
            for route in ("/v1/mangas?search=One", "/v1/mangas/30013/cover"):
                with self.subTest(error=error, route=route):
                    self.connect.side_effect = error("private database diagnostics")
                    response = self.client.get(route)
                    self.assert_error(response, 503, "service_unavailable")
                    self.assertNotIn("private", response.text)

    def test_unexpected_failure_returns_sanitized_500(self):
        self.connect.side_effect = RuntimeError("private implementation details")
        with self.assertLogs("api", level="ERROR"):
            response = self.client.get("/v1/mangas?search=One")
        self.assert_error(response, 500, "internal_error")
        self.assertNotIn("private", response.text)


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL to a disposable PostgreSQL database")
class DatabaseAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.connection = psycopg.connect(os.environ["TEST_DATABASE_URL"], autocommit=True)
        cls.schema = "api_test_" + uuid4().hex
        cls.connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(cls.schema)))
        cls.connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(cls.schema)))
        schema = Path(__file__).resolve().parents[1] / "docs" / "manga-schema.postgresql.sql"
        cls.connection.execute(schema.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(cls.schema)))
        cls.connection.close()

    def connect(self):
        connection = psycopg.connect(os.environ["TEST_DATABASE_URL"], autocommit=True)
        connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        return connection

    def setUp(self):
        self.connection.execute("TRUNCATE mangas CASCADE")
        self.client = TestClient(api.create_app(self.connect), raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def seed(self, cover=True):
        manga, image = fixture_manga(), fixture_cover()
        manga.aliases.extend([("romaji", "ONE PIECE"), ("local", "원피스")])
        importer.save_manga(self.connection, manga, image if cover else None)
        return manga, image

    def test_import_search_and_cover_follow_shared_contract(self):
        _manga, cover = self.seed()
        response = self.client.get("/v1/mangas?search=one%20piece")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"items": [
            {"id": 30013, "title": "One Piece", "cover_url": "/v1/mangas/30013/cover", "cover_version": 1}
        ]})
        image = self.client.get(response.json()["items"][0]["cover_url"])
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.content, cover.image_bytes)
        self.assertEqual(image.headers["content-type"], "image/png")
        self.assertEqual(image.headers["cache-control"], "no-cache")

    def test_unicode_and_multiple_matching_aliases_return_one_manga(self):
        self.seed()
        for needle in ("원피스", "ワンピース", "oNe PiEcE"):
            with self.subTest(needle=needle):
                response = self.client.get("/v1/mangas", params={"search": needle})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([item["id"] for item in response.json()["items"]], [30013])

    def test_no_matches_and_untitled_records_return_empty_list(self):
        self.connection.execute("INSERT INTO mangas (id) VALUES (40000)")
        self.connection.execute("INSERT INTO manga_titles VALUES (40000, 'local', 'hidden title')")
        for needle in ("hidden", "nonexistent title"):
            with self.subTest(needle=needle):
                response = self.client.get("/v1/mangas", params={"search": needle})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"items": []})

    def test_missing_cover_projects_zero_and_returns_404(self):
        self.seed(cover=False)
        self.connection.execute("UPDATE mangas SET cover_version = 7 WHERE id = 30013")
        item = self.client.get("/v1/mangas?search=One").json()["items"][0]
        self.assertIsNone(item["cover_url"])
        self.assertEqual(item["cover_version"], 0)
        for manga_id in (30013, 999999):
            with self.subTest(manga_id=manga_id):
                response = self.client.get(f"/v1/mangas/{manga_id}/cover")
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.json()["error"]["code"], "cover_not_found")
                self.assertEqual(response.headers["cache-control"], "no-cache")

    def test_search_treats_wildcards_and_sql_as_literal_text(self):
        self.seed(cover=False)
        self.connection.execute("INSERT INTO mangas (id, title) VALUES (%s, %s)", (40000, "A 100%_! Story"))
        for needle in ("%", "_", "!", "100%_!"):
            with self.subTest(needle=needle):
                response = self.client.get("/v1/mangas", params={"search": needle})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([item["id"] for item in response.json()["items"]], [40000])
        response = self.client.get("/v1/mangas", params={"search": "' OR TRUE --"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"items": []})

    def test_search_ranks_exact_then_word_start_then_anywhere_and_popularity_within_each(self):
        with self.connection.cursor() as cursor:
            cursor.executemany("INSERT INTO mangas (id, title, popularity) VALUES (%s, %s, %s)", [
                (40001, "Anoko no Kyoukaisen", 900000), (40002, "Jujutsu Kaisen", 300000),
                (40003, "Dai Kaisen", 2), (40004, "Minna Genki Kai!!", 130), (40005, "Kaisen", 1),
                (40006, "Kaisen Story", None), (40007, "One Piece: Party", 50), (40008, "One Piece", 10),
                (40009, "Love-One Piece", 99),
            ])
            # A popular alternate-title match competes on popularity, not on being a prefix.
            cursor.execute("INSERT INTO manga_titles VALUES (40004, 'synonym', 'Kaisenki Sea God')")
        cases = {"kaisen": [40005, 40002, 40004, 40003, 40006, 40001],
                 "one piece": [40008, 40009, 40007]}
        for needle, expected in cases.items():
            with self.subTest(needle=needle):
                response = self.client.get("/v1/mangas", params={"search": needle})
                self.assertEqual([item["id"] for item in response.json()["items"]], expected)

    def test_default_and_explicit_limits_preserve_server_order(self):
        with self.connection.cursor() as cursor:
            cursor.executemany("INSERT INTO mangas (id, title) VALUES (%s, %s)",
                               [(40000 + index, f"Manga {index:02}") for index in range(12)])
        default = self.client.get("/v1/mangas?search=Manga")
        self.assertEqual(len(default.json()["items"]), 10)
        limited = self.client.get("/v1/mangas?search=Manga&limit=2")
        self.assertEqual([item["id"] for item in limited.json()["items"]], [40000, 40001])

    def test_replaced_cover_exposes_new_version_and_bytes(self):
        manga, _old_cover = self.seed()
        replacement = fixture_cover("blue")
        importer.save_manga(self.connection, manga, replacement)
        item = self.client.get("/v1/mangas?search=One").json()["items"][0]
        self.assertEqual(item["cover_version"], 2)
        self.assertEqual(self.client.get(item["cover_url"]).content, replacement.image_bytes)

    def test_newly_imported_titles_are_visible_without_restarting_api(self):
        self.assertEqual(self.client.get("/v1/mangas?search=One").json(), {"items": []})
        self.seed()
        self.assertEqual(self.client.get("/v1/mangas?search=One").json()["items"][0]["id"], 30013)


if __name__ == "__main__":
    unittest.main()
