"""Fixture-only HTTP tests; optional isolated-schema PostgreSQL integration tests."""

from dataclasses import replace
from email.message import Message
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, call, patch
from urllib.error import HTTPError
from uuid import uuid4

import psycopg
from psycopg import sql
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import import_anilist as importer


def image_bytes(color="red", image_format="PNG"):
    output = BytesIO()
    Image.new("RGB", (2, 3), color).save(output, format=image_format)
    return output.getvalue()


def response(payload, content_type="application/json"):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    result = BytesIO(body)
    result.headers = {"Content-Type": content_type}
    return result


def staff_page(edges, has_next=False):
    return {"pageInfo": {"hasNextPage": has_next}, "edges": edges}


def author(staff_id=7, role="Story & Art", name="Author One"):
    return {"role": role, "node": {"id": staff_id, "name": {"full": name, "native": None}}}


def media():
    return {"id": 30013, "popularity": 300000,
            "title": {"english": "One Piece", "romaji": "ONE PIECE", "native": "ワンピース"},
            "synonyms": ["원피스", "원피스", "  "],
            "genres": ["Adventure"],
            "tags": [{"id": 1, "name": "Pirates", "rank": 100, "isAdult": False,
                      "isGeneralSpoiler": False, "isMediaSpoiler": False}],
            "staff": staff_page([author()]),
            "coverImage": {"large": "https://s4.anilist.co/test.png", "medium": None}}


def fixture_manga():
    return importer.Manga(30013, "One Piece", [("english", "One Piece"), ("native", "ワンピース")],
                          ["Adventure"], [{"id": 1, "name": "Pirates", "rank": 100}],
                          [{"id": 7, "name": "Author One", "role": "Story & Art"}],
                          "https://s4.anilist.co/test.png")


def fixture_cover(color="red"):
    data = image_bytes(color)
    return importer.Cover(data, "image/png", hashlib.sha256(data).digest(),
                          "https://s4.anilist.co/test.png")


class SourceTests(unittest.TestCase):
    def test_popularity_is_parsed_and_invalid_values_are_rejected(self):
        client = importer.AniListClient(interval=0)
        self.assertEqual(client.from_media(media()).popularity, 300000)
        self.assertIsNone(client.from_media(dict(media(), popularity=None)).popularity)
        for bad in (-1, True, "5"):
            with self.subTest(popularity=bad):
                with self.assertRaises(importer.ImportFailure):
                    client.from_media(dict(media(), popularity=bad))

    def test_catalog_uses_ascending_id_cursor(self):
        client = importer.AniListClient(interval=0)
        client.catalog_bounds = (30001, 40000)
        with patch.object(importer, "urlopen", return_value=response({"data": {"Page": {"media": [media()]}}})) as fetch:
            page = client.catalog_page(30000)
        self.assertEqual([item["id"] for item in page], [30013])
        query = json.loads(fetch.call_args.args[0].data)
        self.assertEqual(query["variables"]["ids"], list(range(30001, 31001)))
        self.assertIn("id_in: $ids", query["query"])
        self.assertIn("format: MANGA", query["query"])

    def test_catalog_rejects_nonadvancing_ids(self):
        for items in ([media(), media()], [{"id": 30000}], [None]):
            client = importer.AniListClient(interval=0)
            client.catalog_bounds = (30001, 40000)
            with self.subTest(items=items):
                with patch.object(importer, "urlopen", return_value=response({"data": {"Page": {"media": items}}})):
                    with self.assertRaises(importer.ImportFailure):
                        client.catalog_page(30000)

    def test_catalog_skips_empty_id_ranges_and_stops_at_last_id(self):
        client = importer.AniListClient(interval=0)
        bounds = {"first": {"media": [{"id": 30001}]}, "last": {"media": [{"id": 32003}]}}
        with patch.object(importer, "urlopen", side_effect=[
                response({"data": bounds}), response({"data": {"Page": {"media": []}}}),
                response({"data": {"Page": {"media": [{"id": 31005}]}}})]) as fetch:
            self.assertEqual(client.catalog_page(0), [{"id": 31005}])
        self.assertEqual(json.loads(fetch.call_args.args[0].data)["variables"]["ids"][0], 31001)
        self.assertEqual(client.catalog_page(32003), [])

    def test_metadata_pagination_filters_roles_and_deduplicates_aliases(self):
        first = media()
        first["staff"] = staff_page([author(), author(8, "Translator", "Not an author")], True)
        second = {"id": 30013, "staff": staff_page([author(), author(9, "Art", "Artist Two")])}
        with patch.object(importer, "urlopen", side_effect=[
                response({"data": {"Media": first}}), response({"data": {"Media": second}})]) as fetch:
            manga = importer.AniListClient(interval=0).fetch(30013)
        self.assertEqual(manga.title, "One Piece")
        self.assertEqual(manga.aliases.count(("synonym", "원피스")), 1)
        self.assertEqual([item["id"] for item in manga.authors], [7, 9])
        self.assertEqual(manga.tags, first["tags"])
        self.assertEqual(manga.cover_url, first["coverImage"]["large"])
        request = fetch.call_args_list[1].args[0]
        self.assertEqual(json.loads(request.data)["variables"], {"id": 30013, "page": 2})
        self.assertIn("type: MANGA", json.loads(request.data)["query"])

    def test_unknown_and_known_empty_metadata_stay_distinct(self):
        first = media()
        first.update(genres=None, tags=[], staff=None, coverImage=None)
        first["title"]["english"] = None
        with patch.object(importer, "urlopen", return_value=response({"data": {"Media": first}})):
            manga = importer.AniListClient(interval=0).fetch(30013)
        self.assertIsNone(manga.genres)
        self.assertEqual(manga.tags, [])
        self.assertIsNone(manga.authors)
        self.assertIsNone(manga.cover_url)
        self.assertEqual(manga.title, "ONE PIECE")

    def test_incomplete_later_staff_page_is_rejected(self):
        first = media()
        first["staff"]["pageInfo"]["hasNextPage"] = True
        with patch.object(importer, "urlopen", side_effect=[
                response({"data": {"Media": first}}),
                response({"data": {"Media": {"id": 30013, "staff": None}}})]):
            with self.assertRaises(importer.ImportFailure):
                importer.AniListClient(interval=0).fetch(30013)

    def test_graphql_errors_and_wrong_media_are_rejected(self):
        for payload in ({"data": {"Media": media()}, "errors": [{"message": "partial failure"}]},
                        {"data": {"Media": {"id": 99}}}, {"data": {"Media": None}}):
            with self.subTest(payload=payload):
                with patch.object(importer, "urlopen", return_value=response(payload)):
                    with self.assertRaises(importer.ImportFailure):
                        importer.AniListClient(interval=0).fetch(30013)

    def test_rate_limit_retries_using_server_header(self):
        headers = Message()
        headers["Retry-After"] = "7"
        failure = HTTPError(importer.API_URL, 429, "Too Many Requests", headers, BytesIO())
        with patch.object(importer, "urlopen", side_effect=[
                failure, response({"data": {"Media": media()}})]), \
                patch.object(importer.time, "sleep") as sleep:
            importer.AniListClient(interval=0).fetch(30013)
        self.assertIn(call(7), sleep.call_args_list)

    def test_retry_count_is_bounded(self):
        failures = [HTTPError(importer.API_URL, 503, "Unavailable", {}, BytesIO()) for _ in range(4)]
        with patch.object(importer, "urlopen", side_effect=failures) as fetch, \
                patch.object(importer.time, "sleep"):
            with self.assertRaises(importer.ImportFailure):
                importer.AniListClient(interval=0).fetch(30013)
        self.assertEqual(fetch.call_count, 4)

    def test_cover_type_comes_from_image_bytes(self):
        for image_format, mime in (("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")):
            with self.subTest(image_format=image_format):
                data = image_bytes(image_format=image_format)
                with patch.object(importer, "urlopen", return_value=response(data, "text/plain")):
                    cover = importer.download_cover("https://s4.anilist.co/test")
                self.assertEqual(cover.mime_type, mime)
                self.assertEqual(cover.image_bytes, data)
                self.assertEqual(cover.sha256, hashlib.sha256(data).digest())

    def test_html_and_truncated_images_are_rejected(self):
        for data in (b"<html>not an image</html>", image_bytes()[:20]):
            with self.subTest(data=data[:20]):
                with patch.object(importer, "urlopen", return_value=response(data, "image/png")):
                    with self.assertRaises(importer.ImportFailure):
                        importer.download_cover("https://s4.anilist.co/test.png")

    def test_oversized_response_is_rejected(self):
        with self.assertRaises(importer.ImportFailure):
            importer.read_limited(BytesIO(b"12345"), 4)

    def test_transient_cover_failure_is_retried(self):
        failure = HTTPError("https://s4.anilist.co/test", 503, "Unavailable", {}, BytesIO())
        with patch.object(importer, "urlopen", side_effect=[failure, response(image_bytes())]), \
                patch.object(importer.time, "sleep"):
            self.assertEqual(importer.download_cover("https://s4.anilist.co/test").mime_type, "image/png")

    def test_ids_are_positive_postgresql_integers(self):
        self.assertEqual(importer.positive_id("30013"), 30013)
        for raw in ("0", "-1", "title", "2147483648"):
            with self.subTest(raw=raw), self.assertRaises(importer.argparse.ArgumentTypeError):
                importer.positive_id(raw)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.connection = MagicMock()
        self.connection.execute.return_value.fetchone.return_value = (True,)
        self.database = {"host": "127.0.0.1", "port": 5432, "name": "test", "user": "test"}

    def test_completed_job_retries_failed_ids_on_resume(self):
        with TemporaryDirectory(prefix="anilist-checkpoint-") as directory:
            checkpoint = Path(directory) / "state.json"
            client = MagicMock()
            client.catalog_page.side_effect = [[{"id": 30013}, {"id": 30014}], []]
            with patch.object(importer, "import_one", side_effect=[True, False]):
                self.assertEqual(importer.import_catalog(self.connection, client, checkpoint, False, self.database), 1)
            state = json.loads(checkpoint.read_text())
            self.assertEqual((state["complete"], state["after_id"], state["imported"], state["failed_ids"]),
                             (True, 30014, 1, [30014]))
            with patch.object(importer, "import_one", return_value=True) as retry:
                self.assertEqual(importer.import_catalog(self.connection, client, checkpoint, True, self.database), 0)
            retry.assert_called_once_with(self.connection, client, 30014)
            self.assertEqual(json.loads(checkpoint.read_text())["failed_ids"], [])
            self.assertEqual(json.loads(checkpoint.read_text())["imported"], 2)

    def test_interruption_saves_last_finished_id(self):
        with TemporaryDirectory(prefix="anilist-checkpoint-") as directory:
            checkpoint = Path(directory) / "state.json"
            client = MagicMock()
            client.catalog_page.return_value = [{"id": 30013}, {"id": 30014}]
            with patch.object(importer, "import_one", side_effect=[True, KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    importer.import_catalog(self.connection, client, checkpoint, False, self.database)
            state = json.loads(checkpoint.read_text())
            self.assertEqual((state["after_id"], state["imported"], state["complete"]), (30013, 1, False))
            client.catalog_page.side_effect = [[{"id": 30014}], []]
            with patch.object(importer, "import_one", return_value=True):
                self.assertEqual(importer.import_catalog(self.connection, client, checkpoint, True, self.database), 0)
            self.assertEqual(client.catalog_page.call_args_list[-2], call(30013))
            self.assertEqual(json.loads(checkpoint.read_text())["imported"], 2)

    def test_resume_rejects_another_database(self):
        with TemporaryDirectory(prefix="anilist-checkpoint-") as directory:
            checkpoint = Path(directory) / "state.json"
            client = MagicMock()
            client.catalog_page.return_value = []
            importer.import_catalog(self.connection, client, checkpoint, False, self.database)
            with self.assertRaises(importer.ImportFailure):
                importer.import_catalog(self.connection, client, checkpoint, True, {"name": "other"})


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL to a disposable PostgreSQL database")
class DatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.connection = psycopg.connect(os.environ["TEST_DATABASE_URL"], autocommit=True)
        cls.schema = "import_test_" + uuid4().hex
        cls.connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(cls.schema)))
        cls.connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(cls.schema)))
        schema_file = Path(__file__).resolve().parents[1] / "docs" / "manga-schema.postgresql.sql"
        cls.connection.execute(schema_file.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(cls.schema)))
        cls.connection.close()

    def setUp(self):
        self.connection.execute("TRUNCATE mangas CASCADE")

    def test_fixture_http_to_database_roundtrip(self):
        image = image_bytes()
        with patch.object(importer, "urlopen", side_effect=[
                response({"data": {"Media": media()}}), response(image, "image/png")]):
            manga = importer.AniListClient(interval=0).fetch(30013)
            cover = importer.download_cover(manga.cover_url)
            version, status = importer.save_manga(self.connection, manga, cover)
        self.assertEqual((version, status), (1, "added"))
        stored = self.connection.execute("""
            SELECT m.title, m.genres, m.tags, m.authors, c.image_bytes, c.mime_type
            FROM mangas m JOIN manga_covers c ON c.manga_id = m.id WHERE m.id = 30013
        """).fetchone()
        self.assertEqual(stored[:4], (manga.title, manga.genres, manga.tags, manga.authors))
        self.assertEqual(bytes(stored[4]), image)
        self.assertEqual(stored[5], "image/png")
        self.assertEqual(self.connection.execute(
            "SELECT count(*) FROM manga_titles WHERE title = '원피스'").fetchone()[0], 1)

    def test_full_catalog_stores_all_fixture_pages(self):
        with TemporaryDirectory(prefix="anilist-checkpoint-") as directory:
            client = importer.AniListClient(interval=0)
            second = media()
            second["id"] = 30014
            with patch.object(client, "catalog_page", side_effect=[[media()], [second], []]), \
                    patch.object(importer, "download_cover", return_value=fixture_cover()):
                result = importer.import_catalog(self.connection, client, Path(directory) / "state.json", False,
                                                 {"name": "test"})
            self.assertEqual(result, 0)
            self.assertEqual(self.connection.execute("SELECT id FROM mangas ORDER BY id").fetchall(),
                             [(30013,), (30014,)])
            self.assertEqual(self.connection.execute("SELECT count(*) FROM manga_covers").fetchone()[0], 2)

    def test_rerun_preserves_local_alias_and_version(self):
        manga, cover = fixture_manga(), fixture_cover()
        importer.save_manga(self.connection, manga, cover)
        self.connection.execute("INSERT INTO manga_titles VALUES (30013, 'local', '로컬 제목')")
        manga.aliases = [("english", "Updated Title")]
        manga.title = "Updated Title"
        self.assertEqual(importer.save_manga(self.connection, manga, cover), (1, "unchanged"))
        self.assertEqual(self.connection.execute("SELECT count(*) FROM mangas").fetchone()[0], 1)
        aliases = self.connection.execute("SELECT kind, title FROM manga_titles ORDER BY kind").fetchall()
        self.assertEqual(aliases, [("english", "Updated Title"), ("local", "로컬 제목")])

    def test_changed_and_reintroduced_cover_increment_counter(self):
        manga = fixture_manga()
        importer.save_manga(self.connection, manga, fixture_cover())
        self.assertEqual(importer.save_manga(self.connection, manga, fixture_cover("blue")), (2, "replaced"))
        self.connection.execute("DELETE FROM manga_covers WHERE manga_id = 30013")
        self.assertEqual(importer.save_manga(self.connection, manga, fixture_cover()), (3, "added"))

    def test_unknown_metadata_preserves_existing_values_but_empty_clears_them(self):
        manga = fixture_manga()
        importer.save_manga(self.connection, manga, fixture_cover())
        importer.save_manga(self.connection, replace(manga, genres=None, tags=None, authors=None), None)
        self.assertEqual(self.connection.execute("SELECT genres, tags, authors FROM mangas").fetchone(),
                         (manga.genres, manga.tags, manga.authors))
        self.assertEqual(self.connection.execute("SELECT count(*) FROM manga_covers").fetchone()[0], 1)
        importer.save_manga(self.connection, replace(manga, genres=[], tags=[], authors=[]), None)
        self.assertEqual(self.connection.execute("SELECT genres, tags, authors FROM mangas").fetchone(), ([], [], []))
        self.assertEqual(self.connection.execute("SELECT cover_version FROM mangas").fetchone()[0], 1)

    def test_popularity_is_saved_and_unknown_popularity_keeps_previous_value(self):
        manga = fixture_manga()
        importer.save_manga(self.connection, replace(manga, popularity=500), None)
        importer.save_manga(self.connection, replace(manga, popularity=None), None)
        self.assertEqual(self.connection.execute("SELECT popularity FROM mangas").fetchone()[0], 500)
        importer.save_manga(self.connection, replace(manga, popularity=0), None)
        self.assertEqual(self.connection.execute("SELECT popularity FROM mangas").fetchone()[0], 0)

    def test_cover_constraint_failure_rolls_back_metadata_aliases_and_version(self):
        manga, cover = fixture_manga(), fixture_cover()
        importer.save_manga(self.connection, manga, cover)
        broken_cover = replace(fixture_cover("blue"), mime_type="image/gif")
        changed = replace(manga, title="Should roll back", aliases=[("english", "Should roll back")])
        with self.assertRaises(psycopg.errors.CheckViolation):
            importer.save_manga(self.connection, changed, broken_cover)
        self.assertEqual(self.connection.execute("SELECT title, cover_version FROM mangas").fetchone(),
                         ("One Piece", 1))
        self.assertEqual(bytes(self.connection.execute("SELECT image_bytes FROM manga_covers").fetchone()[0]),
                         cover.image_bytes)
        self.assertEqual(self.connection.execute(
            "SELECT count(*) FROM manga_titles WHERE title = 'Should roll back'").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
