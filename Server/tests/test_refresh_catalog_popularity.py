"""Catalog popularity refresh: bounded batches, validation and resumable updates."""
import os
from pathlib import Path
import sys
import unittest
from uuid import uuid4

import psycopg
from psycopg import sql

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import import_anilist as importer
import refresh_catalog_popularity as refresh


class FakeClient:
    def __init__(self, popularity):
        self.popularity = popularity
        self.batches = []

    def request(self, query, variables):
        self.batches.append(variables["ids"])
        return {"Page": {"media": [dict(id=manga_id, popularity=self.popularity[manga_id])
                                   for manga_id in variables["ids"] if manga_id in self.popularity]}}


class FetchTests(unittest.TestCase):
    def test_unrequested_or_invalid_values_are_rejected(self):
        for media in ([{"id": 2, "popularity": 5}], [{"id": 1, "popularity": -1}],
                      [{"id": 1, "popularity": True}], [None]):
            client = FakeClient({})
            client.request = lambda query, variables, media=media: {"Page": {"media": media}}
            with self.subTest(media=media):
                with self.assertRaises(importer.ImportFailure):
                    refresh.fetch_popularity(client, [1])


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL to a disposable PostgreSQL database")
class DatabaseTests(unittest.TestCase):
    def setUp(self):
        schema = "popularity_test_" + uuid4().hex
        self.connection = psycopg.connect(os.environ["TEST_DATABASE_URL"], autocommit=True)
        self.addCleanup(self.connection.close)
        self.connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        self.addCleanup(self.connection.execute, sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        self.connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        self.connection.execute((Path(__file__).resolve().parents[1] / "docs/manga-schema.postgresql.sql")
                                .read_text(encoding="utf-8"))
        with self.connection.cursor() as cursor:
            cursor.executemany("INSERT INTO mangas (id, title) VALUES (%s, %s)",
                               [(manga_id, f"Manga {manga_id}") for manga_id in range(1, 121)])

    def popularity(self):
        return dict(self.connection.execute("SELECT id, popularity FROM mangas").fetchall())

    def test_all_titles_update_in_batches_of_50_and_missing_only_resumes(self):
        values = {manga_id: manga_id * 10 for manga_id in range(1, 121) if manga_id != 7}
        client = FakeClient(values)
        self.assertEqual(refresh.refresh_popularity(self.connection, client, report=lambda *a, **k: None), (120, 119))
        self.assertEqual([len(batch) for batch in client.batches], [50, 50, 20])
        self.assertEqual(self.popularity(), {**values, 7: None})
        client = FakeClient({7: 70})
        self.assertEqual(refresh.refresh_popularity(self.connection, client, True, report=lambda *a, **k: None), (1, 1))
        self.assertEqual(client.batches, [[7]])
        self.assertEqual(self.popularity()[7], 70)

    def test_older_catalog_gains_the_column_once(self):
        self.connection.execute("ALTER TABLE mangas DROP COLUMN popularity")
        importer.ensure_popularity_column(self.connection)
        importer.ensure_popularity_column(self.connection)
        self.assertEqual(set(self.popularity().values()), {None})


if __name__ == "__main__":
    unittest.main()
