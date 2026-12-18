"""LightGCN and BIPN recommendation checks with small fixture exports; no torch or database."""
from array import array
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

from fastapi.testclient import TestClient

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
import api
import popularity
import recommendations

TOKEN = "a" * 43
HEADERS = {"Authorization": "Bearer " + TOKEN}
# Title 1 points along the first axis, title 2 along the second, title 3 between them,
# title 4 against the first axis and title 5 mostly along the first axis.
EMBEDDINGS = {1: (1.0, 0.0), 2: (0.0, 1.0), 3: (0.7, 0.7), 4: (-1.0, 0.0), 5: (0.9, 0.1)}


DAY = 86400


def activity_row(media_id, like=0, status="COMPLETED", score=None, progress=None, updated=0, created=0):
    """A user_manga_activity row in api.ACTIVITY_COLUMNS order."""
    return (media_id, status, score, 0 if score is None else 1, like, progress, updated, created)


def write_floats(path, rows):
    Path(path).write_bytes(array("f", [value for row in rows for value in row]).tobytes())


def write_bipn_export(directory, vectors=EMBEDDINGS, like_gate=0.0):
    """A 2-dimension BIPN export with 3 behaviors. Every title's layer-0, layer-1 and final vectors
    are its EMBEDDINGS vector; like_gate weights U's second output on the like behavior vector."""
    size, behaviors = 2, 3
    width = 2 * size + behaviors
    write_floats(Path(directory) / recommendations.BIPN_SCORING, [vector + vector for vector in vectors.values()])
    for name in (recommendations.BIPN_LAYER0, recommendations.BIPN_GLOBAL1):
        write_floats(Path(directory) / name, vectors.values())
    write_floats(Path(directory) / recommendations.BIPN_LIKE1, [(0.0, 0.0)] * len(vectors))
    gate = [[0.0] * width for _ in range(3 * size + 1)]
    gate[2 * size + 1][2 * size + behaviors - 1] = like_gate   # U row 1 reads the like behavior's last value
    gate[3 * size][:behaviors] = [0.0, 0.0, 1.0]               # the like behavior vector
    write_floats(Path(directory) / recommendations.BIPN_GATE, gate)
    (Path(directory) / recommendations.BIPN_META).write_text(json.dumps(dict(
        source="fixture.pth", dimensions=size, behavior_count=behaviors, item_ids=list(vectors),
        derived=dict(high_progress=0.1, engaged_span=17, silent_drop=180),
        global_degree=[3] * len(vectors), like_degree=[2] * len(vectors))), encoding="utf-8")


def as_dicts(rows):
    return [dict(zip(api.ACTIVITY_COLUMNS, row)) for row in rows]


def write_export(directory, embeddings=EMBEDDINGS, layer0=None):
    for name, vectors in ((recommendations.ROWS_FILE, embeddings), (recommendations.LAYER0_FILE, layer0 or embeddings)):
        rows = array("f", [value for vector in vectors.values() for value in vector])
        (Path(directory) / name).write_bytes(rows.tobytes())
    (Path(directory) / recommendations.TITLES_FILE).write_text(json.dumps(dict(
        source="fixture.pth", dimensions=2, item_ids=list(embeddings))), encoding="utf-8")


class TitleEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        write_export(self.temporary.name)
        self.model = recommendations.TitleEmbeddings(self.temporary.name)

    def test_titles_rank_by_dot_product_with_the_mean_of_liked_titles(self):
        self.assertEqual(self.model.rank([1], [1], 10), [5, 3, 2, 4])
        self.assertEqual(self.model.rank([1, 2], [1, 2], 2), [3, 5])

    def test_a_profile_mixes_the_final_and_layer0_directions_of_liked_titles(self):
        with TemporaryDirectory() as directory:
            # Title 1's layer-0 vector points along the second axis instead.
            write_export(directory, layer0={**EMBEDDINGS, 1: (0.0, 1.0)})
            model = recommendations.TitleEmbeddings(directory)
            for weight, first in ((1.0, 5), (0.0, 2), (0.5, 3)):
                with patch.object(recommendations, "FINAL_WEIGHT", weight):
                    self.assertEqual(model.rank([1], [1], 1), [first])

    def test_seen_titles_are_excluded_and_unknown_titles_are_ignored(self):
        self.assertEqual(self.model.rank([1, 999], [1, 5, 999], 10), [3, 2, 4])
        self.assertEqual(self.model.rank([999], [], 10), [])

    def test_an_export_whose_rows_do_not_match_its_titles_is_rejected(self):
        with TemporaryDirectory() as directory:
            write_export(directory)
            (Path(directory) / recommendations.ROWS_FILE).write_bytes(b"\0" * 12)
            with self.assertRaises(ValueError):
                recommendations.TitleEmbeddings(directory)

    def test_a_missing_export_loads_as_none(self):
        with TemporaryDirectory() as directory:
            self.assertIsNone(recommendations.load_embeddings(directory))


class BIPNTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        write_bipn_export(self.temporary.name)
        self.model = recommendations.BIPNModel(self.temporary.name)

    def test_behaviors_follow_the_training_conversion(self):
        rows = as_dicts([activity_row(1, like=1, score=90, progress=50, updated=100 * DAY, created=10 * DAY),
                         activity_row(2, score=30, progress=1, status="DROPPED", updated=100 * DAY, created=95 * DAY),
                         activity_row(3, score=60, status="CURRENT", progress=20, updated=1 * DAY, created=1 * DAY),
                         activity_row(4, status="PLANNING", updated=100 * DAY, created=1 * DAY),
                         activity_row(5, status=None)])
        self.assertEqual(self.model.behaviors(rows), {
            # 90 days from added to last edit; most progress; a like
            1: {"completed", "like", "engaged_span", "high_progress"},
            # less progress than every other read title (rank 1/6 is still >= 0.1)
            2: {"dropped", "dislike", "high_progress"},
            # still reading, untouched for 99 days: not yet a silent drop (180)
            3: {"current", "neutral", "high_progress"},
            4: {"planning"},
            5: set()})
        rows[0]["updated_at"] = 200 * DAY   # the profile's latest edit: title 3 now untouched for 199 days
        self.assertIn("silent_drop", self.model.behaviors(rows)[3])

    def test_a_profile_without_likes_ranks_by_its_titles_through_the_graph(self):
        self.assertEqual(self.model.rank(as_dicts([activity_row(1)]), 10), [5, 3, 2, 4])

    def test_listed_titles_are_excluded_and_unknown_or_empty_profiles_get_nothing(self):
        self.assertEqual(self.model.rank(as_dicts([activity_row(1), activity_row(5), activity_row(999)]), 10), [3, 2, 4])
        self.assertEqual(self.model.rank(as_dicts([activity_row(999)]), 10), [])
        self.assertEqual(self.model.rank(as_dicts([activity_row(2, status=None)]), 10), [])
        self.assertEqual(self.model.rank([], 10), [])

    def test_with_several_likes_the_gated_point_vector_takes_part(self):
        # Likes on titles 1 and 4 cancel in the graph part; the gate points along the second axis.
        likes = as_dicts([activity_row(1, like=1), activity_row(4, like=1)])
        with TemporaryDirectory() as directory:
            write_bipn_export(directory, like_gate=5.0)
            self.assertEqual(recommendations.BIPNModel(directory).rank(likes, 10), [2, 3, 5])

    def test_an_export_with_behaviors_the_server_cannot_compute_is_rejected(self):
        meta = Path(self.temporary.name) / recommendations.BIPN_META
        raw = json.loads(meta.read_text(encoding="utf-8"))
        raw["derived"]["liked_genre"] = 0.3
        meta.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(ValueError):
            recommendations.BIPNModel(self.temporary.name)
        self.assertIsNone(recommendations.load_bipn(Path(self.temporary.name) / "never-exported"))


class RecommendationAPITests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.model_directory = Path(self.temporary.name) / "model"
        self.model_directory.mkdir()
        write_export(self.model_directory)
        self.bipn_directory = Path(self.temporary.name) / "bipn"
        self.bipn_directory.mkdir()
        write_bipn_export(self.bipn_directory)
        self.snapshot_file = Path(self.temporary.name) / "popular.json"
        popularity.save_snapshot(dict(version=1, source="AniList", fetched_at="2026-12-05T00:00:00+00:00",
                                      items=[dict(id=4, title="Four", popularity=10),
                                             dict(id=2, title="Two", popularity=5)]), self.snapshot_file)
        self.profiles = {hashlib.sha256(TOKEN.encode()).digest(): 1000000000001}
        self.demo = False
        # Title 1 is liked, title 2 was read without being liked.
        self.activity = [activity_row(1, like=1), activity_row(2)]
        # Title 3 is in the model but not imported into the catalog.
        self.catalog = {media_id: (media_id, f"Title {media_id}", 1, media_id != 4) for media_id in (1, 2, 4, 5)}
        self.queries = []
        self.connection = MagicMock()
        self.connection.__enter__.return_value = self.connection
        self.connection.execute.side_effect = self.execute
        self.client = TestClient(api.create_app(Mock(return_value=self.connection), self.snapshot_file,
                                                self.model_directory, self.bipn_directory),
                                 raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def execute(self, sql, parameters=()):
        self.queries.append(sql)
        result = Mock()
        if "FROM app_profiles" in sql:
            user_id = self.profiles.get(parameters[0])
            result.fetchone.return_value = None if user_id is None else (user_id, self.demo)
        elif "FROM user_manga_activity" in sql:
            result.fetchall.return_value = self.activity
        else:
            result.fetchall.return_value = [self.catalog[media_id] for media_id in parameters[0]
                                            if media_id in self.catalog]
        return result

    def recommended(self, headers=HEADERS, limit=10, model=None):
        query = f"limit={limit}" + (f"&model={model}" if model else "")
        response = self.client.get(f"/v1/mangas/recommendations?{query}", headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        return payload["basis"], [item["id"] for item in payload["items"]]

    def test_a_profile_with_likes_gets_unseen_catalog_titles_in_model_order(self):
        basis, ids = self.recommended()
        self.assertEqual(basis, "lightgcn")
        self.assertEqual(ids, [5, 4])
        self.assertEqual(self.recommended(limit=1), ("lightgcn", [5]))
        item = self.client.get("/v1/mangas/recommendations", headers=HEADERS).json()["items"][0]
        self.assertEqual(item, dict(id=5, title="Title 5", cover_url="/v1/mangas/5/cover", cover_version=1))

    def test_popularity_is_served_without_credential_likes_profile_or_model(self):
        self.assertEqual(self.recommended(headers={}), ("popularity", [4, 2]))
        self.assertFalse(any("app_profiles" in sql for sql in self.queries))
        self.activity = [activity_row(1), activity_row(2, like=None)]
        self.assertEqual(self.recommended(), ("popularity", [4, 2]))
        self.activity = [activity_row(1, like=1)]
        self.profiles.clear()
        self.assertEqual(self.recommended(), ("popularity", [4, 2]))
        self.profiles[hashlib.sha256(TOKEN.encode()).digest()] = 1000000000001
        for name in (recommendations.ROWS_FILE, recommendations.TITLES_FILE):
            (self.model_directory / name).unlink()
        self.client.app.state.model_directory = self.model_directory.parent / "never-exported"
        self.assertEqual(self.recommended(), ("popularity", [4, 2]))

    def test_bipn_ranks_any_listed_title_and_falls_back_to_popularity(self):
        # Title 5 has no like, so LightGCN falls back; BIPN ranks from it.
        self.activity = [activity_row(5)]
        self.assertEqual(self.recommended(), ("popularity", [4, 2]))
        self.assertEqual(self.recommended(model="bipn"), ("bipn", [1, 2, 4]))   # 3 is not in the catalog
        self.assertEqual(self.recommended(model="lightgcn"), ("popularity", [4, 2]))
        self.assertEqual(self.recommended(headers={}, model="bipn"), ("popularity", [4, 2]))
        self.activity = []
        self.assertEqual(self.recommended(model="bipn"), ("popularity", [4, 2]))
        self.activity = [activity_row(5)]
        self.client.app.state.bipn_directory = self.bipn_directory.parent / "never-exported"
        self.assertEqual(self.recommended(model="bipn"), ("popularity", [4, 2]))

    def test_a_demo_profile_gets_the_trained_users_own_ranking_minus_its_titles(self):
        for directory, ranking in ((self.model_directory, [2, 3, 4, 1, 5]), (self.bipn_directory, [5, 1, 4])):
            (directory / recommendations.TRAINED_USER_FILE).write_text(
                json.dumps(dict(source="run.pth", anilist_user=1, ranking=ranking)), encoding="utf-8")
        self.assertEqual(self.recommended(model="lightgcn"), ("lightgcn", [5, 4]))   # fold-in, not a demo
        self.demo = True
        # Titles 1 and 2 are the profile's own; 3 is not in the catalog.
        self.assertEqual(self.recommended(model="lightgcn"), ("lightgcn", [4, 5]))
        self.assertEqual(self.recommended(model="bipn"), ("bipn", [5, 4]))
        self.assertEqual(self.recommended(model="bipn", limit=1), ("bipn", [5]))
        # A demo still needs a listed title; without a ranking file it is folded in like any profile.
        self.activity = []
        self.assertEqual(self.recommended(model="bipn"), ("popularity", [4, 2]))
        self.activity = [activity_row(1, like=1), activity_row(2)]
        self.client.app.state.model_directory = self.bipn_directory.parent / "lightgcn-without-ranking"
        self.client.app.state.model_directory.mkdir()
        write_export(self.client.app.state.model_directory)
        self.assertEqual(self.recommended(model="lightgcn"), ("lightgcn", [5, 4]))

    def test_an_unknown_model_is_rejected(self):
        response = self.client.get("/v1/mangas/recommendations?model=svd", headers=HEADERS)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "invalid_request")

    def test_a_malformed_credential_is_rejected(self):
        response = self.client.get("/v1/mangas/recommendations", headers={"Authorization": "Bearer short"})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"]["code"], "unauthorized")


if __name__ == "__main__":
    unittest.main()
