"""Activity authentication, CSV-compatible columns and isolated database writes."""
import os
from pathlib import Path
import secrets
import sys
import unittest
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient
import psycopg
from psycopg import sql

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import create_app
from activity import SCHEMA, ensure_activity_schema
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

APP_OFFSET = 1_000_000_000_000


class ActivityValidationTests(unittest.TestCase):
    def setUp(self):
        self.connect = Mock(side_effect=AssertionError('Invalid request accessed database'))
        self.client = TestClient(create_app(self.connect), raise_server_exceptions=False)
        self.addCleanup(self.client.close)

    def test_authentication_is_required(self):
        self.assertEqual(self.client.get('/v1/activity').status_code, 401)
        self.assertEqual(self.client.put('/v1/activity/30013', json={'revision':1}).status_code, 401)
        self.connect.assert_not_called()

    def test_delete_needs_a_credential_and_a_revision(self):
        self.assertEqual(self.client.delete('/v1/activity/30013?revision=1').status_code, 401)
        headers = {'Authorization': 'Bearer ' + secrets.token_urlsafe(32)}
        for path in ('/v1/activity/30013', '/v1/activity/30013?revision=0', '/v1/activity/30013?revision=1.5',
                     '/v1/activity/30013?revision=x', '/v1/activity/0?revision=1', '/v1/activity/+5?revision=1'):
            with self.subTest(path=path):
                self.assertEqual(self.client.delete(path, headers=headers).status_code, 400)
        self.connect.assert_not_called()

    def test_invalid_scores_revisions_and_training_labels_are_rejected(self):
        for patch in [{'score_100':101},{'score_100':True},{'revision':0},{'revision':1.2},
                      {'progress':-1},{'progress_volumes':2},{'eval_like':1},{'favorite':True},{'repeat':-1},
                      {'started_year':2026},{'completed_year':2026,'completed_month':2,'completed_day':30}]:
            with self.subTest(patch=patch):
                result = self.client.put('/v1/activity/30013', json={'revision':1, **patch})
                self.assertEqual(result.status_code, 400)
        self.connect.assert_not_called()


@unittest.skipUnless(os.environ.get('TEST_DATABASE_URL'), 'Requires disposable TEST_DATABASE_URL')
class ActivityDatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = 'activity_test_' + uuid4().hex
        cls.connection = psycopg.connect(os.environ['TEST_DATABASE_URL'], autocommit=True)
        cls.connection.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(cls.schema)))
        cls.connection.execute(sql.SQL('SET search_path TO {}').format(sql.Identifier(cls.schema)))
        cls.connection.execute((Path(__file__).resolve().parents[1]/'docs/manga-schema.postgresql.sql').read_text(encoding='utf-8'))
        ensure_activity_schema(cls.connection)
        ensure_activity_schema(cls.connection)

    @classmethod
    def tearDownClass(cls):
        cls.connection.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(cls.schema)))
        cls.connection.close()

    def setUp(self):
        self.connection.execute('TRUNCATE app_profiles,mangas CASCADE')
        self.connection.execute("INSERT INTO mangas (id,title,genres) VALUES (30013,'One Piece','[\"Action\"]')")
        def connect():
            return psycopg.connect(os.environ['TEST_DATABASE_URL'], autocommit=True, options='-c search_path='+self.schema)
        self.client = TestClient(create_app(connect), raise_server_exceptions=False)
        self.addCleanup(self.client.close)
        self.headers = {'Authorization':'Bearer '+secrets.token_urlsafe(32)}
        self.app_id = str(uuid4())
        self.profile = self.client.post('/v1/profiles', headers=self.headers, json={'app_id':self.app_id}).json()

    def put(self, **changes):
        return self.client.put('/v1/activity/30013',headers=self.headers,json={'revision':1,**changes})

    def items(self, headers=None):
        return self.client.get('/v1/activity',headers=headers or self.headers).json()['items']

    def test_profile_is_stable_credential_is_hashed_and_another_app_cannot_claim_it(self):
        again = self.client.post('/v1/profiles',headers=self.headers,json={'app_id':self.app_id})
        self.assertEqual(again.json(),self.profile)
        other = {'Authorization':'Bearer '+secrets.token_urlsafe(32)}
        self.assertEqual(self.client.post('/v1/profiles',headers=other,json={'app_id':self.app_id}).status_code,409)
        digest = self.connection.execute('SELECT token_hash FROM app_profiles').fetchone()[0]
        self.assertEqual(len(digest),32)

    def test_demo_profiles_are_flagged_for_exclusion_from_retraining(self):
        demo = {'Authorization':'Bearer '+secrets.token_urlsafe(32)}
        self.assertEqual(self.client.post('/v1/profiles',headers=demo,json={'app_id':str(uuid4()),'demo':True}).status_code,200)
        bad = self.client.post('/v1/profiles',headers=demo,json={'app_id':str(uuid4()),'demo':'yes'})
        self.assertEqual(bad.status_code,400)
        flags = self.connection.execute('SELECT demo FROM app_profiles ORDER BY user_id').fetchall()
        self.assertEqual(flags,[(False,),(True,)])

    def test_rating_zero_clear_and_csv_columns_do_not_invent_chapters_or_training_labels(self):
        self.assertEqual(self.put(score_100=0).status_code,200)
        item = self.items()[0]
        self.assertEqual((item['score_100'],item['score_available']),(0,1))
        self.assertEqual((item['media_title'],item['genres_json']),('One Piece',['Action']))
        for field in ['progress','progress_volumes','chapters','volumes','rating_percentile']:
            self.assertIsNone(item[field])
        self.assertEqual((item['scaled_like'],item['eval_like']),(0,0))  # Fewer than 10 ratings.
        self.assertEqual(len(item),32)  # The CSV's 30 columns, plus page_progress and revision.
        self.assertEqual(self.put(revision=2,score_100=None).status_code,200)
        self.assertEqual((self.items()[0]['score_100'],self.items()[0]['score_available']),(None,0))

    def test_reading_and_preference_updates_are_idempotent_and_cannot_go_backwards(self):
        page = {'a'*32:dict(page_index=2,pages_total=8,viewed_pages=[0,2])}
        self.assertEqual(self.put(revision=20,score_100=80,status='CURRENT',favorite=1,page_progress=page).status_code,200)
        self.assertEqual(self.put(revision=19,score_100=10).json()['revision'],20)
        self.assertEqual(self.put(revision=20,score_100=20).json()['revision'],20)
        self.assertEqual(len(self.items()),1)
        item = self.items()[0]
        self.assertEqual((item['score_100'],item['favorite'],item['page_progress']),(80,1,page))

    def test_delete_removes_the_title_unless_a_newer_save_arrived(self):
        self.connection.execute("INSERT INTO mangas (id,title) SELECT g, 'Title '||g FROM generate_series(1,10) g")
        for media_id in range(1, 11):   # ten ratings give percentiles
            self.client.put(f'/v1/activity/{media_id}', headers=self.headers, json={'revision':1,'score_100':media_id*10})
        self.assertEqual(self.put(revision=5,status='CURRENT',score_100=100).status_code,200)
        other = {'Authorization':'Bearer '+secrets.token_urlsafe(32)}
        self.client.post('/v1/profiles',headers=other,json={'app_id':str(uuid4())})
        self.client.put('/v1/activity/30013',headers=other,json={'revision':1,'score_100':70})
        stale = self.client.delete('/v1/activity/30013?revision=4',headers=self.headers)
        self.assertEqual((stale.status_code,stale.json()),(200,{'media_id':30013,'revision':5}))
        before = {item['media_id']:item['rating_percentile'] for item in self.items()}
        deleted = self.client.delete('/v1/activity/30013?revision=6',headers=self.headers)
        self.assertEqual((deleted.status_code,deleted.json()),(200,{'media_id':30013,'revision':6}))
        after = {item['media_id']:item['rating_percentile'] for item in self.items()}
        self.assertNotIn(30013,after)
        self.assertNotEqual(after[10],before[10])   # labels follow the removal
        again = self.client.delete('/v1/activity/30013?revision=6',headers=self.headers)
        self.assertEqual(again.json(),{'media_id':30013,'revision':6})
        self.assertEqual(len(self.items(other)),1)   # other profiles keep their rows
        self.assertEqual(self.put(revision=7,status='CURRENT').status_code,200)   # adding it again works
        self.assertIn(30013,{item['media_id'] for item in self.items()})

    def test_profiles_are_isolated_and_missing_catalog_titles_cannot_be_written(self):
        self.put(score_100=90)
        other = {'Authorization':'Bearer '+secrets.token_urlsafe(32)}
        self.client.post('/v1/profiles',headers=other,json={'app_id':str(uuid4())})
        self.assertEqual(self.items(other),[])
        self.assertEqual(self.client.put('/v1/activity/999999',headers=self.headers,json={'revision':1}).status_code,404)
        self.assertEqual(self.client.get('/v1/activity',headers={'Authorization':'Bearer '+secrets.token_urlsafe(32)}).status_code,401)

    def test_dates_and_rereads_are_stored_in_csv_columns(self):
        dates = dict(started_year=2026,started_month=12,started_day=1,
                     completed_year=2026,completed_month=12,completed_day=5)
        self.assertEqual(self.put(status='REPEATING',repeat=2,progress=12,**dates).status_code,200)
        item = self.items()[0]
        self.assertEqual({key:item[key] for key in [*dates,'repeat','progress']},{**dates,'repeat':2,'progress':12})
        self.assertEqual(self.put(revision=2).status_code,200)
        self.assertEqual((self.items()[0]['started_year'],self.items()[0]['repeat']),(None,0))

    def rate(self, scores, revision):
        for media_id, score in scores.items():
            self.connection.execute("INSERT INTO mangas (id,title) VALUES (%s,'Title') ON CONFLICT DO NOTHING", (media_id,))
            result = self.client.put(f'/v1/activity/{media_id}',headers=self.headers,
                                     json={'revision':revision,'score_100':score})
            self.assertEqual(result.status_code,200)

    def labels(self):
        return {item['media_id']:(item['rating_percentile'],item['scaled_like'],item['eval_like']) for item in self.items()}

    @staticmethod
    def expected(scores):
        # The training split's rule, computed independently of the SQL.
        rated = [score for score in scores.values() if score is not None]
        varied = len(rated) >= 10 and len(set(rated)) > 1
        result = {}
        for media_id, score in scores.items():
            if score is None or not varied:
                result[media_id] = (None,0,0)
                continue
            mid = sum(v < score for v in rated) + Fraction(sum(v == score for v in rated) + 1, 2)
            exact = Decimal(100 * mid.numerator) / Decimal(mid.denominator * (len(rated) + 1))
            percentile = float(exact.quantize(Decimal('0.0001'), ROUND_HALF_UP))
            result[media_id] = (percentile, int(percentile >= 70 and score >= 50), int(percentile >= 80 and score >= 50))
        return result

    def test_training_labels_follow_every_rating_change(self):
        scores = {40000+index:score for index,score in enumerate([0,10,20,30,45,50,60,70,80])}
        self.rate(scores, 1)
        self.assertEqual(self.labels(), self.expected(scores))  # 9 ratings: no percentile yet.
        scores.update({40009:100, 40010:100, 40011:90})
        self.rate({key:scores[key] for key in (40009,40010,40011)}, 1)
        self.assertEqual(self.labels(), self.expected(scores))
        self.assertEqual(self.labels()[40009], (88.4615,1,1))  # Two tied 100s share mid-rank 11.5: 100 x 11.5 / 13.
        scores[40008] = 100  # One change moves the other ratings' percentiles too.
        self.rate({40008:100}, 2)
        self.assertEqual(self.labels(), self.expected(scores))
        scores[40009] = None
        self.rate({40009:None}, 2)
        self.assertEqual(self.labels(), self.expected(scores))
        self.assertEqual(self.labels()[40009], (None,0,0))

    def test_a_single_repeated_score_has_no_percentile(self):
        scores = {40000+index:80 for index in range(10)}
        self.rate(scores, 1)
        self.assertEqual(set(self.labels().values()), {(None,0,0)})

    def test_app_user_and_entry_ids_start_above_the_csv_id_range(self):
        self.assertEqual(self.put().status_code,200)
        item = self.items()[0]
        self.assertEqual(item['user_id'],self.profile['user_id'])
        self.assertGreater(item['user_id'],APP_OFFSET)
        self.assertGreater(item['entry_id'],APP_OFFSET)

    def test_invalid_page_indices_and_batch_ids_are_rejected(self):
        for batch,index in [('a'*32,4),('../outside',0)]:
            result = self.put(page_progress={batch:dict(page_index=index,pages_total=4,viewed_pages=[index])})
            self.assertEqual(result.status_code,400)


@unittest.skipUnless(os.environ.get('TEST_DATABASE_URL'), 'Requires disposable TEST_DATABASE_URL')
class ActivityIdOffsetMigrationTests(unittest.TestCase):
    def setUp(self):
        schema = 'activity_ids_' + uuid4().hex
        self.connection = psycopg.connect(os.environ['TEST_DATABASE_URL'], autocommit=True)
        self.addCleanup(self.connection.close)
        self.connection.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        self.addCleanup(self.connection.execute, sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
        self.connection.execute(sql.SQL('SET search_path TO {}').format(sql.Identifier(schema)))
        self.connection.execute((Path(__file__).resolve().parents[1]/'docs/manga-schema.postgresql.sql').read_text(encoding='utf-8'))
        # Tables as created before the offset existed, with IDs starting at 1.
        tables = SCHEMA.read_text(encoding='utf-8').split('\n-- Tables created before')[0]
        self.connection.execute(tables.replace(' (START WITH 1000000000001)', ''))
        self.connection.execute("INSERT INTO mangas (id,title) VALUES (30013,'One Piece'),(30002,'Berserk')")
        self.connection.execute('INSERT INTO app_profiles (app_id,token_hash) VALUES (%s,%s),(%s,%s)',
                                (uuid4(), b'a'*32, uuid4(), b'b'*32))
        self.connection.execute('INSERT INTO user_manga_activity (user_id,media_id,updated_at,created_at,revision) '
                                'VALUES (1,30013,0,0,1),(2,30013,0,0,1),(2,30002,0,0,1)')

    def ids(self):
        return (self.connection.execute('SELECT user_id FROM app_profiles ORDER BY user_id').fetchall(),
                self.connection.execute('SELECT user_id,entry_id FROM user_manga_activity ORDER BY entry_id').fetchall())

    def insert_activity(self, user_id, media_id):
        return self.connection.execute('INSERT INTO user_manga_activity (user_id,media_id,updated_at,created_at,revision) '
                                       'VALUES (%s,%s,0,0,1) RETURNING entry_id', (user_id, media_id)).fetchone()[0]

    def test_rated_rows_saved_before_labels_get_them_on_startup(self):
        for index in range(10):
            self.connection.execute("INSERT INTO mangas (id,title) VALUES (%s,'Title')", (40000+index,))
            self.connection.execute('INSERT INTO user_manga_activity (user_id,media_id,score_100,score_available,'
                                    'updated_at,created_at,revision) VALUES (1,%s,%s,1,0,0,1)', (40000+index, index*10))
        ensure_activity_schema(self.connection)
        top = self.connection.execute('SELECT rating_percentile,scaled_like,eval_like FROM user_manga_activity '
                                      'WHERE media_id = 40009').fetchone()
        self.assertEqual(top, (round(100*10/11, 4), 1, 1))  # Highest of 10 ratings, score 90.

    def test_existing_ids_move_above_the_offset_once_and_new_ids_follow(self):
        ensure_activity_schema(self.connection)
        expected = ([(APP_OFFSET+1,),(APP_OFFSET+2,)],
                    [(APP_OFFSET+1,APP_OFFSET+1),(APP_OFFSET+2,APP_OFFSET+2),(APP_OFFSET+2,APP_OFFSET+3)])
        self.assertEqual(self.ids(), expected)
        ensure_activity_schema(self.connection)
        self.assertEqual(self.ids(), expected)
        # Rows saved before label calculation get them on startup (unrated: no percentile, no like).
        labels = self.connection.execute('SELECT DISTINCT rating_percentile,scaled_like,eval_like FROM user_manga_activity').fetchall()
        self.assertEqual(labels, [(None,0,0)])
        new_user = self.connection.execute('INSERT INTO app_profiles (app_id,token_hash) VALUES (%s,%s) RETURNING user_id',
                                           (uuid4(), b'c'*32)).fetchone()[0]
        self.assertEqual(new_user, APP_OFFSET+3)
        self.assertEqual(self.insert_activity(new_user, 30002), APP_OFFSET+4)
        identity = self.connection.execute(
            "SELECT attname,attidentity FROM pg_attribute WHERE attidentity <> '' "
            "AND attrelid IN ('app_profiles'::regclass,'user_manga_activity'::regclass) ORDER BY attname").fetchall()
        self.assertEqual(identity, [('entry_id','a'),('user_id','a')])
        with self.assertRaises(psycopg.errors.ForeignKeyViolation):
            self.insert_activity(1, 30013)
