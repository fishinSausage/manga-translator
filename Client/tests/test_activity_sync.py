"""Local durability and retry behavior without model calls or a real database."""
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from native_app.activity_sync import ActivitySync, activity_dates
from native_app.manga_details import MangaDetailsPage
from native_app.library_store import LibraryStore
from native_app.settings import APP
from native_app.state import BatchState


class ActivitySyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = APP / 'output/test-workspaces'
        root.mkdir(parents=True,exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=root)
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.saved = []
        self.deleted = []
        self.status = 200
        fixture = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def send(self,payload,status=200):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.send(dict(user_id=10,app_id=body['app_id']))
            def do_GET(self): self.send(dict(items=[]))
            def do_DELETE(self):
                fixture.deleted.append(self.path)
                media_id, query = self.path.rsplit('/', 1)[1].split('?revision=')
                self.send(dict(media_id=int(media_id), revision=int(query)))
            def do_PUT(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if fixture.status == 200:
                    fixture.saved.append(body)
                    self.send(dict(revision=body['revision']))
                else: self.send({},fixture.status)
        self.server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.origin = f'http://127.0.0.1:{self.server.server_port}'
        self.syncs = []

    def tearDown(self):
        for sync in self.syncs:
            sync.timer.stop()
            if sync.reply is not None: sync.reply.abort()
            sync.deleteLater()
        QTest.qWait(10)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def sync(self):
        value = ActivitySync(self.origin,self.directory)
        self.syncs.append(value)
        return value

    def wait(self,predicate):
        deadline = time.monotonic()+4
        while not predicate() and time.monotonic()<deadline: QTest.qWait(10)
        self.assertTrue(predicate())

    def test_local_ratings_zero_clear_and_progress_reach_server(self):
        sync = self.sync()
        store = LibraryStore(self.directory)
        store.activity_sync = sync
        store.set_rating('30013',0)
        store.mark_reading('30013')
        sync.set_progress('30013',12)
        sync.start()
        self.wait(lambda:sync.ready and not sync.state['pending'])
        self.assertEqual(self.saved[-1]['score_100'],0)
        self.assertEqual(self.saved[-1]['status'],'CURRENT')
        self.assertEqual(self.saved[-1]['progress'],12)
        store.set_rating('30013',None)
        self.wait(lambda:not sync.state['pending'])
        self.assertIsNone(self.saved[-1]['score_100'])

    def test_only_synced_ratings_and_new_titles_mark_recommendations_outdated(self):
        sync = self.sync()
        outdated = []
        sync.recommendationsOutdated.connect(lambda: outdated.append(True))
        sync.change('30013',score_100=80)
        sync.start()
        self.wait(lambda:sync.ready and not sync.state['pending'] and outdated)
        self.assertEqual(len(outdated),1)
        sync.set_progress('30013',3)
        self.wait(lambda:not sync.state['pending'] and sync.reply is None)
        QTest.qWait(50)
        self.assertEqual(len(outdated),1)
        sync.change('30013',score_100=90)
        self.wait(lambda:len(outdated)==2)

    def test_failed_sync_survives_restart_and_reuses_protected_app_profile(self):
        sync = self.sync()
        sync.change('30013',score_100=80)
        self.status = 503
        sync.start()
        self.wait(lambda:'unavailable' in sync.message)
        self.assertIn('30013',sync.state['pending'])
        sync.timer.stop()
        restored = self.sync()
        self.assertEqual(restored.profile['app_id'],sync.profile['app_id'])
        self.assertEqual(restored.token,sync.token)
        self.assertNotIn(sync.token, sync.profile_path.read_text())
        self.status = 200
        restored.start()
        self.wait(lambda:restored.ready and not restored.state['pending'])
        self.assertEqual(self.saved[-1]['score_100'],80)

    def test_seeding_is_idempotent_and_demo_library_is_local(self):
        store = LibraryStore(self.directory)
        store.set_rating('30013',9)
        sync = self.sync()
        sync.seed(store)
        revision = sync.values('30013')['revision']
        sync.seed(store)
        self.assertEqual(sync.values('30013')['revision'],revision)
        demo = LibraryStore(self.directory/'demo')
        demo.set_rating('30013',1)
        demo.set_activity('30013','COMPLETED',True)
        self.assertEqual(sync.values('30013')['score_100'],90)
        self.assertEqual(demo.activity_values('30013')['status'],'COMPLETED')

    def test_started_and_completed_dates_follow_status_changes(self):
        day, later = date(2026,12,1), date(2026,12,5)
        self.assertEqual(activity_dates({},'PLANNING',day),{})
        started = activity_dates({},'CURRENT',day)
        self.assertEqual(started,dict(started_year=2026,started_month=12,started_day=1))
        completed = activity_dates({**started,'status':'CURRENT'},'COMPLETED',later)
        self.assertEqual(completed,dict(completed_year=2026,completed_month=12,completed_day=5))
        self.assertEqual(activity_dates({**started,**completed,'status':'COMPLETED'},'COMPLETED',date(2027,1,1)),{})

    def test_library_store_adds_dates_and_one_reread_when_rereading(self):
        store = LibraryStore(self.directory/'local')
        store.set_activity('30013','PLANNING',False)
        self.assertNotIn('started_year',store.activity_values('30013'))
        store.set_activity('30013','COMPLETED',False)
        values = store.activity_values('30013')
        today = date.today()
        self.assertEqual((values['started_day'],values['completed_day']),(today.day,today.day))
        store.set_activity('30013','REPEATING',True,0)
        self.assertEqual(store.activity_values('30013')['repeat'],1)
        store.set_activity('30013','REPEATING',True,3)
        self.assertEqual(store.activity_values('30013')['repeat'],3)

    def test_reread_count_is_shown_only_while_rereading(self):
        page = MangaDetailsPage()
        page.manga = SimpleNamespace(id='30013')
        emitted = []
        page.activityChanged.connect(lambda *values: emitted.append(values))
        page.set_activity(dict(status='CURRENT'))
        self.assertTrue(page.repeat.isHidden())
        page.reading_status.setCurrentIndex(page.reading_status.findData('REPEATING'))
        self.assertFalse(page.repeat.isHidden())
        self.assertEqual(emitted[-1],('30013','REPEATING',False,1))
        page.repeat.setValue(4)
        self.assertEqual(emitted[-1][3],4)
        page.set_activity(dict(status='COMPLETED',repeat=4))
        self.assertTrue(page.repeat.isHidden())

    def test_chapter_progress_counts_chapters_whose_last_page_is_translated(self):
        sync = self.sync()
        store = LibraryStore(self.directory)
        store.activity_sync = sync
        sources = []
        for chapter, page in ((12, 1), (12, 2), (13, 1)):
            source = self.directory / 'pages' / f'c{chapter:03d}' / f'{page:03d}.png'
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b'page')
            sources.append(source)
        batch = BatchState(manga=dict(id='30013', title='Fixture', source='server'))
        batch.add(sources)
        def translate(count):
            for job in batch.jobs[:count]:
                output = self.directory / 'out' / (job.id + '.png')
                output.parent.mkdir(exist_ok=True)
                output.write_bytes(b'translated')
                job.status, job.output = 'complete', str(output)
            store.save(batch, batch.jobs[0].id, {})
            return sync.values('30013').get('progress')
        self.assertIsNone(translate(0))
        self.assertEqual(sync.values('30013')['status'],'CURRENT')  # adding a batch starts Reading
        self.assertIsNone(translate(1))   # chapter 12 still has an untranslated page
        self.assertEqual(translate(2),12)
        self.assertEqual(translate(3),13)
        revision = sync.values('30013')['revision']
        store.save(batch, batch.jobs[0].id, {})
        self.assertEqual(sync.values('30013')['revision'],revision)  # unchanged progress is not resent
        store.set_chapter_starts(batch.batch_id, {0: 20, 2: 21})
        store.refresh_progress('30013')
        self.assertEqual(sync.values('30013')['progress'],21)
        restarted = self.sync()
        restarted.seed(store)   # startup catches up batches translated before syncing
        self.assertEqual(restarted.values('30013')['progress'],21)

    def test_titles_leaving_the_library_are_deleted_on_the_server_and_can_return(self):
        sync = self.sync()
        store = LibraryStore(self.directory)
        store.activity_sync = sync
        store.set_rating('30013',8)
        store.mark_reading('30013')
        outdated = []
        sync.recommendationsOutdated.connect(lambda: outdated.append(True))
        sync.start()
        self.wait(lambda:sync.ready and not sync.state['pending'] and outdated)
        revision = sync.values('30013')['revision']
        store.forget('30013')
        self.assertEqual((sync.values('30013'), store.rating('30013'), store._ratings()), ({}, None, {}))
        self.wait(lambda:not sync.state['pending'] and self.deleted and len(outdated) == 2)
        path, deleted_revision = self.deleted[-1].split('?revision=')
        self.assertEqual(path, '/v1/activity/30013')
        self.assertGreater(int(deleted_revision), revision)
        self.assertEqual(sync.state['deleted'], {})
        store.forget('30013')   # nothing left to delete
        store.forget('99999')   # never listed
        self.assertFalse(sync.state['pending'])
        store.mark_reading('30013')
        self.assertGreater(sync.values('30013')['revision'], int(deleted_revision))
        self.wait(lambda:not sync.state['pending'])
        self.assertEqual(self.saved[-1]['status'],'CURRENT')
        self.assertNotIn('score_100', self.saved[-1])

    def test_startup_removes_leftover_unrated_titles_without_a_batch_once(self):
        store = LibraryStore(self.directory)
        source = self.directory / 'page.png'
        source.write_bytes(b'page')
        batch = BatchState(manga=dict(id='101517', title='Jujutsu Kaisen', source='server'))
        batch.add([source])
        store.save(batch, batch.jobs[0].id, {})
        sync = self.sync()
        sync.change('30013', status='CURRENT', favorite=1)   # removed from History earlier
        sync.change('30002', status='CURRENT', score_100=80)   # rated: kept
        sync.change('101517', status='CURRENT')                # still in History: kept
        store.set_rating('46765', 9)   # an older local rating, migrated by the same startup
        sync.seed(store)
        self.assertEqual(set(sync.state['records']), {'30002', '101517', '46765'})
        self.assertIn('30013', sync.state['deleted'])
        self.wait(lambda:self.deleted and not sync.state['pending'])
        self.assertTrue(any(path.startswith('/v1/activity/30013?revision=') for path in self.deleted))
        sync.change('30013', status='PLANNING')   # later, from a details page
        restarted = self.sync()
        restarted.seed(store)
        self.assertEqual(restarted.values('30013')['status'], 'PLANNING')   # the cleanup ran once

    def test_a_pending_delete_is_not_undone_by_the_startup_download(self):
        self.status = 503
        sync = self.sync()
        sync.change('30013',status='CURRENT')
        sync.forget('30013')
        revision = sync.state['deleted']['30013']
        restarted = self.sync()   # the journal survives a restart
        self.assertEqual(restarted.state['deleted'], {'30013': revision})
        restarted.ready = True
        restarted._loaded(dict(items=[dict(media_id=30013,status='CURRENT',revision=1)]))
        self.assertEqual(restarted.values('30013'), {})
        self.wait(lambda:bool(self.deleted))
        self.assertEqual(self.deleted[-1], f'/v1/activity/30013?revision={revision}')

    def test_development_titles_do_not_enter_the_server_outbox(self):
        sync = self.sync()
        sync.change('dev:sample',score_100=70)
        sync.set_progress('dev:sample',3)
        self.assertFalse(sync.state['pending'])
