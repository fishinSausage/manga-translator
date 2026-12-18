"""Native app -> real HTTP API -> disposable PostgreSQL activity row."""
from datetime import date
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from uuid import uuid4

import psycopg
from psycopg import sql
import uvicorn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Server'))
from api import create_app
from activity import ensure_activity_schema


@unittest.skipUnless(os.environ.get('TEST_DATABASE_URL'),'Requires disposable TEST_DATABASE_URL')
class ActivityFlowTests(unittest.TestCase):
    def test_rating_reading_and_profile_roundtrip(self):
        schema = 'activity_flow_' + uuid4().hex
        with psycopg.connect(os.environ['TEST_DATABASE_URL'],autocommit=True) as connection:
            connection.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
            try:
                connection.execute(sql.SQL('SET search_path TO {}').format(sql.Identifier(schema)))
                connection.execute((ROOT/'Server/docs/manga-schema.postgresql.sql').read_text(encoding='utf-8'))
                ensure_activity_schema(connection)
                connection.execute("INSERT INTO mangas (id,title) VALUES (30013,'One Piece')")
                def connect():
                    return psycopg.connect(os.environ['TEST_DATABASE_URL'],autocommit=True,options='-c search_path='+schema)
                listener = socket.socket()
                listener.bind(('127.0.0.1',0))
                origin = f'http://127.0.0.1:{listener.getsockname()[1]}'
                server = uvicorn.Server(uvicorn.Config(create_app(connect),log_level='error'))
                thread = threading.Thread(target=server.run,kwargs={'sockets':[listener]},daemon=True)
                thread.start()
                try:
                    deadline = time.monotonic()+5
                    while not server.started and time.monotonic()<deadline: time.sleep(.01)
                    self.assertTrue(server.started)
                    with tempfile.TemporaryDirectory(prefix='activity-flow-') as temporary:
                        code = '''
import sys,time
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from native_app.activity_sync import ActivitySync
from native_app.library_store import LibraryStore
app=QApplication([])
sync=ActivitySync(sys.argv[1],sys.argv[2])
store=LibraryStore(sys.argv[2]);store.activity_sync=sync
store.set_rating('30013',8)
store.set_activity('30013','CURRENT',True)
sync.record_page(dict(id='30013',source='server'),'a'*32,1,3)
sync.start()
deadline=time.monotonic()+8
while (not sync.ready or sync.state['pending']) and time.monotonic()<deadline: QTest.qWait(20)
assert sync.ready and not sync.state['pending'],sync.message
assert sync.profile['user_id']>0
print('activity synced')
'''
                        result = subprocess.run([str(ROOT/'Client/runtime/python.exe'),'-B','-c',code,origin,temporary],
                            cwd=ROOT,env={**os.environ,'QT_QPA_PLATFORM':'offscreen'},capture_output=True,text=True,timeout=15)
                        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                    row = connection.execute('SELECT score_100,score_available,status,favorite,progress,page_progress,started_year,started_month,started_day,completed_year FROM user_manga_activity').fetchone()
                    self.assertEqual(row[:5],(80,1,'CURRENT',1,None))
                    self.assertEqual(row[5]['a'*32],dict(page_index=1,pages_total=3,viewed_pages=[1]))
                    today = date.today()  # Client local date; the check runs on the same machine.
                    self.assertEqual(row[6:],(today.year,today.month,today.day,None))
                    self.assertEqual(connection.execute('SELECT count(*) FROM app_profiles').fetchone()[0],1)
                finally:
                    server.should_exit = True
                    thread.join(timeout=10)
                    listener.close()
            finally:
                connection.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
