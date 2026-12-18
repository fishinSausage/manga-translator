"""Durable per-app activity outbox; network work stays on Qt's event loop."""
import base64
from datetime import date
import hashlib
import json
from pathlib import Path
import secrets
import time
import uuid

from PyQt6.QtCore import QObject, QTimer, QUrl, pyqtSignal
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from .settings import _dpapi


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


DATE_FIELDS = tuple(f'{kind}_{part}' for kind in ('started', 'completed') for part in ('year', 'month', 'day'))
SYNCED_FIELDS = ('revision', 'score_100', 'status', 'favorite', 'page_progress', 'repeat', 'progress') + DATE_FIELDS


def activity_dates(previous, status, today=None):
    """Start when a manga first gets a status other than Plan to read; complete on each change to Completed."""
    today = today or date.today()
    fields = {}
    if status not in (None, 'PLANNING') and previous.get('started_year') is None:
        fields.update(started_year=today.year, started_month=today.month, started_day=today.day)
    if status == 'COMPLETED' and previous.get('status') != 'COMPLETED':
        fields.update(completed_year=today.year, completed_month=today.month, completed_day=today.day)
    return fields


class ActivitySync(QObject):
    statusChanged = pyqtSignal(str)
    recordsChanged = pyqtSignal()
    recommendationsOutdated = pyqtSignal()  # a rating or a new title reached the server

    def __init__(self, origin, directory, parent=None, demo=False, shared=None):
        super().__init__(parent)
        self.origin = origin.rstrip('/')
        self.demo = demo  # registers as a demo profile, which retraining leaves out
        namespace = hashlib.sha256(self.origin.encode()).hexdigest()[:16]
        directory = Path(directory)
        if shared is not None:
            # One profile for every computer (the demo's): a fixed (app_id, credential) built into
            # the client, so no protected credential is kept. It has its own journal.
            app_id, self.token = shared
            namespace += '-' + str(uuid.UUID(app_id))[:8]
        self.profile_path = directory / f'activity-profile-{namespace}.json'
        self.path = directory / f'activity-{namespace}.json'
        if shared is not None:
            self.profile = dict(app_id=app_id)
        elif self.profile_path.exists():
            self.profile = json.loads(self.profile_path.read_text(encoding='utf-8'))
            uuid.UUID(self.profile['app_id'])
            self.token = _dpapi(base64.b64decode(self.profile['protected_token'], validate=True), True).decode('ascii')
        else:
            self.token = secrets.token_urlsafe(32)
            self.profile = dict(app_id=str(uuid.uuid4()), protected_token=base64.b64encode(_dpapi(self.token.encode('ascii'))).decode('ascii'))
            atomic_json(self.profile_path, self.profile)
        self.state = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else dict(records={}, pending={})
        if not isinstance(self.state, dict) or not isinstance(self.state.get('records'), dict) or not isinstance(self.state.get('pending'), dict):
            raise ValueError('Activity journal could not be loaded')
        # Titles taken out of the library: {media_id: revision of the delete}, until the server confirms.
        self.state.setdefault('deleted', {})
        if not isinstance(self.state['deleted'], dict):
            raise ValueError('Activity journal could not be loaded')
        # Ratings choose the server's recommendations and listed titles are left out of them.
        self.outdated = bool(self.state['pending'])
        self.network = QNetworkAccessManager(self)
        self.reply = None
        self.ready = False
        self.message = 'Activity is saved on this computer.'
        self.delay = 5
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.flush)

    def values(self, media_id):
        return self.state['records'].get(str(media_id), {})

    def status(self, text):
        self.message = text
        self.statusChanged.emit(text)

    def change(self, media_id, **fields):
        media_id = str(media_id)
        if not media_id.isascii() or not media_id.isdecimal() or not 0 < int(media_id) <= 2_147_483_647:
            return
        previous = self.values(media_id)
        record = dict(previous)
        record.update(fields)
        if record == previous:
            return
        if not previous or record.get('score_100') != previous.get('score_100'):
            self.outdated = True
        deleted = self.state['deleted'].pop(media_id, 0)  # adding it again replaces a pending delete
        record['revision'] = max(time.time_ns(), previous.get('revision', 0) + 1, deleted + 1)
        self.state['records'][media_id] = record
        self.state['pending'][media_id] = record['revision']
        atomic_json(self.path, self.state)
        self.status('Saved on this computer · Waiting to sync')
        if self.reply is None:
            self.timer.start(400)

    def forget(self, media_id):
        """Delete a title's activity, here and on the server, once it leaves the library."""
        media_id = str(media_id)
        previous = self.values(media_id)
        if not previous and media_id not in self.state['pending']:
            return
        revision = max(time.time_ns(), previous.get('revision', 0) + 1)
        self.state['records'].pop(media_id, None)
        self.state['deleted'][media_id] = revision
        self.state['pending'][media_id] = revision
        self.outdated = True  # listed titles shape the recommendations
        atomic_json(self.path, self.state)
        self.status('Saved on this computer · Waiting to sync')
        if self.reply is None:
            self.timer.start(400)

    def set_progress(self, media_id, progress):
        """Chapter progress, sent only when it changed."""
        if self.values(media_id).get('progress') != progress:
            self.change(media_id, progress=progress)

    def seed(self, store):
        # Migrate saved ratings and catch up chapter progress without reading or modifying any training CSV.
        for media_id, rating in store._ratings().items():
            if type(rating) is int and 0 <= rating <= 10 and 'score_100' not in self.values(media_id):
                self.change(media_id, score_100=rating * 10)
        for media_id in sorted({entry.manga_id for entry in store.entries() if entry.source == 'server'}):
            self.set_progress(media_id, store.chapter_progress(media_id))
        if not self.state.get('removed_titles_cleaned'):
            # Once per journal: before deletes were synced, titles removed from History kept
            # their activity. Unrated titles without a batch are those leftovers; rated ones,
            # and anything added later from a details page, are kept.
            listed = {entry.manga_id for entry in store.entries()}
            for media_id, record in list(self.state['records'].items()):
                if media_id not in listed and record.get('score_100') is None:
                    self.forget(media_id)
            self.state['removed_titles_cleaned'] = True
            atomic_json(self.path, self.state)

    def start(self):
        self.timer.start(0)

    def _request(self, method, path, body, callback):
        request = QNetworkRequest(QUrl(self.origin + path))
        request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, 'application/json')
        request.setRawHeader(b'Authorization', ('Bearer ' + self.token).encode('ascii'))
        request.setTransferTimeout(8000)
        request.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute,
                             QNetworkRequest.RedirectPolicy.ManualRedirectPolicy)
        if method == 'GET':
            reply = self.network.get(request)
        elif body is None:
            reply = self.network.sendCustomRequest(request, method.encode('ascii'))
        else:
            reply = self.network.sendCustomRequest(request, method.encode('ascii'), json.dumps(body).encode())
        self.reply = reply

        def finished():
            self.reply = None
            status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
            try:
                payload = json.loads(bytes(reply.readAll()))
            except (ValueError, TypeError):
                payload = {}
            ok = reply.error() == QNetworkReply.NetworkError.NoError and status == 200
            reply.deleteLater()
            if not ok:
                self.failed(status)
            else:
                self.delay = 5
                callback(payload)
        reply.finished.connect(finished)

    def failed(self, status=None):
        self.status('Saved locally · Restart the API server to enable activity sync' if status == 404
                    else 'Saved locally · Server sync unavailable; will retry')
        if self.state['pending']:
            self.timer.start(self.delay * 1000)
            self.delay = min(self.delay * 2, 60)

    def flush(self):
        if self.reply is not None:
            return
        if not self.ready:
            body = dict(app_id=self.profile['app_id'], **(dict(demo=True) if self.demo else {}))
            self._request('POST', '/v1/profiles', body, self._registered)
            return
        if not self.state['pending']:
            self.status('Activity synced to server')
            if self.outdated:
                self.outdated = False
                self.recommendationsOutdated.emit()
            return
        media_id = next(iter(self.state['pending']))
        if media_id in self.state['deleted']:
            revision = self.state['deleted'][media_id]
            self._request('DELETE', f'/v1/activity/{media_id}?revision={revision}', None,
                          lambda payload: self._saved(media_id, revision, payload))
            return
        record = dict(self.values(media_id))
        revision = record['revision']
        self._request('PUT', '/v1/activity/' + media_id, record,
                      lambda payload: self._saved(media_id, revision, payload))

    def _registered(self, payload):
        if type(payload.get('user_id')) is not int or payload['user_id'] < 1:
            self.failed()
            return
        self.profile['user_id'] = payload['user_id']
        atomic_json(self.profile_path, self.profile)
        self._request('GET', '/v1/activity', None, self._loaded)

    def _loaded(self, payload):
        if not isinstance(payload.get('items'), list):
            self.failed()
            return
        for item in payload['items']:
            media_id = str(item['media_id'])
            if media_id in self.state['deleted']:
                continue  # its delete is still waiting to be sent
            remote = {key: item[key] for key in SYNCED_FIELDS if item.get(key) is not None}
            if media_id in self.state['pending']:
                remote.update(self.values(media_id))
            self.state['records'][media_id] = remote
        atomic_json(self.path, self.state)
        self.ready = True
        self.recordsChanged.emit()
        self.flush()

    def _saved(self, media_id, revision, payload):
        ack = payload.get('revision')
        if type(ack) is not int or ack < revision:
            self.failed()
            return
        if self.state['pending'].get(media_id) == revision:
            self.state['pending'].pop(media_id)
            if self.state['deleted'].get(media_id) == revision:
                self.state['deleted'].pop(media_id)
            atomic_json(self.path, self.state)
        if ack > revision:
            self.ready = False
        self.flush()
