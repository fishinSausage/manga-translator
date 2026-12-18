"""Asynchronous access to our catalog API and versioned on-disk covers."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from PyQt6.QtCore import QObject, QSaveFile, QIODevice, QUrl, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from .catalog import MangaTitle
from .settings import APP


RECOMMENDATION_LIMIT = 20  # titles on the Recommendations shelf, in the normal and the demo library


class ServerCatalog(QObject):
    searchFinished = pyqtSignal(str, list)
    searchFailed = pyqtSignal(str, str)
    coverReady = pyqtSignal(str)
    recommendationsFinished = pyqtSignal(list)
    recommendationsFailed = pyqtSignal(str)

    def __init__(self, origin=None, cache_directory=None, parent=None):
        super().__init__(parent)
        address = (origin if origin is not None else os.environ.get(
            "MANGA_CATALOG_URL", "http://127.0.0.1:8000")).strip().rstrip("/")
        # Accept a pasted /v1 base while keeping origin-relative cover URLs correct.
        if address.endswith("/v1"):
            address = address[:-3]
        self.origin = address
        try:
            parsed = urlsplit(address)
            self.valid_origin = (parsed.scheme in ("http", "https") and bool(parsed.hostname)
                                 and bool(parsed.port or 80) and not parsed.path and not parsed.query
                                 and not parsed.fragment and parsed.username is None and parsed.password is None)
        except ValueError:
            self.valid_origin = False
        self.label = "Server catalog · " + address
        namespace = hashlib.sha256(address.encode()).hexdigest()[:16]
        root = Path(cache_directory) if cache_directory is not None else APP / "output/cache/catalog"
        self.cache_directory = root / namespace
        self.network = QNetworkAccessManager(self)
        self._titles = {}
        self._search = None
        self._covers = {}
        self._recommendations = None
        self._recommended_ids = []
        self._recommendations_loaded = False
        self.recommender = "bipn"  # the model the shelf asks for: "bipn" or, in demo mode, "lightgcn"
        # The model's name when the server personalized the shelf for this app profile.
        self.recommendation_basis = "popularity"
        self.token = None  # app profile credential; sent only with recommendation requests
        # False below the History cut-off: the request then goes without the credential and
        # the server answers with popularity, whatever activity the profile still has.
        self.personalized = True

    @property
    def titles(self):
        return list(self._titles.values())

    def get(self, manga_id):
        return self._titles.get(manga_id)

    @property
    def recommendations(self):
        return [self._titles[manga_id] for manga_id in self._recommended_ids if manga_id in self._titles]

    def load_recommendations(self):
        if self._recommendations_loaded:
            self.recommendationsFinished.emit(self.recommendations)
            return
        if self._recommendations is not None:
            return
        if not self.valid_origin:
            self.recommendationsFailed.emit("Set MANGA_CATALOG_URL to the catalog server address.")
            return
        reply = self._request("/v1/mangas/recommendations?" + urlencode(dict(limit=RECOMMENDATION_LIMIT, model=self.recommender)),
                              self.token if self.personalized else None)
        self._recommendations = reply
        reply.finished.connect(lambda: self._recommendations_done(reply))

    def _recommendations_done(self, reply):
        try:
            if self._recommendations is not reply:
                return
            self._recommendations = None
            status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
            if status != 200 or reply.error() != QNetworkReply.NetworkError.NoError:
                self.recommendationsFailed.emit("Could not load popular manga. Start or restart the catalog API server.")
                return
            try:
                payload = json.loads(bytes(reply.readAll()))
                if not isinstance(payload, dict) or not isinstance(payload.get("items"), list) or len(payload["items"]) > RECOMMENDATION_LIMIT:
                    raise ValueError("Invalid popular manga list")
                titles = self._parse_items(payload)
            except (ValueError, TypeError, KeyError, AttributeError):
                self.recommendationsFailed.emit("The catalog server returned an invalid popular manga list.")
                return
            self.recommendation_basis = (payload["basis"] if payload.get("basis") in ("lightgcn", "bipn")
                                         else "popularity")
            self._recommended_ids = [title.id for title in titles]
            self._recommendations_loaded = True
            self.recommendationsFinished.emit(self.recommendations)
            for title in titles:
                self.request_cover(title)
        finally:
            reply.deleteLater()

    def reload_recommendations(self):
        """Fetch the shelf again, such as after new ratings reach the server."""
        reply, self._recommendations = self._recommendations, None
        if reply is not None:
            reply.abort()
        self._recommendations_loaded = False
        self.load_recommendations()

    def _cached(self, title):
        if title.id.isdecimal() and title.cover_url and title.cover_version > 0:
            path = self.cache_directory / f"{title.id}-{title.cover_version}.img"
            if path.is_file() and not QImage(str(path)).isNull():
                return replace(title, cover=str(path))
        return replace(title, cover="")

    def restore(self, title):
        """Recover a saved selection without replacing fresher search metadata."""
        if title.id not in self._titles:
            self._titles[title.id] = self._cached(title)
        self.request_cover(self._titles[title.id])
        return self._titles[title.id]

    def _request(self, path, token=None):
        request = QNetworkRequest(QUrl(self.origin + path))
        if token:
            request.setRawHeader(b"Authorization", ("Bearer " + token).encode("ascii"))
        request.setTransferTimeout(5000)
        request.setAttribute(QNetworkRequest.Attribute.CacheLoadControlAttribute,
                             QNetworkRequest.CacheLoadControl.AlwaysNetwork)
        # Covers must remain on our server, including redirects.
        request.setAttribute(QNetworkRequest.Attribute.RedirectPolicyAttribute,
                             QNetworkRequest.RedirectPolicy.SameOriginRedirectPolicy)
        return self.network.get(request)

    def cancel_search(self):
        reply, self._search = self._search, None
        if reply is not None:
            reply.abort()

    def search(self, query):
        self.cancel_search()
        query = query.strip()
        if not query:
            self.searchFinished.emit(query, [])
            return
        if not self.valid_origin:
            self.searchFailed.emit(query, "Set MANGA_CATALOG_URL to an HTTP server address, such as http://127.0.0.1:8000.")
            return
        reply = self._request("/v1/mangas?" + urlencode({"search": query, "limit": 10}))
        self._search = reply
        reply.finished.connect(lambda: self._search_done(reply, query))

    def _search_done(self, reply, query):
        try:
            if self._search is not reply:
                return
            self._search = None
            status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
            if status != 200 or reply.error() != QNetworkReply.NetworkError.NoError:
                self.searchFailed.emit(query, self._search_error(reply, status))
                return
            try:
                payload = json.loads(bytes(reply.readAll()))
                titles = self._parse_items(payload)
            except (ValueError, TypeError, KeyError, AttributeError):
                self.searchFailed.emit(query, "The catalog server returned an invalid response.")
                return
            self.searchFinished.emit(query, titles)
            for title in titles:
                self.request_cover(title)
        finally:
            reply.deleteLater()

    @staticmethod
    def _search_error(reply, status):
        try:
            error = json.loads(bytes(reply.readAll()))["error"]
            code, message = error.get("code"), error.get("message")
        except (ValueError, TypeError, KeyError, AttributeError):
            code, message = None, None
        if status == 503 and code == "service_unavailable":
            return "The catalog database is temporarily unavailable. Try again."
        if status == 400 and code == "invalid_request" and isinstance(message, str) and message.strip():
            return "Search rejected: " + message
        if not status:
            return "Cannot reach the catalog server. Start the API server and search again."
        return "The catalog server could not complete the search. Try again."

    def _parse_items(self, payload):
        items = payload["items"]
        if not isinstance(items, list):
            raise ValueError("items must be a list")
        titles = []
        ids = set()
        for item in items:
            manga_id, name = item["id"], item["title"]
            version, url = item["cover_version"], item["cover_url"]
            if (type(manga_id) is not int or manga_id <= 0 or manga_id in ids
                    or not isinstance(name, str) or not name.strip() or type(version) is not int
                    or version < 0 or (url is None and version != 0)
                    or (url is not None and (url != f"/v1/mangas/{manga_id}/cover" or version < 1))):
                raise ValueError("Invalid manga item")
            ids.add(manga_id)
            titles.append(self._cached(MangaTitle(str(manga_id), name, source="server",
                                                  cover_url=url or "", cover_version=version)))
        # Only publish a fully validated response; preserve the server's order.
        for title in titles:
            self._titles[title.id] = title
        return titles

    def request_cover(self, title):
        key = (title.id, title.cover_version)
        if (title.cover or not self.valid_origin or key in self._covers
                or title.cover_version < 1 or not title.id.isdecimal()
                or title.cover_url != f"/v1/mangas/{title.id}/cover"):
            return
        reply = self._request(title.cover_url)
        self._covers[key] = reply
        reply.finished.connect(lambda: self._cover_done(reply, title))

    def _cover_done(self, reply, title):
        self._covers.pop((title.id, title.cover_version), None)
        try:
            if (reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) != 200
                    or reply.error() != QNetworkReply.NetworkError.NoError):
                return  # Keep the title selectable with its placeholder.
            data = bytes(reply.readAll())
            if QImage.fromData(data).isNull():
                return
            try:
                self.cache_directory.mkdir(parents=True, exist_ok=True)
                path = self.cache_directory / f"{title.id}-{title.cover_version}.img"
                saved = QSaveFile(str(path))
                if not saved.open(QIODevice.OpenModeFlag.WriteOnly):
                    return
                if saved.write(data) != len(data) or not saved.commit():
                    return
            except OSError:
                return
            current = self.get(title.id)
            if current is not None and current.cover_version == title.cover_version and current.cover_url == title.cover_url:
                self._titles[title.id] = replace(current, cover=str(path))
                self.coverReady.emit(title.id)
        finally:
            reply.deleteLater()
