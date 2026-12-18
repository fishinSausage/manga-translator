"""Import selected AniList manga into the existing PostgreSQL catalog.

Run from Server: python scripts/import_anilist.py 30013 30001
Full catalog: python scripts/import_anilist.py --all --resume
The PostgreSQL password is requested privately; AniList needs no API key.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from getpass import getpass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import warnings

try:
    import psycopg
    from psycopg.types.json import Jsonb
    from PIL import Image, UnidentifiedImageError
except ImportError:
    raise SystemExit("Install the dependencies first: python -m pip install -r requirements.txt")


API_URL = "https://graphql.anilist.co"
MAX_API_BYTES = 2 * 1024 * 1024
MAX_COVER_BYTES = 10 * 1024 * 1024
MAX_COVER_PIXELS = 20_000_000
AUTHOR_ROLES = {"story", "art", "story & art", "original story", "original creator", "illustration"}
STAFF_FIELDS = """
    staff(page: $page, perPage: 25) {
      pageInfo { hasNextPage }
      edges { role node { id name { full native } } }
    }
"""
MEDIA_FIELDS = """
    id
    popularity
    title { romaji english native }
    synonyms
    genres
    tags { id name rank isAdult isGeneralSpoiler isMediaSpoiler }
    coverImage { large medium }
""" + STAFF_FIELDS
MEDIA_QUERY = (
    "query ($id: Int!, $page: Int!) { Media(id: $id, type: MANGA, format: MANGA) {"
    + MEDIA_FIELDS + "} }"
)
CATALOG_QUERY = """
query ($ids: [Int]!, $page: Int!) {
  Page(page: 1, perPage: 50) {
    media(type: MANGA, format: MANGA, sort: ID, id_in: $ids) {
""" + MEDIA_FIELDS + "\n    }\n  }\n}"
CATALOG_BOUNDS_QUERY = """
query {
  first: Page(page: 1, perPage: 1) { media(type: MANGA, format: MANGA, sort: ID) { id } }
  last: Page(page: 1, perPage: 1) { media(type: MANGA, format: MANGA, sort: ID_DESC) { id } }
}
"""
STAFF_QUERY = """
query ($id: Int!, $page: Int!) {
  Media(id: $id, type: MANGA, format: MANGA) {
    id
""" + STAFF_FIELDS + "\n  }\n}"


class ImportFailure(Exception):
    """A source entry could not be imported; leave its database rows unchanged."""


@dataclass
class Manga:
    id: int
    title: str
    aliases: list[tuple[str, str]]
    genres: list | None
    tags: list | None
    authors: list | None
    cover_url: str | None
    popularity: int | None = None


@dataclass
class Cover:
    image_bytes: bytes
    mime_type: str
    sha256: bytes
    source_url: str


def text(value):
    if isinstance(value, str):
        return value.strip() or None
    return None


def read_limited(response, limit):
    data = response.read(limit + 1)
    if len(data) > limit:
        raise ImportFailure("Response exceeds the download size limit.")
    return data


def retry_delay(headers):
    """AniList supplies seconds in Retry-After, or a Unix reset timestamp."""
    try:
        value = float(headers.get("Retry-After", ""))
        if 0 <= value <= 86400:
            return max(1, value)
    except (ValueError, TypeError):
        pass
    try:
        value = float(headers.get("X-RateLimit-Reset", "")) - time.time()
        if 0 <= value <= 86400:
            return max(1, value)
    except (ValueError, TypeError):
        pass
    return 60


def fetch_bytes(request, limit, label, before_attempt=None):
    """Download a bounded response, retrying transient failures up to four times."""
    for attempt in range(4):
        if before_attempt is not None:
            before_attempt()
        try:
            with urlopen(request, timeout=30) as response:
                return read_limited(response, limit)
        except HTTPError as error:
            status = error.code
            delay = retry_delay(error.headers) if status == 429 else 2 ** attempt
            error.close()
            if attempt < 3 and (status == 429 or 500 <= status < 600):
                print(f"{label} HTTP {status}; retrying in {delay:g}s.", file=sys.stderr)
                time.sleep(delay)
                continue
            raise ImportFailure(f"{label} returned HTTP {status}.") from error
        except (URLError, TimeoutError, OSError) as error:
            if attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise ImportFailure(f"{label} failed after four attempts.") from error
    raise AssertionError("Unreachable")


class AniListClient:
    def __init__(self, interval=2.1):
        # Below the currently documented 30 requests/minute, including staff pages.
        self.interval = interval
        self.last_request = None
        self.catalog_bounds = None

    def _pace(self):
        if self.last_request is not None:
            time.sleep(max(0, self.interval - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()

    def request(self, query, variables):
        request = Request(
            API_URL,
            data=json.dumps({"query": query, "variables": variables}).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json",
                     "User-Agent": "manga-catalog-importer/0.1"},
            method="POST",
        )
        body = fetch_bytes(request, MAX_API_BYTES, "AniList", before_attempt=self._pace)
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict) or payload.get("errors"):
                raise ImportFailure("AniList returned GraphQL errors; no data was saved.")
            data = payload.get("data")
            if not isinstance(data, dict):
                raise ImportFailure("AniList returned no usable data.")
            return data
        except ValueError as error:
            raise ImportFailure("AniList returned an invalid JSON response.") from error

    def query(self, query, manga_id, page):
        data = self.request(query, {"id": manga_id, "page": page})
        media = data.get("Media")
        if not isinstance(media, dict) or media.get("id") != manga_id:
            raise ImportFailure(f"AniList did not return manga ID {manga_id}.")
        return media

    def catalog_page(self, after_id):
        if self.catalog_bounds is None:
            data = self.request(CATALOG_BOUNDS_QUERY, {})
            try:
                first, last = data["first"]["media"], data["last"]["media"]
                self.catalog_bounds = (first[0]["id"], last[0]["id"]) if first and last else (1, 0)
                if not all(type(value) is int for value in self.catalog_bounds):
                    raise ValueError("Invalid IDs")
            except (KeyError, TypeError, IndexError, ValueError) as error:
                raise ImportFailure("AniList returned invalid catalog ID bounds.") from error
        first_id, last_id = self.catalog_bounds
        cursor = max(after_id, first_id - 1)
        while cursor < last_id:
            # Read each bounded ID range in ascending batches of up to 50 matches.
            upper = min((cursor // 1000 + 1) * 1000, last_id)
            data = self.request(CATALOG_QUERY, {"ids": list(range(cursor + 1, upper + 1)), "page": 1})
            page = data.get("Page")
            if not isinstance(page, dict) or not isinstance(page.get("media"), list):
                raise ImportFailure("AniList returned an invalid catalog page.")
            previous = cursor
            for media in page["media"]:
                manga_id = media.get("id") if isinstance(media, dict) else None
                if type(manga_id) is not int or not previous < manga_id <= upper:
                    raise ImportFailure("AniList catalog IDs were not in the requested ascending range.")
                previous = manga_id
            if page["media"]:
                return page["media"]
            cursor = upper
        return []

    def fetch(self, manga_id):
        media = self.query(MEDIA_QUERY, manga_id, 1)
        return self.from_media(media)

    def from_media(self, media):
        manga_id = media["id"]
        staff = media.get("staff")
        authors = None
        if staff is not None:
            authors = []
            seen = set()
            page = 1
            while True:
                if not isinstance(staff, dict) or not isinstance(staff.get("edges"), list):
                    raise ImportFailure("AniList returned incomplete staff data.")
                page_info = staff.get("pageInfo") or {}
                if not isinstance(page_info, dict) or not isinstance(page_info.get("hasNextPage"), bool):
                    raise ImportFailure("AniList did not report staff pagination.")
                for edge in staff["edges"]:
                    role = text(edge.get("role")) if isinstance(edge, dict) else None
                    if role is None or role.casefold() not in AUTHOR_ROLES:
                        continue
                    node = edge.get("node") or {}
                    if not isinstance(node, dict):
                        raise ImportFailure("AniList returned invalid author data.")
                    name_fields = node.get("name") or {}
                    if not isinstance(name_fields, dict):
                        raise ImportFailure("AniList returned invalid author names.")
                    name = text(name_fields.get("full")) or text(name_fields.get("native"))
                    if not isinstance(node.get("id"), int) or not name:
                        raise ImportFailure("AniList returned an author without an ID or name.")
                    key = (node["id"], role)
                    if key not in seen:
                        authors.append({"id": node["id"], "name": name, "role": role})
                        seen.add(key)
                if not page_info["hasNextPage"]:
                    break
                page += 1
                next_media = self.query(STAFF_QUERY, manga_id, page)
                staff = next_media.get("staff")

        raw_titles = media.get("title") or {}
        if not isinstance(raw_titles, dict):
            raise ImportFailure("AniList returned invalid title data.")
        titles = {kind: text(raw_titles.get(kind)) for kind in ("romaji", "english", "native")}
        aliases = [(kind, value) for kind, value in titles.items() if value]
        synonyms = media.get("synonyms")
        if synonyms is not None and not isinstance(synonyms, list):
            raise ImportFailure("AniList returned invalid alternate titles.")
        aliases.extend(("synonym", value) for raw in synonyms or [] if (value := text(raw)))
        aliases = list(dict.fromkeys(aliases))
        title = titles["english"] or titles["romaji"] or titles["native"]
        title = title or (aliases[0][1] if aliases else None)
        if title is None:
            raise ImportFailure("Manga has no usable title.")
        for field in ("genres", "tags"):
            if media.get(field) is not None and not isinstance(media[field], list):
                raise ImportFailure(f"AniList returned invalid {field}.")
        popularity = media.get("popularity")
        if popularity is not None and (type(popularity) is not int or popularity < 0):
            raise ImportFailure("AniList returned an invalid popularity.")
        covers = media.get("coverImage") or {}
        if not isinstance(covers, dict):
            raise ImportFailure("AniList returned invalid cover data.")
        return Manga(manga_id, title, aliases, media.get("genres"), media.get("tags"),
                     authors, text(covers.get("large")) or text(covers.get("medium")), popularity)


def download_cover(url):
    if urlparse(url).scheme != "https":
        raise ImportFailure("AniList supplied a cover URL that does not use HTTPS.")
    request = Request(url, headers={"User-Agent": "manga-catalog-importer/0.1"})
    image_bytes = fetch_bytes(request, MAX_COVER_BYTES, "Cover download")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(image_bytes), formats=["JPEG", "PNG", "WEBP"]) as image:
                mime_type = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}[image.format]
                if image.width * image.height > MAX_COVER_PIXELS:
                    raise ImportFailure("Cover exceeds the supported image dimensions.")
                image.load()
    except (UnidentifiedImageError, OSError, ValueError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ImportFailure("Cover is not a valid JPEG, PNG, or WebP image.") from error
    return Cover(image_bytes, mime_type, hashlib.sha256(image_bytes).digest(), url)


def save_manga(connection, manga, cover):
    """Commit metadata, aliases, image and version together, once per manga."""
    with connection.transaction():
        # ON CONFLICT UPDATE locks the manga row until this transaction finishes.
        # Keep the existing cover counter and any metadata the source didn't supply.
        row = connection.execute("""
            INSERT INTO mangas (id, title, genres, tags, authors, popularity)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title,
                popularity = COALESCE(EXCLUDED.popularity, mangas.popularity),
                genres = COALESCE(EXCLUDED.genres, mangas.genres),
                tags = COALESCE(EXCLUDED.tags, mangas.tags),
                authors = COALESCE(EXCLUDED.authors, mangas.authors)
            RETURNING cover_version
        """, (manga.id, manga.title,
              Jsonb(manga.genres) if manga.genres is not None else None,
              Jsonb(manga.tags) if manga.tags is not None else None,
              Jsonb(manga.authors) if manga.authors is not None else None,
              manga.popularity)).fetchone()
        version = row[0]
        connection.execute("DELETE FROM manga_titles WHERE manga_id = %s AND kind <> 'local'", (manga.id,))
        if manga.aliases:
            with connection.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO manga_titles (manga_id, kind, title) VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, [(manga.id, kind, title) for kind, title in manga.aliases])
        status = "not supplied (existing cover kept)"
        if cover is not None:
            previous = connection.execute(
                "SELECT sha256 FROM manga_covers WHERE manga_id = %s", (manga.id,)).fetchone()
            if previous is not None and bytes(previous[0]) == cover.sha256:
                status = "unchanged"
            else:
                connection.execute("""
                    INSERT INTO manga_covers (manga_id, image_bytes, mime_type, sha256, source_url)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (manga_id) DO UPDATE SET
                        image_bytes = EXCLUDED.image_bytes, mime_type = EXCLUDED.mime_type,
                        sha256 = EXCLUDED.sha256, source_url = EXCLUDED.source_url,
                        downloaded_at = CURRENT_TIMESTAMP
                """, (manga.id, cover.image_bytes, cover.mime_type, cover.sha256, cover.source_url))
                version = connection.execute("""
                    UPDATE mangas SET cover_version = cover_version + 1 WHERE id = %s
                    RETURNING cover_version
                """, (manga.id,)).fetchone()[0]
                status = "added" if previous is None else "replaced"
        return version, status


def positive_id(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a positive AniList manga ID.") from error
    if not 0 < number <= 2_147_483_647:
        raise argparse.ArgumentTypeError("ID must be between 1 and 2147483647.")
    return number


def import_one(connection, client, manga_id, raw_media=None):
    try:
        manga = client.fetch(manga_id) if raw_media is None else client.from_media(raw_media)
        cover = download_cover(manga.cover_url) if manga.cover_url else None
        version, status = save_manga(connection, manga, cover)
        print(f"OK {manga_id}: {manga.title} | cover {status} | version {version}", flush=True)
        return True
    except (ImportFailure, psycopg.Error) as error:
        if isinstance(error, (psycopg.OperationalError, psycopg.InterfaceError, psycopg.ProgrammingError)):
            raise
        message = error.diag.message_primary if isinstance(error, psycopg.Error) else str(error)
        print(f"FAILED {manga_id}: {message}", file=sys.stderr, flush=True)
        return False


def write_checkpoint(path, state):
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def import_catalog(connection, client, checkpoint, resume, database):
    # Session lock prevents two catalog jobs from writing the same progress file.
    if not connection.execute("SELECT pg_try_advisory_lock(148129017, 1)").fetchone()[0]:
        raise ImportFailure("A full catalog importer is already running for this database.")
    state = {"version": 1, "source": "AniList format MANGA", "database": database,
             "after_id": 0, "imported": 0, "failed_ids": [], "complete": False}
    if resume and checkpoint.exists():
        try:
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            valid = (isinstance(saved, dict) and saved.get("version") == 1
                     and saved.get("source") == state["source"]
                     and saved.get("database") == database
                     and type(saved.get("after_id")) is int and saved["after_id"] >= 0
                     and type(saved.get("imported")) is int and saved["imported"] >= 0
                     and isinstance(saved.get("failed_ids"), list)
                     and all(type(item) is int and item > 0 for item in saved["failed_ids"])
                     and isinstance(saved.get("complete"), bool))
        except (OSError, ValueError):
            valid = False
        if not valid:
            raise ImportFailure("Checkpoint is invalid or belongs to another database; choose another --checkpoint file.")
        state = saved
    print(f"Full catalog: after ID {state['after_id']}, {state['imported']} imported, "
          f"{len(state['failed_ids'])} pending retries. Checkpoint: {checkpoint}", flush=True)
    write_checkpoint(checkpoint, state)
    try:
        # Retry previously failed items even if the main catalog traversal completed.
        for manga_id in list(state["failed_ids"]):
            if import_one(connection, client, manga_id):
                state["failed_ids"].remove(manga_id)
                state["imported"] += 1
            write_checkpoint(checkpoint, state)
        while not state["complete"]:
            page = client.catalog_page(state["after_id"])
            if not page:
                state["complete"] = True
                break
            for index, raw_media in enumerate(page, 1):
                manga_id = raw_media["id"]
                if import_one(connection, client, manga_id, raw_media):
                    state["imported"] += 1
                elif manga_id not in state["failed_ids"]:
                    state["failed_ids"].append(manga_id)
                state["after_id"] = manga_id
                if index % 25 == 0:
                    write_checkpoint(checkpoint, state)
            write_checkpoint(checkpoint, state)
            print(f"PROGRESS: {state['imported']} imported, {len(state['failed_ids'])} pending, "
                  f"last ID {state['after_id']}.", flush=True)
    finally:
        write_checkpoint(checkpoint, state)
    print(f"Catalog traversal finished: {state['imported']} imported, "
          f"{len(state['failed_ids'])} failed. Use --all --resume to retry failures.", flush=True)
    return 1 if state["failed_ids"] else 0


def connect_database(args):
    """Connect using PGPASSWORD, a saved pgpass entry or a private prompt."""
    settings = dict(host=args.host, port=args.port, dbname=args.database, user=args.user,
                    connect_timeout=10, autocommit=True)
    password = os.environ.pop("PGPASSWORD", None)
    try:
        if password is None:
            # An empty password lets libpq use a saved pgpass.conf entry; prompt only without one.
            try:
                connection = psycopg.connect(password="", **settings)
            except psycopg.OperationalError:
                connection = psycopg.connect(
                    password=getpass(f"PostgreSQL password for {args.user}: "), **settings)
        else:
            connection = psycopg.connect(password=password, **settings)
        ensure_popularity_column(connection)
        return connection
    except psycopg.Error:
        print("Could not connect to PostgreSQL. Check the host, port, database, user and password.",
              file=sys.stderr)
        return None


def ensure_popularity_column(connection):
    """Add mangas.popularity to catalogs created before it existed."""
    exists = connection.execute(
        "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() "
        "AND table_name = 'mangas' AND column_name = 'popularity'").fetchone()
    if exists is None:
        connection.execute("ALTER TABLE mangas ADD COLUMN IF NOT EXISTS popularity INTEGER "
                           "CHECK (popularity >= 0)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", type=positive_id, help="Selected AniList manga IDs")
    parser.add_argument("--all", action="store_true", help="Import all manga series (excluding one-shots and novels)")
    parser.add_argument("--resume", action="store_true", help="Resume the saved full-catalog job and retry failures")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parents[1] / ".data" / "anilist-import.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5432)
    parser.add_argument("--database", default="manga_catalog")
    parser.add_argument("--user", default="postgres")
    args = parser.parse_args(argv)
    if bool(args.ids) == args.all:
        parser.error("Specify manga IDs or --all, but not both.")
    if args.resume and not args.all:
        parser.error("--resume requires --all.")
    connection = connect_database(args)
    if connection is None:
        return 1
    client = AniListClient()
    with connection:
        try:
            if args.all:
                database = {"host": args.host, "port": args.port, "name": args.database, "user": args.user}
                return import_catalog(connection, client, args.checkpoint, args.resume, database)
            succeeded = failed = 0
            for manga_id in dict.fromkeys(args.ids):
                if import_one(connection, client, manga_id):
                    succeeded += 1
                else:
                    failed += 1
        except (ImportFailure, psycopg.Error, OSError) as error:
            message = error.diag.message_primary if isinstance(error, psycopg.Error) else str(error)
            print(f"Import stopped: {message}", file=sys.stderr, flush=True)
            return 1
    print(f"Finished: {succeeded} imported, {failed} failed.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Import cancelled.")
