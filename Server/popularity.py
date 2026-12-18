"""A bounded AniList top-100 snapshot, separate from the full catalog import."""
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid


POPULARITY_FILE = Path(__file__).resolve().parent / ".data/popular-manga.json"
POPULARITY_LIMIT = 100
POPULARITY_QUERY = """
query ($page: Int!) {
  Page(page: $page, perPage: 50) {
    media(type: MANGA, format: MANGA, sort: [POPULARITY_DESC, ID]) {
      id
      popularity
      title { english romaji native }
    }
  }
}
"""


def validate_snapshot(snapshot):
    if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
        raise ValueError("Invalid popularity snapshot format.")
    items = snapshot.get("items")
    if not isinstance(items, list) or len(items) > POPULARITY_LIMIT:
        raise ValueError("The popularity snapshot may contain at most 100 manga.")
    seen = set()
    previous = None
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Invalid popularity entry.")
        manga_id, popularity = item.get("id"), item.get("popularity")
        if (type(manga_id) is not int or not 0 < manga_id <= 2_147_483_647 or manga_id in seen
                or type(popularity) is not int or popularity < 0):
            raise ValueError("Popularity entries need unique manga IDs and nonnegative counts.")
        order = (-popularity, manga_id)
        if previous is not None and order < previous:
            raise ValueError("Popularity entries must be ordered by popularity, then ID.")
        previous = order
        seen.add(manga_id)
    return items


def fetch_top_100(client):
    items = []
    for page in (1, 2):
        data = client.request(POPULARITY_QUERY, {"page": page})
        source_page = data.get("Page") if isinstance(data, dict) else None
        media = source_page.get("media") if isinstance(source_page, dict) else None
        if not isinstance(media, list) or len(media) != 50:
            raise ValueError("AniList did not return a complete 50-title page; the previous ranking is kept.")
        for source in media:
            if not isinstance(source, dict):
                raise ValueError("AniList returned an invalid popularity entry.")
            title = source.get("title")
            title = title if isinstance(title, dict) else {}
            name = next((title[key].strip() for key in ("english", "romaji", "native")
                         if isinstance(title.get(key), str) and title[key].strip()), "")
            if not name:
                raise ValueError("AniList returned a manga without a title.")
            items.append(dict(id=source.get("id"), title=name, popularity=source.get("popularity")))
    # Validate source data before sorting so malformed values cannot pass silently.
    for item in items:
        if type(item["id"]) is not int or type(item["popularity"]) is not int:
            raise ValueError("AniList returned an invalid ID or popularity count.")
    items.sort(key=lambda item: (-item["popularity"], item["id"]))
    snapshot = dict(version=1, source="AniList", fetched_at=datetime.now(timezone.utc).isoformat(), items=items)
    validate_snapshot(snapshot)
    return snapshot


def save_snapshot(snapshot, path=POPULARITY_FILE):
    validate_snapshot(snapshot)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_snapshot(path=POPULARITY_FILE):
    try:
        snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return validate_snapshot(snapshot)
