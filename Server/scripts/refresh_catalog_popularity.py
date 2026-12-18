"""Update AniList popularity for manga already in the catalog; titles and covers are unchanged.

Run from Server: python scripts/refresh_catalog_popularity.py
Resume after an interruption: python scripts/refresh_catalog_popularity.py --missing
"""
import argparse
from pathlib import Path
import sys

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_anilist import AniListClient, ImportFailure, connect_database

BATCH_SIZE = 50
POPULARITY_QUERY = """
query ($ids: [Int]!) {
  Page(page: 1, perPage: 50) { media(type: MANGA, id_in: $ids) { id popularity } }
}
"""


def fetch_popularity(client, ids):
    """Return {id: popularity} for the requested IDs that AniList still lists."""
    page = client.request(POPULARITY_QUERY, {"ids": ids}).get("Page")
    if not isinstance(page, dict) or not isinstance(page.get("media"), list):
        raise ImportFailure("AniList returned an invalid popularity page.")
    values = {}
    for media in page["media"]:
        manga_id = media.get("id") if isinstance(media, dict) else None
        popularity = media.get("popularity") if isinstance(media, dict) else None
        if manga_id not in ids or type(popularity) is not int or popularity < 0:
            raise ImportFailure("AniList returned invalid popularity data.")
        values[manga_id] = popularity
    return values


def refresh_popularity(connection, client, missing_only=False, report=print):
    condition = "WHERE popularity IS NULL" if missing_only else ""
    ids = [row[0] for row in connection.execute(f"SELECT id FROM mangas {condition} ORDER BY id")]
    updated = 0
    for start in range(0, len(ids), BATCH_SIZE):
        values = fetch_popularity(client, ids[start:start + BATCH_SIZE])
        with connection.cursor() as cursor:
            cursor.executemany("UPDATE mangas SET popularity = %s WHERE id = %s",
                               [(popularity, manga_id) for manga_id, popularity in values.items()])
        updated += len(values)
        done = min(start + BATCH_SIZE, len(ids))
        if done % 1000 == 0 or done == len(ids):
            report(f"{done:,}/{len(ids):,} checked, {updated:,} updated", flush=True)
    return len(ids), updated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--missing", action="store_true", help="Only fill titles without a stored popularity")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5432)
    parser.add_argument("--database", default="manga_catalog")
    parser.add_argument("--user", default="postgres")
    args = parser.parse_args(argv)
    connection = connect_database(args)
    if connection is None:
        return 1
    with connection:
        try:
            checked, updated = refresh_popularity(connection, AniListClient(), args.missing)
        except (ImportFailure, psycopg.Error, OSError) as error:
            message = error.diag.message_primary if isinstance(error, psycopg.Error) else str(error)
            print(f"Popularity refresh stopped: {message}. Rerun with --missing to continue.",
                  file=sys.stderr, flush=True)
            return 1
    print(f"Finished: {checked:,} checked, {updated:,} updated.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Popularity refresh cancelled. Rerun with --missing to continue.")
