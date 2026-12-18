"""Fetch exactly AniList's top 100 manga; no database or cover refresh."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from popularity import POPULARITY_FILE, fetch_top_100, save_snapshot
from import_anilist import AniListClient, ImportFailure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=POPULARITY_FILE, help="Server popularity snapshot path")
    args = parser.parse_args(argv)
    try:
        snapshot = fetch_top_100(AniListClient())
        save_snapshot(snapshot, args.output)
    except (ImportFailure, OSError, ValueError) as error:
        print(f"Popularity refresh failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved {len(snapshot['items'])} popular manga to {args.output}")
    for rank, item in enumerate(snapshot["items"][:5], 1):
        print(f"{rank}. {item['title']} (ID {item['id']}, popularity {item['popularity']:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
