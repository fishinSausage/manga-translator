"""Start the catalog API using a privately entered PostgreSQL password."""

import argparse
from functools import partial
from getpass import getpass
import os
from pathlib import Path
import sys

import psycopg
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import create_app
from activity import ensure_activity_schema
from import_anilist import ensure_popularity_column


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="HTTP listen address")
    parser.add_argument("--port", type=int, default=8000, help="HTTP listen port")
    parser.add_argument("--db-host", default=os.environ.get("PGHOST", "127.0.0.1"))
    parser.add_argument("--db-port", type=int, default=os.environ.get("PGPORT", "5432"))
    parser.add_argument("--database", default=os.environ.get("PGDATABASE", "manga_catalog"))
    parser.add_argument("--user", default=os.environ.get("PGUSER", "postgres"))
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 1 <= args.db_port <= 65535:
        parser.error("HTTP and database ports must be between 1 and 65535")
    settings = dict(host=args.db_host, port=args.db_port, dbname=args.database,
                    user=args.user, connect_timeout=5, autocommit=True)
    password = os.environ.pop("PGPASSWORD", None)
    if password is None:
        # An empty password lets libpq use a saved pgpass.conf entry; prompt only without one.
        try:
            psycopg.connect(password="", **settings).close()
            password = ""
        except psycopg.OperationalError:
            password = getpass(f"PostgreSQL password for {args.user}: ")
    connect = partial(psycopg.connect, password=password, **settings)
    try:
        with connect() as connection:
            tables = connection.execute(
                "SELECT to_regclass('mangas'), to_regclass('manga_titles'), to_regclass('manga_covers')"
            ).fetchone()
            if not all(tables):
                print("Catalog tables are missing. Apply docs/manga-schema.postgresql.sql first.", file=sys.stderr)
                return 1
            ensure_popularity_column(connection)
            ensure_activity_schema(connection)
    except psycopg.Error:
        print("Could not connect to PostgreSQL. Check the database settings and password.", file=sys.stderr)
        return 1
    app = create_app(connect)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Server startup cancelled.")
