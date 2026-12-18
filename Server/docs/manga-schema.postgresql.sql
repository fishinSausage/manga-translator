-- Catalog schema, PostgreSQL syntax. Run once in a new manga_catalog database
-- before importing; see ../README.md.
-- mangas.id is the AniList media ID, also interactions.csv media_id.
-- These three tables support the catalog. Training/evaluation ratings remain in
-- the original CSV; live app activity is in activity-schema.postgresql.sql.

CREATE TABLE mangas (
    id                  INTEGER PRIMARY KEY CHECK (id > 0),
    title               TEXT CHECK (length(btrim(title)) > 0),
    genres              JSONB CHECK (jsonb_typeof(genres) = 'array'),
    tags                JSONB CHECK (jsonb_typeof(tags) = 'array'),
    authors             JSONB CHECK (jsonb_typeof(authors) = 'array'),
    cover_version       BIGINT NOT NULL DEFAULT 0 CHECK (cover_version >= 0),
    popularity          INTEGER CHECK (popularity >= 0)
);

-- popularity is AniList's count of users listing the manga, used to order
-- search matches; NULL means not yet fetched. Older catalogs gain this column
-- when the API or importer starts.

-- title may be NULL for an ID-only training-data stub. API list handlers
-- return only records with a non-NULL title.

CREATE TABLE manga_titles (
    manga_id    INTEGER NOT NULL REFERENCES mangas(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL CHECK (kind IN
                    ('romaji', 'english', 'native', 'synonym', 'local')),
    title       TEXT NOT NULL CHECK (length(btrim(title)) > 0),
    PRIMARY KEY (manga_id, kind, title)
);

-- The composite key deduplicates each source/kind's aliases. Search uses
-- EXISTS (or DISTINCT) so several matching aliases yield one manga result.
-- The API display title is mangas.title, not a second business identifier.

CREATE TABLE manga_covers (
    manga_id        INTEGER PRIMARY KEY REFERENCES mangas(id) ON DELETE CASCADE,
    image_bytes     BYTEA NOT NULL CHECK (octet_length(image_bytes) > 0),
    mime_type       TEXT NOT NULL CHECK (mime_type IN
                        ('image/jpeg', 'image/png', 'image/webp')),
    sha256          BYTEA NOT NULL CHECK (octet_length(sha256) = 32),
    source_url      TEXT NOT NULL CHECK (length(btrim(source_url)) > 0),
    downloaded_at   TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Cover writes are an importer/server responsibility: lock the manga row,
-- compare sha256, then replace the cover and increment mangas.cover_version
-- in the same transaction when the bytes change. Metadata imports preserve
-- this counter. Keep it after removing a cover so a later cover gets a newer
-- version. API output is cover_url=NULL/cover_version=0 when no cover exists.

-- genres/tags/authors contain parsed arrays from the corresponding CSV
-- *_json fields, stored once per manga. SQL NULL means unknown metadata; []
-- means a known empty list. Never store a quoted CSV JSON string as the value.
