# Manga catalog schema

The [PostgreSQL SQL file](manga-schema.postgresql.sql) defines the three catalog tables. [Server setup and import commands](../README.md) explain how to populate them. Client-facing fields and routes are defined in the [API contract](../../API_CONTRACT.md).

## Identity and scope

`mangas.id = AniList Media.id = interactions.csv media_id`. Use this one ID throughout the catalog and model output. Matrix row positions belong to the trained model's own index mapping.

Import only AniList entries with `format: MANGA`; one-shots and novels are excluded. This is a source filter, not a database column.

## mangas

One row per manga:

- `id`: positive AniList media ID and primary key.
- `title`: display title, preferring English, romaji, native, then an available alias.
- `genres`: JSON array of genre names.
- `tags`: JSON array of tag objects, retaining IDs, names, ranks and source flags.
- `authors`: JSON array of author objects with IDs, names and roles. The [importer](../scripts/import_anilist.py) collects all staff pages and keeps the creator roles listed in `AUTHOR_ROLES`.
- `cover_version`: persistent image cache counter, initially 0.
- `popularity`: AniList's count of users listing the manga, used to order search matches; `NULL` until imported or refreshed.

The SQL permits null titles, but the importer requires a usable title. Search and recommendations must exclude untitled records.

Unknown metadata uses SQL `NULL`; a known empty list uses `[]`. Imports preserve existing metadata when the source value is unknown, and store parsed JSON arrays rather than quoted JSON strings. Metadata is stored once per manga, not once per user rating.

## manga_titles

Alternate search names: `manga_id`, `kind`, `title`.

`manga_id` references `mangas.id`. The composite primary key is `(manga_id, kind, title)`. Kinds are `romaji`, `english`, `native`, `synonym` and `local`. Import refreshes replace AniList aliases while preserving `local` aliases.

Search the display title and aliases, returning each manga only once.

## manga_covers

One current image per manga: `manga_id`, `image_bytes`, `mime_type`, `sha256`, `source_url`, `downloaded_at`.

`manga_id` is both the primary key and a foreign key to `mangas.id`. The importer downloads a cover and stores its actual bytes in `BYTEA`, with a verified JPEG, PNG or WebP MIME type and a 32-byte SHA-256 digest. The separate table keeps image bytes out of metadata queries.

Metadata, aliases, cover replacement and version updates share one transaction. The manga row remains locked while the importer compares hashes and writes a changed cover. Identical bytes keep their version; changed bytes increment it. Preserve the counter after a cover is removed so a later image receives a newer version. When the source supplies no cover URL, the importer keeps an existing cover.

The API generates the cover URL. Missing covers return `cover_url: null` and `cover_version: 0`, even if the internal counter has an earlier value. See the [cover contract](../../API_CONTRACT.md#2-fetch-a-manga-cover) for retrieval and client caching.

Deleting a manga cascades to its aliases and cover.

## Recommendations and training

Training/evaluation ratings remain in their CSVs. Live app activity uses separate tables below and does not rewrite that dataset. CF output IDs are resolved against titled catalog entries, preserving model order. Training and catalog imports run separately from client requests.

App profiles provide a separate identity namespace; a personalized recommender has not yet been connected to these interactions.

The default popularity ranking is a separate top-100 AniList snapshot at
`Server/.data/popular-manga.json`. It stores ranked media IDs, popularity counts,
display names for inspection and the fetch time. The API joins only these IDs to
the existing catalog and uses the database's titles and stored covers. This needs
no additional database column or table and no refresh of the full catalog.

## App activity

[activity-schema.postgresql.sql](activity-schema.postgresql.sql) adds `app_profiles` and `user_manga_activity` to this database without changing catalog records. The API launcher applies this addition idempotently on startup.

`app_profiles` maps a persistent client UUID to an integer `user_id` and credential hash. `demo` marks the demo profile, which every client's demo library shares; it is served like any profile, but retraining with app activity must leave its rows out (`WHERE NOT demo`). Startup adds the column, default `false`, to older tables. `user_manga_activity` contains the supplied CSV's 30 column names, followed by `page_progress` and `revision`, with one row per `(user_id,media_id)`. App user/entry IDs are separate from AniList identities and start at 1000000000001. The largest training CSV IDs are about 8.3 million (`user_id`) and 602 million (`entry_id`), so app rows and CSV rows can be combined without collisions. Tables created before this offset are renumbered once on API startup by adding 1000000000000 to existing IDs; clients receive the new `user_id` when they next register. Media IDs reference `mangas.id`; a catalog row with activity is protected from deletion by its foreign key.

Ratings, status, favorite, reread count (`repeat`), chapters read (`progress`, the highest chapter the app has translated), started/completed dates and, from older clients, viewed image positions come from the app. The server derives `score_available` and timestamps, and copies available title/genre/tag/author arrays from catalog metadata. Volume progress, unknown chapter/volume totals and source pagination state remain null. The server recalculates `rating_percentile`, `scaled_like` and `eval_like` for all of a profile's rows whenever it saves one, because one rating moves the others' percentiles. The rules are those of the training split (`AniList_split_scaled_like_20261128/README.txt`):

- `rating_percentile` = 100 × mid-rank of the score among the profile's own ratings / (number of ratings + 1), rounded to 4 decimals; tied scores share the average rank. It is null for unrated rows, and for every row while the profile has fewer than 10 ratings or only one distinct score.
- `scaled_like` = 1 when the percentile is at least 70 and `score_100` at least 50; `eval_like` = 1 when the percentile is at least 80 and `score_100` at least 50. Otherwise both are 0, including when the percentile is null.

The CSV computes percentiles from train rows only; app profiles have no held-out split, so all of a profile's ratings are used and `eval_like` is filled on every row. On the first 25,380 rows of `train.csv` these rules reproduce every `scaled_like` and `eval_like`; `rating_percentile` differs by 0.0001 on 172 rows from the generator's rounding. Rows saved before this calculation existed are filled once on API startup.

Credentials are hashed on the server and encrypted with Windows DPAPI on the client. Authenticated endpoints only access their profile's rows and reject client-supplied user IDs, training labels and catalog metadata. See [the activity contract](../../API_CONTRACT.md#4-app-profile-and-activity).

## References

- [AniList Media fields](https://docs.anilist.co/reference/object/media)
- [AniList formats](https://docs.anilist.co/reference/enum/mediaformat)
- [PostgreSQL JSONB](https://www.postgresql.org/docs/18/datatype-json.html)
- [PostgreSQL binary data](https://www.postgresql.org/docs/18/datatype-binary.html)
