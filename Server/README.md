# Manga catalog server

Import AniList manga series and cover images into PostgreSQL, then serve them through the [catalog API](../API_CONTRACT.md). Search, cover retrieval, popularity recommendations and [LightGCN](#lightgcn-recommendations) and [BIPN](#bipn-recommendations) recommendations for app profiles are implemented.

## Setup on Windows

Open PowerShell in this `Server` folder. Python 3.10 or newer and PostgreSQL are required.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Saved PostgreSQL password (optional)

To skip typing the password, create `%APPDATA%\postgresql\pgpass.conf` containing one line:

```
127.0.0.1:5432:manga_catalog:postgres:YOUR_PASSWORD
```

The API and importer then connect without asking for the password; they prompt only when no saved entry works. Database tests and other tools also use it. The file holds the password in plain text: keep it in your own profile and never copy it into this project or commit it. Delete it to go back to typing the password.

For a new installation, create the `manga_catalog` database in pgAdmin first. Select that database and run [manga-schema.postgresql.sql](docs/manga-schema.postgresql.sql) once in its Query Tool before importing.

## Start the API

Double-click [Start_Server.bat](Start_Server.bat) or run this from `Server`:

```powershell
.\.venv\Scripts\python.exe scripts/serve_api.py
```

Enter your PostgreSQL password when prompted. The server listens on `http://127.0.0.1:8000`; interactive API documentation is at `http://127.0.0.1:8000/docs`. Press Ctrl+C in that terminal to stop the API. The importer runs separately and newly committed entries appear in search without restarting the server.

Startup also creates the [app activity tables](docs/activity-schema.postgresql.sql) if absent. The database user needs permission to create them on the first run. App `user_id` and `entry_id` values start at 1000000000001 so they never collide with training CSV IDs; the first startup after this change renumbers existing app rows once (see [the schema](docs/manga-schema.md#app-activity)). Ratings, reading status, favorites and chapter progress sync under a per-app profile, and a title the app removes from its library is deleted from it. Clients' demo libraries share one demo profile (a fixed ID and credential built into the client), flagged `app_profiles.demo`, which retraining should leave out. Training/evaluation CSVs are not imported or changed. Restart an older API process to enable [the activity routes](../API_CONTRACT.md#4-app-profile-and-activity).

- `GET /v1/mangas?search=one%20piece&limit=10` returns matching titles, cover URLs and versions.
- `GET /v1/mangas/30013/cover` returns the stored image bytes with `Cache-Control: no-cache`.
- `GET /v1/mangas/recommendations?limit=100` returns up to 100 catalog titles: LightGCN picks for an app profile with liked titles (`"basis": "lightgcn"`), otherwise AniList popularity order (`"basis": "popularity"`). With `&model=bipn`, BIPN picks for a profile with any listed title (`"basis": "bipn"`).

Search checks display and alternate titles using case-insensitive literal substrings. Results are ranked by each manga's best-matching display or alternate title: exact match, then a title or word starting with the text, then a match anywhere. Within each group, higher AniList popularity comes first; titles without a stored popularity follow, ordered by display title and ID. Missing covers use the placeholder fields defined in the contract. The API reads the local database; requests do not call AniList.

### Reaching the API from another network (Tailscale)

A client on another network, such as a laptop, reaches this API through [Tailscale](https://tailscale.com) without opening router ports. The API keeps listening on `127.0.0.1`; Tailscale forwards a private HTTPS address to it that only devices signed in to your tailnet can open.

1. Install Tailscale on this PC and on the laptop and sign both in to the same account.
2. In the Tailscale admin console, under DNS, keep MagicDNS on and enable HTTPS certificates.
3. On this PC, with the API running, run once (`--bg` keeps it on after restarts):

   ```powershell
   tailscale serve --bg 8000
   ```

   It prints the address, such as `https://my-pc.tail1234.ts.net`. `tailscale serve status` shows it again; `tailscale serve reset` turns it off.
4. On the laptop, double-click **Start_Client.bat** in the copied `Client` folder and enter that address (see the client README).

This PC must be on with the API running while the laptop uses it. Library sync authenticates each app profile with its own token; catalog search, covers and popularity are readable by anyone who can reach the address, so keep it on the tailnet rather than `tailscale funnel`, which would make it public.

`--host` and `--port` change the HTTP listen address. `--db-host`, `--db-port`, `--database` and `--user` change the PostgreSQL connection. The database defaults match the importer. Existing `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` and `PGPASSWORD` variables are also supported. Passwords remain in process memory and are not written to files or logs.

## LightGCN recommendations

`Collaborative Filtering/LightGCN/` holds the λ=1e-3, 3-layer LightGCN run from
`fishinSausage/BIPN-AniList` (`LightGCN/results/runs`, commit `d32d42aed460`):

- `lambda0.001_layers3.pth` and `.json`: the trained run (best epoch 310; test recall@20 0.3282, NDCG@20 0.1996).
- `lightgcn.py`, `preprocess.py`: the code that trained it, for reference.
- `item_final.f32`, `item_embedding.f32`, `item_final.json`: the final and layer-0 title embeddings and their AniList IDs, which the API reads. The API needs no torch or numpy.

After replacing the run, export it again with a Python that has torch, such as the client's:

```powershell
..\Client\runtime\python.exe scripts/export_lightgcn.py --user <AniList user ID>
```

`--user` also writes `trained_user.json`: the top 300 titles of that trained AniList user's own ranking (their final user embedding against every title's). Demo profiles get this ranking instead of a fold-in, without the titles they have listed. For that user, the top 20 without their training titles is the same list as the model's evaluation.

Restart the API afterwards; it reads the export once. Without the export, every request gets popularity.

An app profile gets LightGCN picks once it has a liked title (`scaled_like = 1`). Likes follow the training split's rules, so a profile needs at least 10 rated titles with more than one distinct score, and a like is a title in the profile's top 30% of ratings with a score of at least 50. App profiles are not in the training graph, so the API builds a profile from its liked titles: the normalized mean of their final embeddings plus the normalized mean of their layer-0 embeddings, weighted 0.5 each. The weight was chosen on 3,000 validation users. On 3,000 test users the profile scored recall@20 0.2979 and NDCG@20 0.1827, against 0.3217 and 0.1974 for the same users' trained embeddings. Final embeddings alone scored 0.2676 and 0.1656. Titles the profile has listed are never recommended.

## BIPN recommendations

`Collaborative Filtering/BIPN/` holds the BIPN run with the top 3 behaviors from
`fishinSausage/BIPN-AniList` (commit `75eef8179c92`):

- `all9_top3_full_b0.3_l2_0.001.pth` and `_result.json`: the trained run (best epoch 6; test recall@20 0.3669, NDCG@20 0.2223). Its behaviors are the 9 base behaviors (6 statuses plus like, neutral and dislike) and high progress (cut-off 0.1), engaged span (17 days) and silent drop (180 days).
- `model.py`, `lightGCN.py`, `data_process.py`: the code that trained it and the rules that turn AniList rows into behaviors, for reference.
- `bipn.json`, `item_scoring.f32`, `item_layer0.f32`, `item_global_layer1.f32`, `item_like_layer1.f32`, `gate.f32`: the title tensors, degrees and gate weights the API reads. The API needs no torch or numpy; loading takes about a second and a ranking about 150 ms.

The export rebuilds the run's two graphs from the training split, so it needs its `train.csv` (read only). Run it with a Python that has torch, numpy and scipy, such as the client's:

```powershell
..\Client\runtime\python.exe scripts/export_bipn.py --train <split folder>\train.csv --user <AniList user ID>
```

`--user` also writes `trained_user.json` with that trained user's top 300 titles, scored as the model scores its training users; demo profiles get it as for LightGCN.

Restart the API afterwards. Without the export, `model=bipn` gets popularity.

An app profile gets BIPN picks once it has listed a title in the model; ratings are not required. Its rows become behaviors with the training conversion's rules: the status, `like` for `scaled_like = 1`, otherwise `dislike` for an available score up to 40 and `neutral` above, plus the derived behaviors from chapter progress and the started and updated dates. App profiles are not in the training graph, so the API folds the profile in: its layer-0 vector is zero, and its global and like vectors are propagated from its titles with the trained title vectors, normalized by the titles' training degrees plus the profile's own edge. Titles are then scored as the model scores its users: the gated like messages weighted 1 − 1/likes, plus the general vectors weighted 1/likes; without likes only the general part counts. In the cold-start experiment (all 22,978 test users, ranked lists with their training and validation titles removed), folding in 1, 2, 5 and 10 of a user's titles scored NDCG@20 0.1624, 0.1764, 0.1935 and 0.2051, against 0.1365 for the AniList popularity shelf. Titles the profile has listed are never recommended.

## Import

For the default **인기순** Recommendations shelf, fetch only AniList's top 100:

```powershell
.\.venv\Scripts\python.exe scripts/refresh_popular.py
```

This needs no database password. It makes two popularity-sorted requests of 50
manga each and atomically saves `.data/popular-manga.json`. It does not update
catalog rows, download covers again or run the full importer. The API matches
those IDs to existing titled catalog records and uses their stored covers;
unimported IDs are skipped. Run this command again to update the ranking.
Existing API processes see snapshot refreshes immediately after this endpoint
has been installed. Restart an older API process once to load the new endpoint.

To fill or update search popularity for manga already in the catalog without a full import:

```powershell
.\.venv\Scripts\python.exe -u scripts/refresh_catalog_popularity.py
```

It requests 50 catalog IDs at a time at the importer's pace and changes only `mangas.popularity`. If it stops, rerun it with `--missing` to fill only titles still without a value. New imports also store popularity. The API and importer add the column to older catalogs on startup.

Import the full catalog or resume an interrupted run:

```powershell
.\.venv\Scripts\python.exe -u scripts/import_anilist.py --all --resume
```

To import selected AniList IDs instead:

```powershell
.\.venv\Scripts\python.exe scripts/import_anilist.py 30013 30001
```

The importer accepts AniList's `MANGA` format only, excluding one-shots and novels. The [schema](docs/manga-schema.md) stores titles, genres, tags, authors and cover bytes; it does not store a `format` column. CF training continues to read the existing CSV.

The default connection is `127.0.0.1:5432`, database `manga_catalog`, user `postgres`. Use `--host`, `--port`, `--database` and `--user` to change it. Enter the PostgreSQL password at the private prompt, or supply an existing `PGPASSWORD` environment variable for a noninteractive run. The script does not save or print passwords. Public AniList data needs no API key. [AniList authentication](https://docs.anilist.co/guide/auth/)

## Progress and retries

The importer prints an `OK` or `FAILED` line for each ID. Each manga is committed separately, so a failed import rolls back only that manga. Missing genre, tag or author values preserve the stored values; an empty array clears them. Local title aliases are preserved. Unchanged covers keep their cache version; changed covers receive a newer version.

Full imports save progress to `.data/anilist-import.json` every 25 entries and at page boundaries. `--resume` continues from that checkpoint and retries failed IDs, or starts from the beginning if no checkpoint exists. An abrupt stop can replay up to 25 entries safely. A database lock allows only one full import at a time.

The checkpoint is tied to the database settings and catalog filter. A mismatch stops the run; use another `--checkpoint PATH` or omit `--resume` to refresh the catalog from the beginning.

A run with failed IDs returns a nonzero exit status; repeat `--all --resume` to retry them.

API requests are spaced 2.1 seconds apart. Temporary network/server failures have bounded retries, and HTTP 429 responses follow the server's retry headers. Full imports can take hours. [AniList rate limits](https://docs.anilist.co/guide/rate-limiting)

AniList's [terms](https://docs.anilist.co/guide/terms-of-use) prohibit mass collection and mention leniency for purely educational projects. This catalog is for the school project.

## Verify the data

Run this query in `manga_catalog`:

```sql
SELECT m.id, m.title, m.cover_version,
       c.mime_type, octet_length(c.image_bytes) AS cover_bytes
FROM mangas AS m
LEFT JOIN manga_covers AS c ON c.manga_id = m.id
ORDER BY m.id
LIMIT 20;
```

A stored cover has positive `cover_bytes` and a positive version. A new manga without an available cover has no cover row and version 0.

## Tests

From `Server`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

HTTP tests use fixtures. Database tests run only when `TEST_DATABASE_URL` points to a disposable PostgreSQL database; they create and remove their own unique schema. They do not select `manga_catalog` automatically.

The API-to-native-Client popularity flow also has a fixture check. From the
project root, run:

```powershell
.\Server\.venv\Scripts\python.exe -m unittest discover -s tests/integration -p test_popularity_flow.py -v
```

For an existing test database, set its connection string before running the same test command:

```powershell
$env:TEST_DATABASE_URL = 'host=127.0.0.1 port=5432 dbname=manga_catalog_test user=postgres'
```

Database tests require authentication to be configured already, such as an existing `PGPASSWORD`; they do not prompt for a password.
