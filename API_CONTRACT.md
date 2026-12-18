# Shared Manga Catalog API Contract

Status: draft v0.5. Search, covers, popularity, LightGCN and BIPN recommendations and per-app activity storage are implemented.

The server imports manga titles and cover images from AniList into its own database. The client searches and requests covers through this server. AniList import/update jobs run separately from client searches.

## Shared conventions

- The catalog contains AniList entries with `format: MANGA` only. Exclude one-shots and novels during import; `format` is not stored in the database or returned by these endpoints.
- API paths start with `/v1`. Configure the server address separately in the client.
- Manga `id` is AniList's media ID, the same positive integer as `media_id` in the training CSV; there is no separate internal manga ID.
- Database tables and storage rules are defined in [the schema](Server/docs/manga-schema.md). See [Server setup](Server/README.md) for database and import commands.
- List endpoints return JSON with an `items` array. No results is `200 OK` with `{"items": []}`.
- Each item has `id` (integer), `title` (string), `cover_url` (string or null), and `cover_version` (integer).
- `cover_url` is relative to the server origin, for example `/v1/mangas/30013/cover`. Resolve it against the origin, not by appending it to a base URL already ending in `/v1`.
- `cover_version` starts at 1 and increases when a stored cover changes. A missing cover uses `cover_url: null` and `cover_version: 0`; the client shows a placeholder.
- JSON responses use `Content-Type: application/json`.
- Read-only catalog endpoints require no authentication. Activity routes below require an app profile credential and only access that profile's rows.

## 1. Search manga titles

```http
GET /v1/mangas?search=one%20piece&limit=10
```

Inputs:
- `search`: required, nonblank search text. The client URL-encodes it; `%20` represents a space.
- `limit`: optional integer from 1 to 50; default 10. The response contains at most this many items.

The server searches display and alternate titles stored in its own database using case-insensitive literal substrings, and returns matches in server-selected order. The client preserves that order.

Successful output: `200 OK`.

```json
{
  "items": [
    {
      "id": 30013,
      "title": "One Piece",
      "cover_url": "/v1/mangas/30013/cover",
      "cover_version": 1
    }
  ]
}
```

## 2. Fetch a manga cover

```http
GET /v1/mangas/30013/cover
```

Input: the manga `id` in the URL path.

Successful output: `200 OK`, the image bytes, and the matching content type such as `image/jpeg`, `image/png`, or `image/webp`. This response body is an image, not JSON.

The server serves its stored cover. An unknown manga ID or a missing cover returns `404`. A malformed/non-positive ID returns `400`.

The client caches images in memory or on disk using `(id, cover_version)` as the key. Reuse cached bytes while the version is unchanged. When it changes, download the replacement and replace the cached image. When making a replacement request, bypass any older HTTP-cached representation; the server should send `Cache-Control: no-cache` on cover responses.

## 3. Fetch recommended titles

```http
GET /v1/mangas/recommendations?limit=10&model=bipn
```

Input: optional `limit`, an integer from 1 to 100; default 10. Search retains its separate maximum of 50. Optional `model`, the recommender to use for a profile: `"lightgcn"` (default) or `"bipn"`; any other value returns `400` / `invalid_request`. Optional `Authorization: Bearer <credential>`, the app profile credential of [section 4](#4-app-profile-and-activity).

Successful output: `200 OK`, using the same `items` format as search plus `basis`: `"lightgcn"` or `"bipn"` when the requested model picked the titles, otherwise `"popularity"`. The server chooses recommendations from records already stored in its own database. The client displays them in the supplied order, labels the shelf from `basis` and uses the existing cover endpoint for images.

```json
{"items": [{"id": 30002, "title": "Berserk", "cover_url": "/v1/mangas/30002/cover", "cover_version": 1}], "basis": "lightgcn"}
```

**LightGCN (맞춤 추천)** applies when the credential belongs to a registered profile with at least one liked title in the model. The model is the trained λ=1e-3, 3-layer LightGCN run, stored in `Server/Collaborative Filtering/LightGCN/` (test recall@20 0.3282, NDCG@20 0.1996 for training users). Likes are the profile's rows with `scaled_like = 1`, which the server keeps current with the training split's rules. App profiles are not in the training graph, so the profile combines the normalized means of its liked titles' final and layer-0 embeddings, and titles are ranked by the same dot product with their final embeddings that the model uses for its users ([details](Server/README.md#lightgcn-recommendations)). Titles with any activity row for the profile are excluded, as the evaluation excluded a user's training rows. Ranked IDs are resolved against titled catalog records in order, skipping titles not imported, so the response can hold fewer than `limit` titles. A malformed credential returns `401` / `unauthorized`. An unrecognized credential, a profile without liked titles in the model, or a server without the exported model falls back to popularity; the client may send its credential before the profile is registered.

**BIPN (맞춤 추천)** applies with `model=bipn` when the credential belongs to a registered profile with at least one listed title in the model; a like is not required. The model is the trained BIPN run with the top 3 behaviors (the 9 base behaviors plus high progress, engaged span and silent drop; test recall@20 0.3669, NDCG@20 0.2223 for training users), stored in `Server/Collaborative Filtering/BIPN/`. Each activity row becomes behaviors with the training conversion's rules: its status, `like` for `scaled_like = 1`, otherwise `dislike` or `neutral` for an available score up to or above 40, and the three derived behaviors from progress and dates. The profile is folded into the trained graphs from those titles, and titles are ranked by the model's own score ([details](Server/README.md#bipn-recommendations)). Exclusions, ID resolution, `401` and the fallbacks are as for LightGCN, with a profile without listed titles in the model falling back to popularity.

**Demo profiles** (`app_profiles.demo = true`) are not folded in when the chosen model's folder has a `trained_user.json`: a demo profile with at least one listed title gets that trained user's own ranking (their learned user vector), minus the titles the demo profile has listed, resolved against the catalog as above. The basis is still `lightgcn` or `bipn`. Without that file the demo profile is folded in like any profile.

**인기순** is the fallback and the result without a credential: AniList's top 100 `format: MANGA` titles, ordered by `popularity` descending and ID ascending for ties. Popularity is AniList's number of users listing the manga. A separate bounded refresh job writes `Server/.data/popular-manga.json`; it fetches two pages of 50 titles and never scans or refreshes the whole database. API requests do not call AniList.

Resolve the ranked IDs against titled catalog records and return the existing item format and stored covers. Skip IDs not yet imported into the catalog, preserving ranking order. The response can therefore contain fewer than 100 titles. A missing snapshot returns `200 OK` with `{"items": []}`; an unreadable or invalid snapshot returns `503` / `service_unavailable`. A successful refresh atomically replaces the snapshot and becomes visible without restarting the API.

The client loads up to 20 recommendations (`limit=20`) when its library opens, in the normal and the demo library, including for users without history, and loads them again after a changed rating or a newly listed title has synced, or when the user switches the model. The normal library always asks for `bipn`; only demo mode lets the user switch between `bipn` and `lightgcn`. The client sends its credential only while its History holds at least one title (the cut-off, currently 1); with fewer it asks without one and gets popularity, even if the profile still has activity rows for titles removed from History. Activity collection below does not retrain the model or change the existing training CSV.

## 4. App profile and activity

Each installation creates a persistent UUID `app_id` and random 256-bit credential. The client protects the credential with Windows DPAPI and sends `Authorization: Bearer <credential>`; the server stores only its SHA-256 hash. These are app profiles, not AniList accounts. Server-assigned integer `user_id` and `entry_id` values belong to the app dataset, not AniList. Both start at 1000000000001, above every training CSV ID, so app rows can be combined with the CSV without collisions. Clients treat `user_id` as an opaque positive integer. Moving the complete folder on the same Windows account preserves the profile.

- `POST /v1/profiles`, JSON `{"app_id":"<UUID>"}`: register or recover the same profile using the same credential; returns `{"app_id":"<UUID>","user_id":1000000000001}`. A different credential cannot claim that ID (`409 / profile_conflict`). Optional boolean `demo` (default `false`) registers the demo profile: `{"app_id":"<UUID>","demo":true}`. Every client's demo library uses the same demo `app_id` and credential, built into the client, so all computers share one demo profile; it is not secret and only reaches demo rows. A demo profile syncs and receives recommendations like any other, and is stored with `app_profiles.demo = true` so retraining can leave its rows out. The flag is set only when the profile is first registered.
- `GET /v1/activity`: returns `{"items":[...]}` containing only this profile's rows.
- `DELETE /v1/activity/{media_id}?revision=<revision>`: remove this profile's row for a title that left the client's library. `revision` is a positive integer above every revision the client saved for that title; the row is removed only if its stored revision is lower, so a newer save is never lost. Returns `200 OK` with `{"media_id":30013,"revision":<revision>}` when the row was removed or did not exist, or with the kept row's newer revision, which tells the client to download it again. The profile's training labels are recalculated after a removal. A missing or invalid `revision` or `media_id` returns `400` / `invalid_request`.
- `PUT /v1/activity/{media_id}`: replace this profile's record for an existing catalog title. Body: positive integer `revision`, nullable integer `score_100` (0–100), nullable `status`, integer `favorite` (0 or 1), `page_progress` (object), integer `repeat` (0 or more), nullable integer `progress` (chapters read, 0 or more), and nullable integers `started_year`/`started_month`/`started_day` and `completed_year`/`completed_month`/`completed_day`. Each date is either entirely null or a valid calendar date. Returns `{"media_id":30013,"revision":123}`. Omitted optional values default to null/0/empty object; the client sends its complete record. Unknown fields are rejected.

Statuses are `CURRENT`, `PLANNING`, `COMPLETED`, `PAUSED`, `DROPPED`, `REPEATING`, or null. A rating of 0 is rated; null means not rated. UI ratings 0–10 map to `score_100` by multiplying by 10. The server derives `score_available`.

The client sets the started date to its local date the first time a title receives a status other than `PLANNING`, including the default `CURRENT` when it is added, and sets the completed date each time the status changes to `COMPLETED`. Neither date is cleared by later status changes. `repeat` is the number of rereads; choosing `REPEATING` makes it at least 1, and the details page shows it only while that status is selected.

`page_progress` maps each 32-character batch ID to `{"page_index":0,"pages_total":26,"viewed_pages":[0]}`. Indices are zero-based and within the batch. They represent opened images, not proof of reading. The client no longer writes them: it opens finished batches in the default image viewer, which reports nothing back, so it only resends positions recorded by its former reader; the field stays optional. Adding a batch sets `CURRENT` only when no status is chosen. Translating a batch's final image never completes the whole manga. `progress` is the highest chapter whose last page in a batch has a saved translation, using the client's chapter detection for Japanese manga: chapter numbers in page file or folder names (第12話, 12話, Chapter 12, c012), otherwise short chapter titles in the page text the translation read. Users can correct each batch's chapters; corrections replace detection. With no known chapter `progress` is null. Volume progress stays null.

One row per `(user_id,media_id)` uses the CSV's 30 column names plus `page_progress` and `revision`; see [activity schema](Server/docs/activity-schema.postgresql.sql). Only a newer revision replaces or removes a record, so retries cannot regress activity. The client removes a title's row, with its rating and status, when the title's last batch leaves its History; clearing a batch while keeping the title open removes nothing. A title rated or given a status from its details page without any batch keeps its row. Once per activity journal, the client also removes rows for unrated titles without a History batch, which titles removed before deletes were synced left behind. Profiles cannot select another user's ID in a body. Missing/invalid credentials return `401 / unauthorized`; absent catalog titles return `404 / manga_not_found`.

Changes are journaled locally before sending, rapid page changes are coalesced, and pending writes retry with a bounded backoff. Startup retrieves the profile's rows. Existing local ratings and bookmarks are queued once. The demo library syncs under the shared demo profile, with its own journal in the demo workspace for each server address; each journal sends the sample's statuses and exact scores once. The normal profile never receives demo activity. Payloads contain no local file paths, image data or translation API keys. The server copies available title/genres/tags/authors from its catalog. Unknown chapter/volume totals and source pagination flags remain null. After every save the server recalculates `rating_percentile`, `scaled_like` and `eval_like` for all of the profile's rows with the training split's rules (see [the schema](Server/docs/manga-schema.md#app-activity)); clients cannot send them. Training/evaluation CSVs and model training remain separate; retraining with app activity excludes profiles with `demo = true`.

The API launcher creates the two activity tables idempotently after connecting to PostgreSQL. Use loopback HTTP for this local setup; remote deployment needs HTTPS to protect bearer credentials.

## Errors

Errors from these handlers return JSON:

```json
{
  "error": {
    "code": "invalid_request",
    "message": "search must not be blank"
  }
}
```

- `400` / `invalid_request`: missing or blank search text, malformed IDs, an invalid limit, an unknown recommendation model, or an invalid profile/activity body.
- `401` / `unauthorized`: missing, malformed or unrecognized app profile credential on profile and activity routes; a malformed credential on recommendations.
- `404` / `cover_not_found`: an unknown manga ID or no stored cover; cover endpoint only.
- `404` / `manga_not_found`: the `media_id` is not a titled catalog record; `PUT /v1/activity/{media_id}` only.
- `409` / `profile_conflict`: another credential already owns that `app_id`; profile registration only.
- `500` / `internal_error`: unexpected server failure.
- `503` / `service_unavailable`: the catalog database or popularity snapshot is temporarily unavailable.

The client branches on the HTTP status and stable `error.code`; `error.message` is for display and may change. Empty search/recommendation lists are successful responses, not errors.

## Keeping implementations aligned

- Client and server agents read this file before changing catalog behavior.
- Keep routes, input names, item fields, data types, and error formats consistent across the client, server, and relevant checks.
- Client checks should cover list rendering, empty results, image placeholders, and cached cover replacement.
- Server checks should cover database-backed search, the shared item format, image bytes/content type, and documented errors.
- A shared integration check should import a fixture manga into a disposable database, retrieve it through search, retrieve its cover, and include it in a fixture recommendation list.
- Tests use local fixtures. Live AniList imports are not necessary for ordinary API tests.
- Add exact setup, migration, server-start and check commands to the applicable instructions once those commands exist.

