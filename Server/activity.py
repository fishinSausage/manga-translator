"""Authenticated per-installation activity; never modifies a training CSV."""
from datetime import date
import hashlib
from pathlib import Path
import re
import time
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Header, Query, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


SCHEMA = Path(__file__).parent / 'docs/activity-schema.postgresql.sql'
NATURAL = Annotated[int, Field(strict=True, ge=0, le=2_147_483_647)]
REVISION_MAX = 9_223_372_036_854_775_807


# Training labels for one profile, using the training CSV split's rules
# (AniList_split_scaled_like_20261128/README.txt): rating_percentile is
# 100 x mid-rank / (ratings + 1) among the profile's own ratings, left null
# below 10 ratings or with a single distinct score. scaled_like needs a
# percentile >= 70 and eval_like >= 80, both with score_100 >= 50; otherwise 0.
# One rating moves every other percentile, so all of the profile's rows are
# recalculated and only changed rows are written.
LABELS = '''
WITH rated AS (
    SELECT media_id,
           rank() OVER (ORDER BY score_100) - 1 AS below,
           count(*) OVER (PARTITION BY score_100) AS equal,
           count(*) OVER () AS total,
           min(score_100) OVER () < max(score_100) OVER () AS varied
    FROM user_manga_activity WHERE user_id = %(user_id)s AND score_available = 1
), labels AS (
    SELECT a.media_id, p.percentile,
           CASE WHEN p.percentile >= 70 AND a.score_100 >= 50 THEN 1 ELSE 0 END AS scaled_like,
           CASE WHEN p.percentile >= 80 AND a.score_100 >= 50 THEN 1 ELSE 0 END AS eval_like
    FROM user_manga_activity AS a
    LEFT JOIN (SELECT media_id,
                      round(100 * (below + (equal + 1) / 2.0) / (total + 1), 4)::double precision AS percentile
               FROM rated WHERE total >= 10 AND varied) AS p USING (media_id)
    WHERE a.user_id = %(user_id)s
)
UPDATE user_manga_activity AS a
SET rating_percentile = labels.percentile, scaled_like = labels.scaled_like, eval_like = labels.eval_like
FROM labels
WHERE a.user_id = %(user_id)s AND a.media_id = labels.media_id
  AND (a.rating_percentile, a.scaled_like, a.eval_like)
      IS DISTINCT FROM (labels.percentile, labels.scaled_like, labels.eval_like)
'''


def refresh_labels(connection, user_id):
    connection.execute(LABELS, {'user_id': user_id})


def ensure_activity_schema(connection):
    with connection.transaction():
        connection.execute(SCHEMA.read_text(encoding='utf-8'))
        # Rows saved before labels were calculated get them once.
        for (user_id,) in connection.execute(
                'SELECT DISTINCT user_id FROM user_manga_activity WHERE scaled_like IS NULL').fetchall():
            refresh_labels(connection, user_id)


class Profile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    app_id: UUID
    # A client's demo library; its rows are left out when the model is retrained.
    demo: bool = Field(default=False, strict=True)


class PageProgress(BaseModel):
    model_config = ConfigDict(extra='forbid')
    page_index: NATURAL
    pages_total: Annotated[int, Field(strict=True, ge=1, le=100000)]
    viewed_pages: list[NATURAL] = Field(max_length=100000)


class Activity(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: Annotated[int, Field(strict=True, ge=1, le=REVISION_MAX)]
    score_100: Annotated[int, Field(strict=True, ge=0, le=100)] | None = None
    status: Literal['CURRENT','PLANNING','COMPLETED','PAUSED','DROPPED','REPEATING'] | None = None
    favorite: Annotated[int, Field(strict=True, ge=0, le=1)] = 0
    page_progress: dict[str, PageProgress] = Field(default_factory=dict, max_length=10000)
    repeat: Annotated[int, Field(strict=True, ge=0, le=100000)] = 0
    progress: NATURAL | None = None
    started_year: int | None = Field(default=None, strict=True)
    started_month: int | None = Field(default=None, strict=True)
    started_day: int | None = Field(default=None, strict=True)
    completed_year: int | None = Field(default=None, strict=True)
    completed_month: int | None = Field(default=None, strict=True)
    completed_day: int | None = Field(default=None, strict=True)

    @model_validator(mode='after')
    def whole_dates(self):
        # Each date is either fully absent or a real calendar date.
        for prefix in ('started', 'completed'):
            parts = [getattr(self, f'{prefix}_{part}') for part in ('year', 'month', 'day')]
            if any(part is not None for part in parts):
                if None in parts:
                    raise ValueError(f'{prefix} date must include year, month and day')
                date(*parts)
        return self


def credential_hash(authorization):
    """SHA-256 of a well-formed Bearer credential, else None."""
    if not authorization or not re.fullmatch(r'Bearer [A-Za-z0-9_-]{43}', authorization):
        return None
    return hashlib.sha256(authorization[7:].encode('ascii')).digest()


def profile_user(connection, token_hash):
    """(user_id, demo) of the profile with this credential, or None."""
    return connection.execute('SELECT user_id, demo FROM app_profiles WHERE token_hash = %s', (token_hash,)).fetchone()


def router(error):
    routes = APIRouter()

    def digest(authorization):
        token_hash = credential_hash(authorization)
        if token_hash is None:
            raise error(401, 'unauthorized', 'An app profile credential is required')
        return token_hash

    def user(connection, authorization):
        row = profile_user(connection, digest(authorization))
        if row is None:
            raise error(401, 'unauthorized', 'App profile credential is not recognized')
        return row[0]

    @routes.post('/v1/profiles')
    def register(body: Profile, request: Request, authorization: str | None = Header(default=None)):
        token_hash = digest(authorization)
        with request.app.state.connect() as connection, connection.transaction():
            connection.execute('INSERT INTO app_profiles (app_id, token_hash, demo) VALUES (%s, %s, %s) '
                               'ON CONFLICT (app_id) DO NOTHING', (body.app_id, token_hash, body.demo))
            row = connection.execute('SELECT user_id FROM app_profiles WHERE app_id = %s AND token_hash = %s',
                                     (body.app_id, token_hash)).fetchone()
            if row is None:
                raise error(409, 'profile_conflict', 'That app profile has a different credential')
        return dict(user_id=row[0], app_id=str(body.app_id))

    @routes.get('/v1/activity')
    def activity_list(request: Request, authorization: str | None = Header(default=None)):
        # Validate credentials before obtaining a database connection.
        digest(authorization)
        with request.app.state.connect() as connection:
            owner = user(connection, authorization)
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute('SELECT * FROM user_manga_activity WHERE user_id = %s ORDER BY media_id', (owner,))
                return dict(items=cursor.fetchall())

    def check_media_id(media_id, request):
        if not 0 < media_id <= 2_147_483_647 or not request.path_params['media_id'].isascii() or not request.path_params['media_id'].isdecimal():
            raise error(400, 'invalid_request', 'media_id must be a positive integer')

    @routes.put('/v1/activity/{media_id}')
    def save_activity(media_id: int, body: Activity, request: Request,
                      authorization: str | None = Header(default=None)):
        digest(authorization)
        check_media_id(media_id, request)
        for batch, page in body.page_progress.items():
            if not re.fullmatch('[0-9a-f]{32}', batch) or page.page_index >= page.pages_total or any(p >= page.pages_total for p in page.viewed_pages):
                raise error(400, 'invalid_request', 'Invalid batch reading position')
        now = int(time.time())
        with request.app.state.connect() as connection, connection.transaction():
            owner = user(connection, authorization)
            # One write per profile at a time, so its labels always see all its ratings.
            connection.execute('SELECT 1 FROM app_profiles WHERE user_id = %s FOR UPDATE', (owner,))
            # No client-supplied metadata, volume counts, timestamps or training labels; chapter progress is the client's.
            metadata = connection.execute('SELECT title, genres, tags, authors FROM mangas WHERE id = %s AND title IS NOT NULL',
                                          (media_id,)).fetchone()
            if metadata is None:
                raise error(404, 'manga_not_found', 'Manga is not in the catalog')
            pages = {key: value.model_dump() for key, value in body.page_progress.items()}
            connection.execute('''
                INSERT INTO user_manga_activity
                    (user_id,media_id,status,score_100,score_available,favorite,updated_at,created_at,
                     media_title,genres_json,tags_json,authors_json,page_progress,revision,repeat,progress,
                     started_year,started_month,started_day,completed_year,completed_month,completed_day)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (user_id,media_id) DO UPDATE SET
                    status=EXCLUDED.status, score_100=EXCLUDED.score_100,
                    score_available=EXCLUDED.score_available, favorite=EXCLUDED.favorite,
                    updated_at=EXCLUDED.updated_at, collected_at=CURRENT_TIMESTAMP,
                    media_title=EXCLUDED.media_title, genres_json=EXCLUDED.genres_json,
                    tags_json=EXCLUDED.tags_json, authors_json=EXCLUDED.authors_json,
                    page_progress=EXCLUDED.page_progress, revision=EXCLUDED.revision,
                    repeat=EXCLUDED.repeat, progress=EXCLUDED.progress, started_year=EXCLUDED.started_year,
                    started_month=EXCLUDED.started_month, started_day=EXCLUDED.started_day,
                    completed_year=EXCLUDED.completed_year, completed_month=EXCLUDED.completed_month,
                    completed_day=EXCLUDED.completed_day
                WHERE user_manga_activity.revision < EXCLUDED.revision
                ''', (owner,media_id,body.status,body.score_100,int(body.score_100 is not None),body.favorite,
                      now,now,metadata[0],*[Jsonb(value) if value is not None else None for value in metadata[1:]],
                      Jsonb(pages),body.revision,body.repeat,body.progress,
                      body.started_year,body.started_month,body.started_day,
                      body.completed_year,body.completed_month,body.completed_day))
            refresh_labels(connection, owner)
            row = connection.execute('SELECT revision FROM user_manga_activity WHERE user_id=%s AND media_id=%s',
                                     (owner,media_id)).fetchone()
        return dict(media_id=media_id, revision=row[0])

    @routes.delete('/v1/activity/{media_id}')
    def delete_activity(media_id: int, request: Request,
                        revision: Annotated[int, Query(ge=1, le=REVISION_MAX)],
                        authorization: str | None = Header(default=None)):
        """Remove a title the app took out of its library, unless a newer save already replaced it."""
        digest(authorization)
        check_media_id(media_id, request)
        with request.app.state.connect() as connection, connection.transaction():
            owner = user(connection, authorization)
            connection.execute('SELECT 1 FROM app_profiles WHERE user_id = %s FOR UPDATE', (owner,))
            deleted = connection.execute('DELETE FROM user_manga_activity WHERE user_id=%s AND media_id=%s '
                                         'AND revision < %s RETURNING media_id', (owner, media_id, revision)).fetchone()
            if deleted is not None:
                refresh_labels(connection, owner)  # the other ratings' percentiles change
            row = connection.execute('SELECT revision FROM user_manga_activity WHERE user_id=%s AND media_id=%s',
                                     (owner, media_id)).fetchone()
        # A kept row is newer than the delete; its revision tells the client to reload it.
        return dict(media_id=media_id, revision=row[0] if row is not None else revision)

    return routes
