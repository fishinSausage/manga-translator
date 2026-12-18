"""Catalog and authenticated app activity endpoints defined in API_CONTRACT.md."""

import logging
import os
from typing import Literal

from fastapi import FastAPI, Header, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import psycopg
from popularity import POPULARITY_FILE, load_snapshot
from activity import credential_hash, profile_user, router as activity_router
from recommendations import BIPN_DIRECTORY, MODEL_DIRECTORY, load_bipn, load_embeddings, load_trained_ranking


logger = logging.getLogger(__name__)


class MangaItem(BaseModel):
    id: int
    title: str
    cover_url: str | None
    cover_version: int


class MangaList(BaseModel):
    items: list[MangaItem]


class RecommendationList(MangaList):
    basis: Literal["lightgcn", "bipn", "popularity"]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class APIError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def error_response(status, code, message):
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message}},
        headers={"Cache-Control": "no-cache"},
    )


def positive_integer(value, name, maximum=None):
    if not value.isascii() or not value.isdecimal():
        raise APIError(400, "invalid_request", f"{name} must be a positive integer")
    try:
        number = int(value.lstrip("0") or "0")
    except ValueError as error:
        raise APIError(400, "invalid_request", f"{name} is too large") from error
    if number < 1 or (maximum is not None and number > maximum):
        message = f"{name} must be between 1 and {maximum}" if maximum else f"{name} must be positive"
        raise APIError(400, "invalid_request", message)
    return number


def connect_catalog():
    """Use normal PostgreSQL environment/password-file configuration."""
    return psycopg.connect(
        host=os.environ.get("PGHOST", "127.0.0.1"),
        port=os.environ.get("PGPORT", "5432"),
        dbname=os.environ.get("PGDATABASE", "manga_catalog"),
        user=os.environ.get("PGUSER", "postgres"),
        connect_timeout=5,
        autocommit=True,
    )


def catalog_item(row):
    manga_id, title, version, has_cover = row
    return dict(id=manga_id, title=title,
                cover_url=f"/v1/mangas/{manga_id}/cover" if has_cover else None,
                cover_version=version if has_cover else 0)


TITLED = """
    SELECT m.id, m.title, m.cover_version, c.manga_id IS NOT NULL
    FROM mangas AS m
    LEFT JOIN manga_covers AS c ON c.manga_id = m.id
    WHERE m.id = ANY(%s) AND m.title IS NOT NULL
"""


RECOMMENDERS = ("lightgcn", "bipn")
# What BIPN's behaviors are worked out from; LightGCN uses media_id and scaled_like.
ACTIVITY_COLUMNS = ("media_id", "status", "score_100", "score_available", "scaled_like", "progress",
                    "updated_at", "created_at")


def titled_items(connection, ids, limit):
    """Catalog items for ids in their given order, skipping titles not imported."""
    by_id = {row[0]: row for row in connection.execute(TITLED, (ids,)).fetchall()} if ids else {}
    return [catalog_item(by_id[manga_id]) for manga_id in ids if manga_id in by_id][:limit]


def create_app(connection_factory=None, popularity_file=None, model_directory=None, bipn_directory=None):
    app = FastAPI(
        title="Manga Catalog API", version="0.3.0",
        responses={
            400: {"model": ErrorResponse, "description": "Invalid request"},
            500: {"model": ErrorResponse, "description": "Unexpected server error"},
            503: {"model": ErrorResponse, "description": "Catalog database unavailable"},
            "default": {"model": ErrorResponse, "description": "Error response"},
        },
    )
    app.state.connect = connection_factory or connect_catalog
    app.state.popularity_file = popularity_file if popularity_file is not None else POPULARITY_FILE
    app.state.model_directory = model_directory if model_directory is not None else MODEL_DIRECTORY
    app.state.bipn_directory = bipn_directory if bipn_directory is not None else BIPN_DIRECTORY

    @app.exception_handler(APIError)
    async def api_error(_request: Request, error: APIError):
        return error_response(error.status, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_parameters(_request: Request, _error: RequestValidationError):
        return error_response(400, "invalid_request", "Invalid request parameters")

    async def database_unavailable(_request: Request, _error: Exception):
        return error_response(503, "service_unavailable", "Catalog database is temporarily unavailable")

    app.add_exception_handler(psycopg.OperationalError, database_unavailable)
    app.add_exception_handler(psycopg.InterfaceError, database_unavailable)

    @app.exception_handler(Exception)
    async def unexpected_error(_request: Request, error: Exception):
        logger.error("Catalog API request failed", exc_info=(type(error), error, error.__traceback__))
        return error_response(500, "internal_error", "An unexpected server error occurred")

    @app.get("/v1/mangas", response_model=MangaList)
    def search_mangas(
        request: Request,
        search: str = Query(description="Manga title or alternate title"),
        limit: int = Query(default=10, ge=1, le=50, description="Maximum results"),
    ):
        if not search.strip():
            raise APIError(400, "invalid_request", "search must not be blank")
        # Reject decimal spellings such as 1.0 that integer coercion can accept.
        positive_integer(request.query_params.get("limit", "10"), "limit", maximum=50)
        # Treat user input as literal text rather than SQL LIKE wildcards.
        escaped = search.strip().replace("!", "!!").replace("%", "!%").replace("_", "!_")
        patterns = {
            "exact": escaped,
            "word": "% " + escaped + "%",
            "contains": "%" + escaped + "%",
            "limit": limit,
        }
        with request.app.state.connect() as connection:
            # Rank each manga by its best-matching display or alternate title:
            # exact, then a title or word starting with the text, then anywhere.
            # More popular AniList titles come first within each group.
            rows = connection.execute("""
                WITH names AS (
                    SELECT id, title AS name FROM mangas WHERE title IS NOT NULL
                    UNION ALL
                    SELECT t.manga_id, t.title FROM manga_titles AS t
                    JOIN mangas AS m ON m.id = t.manga_id AND m.title IS NOT NULL
                ), ranked AS (
                    SELECT id, MIN(CASE
                        WHEN name ILIKE %(exact)s ESCAPE '!' THEN 0
                        WHEN ' ' || regexp_replace(name, '[^[:alnum:]]', ' ', 'g')
                             ILIKE %(word)s ESCAPE '!' THEN 1
                        ELSE 2 END) AS match_rank
                    FROM names
                    WHERE name ILIKE %(contains)s ESCAPE '!'
                    GROUP BY id
                )
                SELECT m.id, m.title, m.cover_version, c.manga_id IS NOT NULL
                FROM ranked AS r
                JOIN mangas AS m ON m.id = r.id
                LEFT JOIN manga_covers AS c ON c.manga_id = m.id
                ORDER BY r.match_rank, m.popularity DESC NULLS LAST, lower(m.title), m.id
                LIMIT %(limit)s
            """, patterns).fetchall()
        return {"items": [catalog_item(row) for row in rows]}

    def trained_ranking(request, model):
        """The trained sample user's ranking from the model itself, for demo profiles; None if not exported.

        The demo then shows what the trained model recommends to that user rather than a fold-in.
        """
        directory = request.app.state.bipn_directory if model == "bipn" else request.app.state.model_directory
        try:
            return load_trained_ranking(directory)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("The %s trained user ranking could not be loaded; folding in", model)
            return None

    def personalized(request, token_hash, limit, model):
        """The chosen model's items for a known app profile it can rank, else None.

        LightGCN needs a liked title in the model; BIPN needs any listed title in the model.
        A demo profile gets the exported trained user's own ranking instead (see trained_ranking).
        """
        with request.app.state.connect() as connection:
            profile = profile_user(connection, token_hash)
            if profile is None:
                return None
            # scaled_like is kept current by activity.refresh_labels using the training rules.
            activity = [dict(zip(ACTIVITY_COLUMNS, row)) for row in connection.execute(
                "SELECT " + ", ".join(ACTIVITY_COLUMNS) + " FROM user_manga_activity WHERE user_id = %s",
                (profile[0],)).fetchall()]
            if not activity:
                return None
            if profile[1]:
                ranking = trained_ranking(request, model)
                if ranking is not None:
                    seen = {row["media_id"] for row in activity}
                    return titled_items(connection, [manga_id for manga_id in ranking if manga_id not in seen],
                                        limit) or None
            try:
                if model == "bipn":
                    ranker = load_bipn(request.app.state.bipn_directory)
                else:
                    ranker = load_embeddings(request.app.state.model_directory)
            except (OSError, ValueError, KeyError, TypeError):
                logger.exception("The %s export could not be loaded; serving popularity", model)
                return None
            if ranker is None:
                return None
            # Extra candidates cover model titles that the catalog does not hold.
            if model == "bipn":
                ranked = ranker.rank(activity, limit * 5)
            else:
                liked = [row["media_id"] for row in activity if row["scaled_like"] == 1]
                if not liked:
                    return None
                ranked = ranker.rank(liked, [row["media_id"] for row in activity], limit * 5)
            return titled_items(connection, ranked, limit) or None

    @app.get("/v1/mangas/recommendations", response_model=RecommendationList)
    def recommended_mangas(request: Request, limit: int = Query(default=10, ge=1, le=100),
                           model: str = Query(default="lightgcn"),
                           authorization: str | None = Header(default=None)):
        positive_integer(request.query_params.get("limit", "10"), "limit", maximum=100)
        if model not in RECOMMENDERS:
            raise APIError(400, "invalid_request", "model must be lightgcn or bipn")
        if authorization is not None:
            token_hash = credential_hash(authorization)
            if token_hash is None:
                raise APIError(401, "unauthorized", "An app profile credential is required")
            items = personalized(request, token_hash, limit, model)
            if items:
                return {"items": items, "basis": model}
        try:
            ranking = load_snapshot(request.app.state.popularity_file)
        except (OSError, ValueError):
            raise APIError(503, "service_unavailable", "The popularity list is temporarily unavailable")
        ids = [item["id"] for item in ranking]
        if not ids:
            return {"items": [], "basis": "popularity"}
        with request.app.state.connect() as connection:
            return {"items": titled_items(connection, ids, limit), "basis": "popularity"}

    @app.get(
        "/v1/mangas/{manga_id}/cover",
        response_class=Response,
        responses={
            200: {"content": {mime: {} for mime in ("image/jpeg", "image/png", "image/webp")}},
            404: {"model": ErrorResponse, "description": "Manga or cover not found"},
        },
    )
    def get_cover(request: Request, manga_id: int = Path(gt=0)):
        number = positive_integer(request.path_params["manga_id"], "id")
        # The schema uses INTEGER IDs; larger positive values cannot exist.
        if number > 2_147_483_647:
            raise APIError(404, "cover_not_found", "Manga cover was not found")
        with request.app.state.connect() as connection:
            row = connection.execute(
                "SELECT image_bytes, mime_type FROM manga_covers WHERE manga_id = %s", (number,)
            ).fetchone()
        if row is None:
            raise APIError(404, "cover_not_found", "Manga cover was not found")
        return Response(content=bytes(row[0]), media_type=row[1], headers={"Cache-Control": "no-cache"})

    app.include_router(activity_router(APIError))
    return app


app = create_app()
