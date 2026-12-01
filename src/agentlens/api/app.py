"""FastAPI application. Every route is a GET; nothing here writes to the database."""

from __future__ import annotations

import os
import re
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from agentlens import __version__
from agentlens.api import queries, schemas
from agentlens.compare import compare_experiments
from agentlens.db import make_engine
from agentlens.errors import ExperimentNotFoundError, UsageError
from agentlens.results import CompareReport

ALLOWED_ORIGINS = ["http://localhost:5173"]
# Refusing other Host headers stops a web page from reading traces through DNS rebinding.
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]
# A plain file name in the dashboard folder. Anything else never touches the file system.
_ROOT_FILE = re.compile(r"/[A-Za-z0-9_][A-Za-z0-9_.-]*")
_API_DOCS = ("/docs", "/redoc", "/openapi.json")
_PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-cache",
}


def _session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine) as db:
        yield db


# Module level, because FastAPI cannot resolve an annotation that is local to a function.
Db = Annotated[Session, Depends(_session)]


def find_dashboard() -> Path | None:
    """Locate a built dashboard in the current folder or next to a source checkout."""
    candidates = [
        Path.cwd() / "dashboard" / "dist",
        Path(__file__).resolve().parents[3] / "dashboard" / "dist",
    ]
    return next((c for c in candidates if (c / "index.html").is_file()), None)


def create_app(
    db_path: str | os.PathLike[str] | None = None, dashboard_dir: Path | None = None
) -> FastAPI:
    """Build the application.

    Args:
        db_path: SQLite file. Defaults to ``AGENTLENS_DB``.
        dashboard_dir: Built dashboard to serve, or None for the API alone.
    """
    engine = make_engine(db_path)
    app = FastAPI(title="AgentLens", version=__version__)
    app.add_middleware(
        CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET"], allow_headers=["*"]
    )
    app.state.engine = engine

    @app.exception_handler(ExperimentNotFoundError)
    def not_found(_: Request, exc: ExperimentNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(UsageError)
    def bad_request(_: Request, exc: UsageError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/health")
    def health() -> schemas.Health:
        return schemas.Health(status="ok", version=__version__)

    @app.get("/experiments")
    def experiments(db: Db) -> list[schemas.ExperimentListItem]:
        return queries.experiments(db)

    @app.get("/experiments/{name}")
    def experiment(name: str, db: Db) -> schemas.ExperimentDetail:
        return queries.experiment_detail(db, name)

    @app.get("/experiments/{name}/cases")
    def cases(
        name: str,
        db: Db,
        status: str | None = None,
        tag: str | None = None,
        failed: bool | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> schemas.CasePage:
        return queries.cases(
            db, name, status=status, tag=tag, failed=failed, limit=limit, offset=offset
        )

    @app.get("/runs/{case_result_id}")
    def run(case_result_id: str, db: Db) -> schemas.RunDetail:
        detail = queries.run_detail(db, case_result_id)
        if detail is None:
            raise HTTPException(404, f"No run with id '{case_result_id}' was found.")
        return detail

    @app.get("/compare")
    def compare(
        baseline: str,
        candidate: str,
        tolerance: Annotated[float, Query(ge=0, le=1)] = 0.05,
    ) -> CompareReport:
        return compare_experiments(engine, baseline, candidate, tolerance=tolerance)

    if dashboard_dir is not None:
        _serve_dashboard(app, dashboard_dir.resolve())
    # Added last so that it wraps everything. Large traces shrink by about 20 times.
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    return app


def _serve_dashboard(app: FastAPI, root: Path) -> None:
    """Serve the single page app on the same paths as the API.

    A browser asking for HTML gets ``index.html``; the dashboard itself asks for JSON.
    """
    index = root / "index.html"
    if (root / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

    @app.middleware("http")
    async def pages(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        if request.method == "GET" and not path.startswith(_API_DOCS):
            if _ROOT_FILE.fullmatch(path) and (root / path[1:]).is_file():
                return FileResponse(root / path[1:], headers=_PAGE_HEADERS)
            if "text/html" in request.headers.get("accept", ""):
                return FileResponse(index, headers=_PAGE_HEADERS)
        response = await call_next(request)
        if path.startswith("/assets/"):
            # Vite puts a content hash in every file name, so these never change.
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Vary"] = "Accept"
        return response
