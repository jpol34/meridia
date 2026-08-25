"""FastAPI app for `transitforge serve`: REST snapshot/listing endpoints plus a WebSocket stream
that replays any gap since a client's last-seen cursor and then live-tails. Reads the LIVE
`evolve.db` directly (see `serve/queries.py`) -- no in-process pubsub, no snapshot-copy step.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, QueryParams

from transitforge.data.download import DownloadError, NoDataFoundError
from transitforge.serve import light_curve, queries
from transitforge.serve.tailer import Tailer

_STATIC_DIR = Path(__file__).parent / "static"


class _TokenAuthMiddleware:
    """Gates every request -- HTTP and WebSocket alike -- behind a shared token. A pure ASGI
    middleware, not `BaseHTTPMiddleware`: that class only wraps `http` scopes and passes
    `websocket` scopes straight through unauthenticated, which would leave the live `/stream`
    endpoint wide open. Accepts either an `Authorization: Bearer <token>` header (for
    programmatic polling) or a `?token=...` query param (so a plain bookmarked/clicked browser
    link works, and so a browser's native WebSocket client -- which can't set custom headers --
    can authenticate too)."""

    def __init__(self, app, token: str) -> None:
        self._app = app
        self._token = token

    def _is_authorized(self, scope) -> bool:
        headers = Headers(scope=scope)
        query = QueryParams(scope.get("query_string", b""))
        auth_header = headers.get("authorization", "")
        supplied = (
            auth_header.removeprefix("Bearer ").strip()
            if auth_header.startswith("Bearer ")
            else query.get("token", "")
        )
        return supplied == self._token

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self._app(scope, receive, send)
            return

        if self._is_authorized(scope):
            await self._app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401})
        else:
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"content-type", b"text/plain")],
                }
            )
            await send({"type": "http.response.body", "body": b"unauthorized"})


# Default poll interval for the WS tailer loop. 200ms is well under perceptible staleness for a
# browser animation, and cheap against a `?mode=ro` connection with busy_timeout set (see
# serve/queries.py).
DEFAULT_POLL_INTERVAL_SECONDS = 0.2


def create_app(
    db_path: Path,
    cache_dir: Path,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
):
    app = FastAPI(title="transitforge serve")
    app.state.db_path = Path(db_path)
    app.state.cache_dir = Path(cache_dir)
    app.state.poll_interval_seconds = poll_interval_seconds

    @app.get("/runs")
    def list_runs(limit: int = 20) -> list[dict]:
        return queries.list_runs(app.state.db_path, limit=limit)

    @app.get("/runs/{run_id}/snapshot")
    def snapshot(run_id: str) -> dict:
        result = queries.get_snapshot(app.state.db_path, run_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"no run with id {run_id!r}")
        return result

    @app.get("/candidates/{candidate_id}/evaluation_events")
    def candidate_evaluation_events(candidate_id: int) -> list[dict]:
        return queries.get_evaluation_events_for_candidate(app.state.db_path, candidate_id)

    @app.get("/stars/{tic_id}/light_curve")
    async def star_light_curve(tic_id: str, sector: int | None = None) -> dict:
        """Fetches (cache-hit or cold MAST download) and returns one star's cleaned light curve
        for the particle viewer's click-to-inspect panel -- NOT streamed per event. Blocking
        (network/FITS I/O), so run off the event loop via `asyncio.to_thread`, same pattern
        already used by the WS `stream` route below for the tailer's blocking poll. Known
        limitation (accepted for this PoC): shares Python's default thread pool with every open
        WS connection's poll loop -- fine for a single viewer against a warm cache_dir, worth a
        dedicated executor if this server ever serves multiple simultaneous viewers or cold
        caches."""
        try:
            return await asyncio.to_thread(
                light_curve.get_light_curve, app.state.cache_dir, tic_id, sector
            )
        except (DownloadError, NoDataFoundError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.websocket("/runs/{run_id}/stream")
    async def stream(
        websocket: WebSocket,
        run_id: str,
        after_state_id: int = 0,
        after_eval_id: int = 0,
    ) -> None:
        await websocket.accept()
        tailer = Tailer(app.state.db_path, run_id)
        try:
            while True:
                messages, after_state_id, after_eval_id = await asyncio.to_thread(
                    tailer.poll_once, after_state_id, after_eval_id
                )
                for message in messages:
                    await websocket.send_json(message)
                await asyncio.sleep(app.state.poll_interval_seconds)
        except WebSocketDisconnect:
            pass

    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")

    token = os.environ.get("SERVE_API_TOKEN", "")
    if token:
        return _TokenAuthMiddleware(app, token)
    return app
