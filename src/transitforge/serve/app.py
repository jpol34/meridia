"""FastAPI app for `transitforge serve`: REST snapshot/listing endpoints plus a WebSocket stream
that replays any gap since a client's last-seen cursor and then live-tails. Reads the LIVE
`evolve.db` directly (see `serve/queries.py`) -- no in-process pubsub, no snapshot-copy step.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from transitforge.serve import queries
from transitforge.serve.tailer import Tailer

_STATIC_DIR = Path(__file__).parent / "static"

# Default poll interval for the WS tailer loop. 200ms is well under perceptible staleness for a
# browser animation, and cheap against a `?mode=ro` connection with busy_timeout set (see
# serve/queries.py).
DEFAULT_POLL_INTERVAL_SECONDS = 0.2


def create_app(
    db_path: Path, poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
) -> FastAPI:
    app = FastAPI(title="transitforge serve")
    app.state.db_path = Path(db_path)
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

    return app
