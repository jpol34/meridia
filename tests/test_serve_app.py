from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from transitforge.data.download import DownloadError
from transitforge.evolution.store import EvolutionStore
from transitforge.serve import light_curve as light_curve_module
from transitforge.serve.app import create_app


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "evolve.db"
    store = EvolutionStore(path)
    store.init_schema()
    store.insert_run("run1", "2026-08-23T00:00:00", 5, 4, "claude-sonnet-5", "smoke", 0)
    candidate_id = store.insert_candidate(1, None, "hyp1", "code1", "pending", run_id="run1")
    store.insert_evaluation_event(
        "run1", 1, candidate_id, "TIC1", "easy", 0, "stage1", "exact", 1.0, 0.5
    )
    store.close()
    return path


@pytest.fixture
def client(db_path, tmp_path):
    app = create_app(db_path, cache_dir=tmp_path / "cache")
    return TestClient(app)


def test_token_auth_blocks_and_allows(db_path, tmp_path, monkeypatch):
    monkeypatch.setenv("SERVE_API_TOKEN", "secret123")
    app = create_app(db_path, cache_dir=tmp_path / "cache")
    client = TestClient(app)

    assert client.get("/runs").status_code == 401
    assert client.get("/runs", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/runs", headers={"Authorization": "Bearer secret123"}).status_code == 200
    assert client.get("/runs?token=secret123").status_code == 200
    assert client.get("/").status_code == 401


def test_list_runs(client):
    resp = client.get("/runs")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 1
    assert body[0]["run_id"] == "run1"


def test_snapshot_known_run(client):
    resp = client.get("/runs/run1/snapshot")
    assert resp.status_code == 200
    body = resp.json()
    assert body["run"]["run_id"] == "run1"
    assert len(body["candidates"]) == 1
    assert body["candidates"][0]["state"] == "evaluating"


def test_snapshot_unknown_run_404(client):
    resp = client.get("/runs/nope/snapshot")
    assert resp.status_code == 404


def test_candidate_evaluation_events(client, db_path):
    store = EvolutionStore(db_path)
    candidate_id = store.get_recent_candidates(1)[0]["id"]
    store.close()
    resp = client.get(f"/candidates/{candidate_id}/evaluation_events")
    assert resp.status_code == 200
    events = resp.json()
    assert len(events) == 1
    assert events[0]["stage"] == "stage1"


def test_star_light_curve_returns_cleaned_arrays(client, monkeypatch):
    def _fake_get_light_curve(cache_dir, tic_id, sector=None):
        return {"tic_id": tic_id, "sector": 7, "time": [0.0, 1.0], "flux": [1.0, 0.99]}

    monkeypatch.setattr(light_curve_module, "get_light_curve", _fake_get_light_curve)

    resp = client.get("/stars/TIC1/light_curve")
    assert resp.status_code == 200
    body = resp.json()
    assert body["tic_id"] == "TIC1"
    assert body["sector"] == 7
    assert body["time"] == [0.0, 1.0]


def test_star_light_curve_maps_download_error_to_502(client, monkeypatch):
    def _fake_get_light_curve(cache_dir, tic_id, sector=None):
        raise DownloadError("MAST search failed")

    monkeypatch.setattr(light_curve_module, "get_light_curve", _fake_get_light_curve)

    resp = client.get("/stars/TIC1/light_curve")
    assert resp.status_code == 502


def test_ws_stream_replays_then_live_tails(client):
    with client.websocket_connect("/runs/run1/stream?after_state_id=0&after_eval_id=0") as ws:
        messages = []
        # First poll tick should replay the fixture's candidate insert + evaluation event.
        for _ in range(3):
            messages.append(ws.receive_json())
        types = [m["type"] for m in messages]
        assert "candidate_state" in types
        assert "evaluation_events" in types
