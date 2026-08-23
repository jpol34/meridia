from __future__ import annotations

import os

import httpx
import pytest
import respx

from transitforge.render.client import ShimrynClient
from transitforge.render.errors import MissingShimrynURLError, ShimrynRenderError


def test_missing_base_url_raises():
    old = os.environ.pop("SHIMRYN_BASE_URL", None)
    try:
        with pytest.raises(MissingShimrynURLError):
            ShimrynClient()
    finally:
        if old is not None:
            os.environ["SHIMRYN_BASE_URL"] = old


@respx.mock
def test_render_scene_happy_path(tmp_path):
    base_url = "http://shimryn.test"
    respx.post(f"{base_url}/v1/scenes").mock(
        return_value=httpx.Response(202, json={"job_id": "job-1", "status": "queued"})
    )
    respx.get(f"{base_url}/v1/jobs/job-1").mock(
        return_value=httpx.Response(200, json={"job_id": "job-1", "status": "done"})
    )
    respx.get(f"{base_url}/v1/jobs/job-1/download").mock(
        return_value=httpx.Response(200, content=b"fake-mp4-bytes")
    )

    client = ShimrynClient(base_url=base_url)
    out_path = tmp_path / "render.mp4"

    result = client.render_scene({"ir_version": "1.0"}, out_path=out_path, poll_interval=0.0)

    assert result == out_path
    assert out_path.read_bytes() == b"fake-mp4-bytes"


@respx.mock
def test_render_scene_raises_on_submit_rejection(tmp_path):
    base_url = "http://shimryn.test"
    respx.post(f"{base_url}/v1/scenes").mock(return_value=httpx.Response(422, text="invalid scene"))

    client = ShimrynClient(base_url=base_url)

    with pytest.raises(ShimrynRenderError):
        client.render_scene({"ir_version": "1.0"}, out_path=tmp_path / "render.mp4")


@respx.mock
def test_render_scene_raises_on_job_failure(tmp_path):
    base_url = "http://shimryn.test"
    respx.post(f"{base_url}/v1/scenes").mock(
        return_value=httpx.Response(202, json={"job_id": "job-1", "status": "queued"})
    )
    respx.get(f"{base_url}/v1/jobs/job-1").mock(
        return_value=httpx.Response(
            200, json={"job_id": "job-1", "status": "failed", "error": "render blew up"}
        )
    )

    client = ShimrynClient(base_url=base_url)

    with pytest.raises(ShimrynRenderError, match="render blew up"):
        client.render_scene(
            {"ir_version": "1.0"}, out_path=tmp_path / "render.mp4", poll_interval=0.0
        )


@respx.mock
def test_render_scene_raises_on_timeout(tmp_path):
    base_url = "http://shimryn.test"
    respx.post(f"{base_url}/v1/scenes").mock(
        return_value=httpx.Response(202, json={"job_id": "job-1", "status": "queued"})
    )
    respx.get(f"{base_url}/v1/jobs/job-1").mock(
        return_value=httpx.Response(200, json={"job_id": "job-1", "status": "rendering"})
    )

    client = ShimrynClient(base_url=base_url)

    with pytest.raises(ShimrynRenderError, match="timed out"):
        client.render_scene(
            {"ir_version": "1.0"},
            out_path=tmp_path / "render.mp4",
            poll_interval=0.0,
            timeout=0.0,
        )
