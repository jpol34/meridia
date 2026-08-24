from __future__ import annotations

import os
import time as _time
from pathlib import Path

import httpx

from transitforge.render.errors import MissingShimrynURLError, ShimrynRenderError


class ShimrynClient:
    """Sync HTTP client for the Shimryn render service. Reads SHIMRYN_BASE_URL from the
    environment and raises immediately (not at first .render_scene() call) if it's unset,
    mirroring AnthropicProvider's fail-fast-at-construction pattern."""

    def __init__(self, base_url: str | None = None) -> None:
        resolved = base_url or os.environ.get("SHIMRYN_BASE_URL")
        if not resolved:
            raise MissingShimrynURLError(
                "SHIMRYN_BASE_URL is not set. `--render-3d` requires a running Shimryn "
                "service and this environment variable pointing at it."
            )
        self.base_url = resolved.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=30.0)

    def render_scene(
        self,
        scene: dict,
        *,
        out_path: Path,
        poll_interval: float = 1.0,
        timeout: float = 120.0,
        post_timeout: float = 120.0,
    ) -> Path:
        # The client's default 30s timeout (set in __init__) is fine for the small
        # status-poll/download requests below, but a scene with a large per-frame
        # point cloud (ParticleSystemPrimitive.position_frames -- e.g. an organic-style
        # render) can be several MB of JSON, and 30s isn't enough headroom for the
        # upload + server-side Pydantic parse. Override per-request rather than raising
        # the client's default, so polling/download keep their tighter timeout.
        response = self._client.post("/v1/scenes", json=scene, timeout=post_timeout)
        if response.status_code != 202:
            raise ShimrynRenderError(
                f"Shimryn rejected the scene (status {response.status_code}): {response.text}"
            )
        job_id = response.json()["job_id"]

        deadline = _time.monotonic() + timeout
        while True:
            status_response = self._client.get(f"/v1/jobs/{job_id}")
            status_response.raise_for_status()
            job = status_response.json()

            if job["status"] == "done":
                break
            if job["status"] == "failed":
                raise ShimrynRenderError(f"Shimryn render job {job_id} failed: {job.get('error')}")
            if _time.monotonic() > deadline:
                raise ShimrynRenderError(f"Shimryn render job {job_id} timed out after {timeout}s")
            _time.sleep(poll_interval)

        download_response = self._client.get(f"/v1/jobs/{job_id}/download")
        download_response.raise_for_status()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(download_response.content)
        return out_path

    def close(self) -> None:
        self._client.close()
