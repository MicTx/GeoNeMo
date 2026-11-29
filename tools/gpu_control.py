# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Services client for the private Platform admission authority."""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from geonemo.core import gpu_port
from geonemo.tools import gpu_admission

from .gpu_admission import GpuPolicyConflict


class GpuUnavailable(gpu_admission.GpuUnavailable, gpu_port.GpuUnavailable):
    """GPU work cannot be admitted: core's port error and the admission policy's error.

    ``gpu_admission.py`` also runs alone in the NeMo Platform image, so it cannot import
    core's error; this client raises one error that matches both.
    """


# A logical embedding operation can make many batches without re-admitting after
# a drain. Background jobs set this at their existing durable processing boundary.
current_gpu_operation: ContextVar[dict | None] = ContextVar("gpu_operation", default=None)


class GpuControlClient:
    def __init__(self, endpoint, *, client=None):
        self.endpoint = endpoint.rstrip("/")
        self.client = client

    def request(self, method, path="", body=None):
        try:
            with (
                httpx.Client(timeout=10) if self.client is None else _borrow(self.client) as client
            ):
                response = client.request(method, self.endpoint + "/geonemo/gpus" + path, json=body)
            if response.status_code == 409:
                raise GpuPolicyConflict("GPU policy changed; refresh before editing")
            if response.status_code != 200:
                raise GpuUnavailable(
                    "GPU processing is paused or the admission policy is unavailable"
                )
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise GpuUnavailable("GPU policy is unavailable") from exc

    def snapshot(self):
        return self.request("GET")

    def set_enabled(self, uuid, enabled, revision, actor):
        return self.request(
            "PATCH",
            "/policy",
            {
                "uuid": uuid,
                "enabled": enabled,
                "revision": revision,
                "actor": actor,
            },
        )

    @contextmanager
    def admission(self, device=None, *, metadata=None, request_id=None):
        operation = current_gpu_operation.get()
        if operation and operation.get("admission"):
            yield operation["admission"]
            return
        metadata = {**(metadata or {}), **(operation or {})}
        identifier = request_id or uuid.uuid4().hex
        payload = {"request_id": identifier, "metadata": metadata}
        if device:
            payload["uuid"] = device
        receipt = self.request("POST", "/admissions", payload)
        token = current_gpu_operation.set({"admission": receipt})
        outcome = "completed"
        try:
            yield receipt
        except BaseException:
            outcome = "failed"
            raise
        finally:
            current_gpu_operation.reset(token)
            # A failed finish remains visible as uncertain active work. Never
            # manufacture a successful drain acknowledgement during an outage.
            self.request(
                "POST",
                "/finish",
                {
                    "request_id": receipt["request_id"],
                    "outcome": receipt.get("outcome", outcome),
                },
            )


@contextmanager
def _borrow(client):
    yield client


@contextmanager
def worker_admission(*, request_id, run_id, model, tool):
    """Admit a tool worker's GPU work; ``tool`` is the family's label (decision P134)."""
    endpoint = os.environ.get("GEONEMO_GPU_ADMISSION_ENDPOINT")
    if not endpoint:
        yield None
        return
    with GpuControlClient(endpoint).admission(
        request_id=request_id,
        metadata={
            "kind": "tool",
            "tool": tool,
            "run_id": run_id,
            "model": model,
        },
    ) as receipt:
        yield receipt
