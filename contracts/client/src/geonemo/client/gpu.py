# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public GPU status and admission policy contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from ._base import ServiceAreaClient
from ._models import WireModel


class GpuRequest(WireModel):
    """One request that used a GPU: when it started and finished, and how it ended."""

    id: str
    uuid: str
    started_at: float
    finished_at: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    outcome: str | None = None


class GpuOwner(WireModel):
    """A job or model that holds a GPU, and whether a GPU process was observed for it."""

    id: str
    name: str
    kind: str
    job_id: str | None = None
    model: str | None = None
    gpu_process_observed: bool = False


class GpuDevice(WireModel):
    """One GPU with its admission state (``enabled``, ``draining`` or ``disabled``), sampled load,
    owners and requests.
    """

    uuid: str
    index: int | None
    model: str
    selected: bool
    enabled: bool
    present: bool
    reserved: bool
    state: Literal["enabled", "draining", "disabled"]
    memory_total_bytes: int | None
    sampled_at: float | None
    utilization_percent: float | None = None
    memory_used_bytes: float | None = None
    temperature_celsius: float | None = None
    owners: list[GpuOwner] = Field(default_factory=list)
    requests: list[GpuRequest] = Field(default_factory=list)


class GpuStatus(WireModel):
    """GPU inventory and admission policy, as returned by ``GET /v1/status/gpus``.

    ``revision`` is the policy revision to pass to ``GpuClient.set_enabled``; ``applied_revision``
    is the one the service has applied so far.
    """

    revision: int
    applied_revision: int
    observed_at: float
    can_manage: bool = False
    gpus: list[GpuDevice]
    history: list[GpuRequest] = Field(default_factory=list)
    audit: list[dict[str, Any]] = Field(default_factory=list)


class GpuPolicyUpdate(WireModel):
    """Request body that enables or disables one GPU at a given policy revision."""

    enabled: bool = Field(strict=True)
    revision: int = Field(ge=1, strict=True)


class GpuPolicyReceipt(WireModel):
    """Policy revision accepted for a change, and the revision applied so far."""

    revision: int
    applied_revision: int


class GpuClient(ServiceAreaClient):
    """Read GPU status and change GPU admission policy."""

    def status(self):
        """Fetch GPU inventory, ownership and admission policy (``GET /v1/status/gpus``).

        Returns:
            The current ``GpuStatus``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._transport.request_json(
            "GET", "/v1/status/gpus", GpuStatus, operation="GPU status"
        )

    def set_enabled(self, uuid: str, enabled: bool, *, revision: int):
        """Enable or disable a GPU for new work (``PATCH /v1/status/gpus/{uuid}``).

        Args:
            uuid: UUID of the GPU.
            enabled: ``True`` to admit new work, ``False`` to drain and disable.
            revision: Policy revision this change is based on, from ``GpuStatus.revision``.

        Returns:
            A ``GpuPolicyReceipt`` with the accepted and applied revisions.

        Raises:
            ServicesNotFoundError: If the GPU is unknown.
            ServicesConflictError: If ``revision`` is stale.
            ServicesClientError: On other transport or HTTP failures.
        """
        from urllib.parse import quote

        return self._transport.request_json(
            "PATCH",
            "/v1/status/gpus/" + quote(uuid, safe=""),
            GpuPolicyReceipt,
            json=GpuPolicyUpdate(enabled=enabled, revision=revision).model_dump(),
            operation="GPU admission policy",
        )
