# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private filesystem protocol for one allocated, initialized Sentinel-2 worker."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .runtime_contract import RuntimeContractError
from .runtime_profiles import S2

QUEUE_CAPACITY = 4
HEARTBEAT_SECONDS = 1.0
HEARTBEAT_MAX_AGE = 30.0
QUEUE_POLL_SECONDS = 0.1
CONTROLLER_MAX_AGE = 90.0
MAX_PROTOCOL_BYTES = 16 * 1024
S2_JOB_PATTERN = r"^geonemo-vsl-s2-[0-9a-f]{32}-[1-9][0-9]{0,2}$"
TERMINAL_STATUSES = {"completed", "failed", "error", "cancelled"}


class QueueModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class S2PoolConfig(QueueModel):
    schema_version: Literal["s2-warm-pool/v1"] = "s2-warm-pool/v1"
    generation: str = Field(pattern=r"^[0-9a-f]{32}$")
    job_name: str = Field(pattern=S2_JOB_PATTERN)
    worker_image: str = Field(pattern=r"^[^\s]+@sha256:[0-9a-f]{64}$")
    request_timeout_seconds: int = Field(ge=60, le=14_400)
    created_at: float = Field(gt=0)

    @model_validator(mode="after")
    def _job_identity(self):
        if self.job_name != f"geonemo-vsl-s2-{self.generation}-1":
            raise ValueError("S2 pool generation does not match its job identity")
        return self


class S2QueuedRequest(QueueModel):
    schema_version: Literal["s2-warm-request/v1"] = "s2-warm-request/v1"
    pool: S2PoolConfig
    job_name: str = Field(pattern=S2_JOB_PATTERN)
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    submitted_at: float = Field(gt=0)


class S2RequestStatus(QueueModel):
    request: S2QueuedRequest
    status: Literal["pending", "active", "completed", "failed", "error", "cancelled"]
    updated_at: float = Field(gt=0)
    started_at: float | None = Field(default=None, gt=0)
    retryable: bool = True


class S2PoolReady(QueueModel):
    pool: S2PoolConfig
    heartbeat_at: float = Field(gt=0)
    initialization_seconds: float | None = Field(default=None, ge=0)
    preprocessing_profile: str = S2.preprocessing
    model_revision: str = S2.model_revision
    checkpoint_sha256: str = S2.checkpoint_sha256

    @model_validator(mode="after")
    def _provenance(self):
        if (self.preprocessing_profile, self.model_revision, self.checkpoint_sha256) != (
            S2.preprocessing,
            S2.model_revision,
            S2.checkpoint_sha256,
        ):
            raise ValueError("S2 ready worker provenance differs from the compiled model")
        return self


class S2ControllerPulse(QueueModel):
    pool: S2PoolConfig
    heartbeat_at: float = Field(gt=0)


class S2RequestCancelled(RuntimeContractError):
    """Cooperative cancellation at a checksum, decoding or crop-batch boundary."""


def safe_child(root: Path, *parts: str) -> Path:
    root = root.absolute()
    base = root.resolve(strict=True)
    candidate = root.joinpath(*parts)
    if not candidate.resolve().is_relative_to(base):
        raise RuntimeContractError("S2 queue path escapes its allocated job volume")
    current = candidate
    while current != root:
        if current.is_symlink():
            raise RuntimeContractError("S2 queue paths must not contain symlinks")
        current = current.parent
    return candidate


def read_model(path: Path, model, *, max_bytes: int = MAX_PROTOCOL_BYTES):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise RuntimeContractError("S2 queue record is unavailable or too large")
    with path.open("rb") as source:
        encoded = source.read(max_bytes + 1)
    if len(encoded) > max_bytes:
        raise RuntimeContractError("S2 queue record exceeds its size bound")
    return model.model_validate_json(encoded)


def atomic_model(path: Path, value: BaseModel) -> None:
    """Flush before publication; readers only see a complete typed record."""
    encoded = value.model_dump_json().encode()
    if len(encoded) > MAX_PROTOCOL_BYTES:
        raise RuntimeContractError("S2 queue record exceeds its size bound")
    atomic_bytes(path, encoded)


def atomic_bytes(path: Path, encoded: bytes) -> None:
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            pending = Path(output.name)
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
            os.fchmod(output.fileno(), 0o644)
        os.replace(pending, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
