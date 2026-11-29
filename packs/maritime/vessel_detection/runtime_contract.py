# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private, offline contract used by the two vessel detector images."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from geonemo.packs.maritime.client.vessel_detection import VesselSensor

WORKER_INPUT = Path("/input/request.json")
WORKER_OUTPUT = Path("/output/result.json")
MAX_ASSET_BYTES = 100 * 1024**3
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class RuntimeContractError(RuntimeError):
    """Raised when staged input violates the immutable worker contract."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RuntimeSource(_Model):
    collection: str = Field(min_length=1, max_length=128)
    record_id: str = Field(min_length=1, max_length=4096)
    canonical_product_name: str = Field(min_length=1, max_length=1024)
    product_type: str = Field(min_length=1, max_length=128)
    inventory_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tree_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RuntimeAsset(_Model):
    id: str = Field(min_length=1, max_length=256)
    relative_path: str = Field(min_length=1, max_length=4096)
    semantic_role: str = Field(min_length=1, max_length=64)
    media_type: str = Field(min_length=1, max_length=128)
    # SAFE support metadata may legitimately contain empty, checksum-bound files.
    # They remain part of the authoritative product inventory and are verified below.
    byte_size: int = Field(ge=0, le=MAX_ASSET_BYTES)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    polarization: str | None = None
    spectral_band: str | None = None
    resolution_m: float | None = Field(default=None, gt=0)

    @field_validator("relative_path")
    @classmethod
    def _safe_relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            path.is_absolute()
            or path.as_posix() != value
            or "\\" in value
            or "\0" in value
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise ValueError("relative_path must be a canonical relative POSIX path")
        return value


class VesselWorkerInput(_Model):
    schema_version: Literal["vessel-worker-input/v1"] = "vessel-worker-input/v1"
    run_id: str = Field(min_length=1, max_length=128)
    profile: Literal["s1-circlenet-b5-fold0-v2", "s2-allenai-nine-band-v1"]
    sensor: VesselSensor
    source: RuntimeSource
    processing_level: Literal["GRD", "L1C", "L2A"]
    processing_baseline: int | None = Field(default=None, ge=0, le=9999)
    assets: tuple[RuntimeAsset, ...] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _profile_matches_sensor(self) -> VesselWorkerInput:
        expected = {
            "s1-circlenet-b5-fold0-v2": (VesselSensor.SENTINEL_1, "GRD"),
            "s2-allenai-nine-band-v1": (VesselSensor.SENTINEL_2, self.processing_level),
        }[self.profile]
        if self.sensor is not expected[0]:
            raise ValueError("profile does not match sensor")
        if self.sensor is VesselSensor.SENTINEL_1 and self.processing_level != "GRD":
            raise ValueError("S1 worker accepts GRD only")
        if self.sensor is VesselSensor.SENTINEL_2:
            if self.processing_level not in {"L1C", "L2A"}:
                raise ValueError("S2 worker accepts L1C and L2A only")
            if self.processing_baseline is None:
                raise ValueError("S2 processing_baseline is required")
        if len({item.id for item in self.assets}) != len(self.assets):
            raise ValueError("asset IDs must be unique")
        if len({item.relative_path for item in self.assets}) != len(self.assets):
            raise ValueError("asset paths must be unique")
        return self


def verified_assets(
    request: VesselWorkerInput, input_root: Path, *, check_cancel=None
) -> dict[str, Path]:
    """Verify every staged byte and return assets by stable ID."""
    root = input_root.resolve(strict=True)
    result: dict[str, Path] = {}
    total = 0
    for asset in request.assets:
        if check_cancel is not None:
            check_cancel()
        candidate = root.joinpath(*PurePosixPath(asset.relative_path).parts)
        if candidate.is_symlink() or not candidate.is_file():
            raise RuntimeContractError(f"staged asset is not a regular file: {asset.id}")
        resolved = candidate.resolve(strict=True)
        if root not in resolved.parents:
            raise RuntimeContractError(f"staged asset escapes input root: {asset.id}")
        size = resolved.stat().st_size
        total += size
        if size != asset.byte_size or total > MAX_ASSET_BYTES:
            raise RuntimeContractError(f"staged asset size changed: {asset.id}")
        digest = hashlib.sha256()
        with resolved.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                if check_cancel is not None:
                    check_cancel()
                digest.update(block)
        if not _HEX64.fullmatch(asset.sha256) or digest.hexdigest() != asset.sha256:
            raise RuntimeContractError(f"staged asset checksum changed: {asset.id}")
        result[asset.id] = resolved
    return result


__all__ = [
    "RuntimeAsset",
    "RuntimeContractError",
    "RuntimeSource",
    "VesselWorkerInput",
    "WORKER_INPUT",
    "WORKER_OUTPUT",
    "verified_assets",
]
