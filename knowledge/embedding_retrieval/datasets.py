# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only authority for operator-pinned Parquet fragment manifests.

The source revision is the actual fragment checksum, with dataset/snapshot ancestry.
Source image paths embedded by a producer never become service filesystem authority.
"""

from __future__ import annotations

import hashlib
import json
import re
import stat
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from geonemo.client import validate_project_id

from .contracts import RetrievalError, SourceRevision, canonical

_FRAGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.parquet\Z")
FLAT_MAX_ROWS = 250000


def flat_geometry(rows, dimension):
    """Keep tiny references and explicitly bound the qualified larger CPU policy."""
    return type(rows) is int and (
        0 < rows < 1024 or (1024 <= rows <= FLAT_MAX_ROWS and dimension == 2048)
    )


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    root: Path
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_fragment_bytes: int = Field(default=8 * 1024 * 1024, gt=0, le=64 * 1024 * 1024)
    # None retains an explicitly public operator dataset; an empty list denies
    # access, including archives whose historical owner is unknown.
    allowed_user_ids: list[str] | None = Field(default=None, max_length=256)
    project_id: str | None = None
    index_type: Literal["AISAQ", "FLAT"] = "AISAQ"

    @field_validator("allowed_user_ids")
    @classmethod
    def users(cls, values):
        if values is not None and (
            len(set(values)) != len(values)
            or any(not value or len(value) > 256 for value in values)
        ):
            raise ValueError("dataset visibility requires unique bounded account IDs")
        return values

    @field_validator("project_id")
    @classmethod
    def project(cls, value):
        return validate_project_id(value) if value is not None else None

    @field_validator("id")
    @classmethod
    def identifier(cls, value):
        return validate_project_id(value)

    @field_validator("root")
    @classmethod
    def absolute_root(cls, value):
        if not value.is_absolute():
            raise ValueError("dataset root must be an operator-owned absolute path")
        return value


class DatasetSources:
    def __init__(self, configurations):
        self.configs = {config.id: config for config in configurations}
        if len(self.configs) != len(configurations):
            raise ValueError("duplicate dataset identity")
        self._manifests, self._digests = {}, {}

    def visibility_configured(self):
        return any(value.allowed_user_ids is not None for value in self.configs.values())

    def permitted(self, principal, dataset_id):
        config = self.configs.get(dataset_id)
        if config is None:
            return False
        if config.allowed_user_ids is not None and principal.user_id not in config.allowed_user_ids:
            return False
        if principal.deployment_id:
            grant = principal.grant or {}
            if dataset_id not in grant.get("datasets", []):
                return False
            if config.project_id is not None and grant.get("project_id") != config.project_id:
                return False
        return True

    @staticmethod
    def _signature(path):
        value = path.stat()
        if path.is_symlink() or not stat.S_ISREG(value.st_mode):
            raise ValueError("dataset objects must be regular files")
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)

    def manifest(self, dataset_id):
        config = self.configs[dataset_id]
        path = config.root / "manifest.json"
        signature = self._signature(path)
        cached = self._manifests.get(dataset_id)
        if cached and cached[0] == signature:
            # Reopen even cached metadata so filesystem access revocation is observed.
            with path.open("rb"):
                pass
            return cached[1]
        if signature[2] > 64 * 1024 * 1024:
            raise ValueError("dataset manifest exceeds the metadata budget")
        with path.open("rb") as stream:
            data = stream.read(64 * 1024 * 1024 + 1)
        if hashlib.sha256(data).hexdigest() != config.manifest_sha256:
            raise ValueError("dataset snapshot checksum differs from its configured pin")
        if self._signature(path) != signature:
            raise ValueError("dataset manifest changed during verification")
        value = json.loads(data)
        names = value["fragments"]
        if (
            not isinstance(names, list)
            or any(not isinstance(name, str) or not _FRAGMENT.fullmatch(name) for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("invalid dataset fragment inventory")
        value = {**value, "fragments": tuple(names), "fragment_set": frozenset(names)}
        self._manifests[dataset_id] = (signature, value)
        return value

    def fragment(self, dataset_id, name):
        config = self.configs[dataset_id]
        if not _FRAGMENT.fullmatch(name) or name not in self.manifest(dataset_id)["fragment_set"]:
            raise ValueError("fragment is outside the pinned dataset snapshot")
        parts = config.root / "parts"
        if parts.is_symlink():
            raise ValueError("dataset parts directory must not be a symlink")
        path = parts / name
        signature = self._signature(path)
        if not 0 < signature[2] <= config.max_fragment_bytes:
            raise ValueError("dataset fragment exceeds the admitted byte budget")
        key = (dataset_id, name)
        cached = self._digests.get(key)
        with path.open("rb") as stream:
            digest = (
                cached[1]
                if cached and cached[0] == signature
                else hashlib.file_digest(stream, "sha256").hexdigest()
            )
        if self._signature(path) != signature:
            raise ValueError("fragment changed during verification")
        # Bound the cache independently of the complete dataset size.
        if len(self._digests) >= 4096:
            self._digests.clear()
        self._digests[key] = (signature, digest)
        return path, digest

    def source(self, dataset_id, name):
        try:
            from pyarrow.parquet import read_metadata

            path, digest = self.fragment(dataset_id, name)
            count = read_metadata(path).num_rows
            if not 1 <= count <= 256 or self.fragment(dataset_id, name)[1] != digest:
                raise ValueError("dataset fragments require one bounded immutable batch")
            return SourceRevision(
                "dataset",
                canonical([dataset_id, name]),
                digest,
                "application/vnd.apache.parquet",
                canonical(
                    {
                        "dataset_id": dataset_id,
                        "dataset_revision": self.configs[dataset_id].manifest_sha256,
                        "vector_count": count,
                    }
                ),
            )
        except (KeyError, OSError, ValueError):
            raise RetrievalError("SOURCE_UNAVAILABLE", "dataset fragment is unavailable") from None

    def eligible(self, sources, *, historical):
        result = set()
        for source in sources:
            try:
                dataset_id, name = json.loads(source.source_id)
                if source.authority == "dataset" and self.source(dataset_id, name) == source:
                    result.add(source.id)
            except (TypeError, ValueError, RetrievalError):
                continue
        return result

    def read(self, source, *, max_bytes):
        dataset_id, name = json.loads(source.source_id)
        if self.source(dataset_id, name) != source:
            raise RetrievalError("STALE_SOURCE", "dataset source changed")
        path, _ = self.fragment(dataset_id, name)
        with path.open("rb") as stream:
            data = stream.read(max_bytes + 1)
        if len(data) > max_bytes or hashlib.sha256(data).hexdigest() != source.revision:
            raise RetrievalError("STALE_SOURCE", "dataset bytes differ from the captured revision")
        return data
