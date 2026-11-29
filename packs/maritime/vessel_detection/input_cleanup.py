# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local cleanup intents for already committed vessel inference results."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from collections import deque
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .runtime_contract import RuntimeContractError
from .runtime_s2_queue import atomic_model, read_model, safe_child

logger = logging.getLogger(__name__)


class InputCleanupIntent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: UUID
    project_id: str = Field(min_length=1, max_length=256)
    job_name: str = Field(pattern=r"^geonemo-vsl-(s1|s2)-[0-9a-f]{32}-[1-9][0-9]{0,2}$")
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def matching_run(self):
        if self.job_name.split("-")[-2] != self.run_id.hex:
            raise ValueError("cleanup job does not belong to the committed run")
        return self


class InputCleanupQueue:
    def __init__(self, staging_root: Path):
        self.staging_root = staging_root
        self._pending = None

    def _root(self):
        return safe_child(self.staging_root, "input-cleanup")

    def prepare(self, intent: InputCleanupIntent):
        root = self._root()
        root.mkdir(exist_ok=True, mode=0o700)
        atomic_model(safe_child(root, intent.job_name + ".json"), intent)

    def pending(self, *, limit=32):
        if not self.staging_root.exists():
            return []
        root = self._root()
        if not root.exists():
            return []
        # Rotate retries so one unavailable/corrupt entry cannot starve others.
        if not self._pending:
            self._pending = deque(root.glob("*.json"))
        paths = [self._pending.popleft() for _ in range(min(limit, len(self._pending)))]
        intents = []
        for path in paths:
            try:
                if not path.exists():
                    continue
                intent = read_model(path, InputCleanupIntent)
                if path.name != intent.job_name + ".json":
                    raise RuntimeContractError("cleanup intent filename does not match its job")
                intents.append(intent)
            except (OSError, ValueError, RuntimeContractError):
                logger.exception("Could not read staged input cleanup intent %s", path.name)
        return intents

    def acknowledge(self, intent: InputCleanupIntent):
        safe_child(self._root(), intent.job_name + ".json").unlink(missing_ok=True)


def remove_staged_product(
    staging_root: Path, attempt_parts: tuple[str, ...], *, input_sha256: str
) -> None:
    """Delete only product bytes, anchored to directory descriptors without symlinks."""
    if any(not part or part in {".", ".."} or "/" in part for part in attempt_parts):
        raise RuntimeContractError("cleanup path is not an owned attempt")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(staging_root, flags)
    try:
        for part in (*attempt_parts, "input"):
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        request_fd = os.open("request.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(request_fd, "rb") as source:
            encoded = source.read(1024 * 1024 + 1)
        if len(encoded) > 1024 * 1024 or hashlib.sha256(encoded).hexdigest() != input_sha256:
            raise RuntimeContractError("cleanup input identity changed")
        # rmtree uses its symlink-resistant descriptor implementation. Leave the
        # request manifest, result JSON, status, references and shared pool intact.
        if not shutil.rmtree.avoids_symlink_attacks:
            raise RuntimeContractError("safe staged product removal is unsupported")
        try:
            shutil.rmtree("product", dir_fd=fd)
        except FileNotFoundError:
            # Only an absent product is a completed cleanup. A disappearing
            # child during traversal must not acknowledge a partly removed tree.
            try:
                os.stat("product", dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise
        # Persist directory removal before acknowledging the cleanup intent.
        # A crash may replay an intent, but cannot acknowledge unflushed removal.
        os.fsync(fd)
    finally:
        os.close(fd)
