# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small durable idempotency journal for non-GKB service mutations."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any


class IdempotencyConflictError(RuntimeError):
    retryable = False


def validate_idempotency_key(value: str) -> str:
    if (
        not value
        or value != value.strip()
        or len(value) > 256
        or any(ord(character) < 33 or ord(character) > 126 for character in value)
    ):
        raise ValueError("Idempotency-Key must contain 1-256 visible ASCII characters")
    return value


class FilesystemIdempotencyStore:
    """Serialize one key at a time and durably retain successful receipts."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def execute(
        self,
        *,
        key: str,
        fingerprint: str,
        operation: Callable[[], dict[str, Any]],
    ) -> tuple[dict[str, Any], bool]:
        validate_idempotency_key(key)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        shard = self.root / digest[:2]
        shard.mkdir(parents=True, exist_ok=True)
        lock_path = shard / f"{digest}.lock"
        receipt_path = shard / f"{digest}.json"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if receipt.get("fingerprint") != fingerprint:
                    raise IdempotencyConflictError(
                        "idempotency key was already used for a different request"
                    )
                return dict(receipt["response"]), True
            response = operation()
            payload = {
                "schema": "geonemo-idempotency/v1",
                "fingerprint": fingerprint,
                "response": response,
            }
            temporary = receipt_path.with_name(
                f".{receipt_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            )
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, sort_keys=True, separators=(",", ":"))
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, receipt_path)
            directory = os.open(shard, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            return response, False
