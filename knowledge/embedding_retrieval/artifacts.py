# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable bounded binary shards, committed atomically on a service-owned filesystem."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import tempfile
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from .contracts import (
    ArtifactRef,
    EmbeddingSpace,
    ImportedRepresentation,
    PreparedInput,
    canonical,
    identity,
)

_SHARD = re.compile(r"(?:shard|prepared)_[0-9a-f]{64}\Z")


class FilesystemArtifacts:
    def __init__(self, root: Path, *, max_batch: int = 256, max_bytes: int = 64 * 1024 * 1024):
        if max_batch < 1 or max_bytes < 1:
            raise ValueError("artifact limits must be positive")
        self.root = Path(root)
        self.max_batch, self.max_bytes = max_batch, max_bytes
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, shard_id):
        if not _SHARD.fullmatch(shard_id):
            raise ValueError("invalid artifact shard identifier")
        return self.root / shard_id

    def write(self, inputs, vectors, space: EmbeddingSpace, *, attempt_id):
        if any(not isinstance(item, PreparedInput) for item in inputs):
            raise ValueError("expected a validated prepared input")
        return self._write(inputs, vectors, space, attempt_id=attempt_id)

    def write_imported(self, inputs, vectors, space: EmbeddingSpace, *, attempt_id):
        if any(not isinstance(item, ImportedRepresentation) for item in inputs):
            raise ValueError("expected producer-attested imported representations")
        return self._write(inputs, vectors, space, attempt_id=attempt_id)

    def _write(self, inputs, vectors, space, *, attempt_id):
        if not attempt_id or not 0 < len(inputs) <= self.max_batch or len(inputs) != len(vectors):
            raise ValueError("invalid artifact batch or attempt")
        if len({item.representation.id for item in inputs}) != len(inputs):
            raise ValueError("duplicate representation in artifact batch")
        fmt = "<" + ("f" if space.dtype == "float32" else "d") * space.dimension
        if struct.calcsize(fmt) * len(inputs) > self.max_bytes:
            raise ValueError("artifact batch exceeds byte budget")
        metadata, chunks = [], []
        for item, vector in zip(inputs, vectors, strict=True):
            if item.representation.recipe_id != space.preparation_id:
                raise ValueError("representation preparation is incompatible with the space")
            chunk = struct.pack(fmt, *space.vector(vector))
            digest = hashlib.sha256(chunk).hexdigest()
            record = {
                "representation": asdict(item.representation),
                "space_id": space.id,
                "vector_digest": digest,
                "attempt_id": attempt_id,
                "execution_json": item.execution_json,
            }
            metadata.append(record | {"id": identity("artifact", record)})
            chunks.append(chunk)
        header = canonical({"format": 1, "space": asdict(space), "members": metadata}).encode()
        data = struct.pack("<I", len(header)) + header + b"".join(chunks)
        if len(data) > self.max_bytes:
            raise ValueError("artifact metadata exceeds shard byte budget")
        shard_id = "shard_" + hashlib.sha256(data).hexdigest()
        self._commit(shard_id, data)
        return tuple(
            ArtifactRef(
                row["id"],
                shard_id,
                ordinal,
                inputs[ordinal].representation,
                space.id,
                row["vector_digest"],
                attempt_id,
                inputs[ordinal].execution_json,
            )
            for ordinal, row in enumerate(metadata)
        )

    def write_prepared(self, inputs, *, intent):
        from .prepared import pack

        data = pack(inputs, intent, max_members=self.max_batch, max_bytes=self.max_bytes)
        name = "prepared_" + hashlib.sha256(data).hexdigest()
        self._commit(name, data)
        return {"id": name, "intent": intent}

    def read_prepared(self, ref, source, recipe, *, max_members, max_bytes):
        from .prepared import unpack

        if not ref["id"].startswith("prepared_"):
            raise ValueError("invalid prepared shard identifier")
        with self._path(ref["id"]).open("rb") as stream:
            data = stream.read(self.max_bytes + 1)
        if len(data) > self.max_bytes:
            raise ValueError("prepared shard exceeds byte budget")
        if "prepared_" + hashlib.sha256(data).hexdigest() != ref["id"]:
            raise ValueError("prepared shard checksum mismatch")
        return unpack(
            data, ref["intent"], source, recipe, max_members=max_members, max_bytes=max_bytes
        )

    def _commit(self, name, data):
        destination = self._path(name)
        # A hard-link commit never overwrites an existing immutable object. Both
        # file contents and the directory entry are durable before returning.
        fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if destination.read_bytes() != data:
                    raise ValueError("existing artifact failed integrity validation") from None
            directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            os.unlink(temporary)

    def read(self, ref: ArtifactRef, space: EmbeddingSpace) -> tuple[float, ...]:
        return self.read_many((ref,), space)[0]

    def read_many(self, refs, space: EmbeddingSpace) -> tuple[tuple[float, ...], ...]:
        """Verify each shard once per bounded call, preserving caller order.

        Only one shard payload stays resident at a time. Nothing is cached across
        calls, so corruption or loss of filesystem access is observed on retry.
        """
        refs = tuple(islice(refs, self.max_batch + 1))
        if len(refs) > self.max_batch:
            raise ValueError("artifact read batch exceeds member budget")
        stride = (4 if space.dtype == "float32" else 8) * space.dimension
        if stride * len(refs) > self.max_bytes:
            raise ValueError("artifact read batch exceeds byte budget")
        grouped, values = {}, [None] * len(refs)
        for position, ref in enumerate(refs):
            if ref.space_id != space.id:
                raise ValueError("artifact belongs to a different embedding space")
            grouped.setdefault(ref.shard_id, []).append((position, ref))
        for shard_id, members in grouped.items():
            data, header, size = self._read_shard(shard_id, space)
            for position, ref in members:
                values[position] = self._read_member(ref, space, data, header, size)
            del data, header
        return tuple(values)

    def _read_shard(self, shard_id, space):
        with self._path(shard_id).open("rb") as source:
            data = source.read(self.max_bytes + 1)
        if len(data) > self.max_bytes or len(data) < 4:
            raise ValueError("artifact violates shard byte bounds")
        if "shard_" + hashlib.sha256(data).hexdigest() != shard_id:
            raise ValueError("artifact shard checksum mismatch")
        size = struct.unpack("<I", data[:4])[0]
        if size > len(data) - 4:
            raise ValueError("invalid artifact header")
        header = json.loads(data[4 : 4 + size])
        if header["format"] != 1 or identity("space", header["space"]) != space.id:
            raise ValueError("artifact encoding mismatch")
        return data, header, size

    @staticmethod
    def _read_member(ref, space, data, header, size):
        if type(ref.ordinal) is not int or not 0 <= ref.ordinal < len(header["members"]):
            raise ValueError("artifact member is out of range")
        row = header["members"][ref.ordinal]
        expected = {
            "id": ref.id,
            "representation": asdict(ref.representation),
            "space_id": ref.space_id,
            "vector_digest": ref.vector_digest,
            "attempt_id": ref.attempt_id,
            "execution_json": ref.execution_json,
        }
        if row != expected:
            raise ValueError("artifact reference does not match its immutable manifest")
        fmt = "<" + ("f" if space.dtype == "float32" else "d") * space.dimension
        stride = struct.calcsize(fmt)
        if len(data) != 4 + size + stride * len(header["members"]):
            raise ValueError("artifact payload length mismatch")
        offset = 4 + size + ref.ordinal * stride
        chunk = data[offset : offset + stride]
        if hashlib.sha256(chunk).hexdigest() != ref.vector_digest:
            raise ValueError("artifact vector checksum mismatch")
        return space.vector(struct.unpack(fmt, chunk))
