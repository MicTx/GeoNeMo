# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small in-memory sources and deterministic fixtures for examples and contract tests."""

from __future__ import annotations

import hashlib
import json

from .contracts import (
    PreparedInput,
    Representation,
    RetrievalError,
    SourceRevision,
    canonical,
    identity,
)


class MemorySources:
    def __init__(self):
        self.contents, self.current, self.revoked = {}, {}, set()

    def add(self, authority, source_id, content, *, media_type="text/plain", metadata=None):
        source = SourceRevision(
            authority,
            source_id,
            hashlib.sha256(content).hexdigest(),
            media_type,
            canonical(metadata or {}),
        )
        self.contents[source.id] = content
        self.current[source.key] = source.id
        self.revoked.discard(source.key)
        return source

    def serving_watermark(self):
        """Fixture-only certificate; production adapters use indexed change counters."""
        return identity("fixture_authority", [self.current, sorted(self.revoked)])

    def read(self, source, *, max_bytes):
        if source.id not in self.eligible([source], historical=False):
            raise RetrievalError("STALE_SOURCE", "source is no longer eligible")
        value = self.contents[source.id]
        if len(value) > max_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "source exceeds input budget")
        return value

    def eligible(self, sources, *, historical):
        return {
            source.id
            for source in sources
            if source.key not in self.revoked
            and source.id in self.contents
            and (historical or self.current.get(source.key) == source.id)
        }


class TextChunks:
    def prepare(self, source, content, recipe):
        if not source.media_type.startswith("text/"):
            raise ValueError("text preparer requires a text source")
        parameters = json.loads(recipe.parameters_json)
        length = parameters.get("characters", 1024)
        overlap = parameters.get("overlap", 0)
        if type(length) is not int or type(overlap) is not int or not 0 <= overlap < length <= 8192:
            raise ValueError("invalid text window parameters")
        text = content.decode("utf-8")
        for start in range(0, len(text), length - overlap):
            end = min(start + length, len(text))
            value = text[start:end].encode()
            yield PreparedInput(
                Representation(
                    source,
                    recipe.id,
                    canonical({"start": start, "end": end, "unit": "unicode"}),
                    hashlib.sha256(value).hexdigest(),
                    recipe.output_schema,
                ),
                value,
            )
            if end == len(text):
                break


class FixtureEncoder:
    """Labeled synthetic vectors only; never a model substitute in a service deployment."""

    def encode(self, inputs, space, *, role):
        if space.model != "synthetic-offline-fixture" or role not in space.roles:
            raise ValueError("fixture encoder requires an explicitly synthetic space")
        return [
            tuple(float(byte + 1) for byte in hashlib.shake_256(item.value).digest(space.dimension))
            for item in inputs
        ]


def offline_authority_watermark(adapter):
    """Explicitly bounded fixture certificate; never a production inventory path."""
    if hasattr(adapter, "serving_watermark"):
        return adapter.serving_watermark()
    from .datasets import DatasetSources

    if not isinstance(adapter, DatasetSources) or len(adapter.configs) > 64:
        raise RetrievalError("SOURCE_UNAVAILABLE", "offline authority lacks a certificate")
    values, fragments = {}, 0
    for dataset_id, config in sorted(adapter.configs.items()):
        manifest = adapter.manifest(dataset_id)
        fragments += len(manifest["fragments"])
        if fragments > 10000:
            raise RetrievalError(
                "BUDGET_EXHAUSTED", "offline dataset certificate exceeds fixture bound"
            )
        signatures = []
        for name in manifest["fragments"]:
            path = config.root / "parts" / name
            signatures.append((name, adapter._signature(path)))
            with path.open("rb"):
                pass
        values[dataset_id] = [config.manifest_sha256, signatures]
    return identity("offline_dataset_authority", values)
