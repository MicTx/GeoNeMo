# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable scientific identities; no transport, database or provider dependencies."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import asdict, dataclass
from typing import Any, Literal


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(kind: str, value: Any) -> str:
    return kind + "_" + hashlib.sha256(canonical([1, kind, value]).encode()).hexdigest()


def _json_object(value: str) -> str:
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise ValueError("contract parameters must be a JSON object")
    return canonical(decoded)


@dataclass(frozen=True)
class SourceRevision:
    authority: str
    source_id: str
    revision: str
    media_type: str
    metadata_json: str = "{}"

    def __post_init__(self):
        if not all((self.authority, self.source_id, self.revision, self.media_type)):
            raise ValueError("source identity, revision and media type are required")
        object.__setattr__(self, "metadata_json", _json_object(self.metadata_json))

    @property
    def key(self) -> str:
        return identity("source", [self.authority, self.source_id])

    @property
    def id(self) -> str:
        return identity("revision", asdict(self))


@dataclass(frozen=True)
class Recipe:
    preparer: str
    package_digest: str
    input_schema: str
    output_schema: str
    parameters_json: str = "{}"
    deterministic: bool = True
    media_types: tuple[str, ...] = ()

    def __post_init__(self):
        if not all((self.preparer, self.package_digest, self.input_schema, self.output_schema)):
            raise ValueError("recipe requires a pinned preparer and schemas")
        object.__setattr__(self, "parameters_json", _json_object(self.parameters_json))
        object.__setattr__(self, "media_types", tuple(self.media_types) or (self.input_schema,))
        if (
            not 1 <= len(self.media_types) <= 16
            or len(set(self.media_types)) != len(self.media_types)
            or any(
                not isinstance(value, str) or not 1 <= len(value) <= 128
                for value in self.media_types
            )
        ):
            raise ValueError("recipe media types must be bounded and unique")

    @property
    def id(self) -> str:
        return identity("recipe", asdict(self))


@dataclass(frozen=True)
class EmbeddingSpace:
    model: str
    weights_digest: str | None
    preparation_id: str
    dimension: int
    output: str = "pooled"
    dtype: Literal["float32", "float64"] = "float32"
    metric: Literal["cosine", "inner_product", "squared_l2"] = "cosine"
    roles: tuple[str, ...] = ("document", "query")
    compatibility: str = "same-encoder"

    def __post_init__(self):
        if type(self.dimension) is not int or not 1 <= self.dimension <= 65536:
            raise ValueError("dimension must be between 1 and 65536")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("unsupported numeric encoding")
        if self.metric not in {"cosine", "inner_product", "squared_l2"}:
            raise ValueError("unsupported metric")
        if not all((self.model, self.preparation_id, self.output)):
            raise ValueError("space requires model and preparation identities")
        if not self.weights_digest and not (
            self.weights_digest is None
            and re.fullmatch(r"producer-snapshot:[0-9a-f]{64}", self.compatibility)
        ):
            raise ValueError("space requires verified weights or an isolated producer snapshot")
        object.__setattr__(self, "roles", tuple(self.roles))
        if not self.roles or len(set(self.roles)) != len(self.roles):
            raise ValueError("space roles must be nonempty and unique")

    @property
    def id(self) -> str:
        return identity("space", asdict(self))

    def vector(self, values) -> tuple[float, ...]:
        """Validate and materialize the space's declared little-endian encoding."""
        if len(values) != self.dimension:
            raise ValueError("vector dimension does not match the space")
        if any(type(v) not in {int, float} or not math.isfinite(v) for v in values):
            raise ValueError("vectors require finite numeric components")
        fmt = "<" + ("f" if self.dtype == "float32" else "d") * self.dimension
        try:
            result = struct.unpack(fmt, struct.pack(fmt, *values))
        except (OverflowError, struct.error) as exc:
            raise ValueError("vector is outside the declared numeric encoding") from exc
        if not all(math.isfinite(v) for v in result):
            raise ValueError("vector overflows its declared encoding")
        if self.metric == "cosine" and not any(result):
            raise ValueError("zero-norm vector is invalid for cosine")
        return result


@dataclass(frozen=True)
class Representation:
    source: SourceRevision
    recipe_id: str
    locator_json: str
    content_digest: str
    schema: str

    def __post_init__(self):
        object.__setattr__(self, "locator_json", _json_object(self.locator_json))
        if not all((self.recipe_id, self.content_digest, self.schema)):
            raise ValueError("representation requires recipe, content digest and schema")

    @property
    def id(self) -> str:
        return identity("representation", asdict(self))


@dataclass(frozen=True)
class PreparedInput:
    representation: Representation
    value: bytes
    execution_json: str = "{}"

    def __post_init__(self):
        object.__setattr__(self, "execution_json", _json_object(self.execution_json))
        if len(self.execution_json.encode()) > 16384:
            raise ValueError("preparation execution receipt exceeds byte budget")
        if not isinstance(self.value, bytes):
            raise ValueError("prepared input must be immutable bytes")
        if hashlib.sha256(self.value).hexdigest() != self.representation.content_digest:
            raise ValueError("prepared content does not match its digest")


@dataclass(frozen=True)
class ImportedRepresentation:
    """Producer-attested ancestry; prepared pixels/text were not executed here."""

    representation: Representation
    execution_json: str

    def __post_init__(self):
        receipt = _json_object(self.execution_json)
        if len(receipt.encode()) > 16384 or json.loads(receipt).get("kind") != "external-vectors":
            raise ValueError("external vectors require a bounded producer receipt")
        object.__setattr__(self, "execution_json", receipt)


@dataclass(frozen=True)
class ArtifactRef:
    id: str
    shard_id: str
    ordinal: int
    representation: Representation
    space_id: str
    vector_digest: str
    attempt_id: str
    execution_json: str = "{}"


@dataclass(frozen=True)
class Generation:
    id: str
    corpus_id: str
    space_id: str
    membership_revision: int
    artifact_ids: tuple[str, ...]
    backend: str
    transform_id: str = "identity"


@dataclass(frozen=True)
class Candidate:
    artifact: ArtifactRef
    score: float


class RetrievalError(RuntimeError):
    """An explicit contract, availability or consistency failure."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
