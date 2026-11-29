# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only the replaceable source, execution, artifact and index boundaries."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

from .contracts import (
    ArtifactRef,
    Candidate,
    EmbeddingSpace,
    Generation,
    PreparedInput,
    Recipe,
    SourceRevision,
)


class SourceAdapter(Protocol):
    def read(self, source: SourceRevision, *, max_bytes: int) -> bytes: ...

    def eligible(self, sources: Sequence[SourceRevision], *, historical: bool) -> set[str]: ...


class Preparer(Protocol):
    def prepare(
        self, source: SourceRevision, content: bytes, recipe: Recipe
    ) -> Iterable[PreparedInput]: ...


class Encoder(Protocol):
    def encode(
        self, inputs: Sequence[PreparedInput], space: EmbeddingSpace, *, role: str
    ) -> Sequence[Sequence[float]]: ...


class ArtifactStore(Protocol):
    def write(
        self,
        inputs: Sequence[PreparedInput],
        vectors: Sequence[Sequence[float]],
        space: EmbeddingSpace,
        *,
        attempt_id: str,
    ) -> tuple[ArtifactRef, ...]: ...

    def write_prepared(self, inputs: Sequence[PreparedInput], *, intent: str) -> dict[str, str]: ...

    def read_prepared(
        self,
        ref: dict[str, str],
        source: SourceRevision,
        recipe: Recipe,
        *,
        max_members: int,
        max_bytes: int,
    ) -> list[PreparedInput]: ...

    def read(self, ref: ArtifactRef, space: EmbeddingSpace) -> tuple[float, ...]: ...

    def read_many(
        self, refs: Sequence[ArtifactRef], space: EmbeddingSpace
    ) -> tuple[tuple[float, ...], ...]: ...


class IndexBackend(Protocol):
    def build(
        self,
        corpus_id: str,
        revision: int,
        space: EmbeddingSpace,
        artifacts: Sequence[ArtifactRef],
        store: ArtifactStore,
        *,
        job_id: str | None = None,
    ) -> Generation: ...

    def search_corpus(
        self,
        corpus_id: str,
        space: EmbeddingSpace,
        vector: Sequence[float],
        *,
        limit: int,
        filters: Sequence = (),
    ) -> list[Candidate]: ...

    def ready(self, generation: Generation) -> bool: ...
