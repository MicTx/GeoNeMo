# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded offline correctness oracle. Never a production fallback for a failed index."""

from __future__ import annotations

import math

from .contracts import Candidate, Generation, RetrievalError, identity


class ExactIndex:
    name = "exact-reference"
    offline = True

    def __init__(self, *, max_vectors=10000):
        if not 1 <= max_vectors <= 10000:
            raise ValueError("exact reference is limited to 10000 vectors")
        self.max_vectors = max_vectors
        self.generations = {}
        self.vectors = {}

    def build(self, corpus_id, revision, space, artifacts, store, *, job_id=None):
        if not artifacts or len(artifacts) > self.max_vectors:
            raise RetrievalError("BUDGET_EXHAUSTED", "exact reference vector bound exceeded")
        if len({a.id for a in artifacts}) != len(artifacts):
            raise ValueError("duplicate generation member")
        artifact_ids = tuple(a.id for a in artifacts)
        generation = Generation(
            identity("generation", [corpus_id, space.id, revision, artifact_ids, self.name]),
            corpus_id,
            space.id,
            revision,
            artifact_ids,
            self.name,
        )
        if generation.id in self.generations:
            return self.generations[generation.id]
        existing = {a.id for rows in self.vectors.values() for a, _ in rows}
        if len(existing | set(artifact_ids)) > self.max_vectors:
            raise RetrievalError("BUDGET_EXHAUSTED", "exact reference total vector bound exceeded")
        values = tuple((ref, store.read(ref, space)) for ref in artifacts)
        self.vectors[generation.id] = values
        self.generations[generation.id] = generation
        return generation

    def ready(self, generation):
        return self.generations.get(generation.id) == generation

    def search(self, generation, space, vector, *, limit, eligible_ids):
        if not 1 <= limit <= self.max_vectors:
            raise ValueError("invalid exact candidate budget")
        if generation.space_id != space.id:
            raise RetrievalError("INCOMPATIBLE_SPACE", "query space differs from index")
        query = space.vector(vector)
        if not self.ready(generation):
            raise RetrievalError("GENERATION_UNAVAILABLE", "exact generation is not loaded")
        result = []
        for ref, stored in self.vectors[generation.id]:
            if ref.id not in eligible_ids:
                continue
            if space.metric == "cosine":
                # Scaling first prevents overflow for valid float64 inputs.
                qscale, sscale = max(map(abs, query)), max(map(abs, stored))
                q = tuple(v / qscale for v in query)
                s = tuple(v / sscale for v in stored)
                score = math.fsum(a * b for a, b in zip(q, s, strict=True)) / (
                    math.sqrt(math.fsum(a * a for a in q)) * math.sqrt(math.fsum(b * b for b in s))
                )
            elif space.metric == "inner_product":
                score = math.fsum(a * b for a, b in zip(query, stored, strict=True))
            else:
                score = -math.fsum((a - b) ** 2 for a, b in zip(query, stored, strict=True))
            if not math.isfinite(score):
                raise ValueError("similarity overflows the reference score encoding")
            result.append(Candidate(ref, score))
        return sorted(result, key=lambda row: (-row.score, row.artifact.id))[:limit]

    def search_corpus(self, corpus_id, space, vector, *, limit, filters=()):
        """Bounded offline oracle only; production never uses this linear scan."""
        hits = []
        latest = {}
        for generation in self.generations.values():
            if generation.corpus_id == corpus_id and generation.space_id == space.id:
                for ref, _ in self.vectors[generation.id]:
                    latest[ref.representation.source.key] = generation.id
        for generation_id in dict.fromkeys(latest.values()):
            generation = self.generations[generation_id]
            allowed = {
                ref.id
                for ref, _ in self.vectors[generation_id]
                if all(f.matches(ref.representation.source) for f in filters)
            }
            hits.extend(self.search(generation, space, vector, limit=limit, eligible_ids=allowed))
        if not latest and self.vectors:
            raise RetrievalError("GENERATION_UNAVAILABLE", "exact generation is not loaded")
        return sorted(hits, key=lambda hit: (-hit.score, hit.artifact.id))[:limit]
