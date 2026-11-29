# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection-wide retrieval over compact current serving certificates."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .contracts import EmbeddingSpace, RetrievalError, identity
from .filtering import Filter as Filter
from .filtering import predicate
from .imports import production
from .serving import root


@dataclass(frozen=True)
class RetrievalProfile:
    spaces: tuple[str, ...]
    group_by: str = "source"
    candidate_budget: int = 1024
    rrf_constant: int = 60

    def __post_init__(self):
        object.__setattr__(self, "spaces", tuple(self.spaces))
        if len(set(self.spaces)) != len(self.spaces):
            raise ValueError("duplicate retrieval profile space")
        if not self.spaces or len(self.spaces) > 8:
            raise ValueError("retrieval profile requires one to eight spaces")
        if self.group_by not in {"source", "representation"}:
            raise ValueError("unsupported grouping")
        if not (1 <= self.candidate_budget <= 4096 and 1 <= self.rrf_constant <= 1000):
            raise ValueError("invalid retrieval resource budget")

    @property
    def id(self):
        return identity("profile", asdict(self))


class Retriever:
    def __init__(self, lifecycle, sources, spaces, index):
        self.lifecycle, self.sources, self.spaces, self.index = lifecycle, sources, spaces, index

    def _capture(self, corpus_id, profile):
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            corpus = tx.get(corpus_id, "corpus", corpus_id)
            if corpus is None:
                raise RetrievalError("NOT_FOUND", "corpus does not exist")
            serving = root(tx, corpus_id)
            policy = tx.get(corpus_id, "maintenance", "policy")
            inventory = tx.get(corpus_id, "inventory", "bounded")
            scan = tx.get(corpus_id, "maintenance", "scan") or {}
            inventory_ready = bool(
                policy
                and scan.get("phase") == "idle"
                and scan.get("completed_watermark") is not None
                and scan.get("completed_watermark") == corpus["source_watermark"]
                and scan.get("version") == policy["version"]
                and not scan.get("error")
            )
            if inventory and not policy:
                inventory_ready = (
                    inventory["revision"] == corpus["revision"]
                    and inventory["watermark"] == corpus["source_watermark"]
                )
            if serving["state"] != "ready":
                raise RetrievalError("GENERATION_UNAVAILABLE", "serving projection is updating")
            count = corpus["counts"]["sources"]
            coverage = {
                space_id: serving["spaces"].get(space_id, {"complete_sources": 0, "vectors": 0})
                for space_id in profile.spaces
            }
            return {
                "corpus_id": corpus_id,
                "manifest_id": serving["manifest_id"],
                "version": serving["version"],
                "configuration": serving["configuration"],
                "membership_revision": corpus["revision"],
                "source_watermark": corpus["source_watermark"],
                "source_count": count,
                "profile_id": profile.id,
                "spaces": coverage,
                "selection": policy.get("selection")
                if policy
                else (inventory["selection"] if inventory else None),
                "policy_version": policy["version"] if policy else None,
                "inventory_ready": inventory_ready,
            }

    def _watermark(self, captured, *, strict):
        selection = captured["selection"]
        if selection:
            adapter = self.sources.get(selection["authority"])
            if adapter is None or not hasattr(adapter, "watermark"):
                raise RetrievalError("SOURCE_UNAVAILABLE", "authority watermark is unavailable")
            watermark = adapter.watermark(selection["scope"])
            return watermark, bool(
                captured["inventory_ready"] and watermark == captured["source_watermark"]
            )
        # The exact backend and MemorySources are explicitly bounded offline fixtures.
        if getattr(self.index, "offline", False):
            values = {}
            from .reference import offline_authority_watermark

            for name, adapter in sorted(self.sources.items()):
                values[name] = offline_authority_watermark(adapter)
            return identity("authorities", values), True
        if strict:
            raise RetrievalError(
                "DISABLED_CAPABILITY", "complete serving requires maintained authority watermark"
            )
        return None, False

    def _eligible(self, corpus_id, sources):
        sources = list({source.id: source for source in sources}.values())
        result = set()
        for offset in range(0, len(sources), 1000):
            batch = sources[offset : offset + 1000]
            allowed = self.lifecycle.eligible(corpus_id, batch, historical=False)
            authorities = {}
            for source in batch:
                authorities.setdefault(source.authority, []).append(source)
            for authority, members in authorities.items():
                adapter = self.sources.get(authority)
                if adapter is None:
                    raise RetrievalError(
                        "DISABLED_CAPABILITY", "source authority is not registered"
                    )
                permitted = adapter.eligible(members, historical=False)
                allowed.difference_update(s.id for s in members if s.id not in permitted)
            result.update(allowed)
        return result

    @staticmethod
    def _missing(captured):
        return sum(
            captured["source_count"] - entry["complete_sources"]
            for entry in captured["spaces"].values()
        )

    def _recheck(self, captured, profile):
        current = self._capture(captured["corpus_id"], profile)
        if current != captured:
            raise RetrievalError("CONFLICT", "serving root changed during request")

    def snapshot(self, corpus_id, profile):
        captured = self._capture(corpus_id, profile)
        if self._missing(captured):
            raise RetrievalError("INCOMPLETE_SNAPSHOT", "required source/space work is missing")
        certificate, current = self._watermark(captured, strict=True)
        if not current:
            raise RetrievalError("INCOMPLETE_SNAPSHOT", "source inventory watermark is stale")
        snapshot = captured | {"certificate": certificate}
        snapshot_id = identity("snapshot", snapshot)
        self._recheck(captured, profile)
        final, current = self._watermark(captured, strict=True)
        if final != certificate or not current:
            raise RetrievalError(
                "INCOMPLETE_SNAPSHOT", "authority changed during snapshot publication"
            )
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            serving = root(tx, corpus_id)
            corpus = tx.get(corpus_id, "corpus", corpus_id)
            if (
                serving["state"] != "ready"
                or serving["version"] != captured["version"]
                or corpus["revision"] != captured["membership_revision"]
            ):
                raise RetrievalError("CONFLICT", "corpus changed while publishing snapshot")
            tx.put(corpus_id, "snapshot", snapshot_id, snapshot)
        return snapshot_id

    def search(
        self,
        corpus_id,
        profile,
        queries,
        *,
        limit=20,
        filters=(),
        snapshot_id=None,
        require_current=False,
    ):
        if not 1 <= limit <= 500:
            raise ValueError("query limit exceeds bounds")
        if set(queries) != set(profile.spaces):
            raise RetrievalError("INCOMPATIBLE_SPACE", "query must identify every profile space")
        predicate(filters)  # Validate every expression before backend/model work.
        vectors = {}
        for space_id, values in queries.items():
            space: EmbeddingSpace | None = self.spaces.get(space_id)
            if space is None or "query" not in space.roles:
                raise RetrievalError("INCOMPATIBLE_SPACE", "query space is not enabled")
            vectors[space_id] = space.vector(values)
        captured = self._capture(corpus_id, profile)
        certificate, current = self._watermark(
            captured, strict=bool(snapshot_id or require_current)
        )
        if snapshot_id:
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                snapshot = tx.get(corpus_id, "snapshot", snapshot_id)
            if snapshot != captured | {"certificate": certificate} or not current:
                raise RetrievalError(
                    "INCOMPLETE_SNAPSHOT",
                    "snapshot/profile or authority certificate is unavailable",
                )
        if require_current and (not current or self._missing(captured)):
            raise RetrievalError(
                "STALE_SOURCE", "current complete serving watermark is unavailable"
            )
        per_space = min(
            getattr(self.index, "candidate_limit", 4096),
            profile.candidate_budget // len(profile.spaces),
        )
        if per_space < 1:
            raise RetrievalError("BUDGET_EXHAUSTED", "candidate budget cannot cover spaces")
        channels, sources, serving_artifacts = {}, [], set()
        for space_id in profile.spaces:
            if not captured["spaces"][space_id]["vectors"]:
                channels[space_id] = []
                continue
            hits = self.index.search_corpus(
                corpus_id,
                self.spaces[space_id],
                vectors[space_id],
                limit=per_space,
                filters=filters,
            )
            if (
                len(hits) > per_space
                or len({h.artifact.id for h in hits}) != len(hits)
                or any(
                    h.artifact.space_id != space_id
                    or not math.isfinite(h.score)
                    or not all(f.matches(h.artifact.representation.source) for f in filters)
                    for h in hits
                )
            ):
                raise RetrievalError(
                    "INVALID_BACKEND_RESULT", "index violated compact serving contract"
                )
            with self.lifecycle.registry.transaction(corpus_id) as tx:
                for hit in hits:
                    ref = hit.artifact
                    if tx.get(corpus_id, "artifact", ref.id) != asdict(ref):
                        raise RetrievalError(
                            "INVALID_BACKEND_RESULT", "candidate provenance differs from receipt"
                        )
                    entry = (
                        tx.get(corpus_id, "serving_source", ref.representation.source.key) or {}
                    ).get(space_id)
                    if (
                        entry
                        and entry.get("counted")
                        and entry["source_id"] == ref.representation.source.id
                        and any(raw["id"] == ref.id for raw in entry["artifacts"])
                    ):
                        serving_artifacts.add(ref.id)
            channels[space_id] = hits
            sources.extend(hit.artifact.representation.source for hit in hits)
        eligible = self._eligible(corpus_id, sources)
        final = self._eligible(corpus_id, sources)
        rejected = any(source.id not in final for source in sources) or any(
            hit.artifact.id not in serving_artifacts for hits in channels.values() for hit in hits
        )
        after, still_current = self._watermark(
            captured, strict=bool(snapshot_id or require_current)
        )
        self._recheck(captured, profile)
        if (snapshot_id or require_current) and (
            after != certificate or not still_current or rejected
        ):
            raise RetrievalError("INCOMPLETE_SNAPSHOT", "source eligibility changed during search")
        results = {}
        for space_id, hits in channels.items():
            seen = set()
            rank = 0
            for hit in sorted(hits, key=lambda h: (-h.score, h.artifact.id)):
                ref, representation = hit.artifact, hit.artifact.representation
                if representation.source.id not in final or ref.id not in serving_artifacts:
                    continue
                group = (
                    representation.source.key if profile.group_by == "source" else representation.id
                )
                if group in seen:
                    continue
                seen.add(group)
                rank += 1
                result = results.setdefault(group, {"id": group, "score": 0.0, "matches": []})
                result["score"] += 1 / (profile.rrf_constant + rank)
                import json

                result["matches"].append(
                    {
                        "artifact_id": ref.id,
                        **production(ref),
                        "representation_id": representation.id,
                        "source": asdict(representation.source),
                        "space_id": space_id,
                        "locator": json.loads(representation.locator_json),
                        "rank": rank,
                        "score": hit.score,
                    }
                )
        missing = self._missing(captured)
        return {
            "items": sorted(results.values(), key=lambda r: (-r["score"], r["id"]))[:limit],
            "profile_id": profile.id,
            "manifest_id": captured["manifest_id"],
            "snapshot_id": snapshot_id,
            "historical": False,
            "membership_revision": captured["membership_revision"],
            "source_watermark": captured["source_watermark"],
            "coverage": {
                "source_count": captured["source_count"],
                "eligible_sources": captured["source_count"],
                "missing_source_spaces": missing,
                "searchable_vectors": sum(e["vectors"] for e in captured["spaces"].values()),
            },
            "partial": bool(
                missing
                or rejected
                or eligible != final
                or not current
                or not still_current
                or certificate != after
            ),
            "truncated": any(len(hits) == per_space for hits in channels.values()),
            "fusion": "reciprocal_rank_fusion",
        }
