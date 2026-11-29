# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"Deterministic assertions over public catalog, GKB, media and job contracts."

from __future__ import annotations

import hashlib
import math
import time
from datetime import datetime

import httpx

from geonemo.client.artifacts import ArtifactDraft, KnowledgeArtifact, Source
from geonemo.client.catalog import (
    CatalogBrowseRequest,
    CatalogFacetRequest,
    CatalogRecordBatchRequest,
    CatalogSearchRequest,
)
from geonemo.client.catalog_scan import CatalogScanRequest
from geonemo.client.gkb import (
    GkbBrowseRequest,
    GkbMapRequest,
    GkbRelationshipRequest,
    GkbSearchRequest,
    GkbTimelineRequest,
)
from geonemo.client.retrieval import (
    RetrievalJobAction,
    RetrievalJobCreate,
    RetrievalSearch,
)
from geonemo.packs.maritime.client.ship import DETECTION
from geonemo.packs.maritime.client.ship import digest as ship_digest
from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef
from geonemo.reference.application.monitoring.client.telemetry import ErrorRecord, OperationalEvent

from .runner import Unavailable, paginate, require
from .state import CheckFailed, Incomplete, digest
from .transport import MeasuredTransport, wire


def finite(vector, dimension):
    require(
        len(vector) == dimension and all(math.isfinite(v) for v in vector),
        "vector_dimension_or_finiteness",
    )


class ServiceScenarios:
    def __init__(self, runner):
        self.r, self.api, self.m = runner, runner.api, runner.manifest

    def functions(self):
        return {
            "discovery": self.discovery,
            "access": self.access,
            "catalog": self.catalog,
            "media": self.media,
            "gkb-read": self.gkb_read,
            "observability": self.observability,
            "gkb": self.gkb,
            "embeddings": self.embeddings,
            "clay": self.clay,
            "vessels": self.vessels,
            "telemetry": self.telemetry,
        }

    def discovery(self):
        document = self.api.json("GET", "/v1/discovery")
        require(document["api_version"] == "v1", "discovery_api_version")
        routes = {
            path
            for capability in document["capabilities"]
            if capability["available"]
            for path in capability.get("routes", [])
        }
        for path in ("/v1/health/ready", "/v1/catalog/search", "/v1/gkb/artifacts"):
            require(path in routes, "required_discovery_route")
        record = None
        if self.m.fixtures:
            fixture = self.m.fixtures[0]
            record = {"collection": fixture.collection, "record_id": fixture.records[0].id}
        mcp = self.api.mcp(record=record)
        require(
            {"catalog_get_record", "catalog_search", "gkb_get_artifact", "gkb_publish"}
            <= set(mcp["tools"]),
            "required_mcp_tool",
        )
        return {
            "api_version": document["api_version"],
            "server_version": document["server_version"],
            "mcp": mcp,
        }

    def access(self):
        with httpx.Client(
            transport=MeasuredTransport(self.api.inner_factory(), self.api.budget)
        ) as anonymous:
            response = anonymous.get(
                self.m.target.api_url + "/v1/auth/me", timeout=self.m.limits.request_timeout
            )
            require(response.status_code in {401, 403}, "protected_read_without_auth")
        validation = self.api.json("POST", "/v1/gkb/artifacts/validate", {"markdown": "invalid"})
        require(
            validation.get("valid") is False and bool(validation.get("errors")),
            "malformed_markdown_validation",
        )
        try:
            self.api.json(
                "POST",
                "/v1/catalog/records",
                {"collection": "invalid-fixture", "limit": 0},
                expected=True,
            )
        except Exception as exc:
            require(getattr(exc, "status_code", None) in {400, 422}, "malformed_request_status")
        else:
            raise CheckFailed("malformed_request_accepted")
        return {"anonymous_protected_read": "denied", "malformed_request": "rejected"}

    def catalog(self):
        counts = {}
        for fixture in self.m.fixtures:
            browse = paginate(
                lambda cursor, fixture=fixture: self.api.read(
                    lambda c, fixture=fixture: c.catalog.browse(
                        CatalogBrowseRequest(collection=fixture.collection, limit=1, cursor=cursor)
                    )
                ),
                maximum=fixture.expected_count,
            )
            scan = paginate(
                lambda cursor, fixture=fixture: self.api.read(
                    lambda c, fixture=fixture: c.catalog.scan(
                        CatalogScanRequest(collection=fixture.collection, limit=1, cursor=cursor)
                    )
                ),
                maximum=fixture.expected_count,
            )
            require(
                {r["id"] for r in browse} == {r["id"] for r in scan}, "catalog_scan_browse_disagree"
            )
            search = paginate(
                lambda cursor, fixture=fixture: self.api.read(
                    lambda c, fixture=fixture: c.catalog.search(
                        CatalogSearchRequest(
                            collection=fixture.collection,
                            filters=fixture.filters,
                            bbox=fixture.bbox,
                            when_from=fixture.when_from,
                            when_to=fixture.when_to,
                            cursor=cursor,
                            limit=1,
                        )
                    )
                ),
                maximum=fixture.expected_count,
            )
            if fixture.expected_search_ids is not None:
                require(
                    {r["id"] for r in search} == set(fixture.expected_search_ids),
                    "catalog_search_coverage",
                )
            batch = self.api.read(
                lambda c, fixture=fixture: c.catalog.get_records(
                    CatalogRecordBatchRequest(
                        collection=fixture.collection, ids=tuple(r.id for r in fixture.records)
                    )
                )
            )
            require(
                not batch["missing_ids"]
                and {r["id"] for r in batch["items"]} == {r.id for r in fixture.records},
                "catalog_batch_identity",
            )
            stats = self.api.read(
                lambda c, fixture=fixture: c.catalog.collection_stats(fixture.collection)
            )
            require(stats["record_count"] == fixture.expected_count, "catalog_stats_count")
            fields = self.api.read(
                lambda c, fixture=fixture: c.catalog.metadata_fields(fixture.collection)
            )
            facet_fields = tuple(
                f["name"] for f in fields["items"] if f["name"] in {"sensor", "platform", "product"}
            )
            if facet_fields:
                self.api.read(
                    lambda c, facet_fields=facet_fields, fixture=fixture: c.catalog.facets(
                        CatalogFacetRequest(
                            collection=fixture.collection, fields=facet_fields, limit=5
                        )
                    )
                )
            counts[fixture.collection] = {
                "browse": len(browse),
                "scan": len(scan),
                "search": len(search),
            }
        return counts

    def media(self):
        evidence = []
        for fixture in self.m.fixtures:
            for record in fixture.records:
                if not record.media:
                    continue
                inspect = self.api.read(
                    lambda c, fixture=fixture, record=record: c.media.inspect(
                        fixture.collection, record.id, asset=record.asset
                    )
                )
                require(
                    inspect["collection"] == fixture.collection
                    and inspect["record_id"] == record.id,
                    "media_identity",
                )
                require(inspect["contract_version"].split(".")[0] == "2", "media_contract")
                if record.georeferencing:
                    require(
                        inspect["georeferencing"]["method"] == record.georeferencing,
                        "media_georeferencing_method",
                    )
                source = {
                    "collection": fixture.collection,
                    "id": record.id,
                    "georeferencing": inspect["georeferencing"]["method"],
                }
                if record.product_manifest:
                    manifest = self.api.read(
                        lambda c, fixture=fixture, record=record: c.media.product_manifest(
                            fixture.collection, record.id, page_size=2
                        )
                    )
                    require(manifest["record_id"] == record.id, "manifest_identity")
                    source["inventory_sha256"] = manifest["inventory_sha256"]
                    source["tree_sha256"] = manifest["tree_sha256"]
                    previous = self.r.ledger.meta("media:" + fixture.collection + ":" + record.id)
                    require(previous is None or previous == source, "media_source_changed")
                    self.r.ledger.save("media:" + fixture.collection + ":" + record.id, source)
                size = record.window_size
                require(
                    record.x + size <= inspect["width"] and record.y + size <= inspect["height"],
                    "media_window_fixture_bounds",
                )
                self.api.read(
                    lambda c, fixture=fixture, record=record: c.media.pixel(
                        fixture.collection, record.id, x=record.x, y=record.y, asset=record.asset
                    )
                )
                self.api.read(
                    lambda c, fixture=fixture, record=record: c.media.histogram(
                        fixture.collection, record.id, bins=16, asset=record.asset
                    )
                )
                for operation in (
                    lambda c, fixture=fixture, record=record: c.media.preview(
                        fixture.collection, record.id, max_width=256, asset=record.asset
                    ),
                    lambda c, fixture=fixture, inspect=inspect, record=record: c.media.tile(
                        fixture.collection,
                        record.id,
                        z=inspect["max_level"],
                        x=0,
                        y=0,
                        asset=record.asset,
                    ),
                    lambda c, fixture=fixture, record=record: c.media.download(
                        fixture.collection,
                        record.id,
                        byte_range=(0, 1023),
                        max_bytes=1024,
                        asset=record.asset,
                    ),
                ):
                    content = self.api.read(operation)
                    # Binary client results carry their checked digest and source identity.
                    if record.asset:
                        require(content.asset_id == record.asset, "media_binary_asset_identity")
                    require(
                        hashlib.sha256(content.content).hexdigest() == content.sha256,
                        "media_binary_hash",
                    )
                if inspect["georeferencing"]["method"] != "unsupported":
                    content = self.api.read(
                        lambda c, fixture=fixture, record=record, size=size: (
                            c.media.georeferenced_window(
                                fixture.collection,
                                record.id,
                                x=record.x,
                                y=record.y,
                                width=size,
                                height=size,
                                max_bytes=1024 * 1024,
                                asset=record.asset,
                            )
                        )
                    )
                    require(
                        content.content[:4] in {b"II*\x00", b"MM\x00*"}, "georeferenced_window_tiff"
                    )
                else:
                    try:
                        self.api.read(
                            lambda c, fixture=fixture, record=record, size=size: (
                                c.media.georeferenced_window(
                                    fixture.collection,
                                    record.id,
                                    x=record.x,
                                    y=record.y,
                                    width=size,
                                    height=size,
                                )
                            )
                        )
                    except Exception as exc:
                        require(
                            getattr(exc, "status_code", None) in {409, 422},
                            "unsupported_georeferencing_status",
                        )
                    else:
                        raise CheckFailed("unsupported_georeferencing_accepted")
                evidence.append(source)
        if not evidence:
            raise Unavailable("media_fixtures_missing")
        return {"sources": evidence}

    def gkb_read(self):
        page = self.api.read(
            lambda c: c.gkb.catalog_page(GkbBrowseRequest(project_id=self.r.project, limit=5))
        )
        for identifier in self.m.gkb_artifact_ids:
            artifact = self.api.client.gkb.get(identifier)
            require(artifact is not None, "configured_gkb_artifact_missing")
            require(
                KnowledgeArtifact.parse(artifact.markdown).content_hash == artifact.content_hash,
                "canonical_hash",
            )
        self.api.read(lambda c: c.gkb.project_summaries())
        return {
            "configured_exact_reads": len(self.m.gkb_artifact_ids),
            "browse_freshness": page.get("freshness"),
        }

    def artifact(self, name, *, summary=None, evidence=(), derived_from=(), extensions=None):
        identifier = "gkb_dt_" + digest([self.r.run_id, name])[:32]
        return KnowledgeArtifact.from_draft(
            ArtifactDraft(
                artifact_id=identifier,
                project_id=self.r.project,
                kind="observation",
                title="Deployment test " + self.r.run_id + " " + name,
                summary=summary or "Synthetic deployment acceptance evidence.",
                source=Source("deployment-test", "1"),
                confidence=1.0,
                finding=summary or "Synthetic fixture; this is not an operational observation.",
                created_at=datetime.fromisoformat(self.r.ledger.meta("created_at")),
                evidence=list(evidence),
                derived_from=list(derived_from),
                tags=["deployment-test", self.r.run_id],
                run={"id": self.r.run_id},
                extensions=extensions or {},
                geometry={"type": "Point", "coordinates": [0, 0]},
            )
        )

    def publish(self, name, artifact):
        validation = self.api.read(lambda c: c.gkb.validate(artifact))
        require(validation["valid"], "gkb_artifact_validation")
        key = self.r.key("publish:" + name)
        receipt = self.api.submit(
            key,
            "publication",
            {"markdown": artifact.markdown},
            lambda k: self.api.client.gkb.contribute_artifact(artifact, idempotency_key=k),
            resource=lambda v: v["artifact_id"],
        )
        require(receipt["content_hash"] == artifact.content_hash, "gkb_receipt_hash")
        readback = self.api.client.gkb.get(receipt["artifact_id"])
        require(
            readback is not None and readback.content_hash == artifact.content_hash,
            "gkb_canonical_readback",
        )
        return receipt

    def gkb(self):
        first = self.artifact("baseline")
        receipt = self.publish("baseline", first)
        replay = self.api.read(
            lambda c: c.gkb.contribute_artifact(
                first, idempotency_key=self.r.key("publish:baseline")
            )
        )
        require(
            replay["artifact_id"] == receipt["artifact_id"]
            and replay["content_hash"] == receipt["content_hash"],
            "gkb_idempotent_replay",
        )
        started = time.monotonic()
        second = self.artifact("derived", derived_from=[first.artifact_id])
        self.publish("derived", second)
        page = self.r.wait(
            lambda: self.api.read(
                lambda c: c.gkb.catalog_page(GkbBrowseRequest(project_id=self.r.project, limit=100))
            ),
            lambda p: (
                {first.artifact_id, second.artifact_id} <= {r["artifact_id"] for r in p["rows"]}
            ),
            code="gkb_projection_visibility",
        )
        projection_seconds = time.monotonic() - started
        navigation = self.r.ledger.meta("gkb-navigation")
        if navigation is None:
            snapshot_ids = {row["artifact_id"] for row in page["rows"]}
            pinned = self.api.read(
                lambda c: c.gkb.catalog_page(GkbBrowseRequest(project_id=self.r.project, limit=1))
            )
            require(bool(pinned["next_cursor"]), "gkb_snapshot_cursor_missing")
            generation = self.r.ledger.meta("gkb-concurrent-generation", 0)
            name = "concurrent-" + str(generation)
            if self.r.ledger.operation(self.r.key("publish:" + name)):
                generation += 1
                name = "concurrent-" + str(generation)
            self.r.ledger.save("gkb-concurrent-generation", generation)
            added = self.artifact(name)
            self.publish(name, added)
            rows = paginate(
                lambda cursor: (
                    pinned
                    if cursor is None
                    else self.api.read(
                        lambda c: c.gkb.catalog_page(
                            GkbBrowseRequest(project_id=self.r.project, limit=1, cursor=cursor)
                        )
                    )
                ),
                items="rows",
                identity="artifact_id",
                maximum=self.m.limits.max_publications,
            )
            require(
                {row["artifact_id"] for row in rows} == snapshot_ids
                and added.artifact_id not in snapshot_ids,
                "gkb_cursor_commit_prefix",
            )
            navigation = {"pinned_rows": len(rows), "concurrent_artifact_id": added.artifact_id}
            self.r.ledger.save("gkb-navigation", navigation)
        self.api.read(
            lambda c: c.gkb.map_page(
                GkbMapRequest(
                    project_id=self.r.project, limit=5, viewport_boxes=((-180, -90, 180, 90),)
                )
            )
        )
        self.api.read(
            lambda c: c.gkb.timeline_overview(
                GkbTimelineRequest(project_id=self.r.project, limit=5)
            )
        )
        relationships = self.api.read(
            lambda c: c.gkb.relationships(
                GkbRelationshipRequest(
                    project_id=self.r.project, artifact_ids=[first.artifact_id, second.artifact_id]
                )
            )
        )
        lexical = self.r.wait(
            lambda: self.api.read(
                lambda c: c.gkb.structured_search_page(
                    GkbSearchRequest(
                        project_id=self.r.project, text=self.r.run_id, ranking="lexical", limit=5
                    )
                )
            ),
            lambda p: any(h["artifact_id"] == first.artifact_id for h in p["hits"]),
            code="gkb_search_visibility",
        )
        hybrid = self.semantic_search()
        warnings = []
        return {
            "artifact_ids": [first.artifact_id, second.artifact_id],
            "projection_visibility_seconds": projection_seconds,
            "navigation": navigation,
            "lexical_path": lexical["access_path"],
            "shared_retrieval_manifest": hybrid["manifest_id"],
            "hybrid_warnings": warnings,
            "relationships": relationships,
        }

    def semantic_search(self):
        fixture = self.m.retrieval.get("gkb")
        if fixture is None or not fixture.query_artifact_id:
            raise Unavailable("shared_gkb_retrieval_fixture_missing")
        query = RetrievalSearch(
            corpus_id=fixture.corpus_id,
            profile_id=fixture.profile_id,
            queries={
                fixture.space_id: {"kind": "artifact", "artifact_id": fixture.query_artifact_id}
            },
            require_current=True,
            limit=5,
        )
        return self.r.wait(
            lambda: self.api.read(lambda c: c.retrieval.search(query)),
            lambda page: (
                bool(page["items"])
                and page["coverage"]["missing_source_spaces"] == 0
                and not page["partial"]
            ),
            timeout=min(self.m.limits.operation_timeout, self.m.limits.telemetry_timeout),
            code="gkb_semantic_not_demonstrated",
        )

    def embedding_job(self, name, fixture, setup, kind, *, reembed=False):
        family = next((key for key, value in self.m.setups.items() if value.id == setup.id), None)
        selected = self.m.retrieval.get(family)
        if selected is None:
            raise Unavailable("shared_retrieval_fixture_missing")
        key = self.r.key("shared-embedding:" + name)
        body = RetrievalJobCreate(
            source_key=selected.source_key,
            space_id=selected.space_id,
            execution_setup_id=setup.id,
            idempotency_key=key,
        )
        return self.api.submit(
            key,
            "embedding",
            wire(body) | {"corpus_id": selected.corpus_id},
            lambda _: self.api.client.retrieval.submit(selected.corpus_id, body),
            resource=lambda value: value["corpus_id"] + "/" + value["id"],
        )

    def finish_job(self, job, setup, *, pause=False):
        corpus, identifier = job["corpus_id"], job["id"]
        if pause and job["state"] not in {"completed", "cancelled", "failed"}:
            self.api.read(
                lambda c: c.retrieval.action(corpus, identifier, RetrievalJobAction(action="pause"))
            )
            paused = self.api.read(lambda c: c.retrieval.job(corpus, identifier))
            require(paused["state"] == "paused", "embedding_pause_not_observed")
            # Never authorize retry_ambiguous implicitly during qualification.
            self.api.read(
                lambda c: c.retrieval.action(
                    corpus, identifier, RetrievalJobAction(action="resume")
                )
            )
        elif pause:
            raise Incomplete("embedding_pause_not_observed")
        value = self.r.wait(
            lambda: self.api.read(lambda c: c.retrieval.job(corpus, identifier)),
            lambda row: row["state"] in {"completed", "cancelled", "failed", "paused"},
            code="shared_embedding_job_deadline",
        )
        if value["state"] == "paused":
            raise Incomplete("shared_embedding_requires_explicit_admission")
        require(value["state"] == "completed", "shared_embedding_job_failed")
        require(bool(value["artifact_ids"]), "shared_embedding_originals_missing")
        self.r.ledger.resource_status("embedding", corpus + "/" + identifier, "terminal")
        return value

    def verify_vectors(self, corpus, space, dimension, *, artifact_ids, profile_id):
        artifact = self.api.read(
            lambda c: c.retrieval.artifact(corpus, artifact_ids[0], require_current=True)
        )
        require(artifact["space_id"] == space, "stored_vector_space")
        finite(artifact["values"], dimension)
        require(
            artifact["source"]["revision"]
            and artifact["content_digest"]
            and artifact["vector_digest"],
            "shared_source_provenance",
        )
        import struct

        checksum = hashlib.sha256(
            struct.pack("<" + str(dimension) + "f", *artifact["values"])
        ).hexdigest()
        require(checksum == artifact["vector_digest"], "shared_original_checksum")
        query = RetrievalSearch(
            corpus_id=corpus,
            profile_id=profile_id,
            queries={space: {"kind": "artifact", "artifact_id": artifact_ids[0]}},
            limit=5,
            require_current=True,
        )
        found = self.api.read(lambda c: c.retrieval.search(query))
        require(
            found["coverage"]["missing_source_spaces"] == 0
            and not found["partial"]
            and found["items"],
            "shared_search_coverage_missing",
        )
        return {
            "corpus_id": corpus,
            "space_id": space,
            "dimension": dimension,
            "artifact_id": artifact_ids[0],
            "vector_digest": checksum,
        }

    def _shared_embedding(self, name):
        selected = self.m.retrieval.get(name)
        if selected is None:
            raise Unavailable("shared_retrieval_fixture_missing")
        setup = self.m.setups[name]
        contracts = self.api.read(lambda c: c.retrieval.contracts())
        space = next((row for row in contracts["spaces"] if row["id"] == selected.space_id), None)
        require(
            space is not None and space["dimension"] == setup.dimension, "shared_space_contract"
        )
        if setup.model_revision:
            require(space["weights_digest"] == setup.model_revision, "shared_model_revision")
        if setup.checkpoint_sha256:
            require(space["weights_digest"] == setup.checkpoint_sha256, "shared_checkpoint")
        job = self.embedding_job(name, None, setup, None)
        # Replay the identical captured request; this never creates another invocation.
        replay = self.embedding_job(name, None, setup, None)
        require(replay["id"] == job["id"], "shared_job_replay_identity")
        completed = self.finish_job(job, setup)
        return {
            "job_id": completed["id"],
            **self.verify_vectors(
                selected.corpus_id,
                selected.space_id,
                setup.dimension,
                artifact_ids=completed["artifact_ids"],
                profile_id=selected.profile_id,
            ),
        }

    def embeddings(self):
        return {name: self._shared_embedding(name) for name in ("text", "imagery")}

    def clay(self):
        return self._shared_embedding("clay")

    def vessels(self, *, namespace="vessel"):
        results = []
        for sensor in self.m.required_sensors:
            fixture, record = next(
                (f, r) for f in self.m.fixtures for r in f.records if r.sensor == sensor
            )
            source = CollectionRecordRef(collection=fixture.collection, record_id=record.id)
            start = (
                self.api.client.vessel_detection.start_sentinel1
                if sensor == "sentinel-1"
                else self.api.client.vessel_detection.start_sentinel2
            )
            key = self.r.key(namespace + ":" + sensor)
            run = self.api.submit(
                key,
                "detection",
                wire(source),
                lambda k, source=source, start=start: start(source, idempotency_key=k),
                resource=lambda v: v["id"],
            )
            replay = wire(start(source, idempotency_key=key))
            require(run["id"] == replay["id"], "detection_idempotent_replay")
            terminal = self.r.wait(
                lambda run=run: self.api.read(
                    lambda c, run=run: c.vessel_detection.get_status(run["id"])
                ),
                lambda v: v["status"] in {"succeeded", "failed", "cancelled"},
                code="detection_deadline",
            )
            self.r.ledger.resource_status("detection", run["id"], "terminal")
            self.r.ledger.event(
                "detection_outcome",
                {
                    "run_id": run["id"],
                    "sensor": sensor,
                    "status": terminal["status"],
                    "error_code": (terminal.get("error") or {}).get("code"),
                    "retryable": (terminal.get("error") or {}).get("retryable"),
                },
            )
            require(terminal["status"] == "succeeded", "detection_failed")
            require(terminal["source"] == wire(source), "detection_source_identity")
            cancel_key = self.r.key(namespace + ":cancel:" + sensor)
            probe = self.api.submit(
                cancel_key,
                "detection",
                wire(source),
                lambda k, source=source, start=start: start(source, idempotency_key=k),
                resource=lambda v: v["id"],
            )
            self.api.read(lambda c, probe=probe: c.vessel_detection.cancel(probe["id"]))
            cancelled = self.r.wait(
                lambda probe=probe: self.api.read(
                    lambda c, probe=probe: c.vessel_detection.get_status(probe["id"])
                ),
                lambda v: v["status"] in {"succeeded", "failed", "cancelled"},
                code="detection_cancel_deadline",
            )
            require(cancelled["status"] == "cancelled", "detection_cancellation_not_demonstrated")
            self.r.ledger.resource_status("detection", probe["id"], "terminal")
            pages = []

            def fetch(cursor, pages=pages, run=run):
                page = self.api.read(
                    lambda c, run=run: c.vessel_detection.get_result(
                        run["id"], limit=2, cursor=cursor
                    )
                )
                if pages:
                    require(
                        all(
                            page[k] == pages[0][k]
                            for k in ("source", "provenance", "total", "sensor", "run_id")
                        ),
                        "detection_page_provenance",
                    )
                pages.append(page)
                return page

            candidates = paginate(fetch, items="detections", maximum=50000)
            require(len(candidates) == pages[0]["total"], "detection_candidate_coverage")
            report = self.api.read(lambda c, run=run: c.vessel_detection.render_report(run["id"]))
            require(report["run_id"] == run["id"], "report_run_identity")
            resources = {r["name"]: r for r in report["resources"]}
            require({"report.html", "overview.png"} <= set(resources), "report_resources_missing")
            for name, resource in resources.items():
                payload = self.api.client.vessel_detection.get_report_artifact(run["id"], name)
                require(
                    len(payload) == resource["byte_size"]
                    and hashlib.sha256(payload).hexdigest() == resource["sha256"],
                    "report_resource_integrity",
                )
                if name == "overview.png":
                    require(payload.startswith(b"\x89PNG\r\n\x1a\n"), "report_png")
                if name == "report.html":
                    require(b"<html" in payload.lower(), "report_html")
            aggregate = {
                k: pages[0][k]
                for k in (
                    "run_id",
                    "sensor",
                    "source",
                    "total",
                    "limitations",
                    "provenance",
                    "completed_at",
                )
            }
            aggregate["detections"] = candidates
            extension = {
                **aggregate,
                "service_result_schema": pages[0]["schema_version"],
                "analysis_digest": ship_digest(
                    {**aggregate, "schema_version": pages[0]["schema_version"]}
                ),
                "page_digests": [ship_digest(p) for p in pages],
            }
            artifact = self.artifact(
                namespace + "-" + sensor,
                summary=(
                    f"Test evidence: {len(candidates)} retained vessel candidates; "
                    "detector scores are not calibrated probabilities."
                ),
                extensions={DETECTION: extension},
            )
            receipt = self.publish(namespace + "-" + sensor, artifact)
            self.r.ledger.resource_status("detection", run["id"], "terminal")
            results.append(
                {
                    "sensor": sensor,
                    "run_id": run["id"],
                    "candidates": len(candidates),
                    "started_at": terminal["started_at"],
                    "completed_at": terminal["completed_at"],
                    "resources": len(resources),
                    "artifact_id": receipt["artifact_id"],
                    "cancelled_run_id": probe["id"],
                    "provenance": aggregate["provenance"],
                }
            )
        return {"runs": results}

    def telemetry(self):
        event = OperationalEvent.create(
            project_id=self.r.project,
            component="deployment-test",
            service_id="deployment-test",
            outcome="synthetic",
            message="Synthetic deployment test event",
            operation="acceptance",
            event_type="deployment-test.acceptance.v1",
        )
        error = ErrorRecord.create(
            project_id=self.r.project,
            component="deployment-test",
            severity="warning",
            exception_type="SyntheticDeploymentTest",
            operation="synthetic-error",
            message="Synthetic deployment test error",
        )
        saved = self.r.ledger.meta("telemetry-records")
        if saved is None:
            saved = {"event": wire(event), "error": wire(error)}
            self.r.ledger.save("telemetry-records", saved)
        event = OperationalEvent.model_validate(saved["event"])
        error = ErrorRecord.model_validate(saved["error"])
        self.api.submit(
            self.r.key("telemetry-event"),
            "telemetry",
            wire(event),
            lambda _: self.api.client.telemetry.ingest_event(event),
        )
        self.api.submit(
            self.r.key("telemetry-error"),
            "telemetry",
            wire(error),
            lambda _: self.api.client.telemetry.ingest_error(error),
        )
        actual_event = self.api.read(lambda c: c.telemetry.get_event(event.id))
        actual_error = self.api.read(lambda c: c.telemetry.get_error(error.id))
        require(
            actual_event is not None and actual_event["project_id"] == self.r.project,
            "telemetry_event_readback",
        )
        require(
            actual_error is not None and actual_error["project_id"] == self.r.project,
            "telemetry_error_readback",
        )
        return {"event_id": event.id, "error_id": error.id}

    def observability(self):
        status = self.api.json("GET", "/v1/status")
        require(not status["monitor_stale"], "health_monitor_stale")
        self.api.json("GET", "/v1/status/incidents", params={"limit": 5})
        for endpoint in ("errors", "events"):
            self.api.json(
                "GET",
                "/v1/telemetry/" + endpoint,
                params={"project_id": self.r.project, "limit": 5},
            )
        return {"monitor_stale": status["monitor_stale"], "services": len(status["services"])}
