# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped GeoNemo capabilities exposed by the local stdio MCP server."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote

from geonemo_services_client import KnowledgeArtifact, draft_from_dict, stable_artifact_id

from .native import (
    COLLECTION_TOOLS,
    SHIP_TOOLS,
    SUPPORTED_TOOLS,
    VESSEL_REPORT_SKILLS,
    VESSEL_TOOL_SKILLS,
)
from .providers import ProviderError, VisionProvider
from .services import GeoNemoServicesAdapter, MediaAsset
from .skills import ScriptArtifact, ScriptRunner, SkillCatalog, SkillDefinition, SkillError


@dataclass(frozen=True, slots=True)
class BridgeScope:
    """Immutable authority assigned when the local MCP process is created."""

    project_id: str
    collections: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    skills: tuple[str, ...]
    run_id: str
    skills_commit: str
    agent_name: str
    agent_revision: str
    instance_id: str | None = None
    workflow_id: str | None = None
    execution_contract: str | None = None
    capabilities: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.project_id or len(self.project_id) > 128:
            raise ValueError("project_id must be bounded non-empty text")
        if not self.run_id or len(self.run_id) > 256:
            raise ValueError("run_id must be bounded non-empty text")
        if (
            len(self.collections) > 32
            or len(set(self.collections)) != len(self.collections)
            or any(not item or len(item) > 128 for item in self.collections)
        ):
            raise ValueError("collections must contain at most 32 unique bounded names")
        if (
            len(self.datasets) > 32
            or len(set(self.datasets)) != len(self.datasets)
            or any(
                not isinstance(item, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", item)
                for item in self.datasets
            )
        ):
            raise ValueError("datasets must contain at most 32 unique bounded names")
        if (
            not self.allowed_tools
            or len(self.allowed_tools) > len(SUPPORTED_TOOLS)
            or len(set(self.allowed_tools)) != len(self.allowed_tools)
            or not set(self.allowed_tools).issubset(SUPPORTED_TOOLS)
        ):
            raise ValueError("allowed_tools must be a unique non-empty supported tool subset")
        if (
            not self.skills
            or len(self.skills) > 64
            or len(set(self.skills)) != len(self.skills)
            or any(not item or len(item) > 128 for item in self.skills)
        ):
            raise ValueError("skills must contain unique bounded names")
        if set(self.allowed_tools).intersection(COLLECTION_TOOLS) and not self.collections:
            raise ValueError("collection tools require at least one collection")
        if (
            set(self.allowed_tools).intersection(SHIP_TOOLS)
            and "geonemo-ship-analysis" not in self.skills
        ):
            raise ValueError("ship tools require the geonemo-ship-analysis skill")
        if (
            "render_report" in self.allowed_tools
            and "geonemo-report-generation" not in self.skills
        ):
            raise ValueError("render_report requires the geonemo-report-generation skill")
        for tool, skill in VESSEL_TOOL_SKILLS.items():
            if tool in self.allowed_tools and skill and skill not in self.skills:
                raise ValueError(f"{tool} requires the {skill} skill")
        if "vessel_detection_render_report" in self.allowed_tools and not (
            VESSEL_REPORT_SKILLS.intersection(self.skills)
        ):
            raise ValueError("vessel_detection_render_report requires a vessel detection skill")
        if (
            "ship_finding_publish" in self.allowed_tools
            and "gkb_publish" not in self.allowed_tools
        ):
            raise ValueError("ship_finding_publish requires the gkb_publish authority")
        if not self.execution_contract and bool(self.instance_id) != bool(self.workflow_id):
            raise ValueError("managed scope requires both instance_id and workflow_id")
        if {"collection_work_get", "regional_discover", "regional_report_publish"}.intersection(
            self.allowed_tools
        ) and not self.workflow_id:
            raise ValueError("collection_work_get requires a v2 managed workflow scope")
        if {"agent_task_get", "agent_task_commit"}.intersection(self.allowed_tools) and (
            self.execution_contract != "geonemo-agent-execution/v1" or not self.instance_id
        ):
            raise ValueError("lifecycle tools require generic instance execution authority")
        if len(self.skills_commit) != 40:
            raise ValueError("skills_commit must be a full Git SHA")
        if not self.agent_name or not self.agent_revision:
            raise ValueError("agent identity must be non-empty")


@dataclass(frozen=True, slots=True)
class _StagedRaster:
    asset: MediaAsset
    record: dict[str, Any]


@dataclass(slots=True)
class _DetectionRun:
    preparation: dict[str, Any]
    tile_results: list[dict[str, Any]]
    provider: dict[str, str]
    finalized_analysis_id: str | None = None


class GeoNemoBridge:
    """Agent-scoped operations with only opaque, process-local transient handles."""

    def __init__(
        self,
        *,
        scope: BridgeScope,
        catalog: SkillCatalog,
        scripts: ScriptRunner,
        services: GeoNemoServicesAdapter,
        provider: VisionProvider | None,
        max_media_bytes: int,
    ) -> None:
        self.scope = scope
        self.tools = frozenset(scope.allowed_tools)
        self._skills = {name: catalog.activate(name) for name in scope.skills}
        self._scripts = scripts
        self._services = services
        self._provider = provider
        self._max_media_bytes = max_media_bytes
        self._saved_findings: dict[str, tuple[dict[str, Any], str]] = {}
        self._rasters: dict[str, _StagedRaster] = {}
        self._detector_runs: dict[str, _DetectionRun] = {}
        self._analyses: dict[str, dict[str, Any]] = {}

    @property
    def skill_digest(self) -> str:
        payload = json.dumps(
            {name: skill.digest for name, skill in sorted(self._skills.items())},
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    async def agent_task_get(
        self, task_id: str, assignment_token: str, lease_epoch: int
    ) -> dict[str, Any]:
        self._require("agent_task_get")
        from geonemo_services_client.agent_execution import TaskAssignment

        assignment = TaskAssignment(assignment_token=assignment_token, lease_epoch=lease_epoch)
        return await self._services.task_context(
            self.scope.project_id, self.scope.instance_id, task_id, assignment
        )

    async def agent_task_commit(
        self, task_id: str, assignment_token: str, lease_epoch: int, result: dict[str, Any]
    ) -> dict[str, Any]:
        self._require("agent_task_commit")
        from geonemo_services_client.agent_execution import TaskCommit

        # Authority comes from the fixed scope and assigned token, never result fields.
        commit = TaskCommit(
            **result, assignment_token=assignment_token, lease_epoch=lease_epoch
        )
        return await self._services.task_commit(
            self.scope.project_id, self.scope.instance_id, task_id, commit
        )

    async def catalog_scan(
        self,
        collection: str,
        cursor: str | None = None,
        filters: dict[str, Any] | None = None,
        region: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require("catalog_scan")
        self._collection(collection)
        page = await self._services.catalog_scan(
            self.scope.project_id, collection=collection, cursor=cursor, filters=filters or {}
        )
        if region is not None:
            selection = self._scripts.run(
                self._imagery(),
                "select_region_footprints",
                {
                    "region": region,
                    "records": [
                        {
                            "collection": collection,
                            "record_id": item["id"],
                            "geometry": item.get("geometry"),
                        }
                        for item in page["items"]
                    ],
                },
                subcommand="select",
            ).data
            selected = {item["record_id"] for item in selection["selected"]}
            page["items"] = [item for item in page["items"] if item["id"] in selected]
            page["unresolved"] = selection.get("unverified", selection.get("unresolved", []))
        return page

    async def sentinel_1_vessel_detection_start(
        self,
        collection: str,
        record_id: str,
        work_id: str | None = None,
        assignment_token: str | None = None,
    ) -> dict[str, Any]:
        return await self._vessel_start(
            "sentinel-1", collection, record_id, work_id, assignment_token
        )

    async def sentinel_2_vessel_detection_start(
        self,
        collection: str,
        record_id: str,
        work_id: str | None = None,
        assignment_token: str | None = None,
    ) -> dict[str, Any]:
        return await self._vessel_start(
            "sentinel-2", collection, record_id, work_id, assignment_token
        )

    async def _vessel_start(
        self,
        sensor: str,
        collection: str,
        record_id: str,
        work_id: str | None = None,
        assignment_token: str | None = None,
    ) -> dict[str, Any]:
        self._require(sensor.replace("-", "_") + "_vessel_detection_start")
        self._collection(collection)
        record_id = _text(record_id, "record_id", 4096)
        if self.scope.workflow_id or work_id is not None:
            assignment_token = self._assignment_token(assignment_token)
            work = await self._managed_work(work_id, "start_detection")
            if (work["collection"], work["record_id"], work["sensor"]) != (
                collection,
                record_id,
                sensor,
            ):
                raise PermissionError("detector source/sensor differs from assigned work")
            return await self._services.collection_work_start(
                self.scope.project_id,
                self.scope.instance_id,
                self.scope.workflow_id,
                work["id"],
                sensor=sensor,
                lease_epoch=work["lease_epoch"],
                assignment_token=assignment_token,
            )
        record = await self._services.catalog_record(
            self.scope.project_id, collection=collection, record_id=record_id
        )
        if (
            record is None
            or record.get("id") != record_id
            or record.get("collection") != collection
        ):
            raise SkillError("exact catalog source is unavailable or has changed identity")
        key = (
            "agent-vessel:"
            + hashlib.sha256(
                _bounded_json(
                    [self.scope.project_id, self.scope.run_id, sensor, collection, record_id],
                    8192,
                )
            ).hexdigest()
        )
        result = await self._services.vessel_start(
            self.scope.project_id,
            sensor=sensor,
            collection=collection,
            record_id=record_id,
            idempotency_key=key,
        )
        if self.scope.execution_contract:
            result["operation_id"] = f"detection:{self.scope.instance_id}:{result['id']}"
        return result

    async def _managed_work(
        self, work_id: str | None, stage: str | None = None
    ) -> dict[str, Any]:
        if not self.scope.instance_id or not self.scope.workflow_id:
            raise PermissionError("managed work requires immutable scope v2 identity")
        work_id = _text(work_id, "work_id", 128)
        work = await self._services.collection_work_get(
            self.scope.project_id, self.scope.instance_id, self.scope.workflow_id, work_id
        )
        if not isinstance(work, dict) or (
            work.get("id"),
            work.get("instance_id"),
            work.get("workflow_id"),
            work.get("project_id"),
        ) != (work_id, self.scope.instance_id, self.scope.workflow_id, self.scope.project_id):
            raise PermissionError("work identity differs from immutable scope")
        self._collection(work.get("collection"))
        if stage is not None and work.get("stage") != stage:
            raise PermissionError("work is not assigned to this stage")
        return work

    @staticmethod
    def _assignment_token(value: str | None) -> str:
        if not isinstance(value, str) or not 32 <= len(value) <= 256:
            raise PermissionError("managed tools require the assigned task token")
        return value

    async def collection_work_get(
        self, work_id: str, assignment_token: str | None = None
    ) -> dict[str, Any]:
        self._require("collection_work_get")
        self._assignment_token(assignment_token)
        work = await self._managed_work(work_id)
        return {key: value for key, value in work.items() if key != "frozen_markdown"}

    async def regional_discover(self, assignment_token: str) -> dict[str, Any]:
        """Discover and admit one page using immutable criteria and saved progress."""
        self._require("regional_discover")
        if not self.scope.instance_id or not self.scope.workflow_id:
            raise PermissionError("regional discovery requires immutable scope v2 identity")
        token = self._assignment_token(assignment_token)
        batch = await self._services.regional_begin(
            self.scope.project_id,
            self.scope.instance_id,
            self.scope.workflow_id,
            assignment_token=token,
        )
        candidates = batch.get("candidates")
        if not isinstance(candidates, list) or len(candidates) > 50:
            raise SkillError("regional discovery returned an invalid candidate page")
        for candidate in candidates:
            self._collection(candidate.get("collection"))
        result = self._scripts.run(
            self._imagery(),
            "select_region_footprints",
            {"region": batch["criteria"]["region"], "records": candidates},
            subcommand="select",
        )
        selection = {
            key: [
                {"collection": ref["collection"], "record_id": ref["record_id"]}
                for ref in result.data[key]
            ]
            for key in ("selected", "excluded", "unverified")
        }
        receipt = await self._services.regional_admit(
            self.scope.project_id,
            self.scope.instance_id,
            self.scope.workflow_id,
            assignment_token=token,
            selection=selection,
        )
        return {
            "status": "page_admitted",
            "candidate_count": result.data["candidate_count"],
            "matched_count": result.data["matched_count"],
            "excluded_count": result.data["excluded_count"],
            "unverified_count": result.data["unverified_count"],
            "checkpoint_epoch": receipt["epoch"],
            "continuation_owner": "services",
            "mission_complete": False,
            "provenance": result.provenance,
        }

    async def regional_assessment_publish(
        self,
        artifact_ids: list[str],
        criteria: dict[str, Any],
        idempotency_key: str,
        created_at: str,
        checkpoint_epoch: int = 1,
        outcomes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build qualified evidence from exact saved findings using the pinned skill."""
        self._require("regional_assessment_publish")
        self._require("gkb_publish")
        if "gkb.write" not in self.scope.capabilities:
            raise PermissionError("regional publication requires immutable gkb.write grant")
        if (
            not artifact_ids
            or len(artifact_ids) > 200
            or len(set(artifact_ids)) != len(artifact_ids)
        ):
            raise SkillError(
                "regional evidence requires 1-200 distinct exact finding identities"
            )
        rows = []
        skill = self._skill("geonemo-ship-knowledge")
        for identifier in artifact_ids:
            artifact = await self._services.gkb_read(
                self.scope.project_id, _text(identifier, "artifact_id", 128)
            )
            if (
                artifact.get("project_id") != self.scope.project_id
                or artifact.get("artifact_id") != identifier
            ):
                raise SkillError("exact regional finding is outside project authority")
            metadata = {
                key: value
                for key, value in artifact.items()
                if key not in {"markdown", "content_hash"}
            }
            row = self._scripts.run(
                skill,
                "build_regional_ship_report",
                {
                    "artifact_id": identifier,
                    "artifact": metadata,
                },
                subcommand="summarize",
            ).data
            self._collection(row["source"]["collection"])
            rows.append(row)
        key = _text(idempotency_key, "idempotency_key", 256)
        missing = outcomes or []
        if len(missing) > 200:
            raise SkillError("regional missing observations must be bounded to 200 sources")
        for outcome in missing:
            self._collection(outcome.get("collection"))
            if outcome.get("status") == "complete":
                raise SkillError("completed regional sources require exact finding evidence")
        result = self._scripts.run(
            skill,
            "build_regional_ship_report",
            {
                "rows": rows,
                "outcomes": missing,
                "criteria": criteria,
                "checkpoint_epoch": checkpoint_epoch,
                "artifact_id": stable_artifact_id(key),
                "project_id": self.scope.project_id,
                "created_at": created_at,
            },
            subcommand="build",
        )
        receipt = await self._services.publish_ship_finding(
            self.scope.project_id, result.data["draft"], idempotency_key=key
        )
        return {"receipt": receipt, "viewer_path": f"/gkb/{receipt['artifact_id']}"}

    async def regional_report_publish(self, assignment_token: str) -> dict[str, Any]:
        """Exact-read assigned evidence, build a qualified report and durably commit it."""
        self._require("regional_report_publish")
        if "gkb.write" not in self.scope.capabilities:
            raise PermissionError("regional publication requires immutable gkb.write grant")
        if not self.scope.instance_id or not self.scope.workflow_id:
            raise PermissionError("regional assessment requires immutable scope v2 identity")
        token = self._assignment_token(assignment_token)
        args = (self.scope.project_id, self.scope.instance_id, self.scope.workflow_id)
        plan = await self._services.regional_report_begin(*args, assignment_token=token)
        sources = plan.get("sources")
        if not isinstance(sources, list) or len(sources) > 200:
            raise SkillError("regional assessment returned invalid bounded evidence")
        for source in sources:
            self._collection(source.get("collection"))
        if not plan.get("frozen_markdown"):
            rows, outcomes = [], []
            skill = self._skill("geonemo-ship-knowledge")
            for source in sources:
                if source.get("status") != "complete":
                    outcomes.append(source)
                    continue
                artifact_id = _text(source.get("artifact_id"), "artifact_id", 128)
                artifact = await self._services.gkb_read(self.scope.project_id, artifact_id)
                if (
                    not isinstance(artifact, dict)
                    or artifact.get("artifact_id") != artifact_id
                    or artifact.get("project_id") != self.scope.project_id
                ):
                    raise SkillError("exact assigned regional finding is unavailable")
                metadata = {
                    key: value
                    for key, value in artifact.items()
                    if key not in {"markdown", "content_hash"}
                }
                row = self._scripts.run(
                    skill,
                    "build_regional_ship_report",
                    {"artifact_id": artifact_id, "artifact": metadata},
                    subcommand="summarize",
                ).data
                if row["source"] != {key: source[key] for key in ("collection", "record_id")}:
                    raise SkillError("regional finding source differs from assigned evidence")
                rows.append(row)
            result = self._scripts.run(
                skill,
                "build_regional_ship_report",
                {
                    "rows": rows,
                    "outcomes": outcomes,
                    "criteria": plan["criteria"],
                    "checkpoint_epoch": plan["checkpoint_epoch"],
                    "artifact_id": plan["artifact_id"],
                    "project_id": self.scope.project_id,
                    "created_at": plan["created_at"],
                },
                subcommand="build",
            )
            canonical = KnowledgeArtifact.from_draft(draft_from_dict(result.data["draft"]))
            plan = await self._services.regional_report_freeze(
                *args,
                assignment_token=token,
                markdown=canonical.markdown,
            )
        receipt = plan.get("receipt")
        if receipt is None:
            receipt = await self._services.regional_report_publish(
                *args, assignment_token=token
            )
        if (
            receipt.get("durability") != "committed"
            or receipt.get("artifact_id") != plan["artifact_id"]
        ):
            raise SkillError("regional assessment has no exact committed receipt")
        return {
            "status": "report_committed",
            "receipt": receipt,
            "viewer_path": f"/gkb/{receipt['artifact_id']}",
            "finding_count": sum(source.get("status") == "complete" for source in sources),
            "missing_observation_count": sum(
                source.get("status") != "complete" for source in sources
            ),
            "continuation_owner": "services",
        }

    async def _vessel_run(self, run_id: str) -> dict[str, Any]:
        run_id = _text(run_id, "run_id", 128)
        run = await self._services.vessel_status(self.scope.project_id, run_id)
        if not isinstance(run, dict) or run.get("id") != run_id:
            raise SkillError("detector status has a conflicting run identity")
        source = run.get("source", {})
        self._collection(source.get("collection"))
        sensor = run.get("sensor")
        skill = {
            "sentinel-1": "geonemo-sentinel-1-vessel-detection",
            "sentinel-2": "geonemo-sentinel-2-vessel-detection",
        }.get(sensor)
        if skill is None or skill not in self.scope.skills:
            raise PermissionError("detector sensor is outside the assigned role")
        return run

    async def vessel_detection_get_status(self, run_id: str) -> dict[str, Any]:
        self._require("vessel_detection_get_status")
        return await self._vessel_run(run_id)

    async def vessel_detection_get_result(
        self, run_id: str, limit: int = 200, cursor: str | None = None
    ) -> dict[str, Any]:
        self._require("vessel_detection_get_result")
        run = await self._vessel_run(run_id)
        if run.get("status") != "succeeded":
            raise SkillError("results require a succeeded detector run")
        return await self._services.vessel_result(
            self.scope.project_id,
            run_id,
            limit=_bounded_int(limit, 1, 200, "limit"),
            cursor=_text(cursor, "cursor", 512) if cursor is not None else None,
        )

    async def vessel_detection_cancel(self, run_id: str) -> dict[str, Any]:
        self._require("vessel_detection_cancel")
        await self._vessel_run(run_id)
        return await self._services.vessel_cancel(self.scope.project_id, run_id)

    async def vessel_detection_render_report(self, run_id: str) -> dict[str, Any]:
        self._require("vessel_detection_render_report")
        run = await self._vessel_run(run_id)
        if run.get("status") != "succeeded":
            raise SkillError("a report requires a succeeded detector run")
        report = await self._services.vessel_report(self.scope.project_id, run_id)
        _bounded_json(report, 4_194_304)
        if report.get("run_id") != run_id:
            raise SkillError("report has a conflicting run identity")
        manifest = report.get("manifest", {})
        if not isinstance(manifest, dict) or not isinstance(manifest.get("source"), dict):
            raise SkillError("report has no exact source manifest")
        source = manifest.get("source", {})
        if (
            manifest.get("run_id") != run_id
            or manifest.get("sensor", "sentinel-2") != run["sensor"]
            or any(source.get(key) != run["source"][key] for key in ("collection", "record_id"))
        ):
            raise SkillError("report source differs from the scoped detector run")
        resources = report.get("resources", [])
        if not isinstance(resources, list) or not {"report.html", "overview.png"}.issubset(
            resource.get("name") for resource in resources if isinstance(resource, dict)
        ):
            raise SkillError("report omitted its scene or HTML resources")
        if any(
            not isinstance(resource, dict)
            or resource.get("resource_uri")
            != f"vessel-report://{run_id}/{resource.get('name')}"
            for resource in resources
        ):
            raise SkillError("report resources differ from the scoped detector run")
        return {
            **report,
            "viewer_path": (
                f"/vessel-reports/{quote(self.scope.project_id, safe='')}/"
                f"{quote(run_id, safe='')}/report.html"
            ),
        }

    async def ship_finding_publish(
        self,
        run_id: str,
        publication_requested: bool = False,
        work_id: str | None = None,
        assignment_token: str | None = None,
    ) -> dict[str, Any]:
        self._require("ship_finding_publish")
        self._require("gkb_publish")
        if publication_requested is not True:
            raise PermissionError("an explicit user GKB publication request is required")
        run_id = _text(run_id, "run_id", 128)
        work = None
        if self.scope.workflow_id or work_id is not None:
            assignment_token = self._assignment_token(assignment_token)
            if "gkb.write" not in self.scope.capabilities:
                raise PermissionError("managed publication requires immutable gkb.write grant")
            work = await self._managed_work(work_id)
            if work.get("stage") not in {"publish_finding", "wait_visualization"}:
                raise PermissionError("work is not assigned to the publication stage")
            if work.get("stage") == "wait_visualization" and not work.get("frozen_markdown"):
                raise PermissionError("publication reconciliation requires server frozen bytes")
            if work.get("run_id") != run_id:
                raise PermissionError("detector run differs from assigned work")
            if work.get("frozen_markdown"):
                return await self._managed_publish(work, assignment_token)
        cache_key = work["id"] if work else run_id
        frozen = self._saved_findings.get(cache_key)
        if frozen is None:
            run = await self._vessel_run(run_id)
            if run.get("status") != "succeeded":
                raise SkillError("a finding requires an exact succeeded detector run")
            pages: list[dict[str, Any]] = []
            seen: set[str] = set()
            cursor = None
            total_bytes = 0
            while True:
                page = await self._services.vessel_result(
                    self.scope.project_id, run_id, limit=200, cursor=cursor
                )
                total_bytes += len(_bounded_json(page, 1_048_576))
                if total_bytes > 4_194_304 or len(pages) >= 328:
                    raise SkillError("complete detector result exceeds finding input bounds")
                pages.append(page)
                cursor = page.get("next_cursor")
                if cursor is None:
                    break
                cursor = _text(cursor, "next_cursor", 512)
                if cursor in seen:
                    raise SkillError("detector result repeated a pagination cursor")
                seen.add(cursor)
            source = run["source"]
            if work is not None:
                if (source.get("collection"), source.get("record_id"), run.get("sensor")) != (
                    work["collection"],
                    work["record_id"],
                    work["sensor"],
                ):
                    raise PermissionError("publication source differs from assigned work")
                for page in pages:
                    for digest in ("inventory_sha256", "tree_sha256"):
                        if page.get("source", {}).get(digest) != work.get(digest):
                            raise SkillError("detector revision differs from assigned work")
            record = await self._services.catalog_record(
                self.scope.project_id,
                collection=source["collection"],
                record_id=source["record_id"],
            )
            if (
                record is None
                or record.get("id") != source["record_id"]
                or record.get("collection") != source["collection"]
            ):
                raise SkillError("exact catalog source is unavailable or has changed identity")
            context = {"collection": source["collection"], "record_id": source["record_id"]}
            if record.get("acquired_at") is not None:
                context["acquired_at"] = record["acquired_at"]
            if record.get("geometry") is not None:
                context["source_geometry"] = record["geometry"]
            metadata = record.get("metadata", {})
            if metadata.get("cloud_cover") is not None:
                context["cloud_cover"] = metadata["cloud_cover"]
            key = (
                "agent-ship-finding:"
                + hashlib.sha256(
                    _bounded_json([self.scope.project_id, run_id], 8192)
                ).hexdigest()
            )
            if work is not None:
                key = work["publication_key"]
            skill = self._skill("geonemo-ship-knowledge")
            result = self._scripts.run(
                skill,
                "build_ship_observation",
                {
                    "bundle": {"run": run, "result_pages": pages},
                    "limitations": [],
                    "catalog_context": context,
                    "idempotency_key": key,
                    "artifact_id": work["artifact_id"] if work else stable_artifact_id(key),
                    "project_id": self.scope.project_id,
                    "created_at": work["artifact_created_at"] if work else run["completed_at"],
                },
                subcommand="build-finding",
            )
            draft = result.data["draft"]
            # Use immutable detection/release provenance, never a new MCP-process UUID on retry.
            draft["visibility"] = "private"
            draft["run"] = {
                "run_id": run_id,
                "agent_name": self.scope.agent_name,
                "agent_revision": self.scope.agent_revision,
                "skills_commit": self.scope.skills_commit,
            }
            if work and work.get("supersedes"):
                draft["supersedes"] = work["supersedes"]
            self._scripts.run(skill, "validate_ship_artifact", draft, subcommand="validate")
            frozen = (draft, key)
            self._saved_findings[cache_key] = frozen
        draft, key = frozen
        if work is not None:
            canonical = KnowledgeArtifact.from_draft(draft_from_dict(draft))
            work = await self._services.collection_work_freeze(
                self.scope.project_id,
                self.scope.instance_id,
                self.scope.workflow_id,
                work["id"],
                markdown=canonical.markdown,
                lease_epoch=work["lease_epoch"],
                assignment_token=assignment_token,
            )
            return await self._managed_publish(work, assignment_token)
        receipt = await self._services.publish_ship_finding(
            self.scope.project_id, draft, idempotency_key=key
        )
        if self.scope.execution_contract:
            visualization = await self._services.saved_finding_visualization(
                self.scope.project_id, receipt["artifact_id"]
            )
            return {
                "receipt": receipt,
                "viewer_path": f"/gkb/{receipt['artifact_id']}",
                "operation_id": (
                    f"visualization:{self.scope.instance_id}:{receipt['artifact_id']}"
                ),
                "visualization_status": visualization["status"],
                "retained_count": draft["measures"]["retained_candidates"]["value"],
            }
        return {
            "receipt": receipt,
            "retained_count": draft["measures"]["retained_candidates"]["value"],
            "viewer_path": f"/gkb/{receipt['artifact_id']}",
            "visualization_status": "incomplete_until_viewer_verification",
        }

    async def _managed_publish(
        self, work: dict[str, Any], assignment_token: str
    ) -> dict[str, Any]:
        receipt = work.get("receipt")
        if receipt is None:
            receipt = await self._services.collection_work_publish(
                self.scope.project_id,
                self.scope.instance_id,
                self.scope.workflow_id,
                work["id"],
                lease_epoch=work["lease_epoch"],
                assignment_token=assignment_token,
            )
        canonical = KnowledgeArtifact.parse(work["frozen_markdown"])
        return {
            "receipt": receipt,
            "retained_count": canonical.metadata["measures"]["retained_candidates"]["value"],
            "viewer_path": f"/gkb/{work['artifact_id']}",
            "visualization_status": "pending_services_verification",
        }

    async def catalog_search(
        self,
        collection: str,
        text: str | None = None,
        filters: dict[str, Any] | None = None,
        bbox: list[float] | None = None,
        limit: int = 20,
        cursor: str | None = None,
        region: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require("catalog_search")
        self._collection(collection)
        if region is not None and bbox is not None:
            raise ValueError("region and bbox are mutually exclusive")
        region = _bounded_object(region, "region", 262_144) if region is not None else None
        if region is not None:
            bounds = self._scripts.run(
                self._imagery(),
                "select_region_footprints",
                {"region": region},
                subcommand="bounds",
            )
            bbox = bounds.data["bbox"]
        result = await self._services.catalog_search(
            self.scope.project_id,
            collection=collection,
            text=_optional_text(text, "text"),
            filters=_bounded_object(filters or {}, "filters", 65_536),
            bbox=_bbox(bbox),
            limit=_bounded_int(limit, 1, 50, "limit"),
            **({"cursor": _text(cursor, "cursor", 256)} if cursor is not None else {}),
        )
        if not isinstance(result, dict):
            raise SkillError("catalog search returned an invalid response")
        if region is not None:
            return self._region_page(collection, region, result)
        return {
            **result,
            "has_more": result.get("next_cursor") is not None,
            "geometry_semantics": {
                "bbox_order": ["west", "south", "east", "north"],
                "coverage_analysis": (
                    "not_calculated; call catalog_overlap for hotspots or aligned sets"
                ),
                "envelope_warning": (
                    "record and collection bboxes are envelopes, not continuous coverage"
                ),
            },
        }

    def _region_page(self, collection, region, page):
        """Evaluate an authoritative candidate page; never accept caller-supplied records."""
        items = page.get("items")
        if not isinstance(items, list) or len(items) > 50 or "next_cursor" not in page:
            raise SkillError("catalog region search returned an invalid page")
        cursor = page["next_cursor"]
        if cursor is not None:
            _text(cursor, "next_cursor", 256)
        records = []
        for item in items:
            if not isinstance(item, dict) or item.get("collection") != collection:
                raise PermissionError("catalog candidate is outside the authorized collection")
            records.append(
                {
                    "collection": collection,
                    "record_id": _text(item.get("id"), "record_id", 4096),
                    "geometry": item.get("geometry"),
                }
            )
        selection = self._scripts.run(
            self._imagery(),
            "select_region_footprints",
            {"region": region, "records": records},
            subcommand="select",
        )
        data = selection.data
        selected = {record["record_id"] for record in data["selected"]}
        compact = []
        for item in items:
            if item["id"] in selected:
                metadata = item.get("metadata") or {}
                compact.append(
                    {
                        "id": item["id"],
                        "collection": collection,
                        "geometry": item.get("geometry"),
                        "acquired_at": (
                            item.get("acquired_at")
                            or metadata.get("acquired_at")
                            or metadata.get("acquired_start")
                        ),
                        "metadata": {
                            key: metadata[key]
                            for key in (
                                "filename",
                                "platform",
                                "sensor",
                                "product",
                                "modality",
                            )
                            if key in metadata
                        },
                    }
                )
        return {
            "items": compact,
            "next_cursor": cursor,
            "has_more": cursor is not None,
            "total": page.get("total"),
            "total_semantics": "bounding_box_candidates_not_polygon_matches",
            "footprints_verified": data["unverified_count"] == 0,
            "spatial_selection": {
                key: value for key, value in data.items() if key not in {"selected", "excluded"}
            },
            "provenance": selection.provenance,
            "warnings": [*page.get("warnings", []), *selection.warnings],
        }

    async def catalog_summary(self, collection: str) -> dict[str, Any]:
        """Return authoritative collection counts and source-system facets."""

        self._require("catalog_summary")
        self._collection(collection)
        return await self._services.catalog_summary(
            self.scope.project_id,
            collection=collection,
        )

    async def catalog_extent(self, collection: str) -> dict[str, Any]:
        """Describe the authoritative collection union envelope with named axes."""

        self._require("catalog_extent")
        self._collection(collection)
        summary = await self._services.catalog_summary(
            self.scope.project_id,
            collection=collection,
        )
        statistics = summary.get("statistics") if isinstance(summary, dict) else None
        if not isinstance(statistics, dict):
            raise SkillError("catalog summary has no statistics object")
        bounds = statistics.get("bounds")
        record_count = statistics.get("record_count")
        if bounds is None:
            return {
                "status": "unavailable",
                "reason": "the authoritative catalog summary has no collection bounds",
            }
        if not isinstance(record_count, int) or isinstance(record_count, bool):
            raise SkillError("catalog summary has no valid record count")
        skill = self._imagery()
        result = self._scripts.run(
            skill,
            "analyze_bbox_overlap",
            {
                "collection": collection,
                "record_count": record_count,
                "bounds": list(_bbox(bounds)),
            },
            subcommand="extent",
        )
        return {
            "status": result.status,
            "extent": result.data,
            "warnings": list(result.warnings),
            "truncated": result.truncated,
            "provenance": result.provenance,
        }

    async def catalog_overlap(
        self,
        collection: str,
        analysis: Literal["hotspots", "aligned-sets"],
        text: str | None = None,
        filters: dict[str, Any] | None = None,
        bbox: list[float] | None = None,
        candidate_limit: int = 50,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Search authoritatively and run bounded deterministic footprint overlap."""

        self._require("catalog_overlap")
        self._collection(collection)
        if analysis not in {"hotspots", "aligned-sets"}:
            raise ValueError("analysis must be hotspots or aligned-sets")
        limit = _bounded_int(candidate_limit, 2, 50, "candidate_limit")
        search = await self._services.catalog_search(
            self.scope.project_id,
            collection=collection,
            text=_optional_text(text, "text"),
            filters=_bounded_object(filters or {}, "filters", 65_536),
            bbox=_bbox(bbox),
            limit=limit,
        )
        items = search.get("items") if isinstance(search, dict) else None
        records = _catalog_overlap_records(items, collection)
        if len(records) < 2:
            return {
                "status": "insufficient_candidates",
                "candidate_count": len(records),
                "reason": "overlap analysis requires at least two authoritative records",
            }
        parameters = _bounded_object(options or {}, "options", 1_048_576)
        if "records" in parameters:
            raise ValueError("options cannot replace authoritative catalog records")
        result = self._scripts.run(
            self._imagery(),
            "analyze_bbox_overlap",
            {**parameters, "records": records},
            subcommand=analysis,
        )
        return {
            "status": result.status,
            "analysis": result.data,
            "candidate_count": len(records),
            "candidate_limit": limit,
            "warnings": list(result.warnings),
            "truncated": result.truncated,
            "provenance": result.provenance,
        }

    async def collection_layers_list(self, collection: str, after: str = "") -> dict[str, Any]:
        self._require("collection_layers_list")
        self._collection(collection)
        return await self._services.collection_layers_list(
            self.scope.project_id, collection=collection, after=after
        )

    async def collection_layer_read(
        self, collection: str, layer_id: str, record_id: str | None = None, after: str = ""
    ) -> dict[str, Any]:
        self._require("collection_layer_read")
        self._collection(collection)
        return await self._services.collection_layer_read(
            self.scope.project_id,
            collection=collection,
            layer_id=layer_id,
            record_id=record_id,
            after=after,
        )

    async def ontology_get(self, version_id: str) -> dict[str, Any]:
        self._require("ontology_get")
        view = await self._services.ontology_get(self.scope.project_id, version_id=version_id)
        for mapping in view["document"]["mappings"]:
            self._collection(mapping["collection_id"])
        return view

    async def ontology_search(self, query: dict[str, Any]) -> dict[str, Any]:
        self._require("ontology_search")
        version_id = _text(query.get("ontology_version"), "ontology_version", 256)
        view = await self._services.ontology_get(self.scope.project_id, version_id=version_id)
        for mapping in view["document"]["mappings"]:
            self._collection(mapping["collection_id"])
        return await self._services.ontology_search(self.scope.project_id, query=query)

    async def catalog_record(self, collection: str, record_id: str) -> dict[str, Any] | None:
        self._require("catalog_record")
        self._collection(collection)
        return await self._services.catalog_record(
            self.scope.project_id,
            collection=collection,
            record_id=_text(record_id, "record_id", 4096),
        )

    async def media_inspect(self, collection: str, record_id: str) -> dict[str, Any]:
        self._require("media_inspect")
        self._collection(collection)
        return await self._services.media_inspect(
            self.scope.project_id,
            collection=collection,
            record_id=_text(record_id, "record_id", 4096),
        )

    async def stage_raster(
        self,
        collection: str,
        record_id: str,
        asset_id: str,
        bbox: list[float] | None = None,
    ) -> dict[str, Any]:
        """Stage bounded service media in memory and return only an opaque handle."""

        self._require("stage_raster")
        self._collection(collection)
        record_id = _text(record_id, "record_id", 4096)
        asset_id = _asset_id(asset_id)
        record, asset = await asyncio.gather(
            self._services.catalog_record(
                self.scope.project_id, collection=collection, record_id=record_id
            ),
            self._services.media_raster(
                self.scope.project_id,
                collection=collection,
                record_id=record_id,
                asset_id=asset_id,
                bbox=_bbox(bbox),
                max_bytes=self._max_media_bytes,
            ),
        )
        if record is None:
            raise ValueError("catalog record was not found")
        raster_id = f"raster-{uuid.uuid4()}"
        self._rasters[raster_id] = _StagedRaster(asset, record)
        return {"raster_id": raster_id, "source": asset.evidence()}

    async def gkb_search(self, text: str | None = None, limit: int = 20) -> dict[str, Any]:
        self._require("gkb_search")
        return await self._services.gkb_search(
            self.scope.project_id,
            text=_optional_text(text, "text"),
            limit=_bounded_int(limit, 1, 50, "limit"),
        )

    async def gkb_read(self, artifact_id: str) -> dict[str, Any] | None:
        self._require("gkb_read")
        return await self._services.gkb_read(
            self.scope.project_id, _text(artifact_id, "artifact_id", 4096)
        )

    async def gkb_publish(self, artifact: dict[str, Any]) -> dict[str, Any]:
        self._require("gkb_publish")
        if self.scope.workflow_id:
            raise PermissionError("managed publication must use the assigned ship finding tool")
        provider_revision = (
            self._provider.vision_revision if self._provider is not None else "not-applicable"
        )
        enriched = _publication_draft(
            self.scope, self.skill_digest, artifact, provider_revision=provider_revision
        )
        return await self._services.gkb_publish(self.scope.project_id, enriched)

    async def ship_analyze(
        self,
        raster_id: str,
        requested_geometry: dict[str, Any] | None = None,
        max_tiles: int = 64,
    ) -> dict[str, Any]:
        """Prepare tiles and retain provider output without exposing it to the caller."""

        self._require("ship_analyze")
        if self._provider is None:
            return {
                "status": "unavailable",
                "reason": "no host detector provider is configured for this agent deployment",
                "planned_tiles": 0,
                "successful_tiles": 0,
            }
        staged = self._raster(raster_id)
        modality, data_profile = _imagery_profile(staged.record, staged.asset)
        source = _ship_source(staged.record, staged.asset, modality, data_profile)
        source_name = _asset_name("source", staged.asset)
        payload: dict[str, Any] = {
            "source": {**source, "file": f"input/{source_name}"},
            "max_tiles": _bounded_int(max_tiles, 1, 64, "max_tiles"),
        }
        if requested_geometry is not None:
            payload["requested_geometry"] = _bounded_object(
                requested_geometry, "requested_geometry", 65_536
            )
        ship_skill = self._skill("geonemo-ship-analysis")
        preparation = self._scripts.run(
            ship_skill,
            "ship_detection_pipeline",
            payload,
            subcommand="prepare",
            staged_files={source_name: staged.asset.content},
        )
        protocol = ship_skill.provider_protocol("ship-detection")
        tile_results: list[dict[str, Any]] = []
        prepared_images = _prepared_images(
            preparation.data, preparation.artifacts, staged.asset
        )
        for tile_id, image in prepared_images:
            try:
                result = await self._provider.detect_ships(
                    (image,),
                    system_prompt=protocol.system_prompt,
                    context={
                        "protocol_revision": protocol.revision,
                        "tile_sha256": image.sha256,
                        "modality": modality,
                        "data_profile": data_profile,
                        "product": source["product"],
                        "sensor": source["sensor"],
                    },
                    response_schema=protocol.response_schema,
                )
                detections = result.get("detections")
                limitations = result.get("limitations")
                if not isinstance(detections, list) or not isinstance(limitations, list):
                    raise ProviderError("detector result is incomplete")
                tile_results.append(
                    {
                        "tile_id": tile_id,
                        "status": "complete",
                        "detections": detections,
                        "limitations": limitations,
                    }
                )
            except ProviderError:
                tile_results.append(
                    {
                        "tile_id": tile_id,
                        "status": "error",
                        "reason": "host detector provider failed",
                        "limitations": ["Detector inference failed for this prepared tile."],
                    }
                )
        detector_run_id = f"detector-{uuid.uuid4()}"
        self._detector_runs[detector_run_id] = _DetectionRun(
            preparation.data,
            tile_results,
            {
                "detector_revision": self._provider.detector_revision,
                "model_alias": self._provider.vision_model_alias,
                "prompt_revision": protocol.revision,
            },
        )
        return {
            "detector_run_id": detector_run_id,
            "planned_tiles": len(tile_results),
            "successful_tiles": sum(item["status"] == "complete" for item in tile_results),
            "preparation_digest": preparation.data.get("preparation_digest"),
            "truncated": preparation.truncated,
            "warnings": list(preparation.warnings),
        }

    async def ship_finalize(self, detector_run_id: str) -> dict[str, Any]:
        self._require("ship_finalize")
        run = self._detector_runs.get(_text(detector_run_id, "detector_run_id", 128))
        if run is None:
            raise ValueError("unknown detector_run_id")
        if run.finalized_analysis_id is not None:
            return self._analysis_response(run.finalized_analysis_id)
        finalized = self._scripts.run(
            self._skill("geonemo-ship-analysis"),
            "ship_detection_pipeline",
            {
                "preparation": run.preparation,
                "tile_results": run.tile_results,
                "provider": run.provider,
            },
            subcommand="finalize",
        )
        analysis_id = f"analysis-{uuid.uuid4()}"
        self._analyses[analysis_id] = finalized.data
        run.finalized_analysis_id = analysis_id
        return self._analysis_response(
            analysis_id, warnings=list(finalized.warnings), truncated=finalized.truncated
        )

    async def ship_publish(
        self,
        analysis_id: str,
        campaign_id: str,
        work_key: str,
        region_id: str,
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        self._require("ship_publish")
        analysis = self._analyses.get(_text(analysis_id, "analysis_id", 128))
        if analysis is None:
            raise ValueError("unknown analysis_id")
        basis = {
            "analysis": analysis,
            "campaign_id": _text(campaign_id, "campaign_id", 1024),
            "work_key": _text(work_key, "work_key", 1024),
            "region_id": _text(region_id, "region_id", 1024),
            "limitations": _string_list(limitations or [], "limitations"),
        }
        internal_key = "bridge:" + hashlib.sha256(_bounded_json(basis, 1_048_576)).hexdigest()
        result = self._scripts.run(
            self._skill("geonemo-ship-analysis"),
            "ship_detection_pipeline",
            {**basis, "idempotency_key": internal_key},
            subcommand="build-observation",
        )
        draft = result.data.get("draft")
        if not isinstance(draft, dict):
            raise SkillError("build-observation returned no artifact draft")
        receipt = await self.gkb_publish(draft)
        return {
            "receipt": receipt,
            "analysis_digest": result.data.get("analysis_digest"),
            "draft_sha256": result.data.get("draft_sha256"),
        }

    async def render_report(
        self, manifest: dict[str, Any], title: str | None = None
    ) -> dict[str, Any]:
        self._require("render_report")
        payload: dict[str, Any] = {
            "manifest": _bounded_object(manifest, "manifest", 1_048_576),
            "evidence": [],
        }
        if title is not None:
            payload["title"] = _text(title, "title", 512)
        result = self._scripts.run(
            self._skill("geonemo-report-generation"),
            "render_report",
            payload,
            subcommand="render",
        )
        artifacts: list[dict[str, Any]] = []
        for artifact in result.artifacts:
            item = artifact.public()
            if len(artifact.content) <= 262_144 and artifact.media_type.startswith("text/"):
                item["content"] = artifact.content.decode("utf-8")
            artifacts.append(item)
        return {
            "status": result.status,
            "result": result.data,
            "warnings": list(result.warnings),
            "truncated": result.truncated,
            "artifacts": artifacts,
        }

    def _analysis_response(
        self,
        analysis_id: str,
        *,
        warnings: list[str] | None = None,
        truncated: bool = False,
    ) -> dict[str, Any]:
        result = self._analyses[analysis_id]
        return {
            "analysis_id": analysis_id,
            "status": result.get("status"),
            "count": result.get("count"),
            "count_semantics": result.get("count_semantics"),
            "planned_windows": result.get("planned_windows"),
            "successful_windows": result.get("successful_windows"),
            "analyzed_fraction": result.get("analyzed_fraction"),
            "observable_fraction": result.get("observable_fraction"),
            "reason": result.get("reason"),
            "analysis_digest": result.get("analysis_digest"),
            "warnings": warnings or [],
            "truncated": truncated,
        }

    def _raster(self, raster_id: str) -> _StagedRaster:
        staged = self._rasters.get(_text(raster_id, "raster_id", 128))
        if staged is None:
            raise ValueError("unknown raster_id")
        return staged

    def _collection(self, collection: str) -> None:
        if collection not in self.scope.collections:
            raise ValueError("collection is outside the immutable server scope")

    def _require(self, tool: str) -> None:
        if tool not in self.tools:
            raise PermissionError(f"{tool} is unavailable for agent {self.scope.agent_name}")

    def _skill(self, name: str) -> SkillDefinition:
        skill = self._skills.get(name)
        if skill is None:
            raise PermissionError(f"{name} is not assigned to agent {self.scope.agent_name}")
        return skill

    def _imagery(self) -> SkillDefinition:
        return self._skill("geonemo-imagery-discovery")


def _publication_draft(
    scope: BridgeScope,
    skills_digest: str,
    draft: dict[str, Any],
    *,
    provider_revision: str,
) -> dict[str, Any]:
    _bounded_json(draft, 1_048_576)
    timestamp = draft.get("created_at")
    valid_time = draft.get("valid_time")
    if timestamp is None and isinstance(valid_time, dict):
        timestamp = valid_time.get("from")
    if not isinstance(timestamp, str) or not timestamp or len(timestamp) > 64:
        raise ValueError("artifact draft requires created_at or valid_time.from")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("artifact draft time must be RFC3339") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError("artifact draft time must be UTC")
    created_at = parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")
    result = {
        **draft,
        "project_id": scope.project_id,
        "visibility": "private",
        "source": {"name": "geonemo-agents", "version": skills_digest},
        "created_at": created_at,
        "run": {
            "run_id": scope.run_id,
            "agent_name": scope.agent_name,
            "agent_revision": scope.agent_revision,
            "skills_commit": scope.skills_commit,
            "provider_revision": provider_revision,
        },
    }
    if not result.get("artifact_id"):
        identity = hashlib.sha256(_bounded_json(result, 1_048_576)).hexdigest()
        result["artifact_id"] = stable_artifact_id(f"geonemo-agents:{identity}")
    return result


def _imagery_profile(record: dict[str, Any], asset: MediaAsset) -> tuple[str, str]:
    """Derive EO/SAR only from the selected catalog record and media contract."""

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    descriptor = asset.metadata.get("asset")
    if not isinstance(descriptor, dict):
        descriptor = {}
    explicit = []
    for source in (record, metadata, descriptor):
        for name in ("modality", "instrument_mode", "sensor_type"):
            value = source.get(name)
            if isinstance(value, str) and value.strip():
                explicit.append(value.strip().casefold())
    inferred: set[str] = set()
    for value in explicit:
        normalized = value.replace("_", "-").replace(" ", "-")
        if normalized in {"sar", "radar", "synthetic-aperture-radar"}:
            inferred.add("sar")
        elif normalized in {
            "eo",
            "optical",
            "multispectral",
            "rgb",
            "visual",
            "electro-optical",
        }:
            inferred.add("eo")
    polarization = descriptor.get("polarization")
    if isinstance(polarization, str) and polarization.strip():
        inferred.add("sar")
    if len(inferred) != 1:
        raise ValueError(
            "catalog/media metadata must identify exactly one supported imagery modality"
        )
    modality = inferred.pop()
    if modality == "sar" and not isinstance(polarization, str):
        raise ValueError("SAR imagery requires an asset with declared polarization")
    if modality == "eo" and polarization is not None:
        raise ValueError("EO imagery cannot use a polarized SAR asset")
    return modality, "sar-amplitude" if modality == "sar" else "eo-rgb"


def _prepared_images(
    preparation: dict[str, Any],
    artifacts: tuple[ScriptArtifact, ...],
    source: MediaAsset,
) -> tuple[tuple[str, MediaAsset], ...]:
    planned = preparation.get("tiles")
    if not isinstance(planned, list):
        raise SkillError("ship preparation returned invalid tile descriptors")
    by_name = {artifact.name: artifact for artifact in artifacts}
    images: list[tuple[str, MediaAsset]] = []
    for tile in planned:
        if not isinstance(tile, dict):
            raise SkillError("ship preparation returned an invalid tile descriptor")
        tile_id = str(tile.get("tile_id") or "")
        file_name = str(tile.get("file") or "")
        artifact = by_name.get(file_name.removeprefix("output/"))
        if not tile_id or artifact is None or not artifact.media_type.startswith("image/"):
            raise SkillError("ship preparation did not produce an expected detector tile")
        if artifact.sha256 != tile.get("sha256"):
            raise SkillError("ship detector tile hash did not match its descriptor")
        images.append(
            (
                tile_id,
                MediaAsset(
                    source.collection,
                    source.record_id,
                    artifact.content,
                    artifact.media_type,
                    artifact.sha256,
                    file_name,
                    "manifest",
                    source.asset_id,
                    source.contract_version,
                    "affine_crs",
                    {"tile_id": tile_id},
                ),
            )
        )
    if len(images) > 64:
        raise SkillError("ship preparation produced too many detector tiles")
    return tuple(images)


def _ship_source(
    record: dict[str, Any], asset: MediaAsset, modality: str, data_profile: str
) -> dict[str, Any]:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    def field(*names: str) -> Any:
        for name in names:
            value = record.get(name, metadata.get(name))
            if value is not None:
                return value
        return None

    product = field("product", "product_type", "dataset_type")
    sensor = field("sensor", "platform", "constellation")
    acquired_at = field("acquired_at", "datetime", "timestamp")
    if not all(isinstance(value, str) and value for value in (product, sensor, acquired_at)):
        raise ValueError("catalog record lacks product, sensor, or acquisition metadata")
    return {
        "collection": asset.collection,
        "record_id": asset.record_id,
        "sha256": asset.sha256,
        "asset_id": asset.asset_id,
        "media_contract_version": asset.contract_version,
        "media_type": asset.media_type,
        "media_role": asset.media_role,
        "georeferencing_method": asset.georeferencing_method,
        "modality": modality,
        "data_profile": data_profile,
        "product": product,
        "sensor": sensor,
        "acquired_at": acquired_at,
    }


def _asset_name(prefix: str, asset: MediaAsset) -> str:
    suffix = ".bin"
    candidate = asset.file_name.rsplit("/", 1)[-1]
    if "." in candidate:
        extension = candidate.rsplit(".", 1)[-1].casefold()
        if extension.isalnum() and len(extension) <= 8:
            suffix = f".{extension}"
    return f"{prefix}{suffix}"


def _bbox(value: list[float] | None) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if len(value) != 4 or any(
        not isinstance(item, (int, float)) or isinstance(item, bool) for item in value
    ):
        raise ValueError("bbox must contain four finite numbers")
    west, south, east, north = (float(item) for item in value)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("bbox is outside valid WGS84 bounds")
    return west, south, east, north


def _catalog_overlap_records(value: Any, collection: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) > 50:
        raise SkillError("catalog search returned an invalid bounded item list")
    records: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict) or item.get("collection") != collection:
            raise SkillError(f"catalog search item {index} escaped the requested collection")
        record: dict[str, Any] = {
            "collection": collection,
            "record_id": _text(item.get("id"), f"items[{index}].id", 4096),
        }
        geometry = item.get("geometry")
        bbox = item.get("bbox")
        if geometry is not None:
            record["geometry"] = _bounded_object(
                geometry, f"items[{index}].geometry", 1_048_576
            )
        elif bbox is not None:
            record["bbox"] = list(_bbox(bbox))
        else:
            raise SkillError(f"catalog search item {index} has no geometry")
        metadata = item.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise SkillError(f"catalog search item {index} has invalid metadata")
        for name in ("modality", "product", "sensor"):
            field = (metadata or {}).get(name)
            if field is not None:
                record[name] = _text(field, f"items[{index}].metadata.{name}", 128)
        records.append(record)
    return records


def _asset_id(value: str) -> str:
    result = _text(value, "asset_id", 256)
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    if any(character not in allowed for character in result):
        raise ValueError("asset_id contains unsafe characters")
    return result


def _text(value: Any, name: str, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{name} must be bounded non-empty text")
    return value.strip()


def _optional_text(value: Any, name: str) -> str | None:
    return None if value is None else _text(value, name, 16_384)


def _bounded_int(value: Any, low: int, high: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _bounded_object(value: Any, name: str, maximum: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    _bounded_json(value, maximum)
    return value


def _string_list(value: Any, name: str) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) > 100
        or any(not isinstance(item, str) or not item or len(item) > 1024 for item in value)
    ):
        raise ValueError(f"{name} must be a bounded string list")
    return value


def _bounded_json(value: Any, maximum: int) -> bytes:
    try:
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError("value is not bounded JSON") from exc
    if len(encoded) > maximum:
        raise ValueError("JSON value exceeds its bound")
    return encoded
