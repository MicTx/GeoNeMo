# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"Explicit target, fixture and workload configuration (contains no credentials)."

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCENARIOS = (
    "discovery",
    "access",
    "catalog",
    "media",
    "gkb-read",
    "observability",
    "gkb",
    "embeddings",
    "clay",
    "vessels",
    "agent",
    "telemetry",
    "collaboration-search",
    "collaboration-events",
    "collaboration-fan",
)
READ_ONLY = SCENARIOS[:6]
EFFECTS = {
    "gkb": {"gkb_publish"},
    "embeddings": {"embedding"},
    "clay": {"embedding"},
    "vessels": {"detection", "gkb_publish"},
    "agent": {"agent_run"},
    "telemetry": {"telemetry"},
    "collaboration-search": {"agent_run", "gkb_publish"},
    "collaboration-events": {"agent_run", "gkb_publish"},
    "collaboration-fan": {"agent_run", "gkb_publish"},
}
PROFILES = (
    "read-only",
    "acceptance",
    "collaboration",
    "parallel-ramp",
    "parallel-burst",
    "parallel-soak",
    "mixed",
    "all",
)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Target(Model):
    api_url: str
    mcp_url: str | None = None
    server_identity: str
    environment: str
    token_env: str = "GEONEMO_SERVICES_TOKEN"
    mcp_token_env: str = "GEONEMO_MCP_TOKEN"

    @field_validator("api_url", "mcp_url")
    @classmethod
    def public_url(cls, value):
        if value is None:
            return value
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("target must be a credential-free HTTP(S) URL")
        return value.rstrip("/")

    @field_validator("token_env", "mcp_token_env")
    @classmethod
    def env_name(cls, value):
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
            raise ValueError("credential reference must be an environment variable name")
        return value


class Record(Model):
    id: str = Field(min_length=1, max_length=4096)
    sensor: Literal["sentinel-1", "sentinel-2"] | None = None
    asset: str | None = None
    media: bool = True
    product_manifest: bool = True
    georeferencing: (
        Literal["affine_crs", "embedded_gcps", "safe_annotation_gcps", "unsupported"] | None
    ) = None
    x: int = Field(default=0, ge=0)
    y: int = Field(default=0, ge=0)
    window_size: int = Field(default=64, ge=1, le=512)
    expected_metadata: dict = Field(default_factory=dict)


class Fixture(Model):
    collection: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    expected_count: int = Field(ge=1, le=100)
    records: tuple[Record, ...] = Field(min_length=1, max_length=100)
    filters: dict = Field(default_factory=dict)
    bbox: tuple[float, float, float, float] | None = None
    when_from: str | None = None
    when_to: str | None = None
    expected_search_ids: tuple[str, ...] | None = None
    collection_jobs: bool = False
    collaboration: bool = True
    embedding_kinds: tuple[Literal["record_text", "asset_preview", "sentinel2_chip"], ...] = (
        "record_text",
        "asset_preview",
        "sentinel2_chip",
    )

    @model_validator(mode="after")
    def unique_records(self):
        ids = [r.id for r in self.records]
        if len(ids) != len(set(ids)) or len(ids) > self.expected_count:
            raise ValueError("fixture record IDs must be unique and within expected_count")
        return self


class Setup(Model):
    id: str = Field(pattern=r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")
    dimension: int = Field(ge=1)
    model_revision: str | None = None
    checkpoint_sha256: str | None = None
    allowed_skips: tuple[str, ...] = ()


class RetrievalFixture(Model):
    corpus_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    profile_id: str = Field(min_length=1, max_length=128)
    space_id: str = Field(min_length=1, max_length=128)
    source_key: str = Field(min_length=1, max_length=128)
    query_artifact_id: str | None = Field(default=None, min_length=1, max_length=128)


class AgentRole(Model):
    agent_id: str
    release_id: str
    definition_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    connection_id: str
    model_id: str
    max_turns: int = Field(default=64, ge=1, le=128)
    timeout_seconds: int = Field(default=300, ge=1, le=3600)


class Limits(Model):
    http_workers: int = Field(default=8, ge=1, le=32)
    requests_per_second: float = Field(default=10, gt=0, le=100)
    poll_seconds: float = Field(default=5, ge=0.01, le=60)
    request_timeout: float = Field(default=60, gt=0, le=3600)
    operation_timeout: float = Field(default=3600, gt=0, le=14400)
    telemetry_timeout: float = Field(default=300, gt=0, le=3600)
    duration_seconds: float = Field(default=7200, gt=0, le=86400)
    drain_seconds: float = Field(default=300, gt=0, le=3600)
    max_requests: int = Field(default=50000, ge=1)
    max_bytes: int = Field(default=512 * 1024 * 1024, ge=1)
    max_response_bytes: int = Field(default=64 * 1024 * 1024, ge=1)
    max_instances: int = Field(default=32, ge=1, le=32)
    max_launches: int = Field(default=256, ge=1)
    max_tasks: int = Field(default=2048, ge=1)
    max_detection_jobs: int = Field(default=16, ge=1)
    max_embedding_jobs: int = Field(default=12, ge=1)
    max_publications: int = Field(default=512, ge=1)
    readiness_failures: int = Field(default=3, ge=1)
    error_fraction: float = Field(default=0.05, ge=0, le=1)
    error_min_samples: int = Field(default=20, ge=1)


class Workload(Model):
    concurrency: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    waves: int = Field(default=3, ge=1, le=10)
    burst_agents: int = Field(default=32, ge=2, le=32)
    soak_agents: int = Field(default=8, ge=2, le=32)
    soak_seconds: float = Field(default=1800, gt=0, le=14400)
    task_interval_seconds: float = Field(default=60, gt=0, le=3600)
    variant: Literal["reuse", "computation"] = "reuse"
    assignment: Literal["disjoint", "shared", "both"] = "both"
    require_target_concurrency: bool = False
    reader_workers: int = Field(default=4, ge=1, le=8)
    startup_batch_size: int = Field(default=32, ge=1, le=32)

    @field_validator("concurrency")
    @classmethod
    def stages(cls, value):
        if not value or tuple(sorted(set(value))) != value or not all(1 <= n <= 32 for n in value):
            raise ValueError("concurrency must be increasing unique steps from 1 through 32")
        return value


class Manifest(Model):
    schema_version: Literal["geonemo-deployment-test/v1"] = "geonemo-deployment-test/v1"
    target: Target
    project_prefix: str = Field(default="deployment-test", pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    fixtures: tuple[Fixture, ...] = Field(default=(), max_length=16)
    setups: dict[Literal["text", "imagery", "clay"], Setup] = Field(default_factory=dict)
    retrieval: dict[Literal["text", "imagery", "clay", "gkb"], RetrievalFixture] = Field(
        default_factory=dict
    )
    agents: dict[Literal["worker", "producer", "consumer"], AgentRole] = Field(default_factory=dict)
    allowed_effects: frozenset[
        Literal["gkb_publish", "embedding", "detection", "agent_run", "telemetry"]
    ] = frozenset()
    scenarios: tuple[str, ...] = READ_ONLY
    optional_scenarios: frozenset[str] = frozenset()
    gkb_artifact_ids: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ("catalog", "gkb", "status")
    required_sensors: tuple[Literal["sentinel-1", "sentinel-2"], ...] = ("sentinel-1", "sentinel-2")
    require_traces: bool = False
    require_resource_samples: bool = False
    limits: Limits = Field(default_factory=Limits)
    workload: Workload = Field(default_factory=Workload)
    p95_limits_ms: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def coherent(self):
        if len(set(self.scenarios)) != len(self.scenarios) or set(self.scenarios) - set(SCENARIOS):
            raise ValueError("scenarios must be unique known scenario names")
        if not self.optional_scenarios <= set(self.scenarios):
            raise ValueError("optional scenarios must be selected")
        collections = [f.collection for f in self.fixtures]
        if len(collections) != len(set(collections)):
            raise ValueError("fixture collections must be unique")
        if any(v <= 0 for v in self.p95_limits_ms.values()):
            raise ValueError("latency thresholds must be positive")
        return self

    def digest(self):
        value = self.model_dump(mode="json")
        value["allowed_effects"] = sorted(self.allowed_effects)
        value["optional_scenarios"] = sorted(self.optional_scenarios)
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def selected(self, profile):
        if profile not in PROFILES:
            raise ValueError("unknown profile")
        if profile == "read-only":
            selected = [s for s in self.scenarios if s in READ_ONLY]
        elif profile == "acceptance":
            selected = [s for s in self.scenarios if not s.startswith("collaboration-")]
        elif profile == "collaboration":
            selected = [s for s in self.scenarios if s.startswith("collaboration-")]
        elif profile == "all":
            selected = list(self.scenarios)
        else:
            selected = []
        effects = set().union(*(EFFECTS.get(s, set()) for s in selected))
        if profile.startswith("parallel-") or profile in {"mixed", "all"}:
            effects.add("agent_run")
        if profile in {"mixed", "all"}:
            effects.add("gkb_publish")
        if not effects <= self.allowed_effects:
            raise ValueError("profile requires effects absent from allowed_effects")
        if profile in {"read-only", "acceptance", "collaboration"} and not selected:
            raise ValueError("profile selects no scenarios")
        return selected

    def planned(self, profile):
        """Include implicit stress workloads in the reviewable execution plan."""
        planned = list(self.selected(profile))
        if profile.startswith("parallel-") or profile == "mixed":
            planned.append(profile)
        elif profile == "all":
            planned.extend(("parallel-ramp", "parallel-burst", "parallel-soak", "mixed"))
        return planned


def load_manifest(path: Path) -> Manifest:
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("manifest exceeds 1 MiB")
    return Manifest.model_validate(yaml.safe_load(path.read_text()))
