# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private reference deployment configuration; no executable plugin discovery."""

from __future__ import annotations

import functools
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from geonemo.client import validate_project_id
from geonemo.core.parts import environment_parts

from .artifacts import FilesystemArtifacts
from .composition import create_model_host
from .contracts import EmbeddingSpace, Recipe, RetrievalError, canonical
from .datasets import DatasetConfig, DatasetSources
from .milvus import MilvusBatchIndex
from .pipeline import Budget
from .registry import PostgresRegistry

# Native indexing bundle identity. Daemon-only backports require separate,
# verified runtime-image provenance; they do not change these native libraries.
MILVUS_BUNDLE = "sha256:b9a5b6383c841d4b835ec348893f0d576df90066d7383b49939a50582ffa4aee"


class ExternalSpaceConfig(BaseModel):
    """Scientific contract for an import-only producer; it loads no executable code."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=256)
    weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    dataset_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    preparation_revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})$")
    preparation_json: str = Field(min_length=2, max_length=16384)
    dimension: int = Field(gt=0, le=65536)
    output: str = Field(min_length=1, max_length=128)
    metric: Literal["squared_l2", "cosine"] = "squared_l2"

    @model_validator(mode="after")
    def immutable_identity(self):
        if (self.weights_sha256 is None) == (self.dataset_revision is None):
            raise ValueError("declare verified weights or an isolated dataset snapshot")
        return self

    def contracts(self):
        recipe = Recipe(
            "external-vectors",
            self.preparation_revision,
            "producer-prepared-input/v1",
            "producer-representation/v1",
            parameters_json=self.preparation_json,
        )
        return recipe, EmbeddingSpace(
            self.model,
            self.weights_sha256,
            recipe.id,
            self.dimension,
            output=self.output,
            metric=self.metric,
            compatibility=(
                "same-encoder"
                if self.weights_sha256
                else "producer-snapshot:" + self.dataset_revision
            ),
        )


class BaseDeploymentConfig(BaseModel):
    """The configuration file's keys that every deployment has.

    ``DeploymentConfig`` adds the keys of the retrieval models the loaded packs register
    (``PartRegistry.add_retrieval_model``), such as each model's ``<model>_profile_id``
    (decision P133).
    """

    model_config = ConfigDict(extra="forbid")

    milvus_uri: str
    artifact_root: Path
    collections: list[str] = Field(default_factory=list, max_length=256)
    gkb_projects: list[str] = Field(default_factory=list, max_length=256)
    prepared_bytes: int = Field(default=16 * 1024 * 1024, gt=0, le=64 * 1024 * 1024)
    lease_seconds: int = Field(default=60, ge=10, le=3600)
    build_gpu_uuid: str | None = Field(default=None, pattern=r"^GPU-[0-9a-fA-F-]{36}$")
    build_receipts_root: Path | None = None
    bundle_digest: str = MILVUS_BUNDLE
    allow_vector_imports: bool = False
    allow_prepared_inputs: bool = False
    external_spaces: list[ExternalSpaceConfig] = Field(default_factory=list, max_length=64)
    datasets: list[DatasetConfig] = Field(default_factory=list, max_length=64)

    @field_validator("milvus_uri")
    @classmethod
    def endpoint(cls, value):
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("Milvus requires a private HTTP endpoint without embedded credentials")
        return value.rstrip("/")

    @field_validator("artifact_root", "build_receipts_root")
    @classmethod
    def absolute_path(cls, value):
        if value is not None and not value.is_absolute():
            raise ValueError("private storage paths must be absolute")
        return value

    @field_validator("collections", "gkb_projects")
    @classmethod
    def source_names(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("source policy contains duplicates")
        return [validate_project_id(value) for value in values]

    def model_arguments(self) -> dict:
        """The retrieval models' arguments to ``composition.create_model_host``."""
        arguments = {}
        for base in type(self).__mro__:
            if "retrieval_arguments" in base.__dict__:
                arguments |= base.retrieval_arguments(self)
        return arguments

    @model_validator(mode="after")
    def enabled_contract(self):
        enabled = any(
            getattr(self, name) for name in type(self).model_fields if name.endswith("_profile_id")
        )
        if not enabled and not self.external_spaces:
            raise ValueError("enable at least one supported model profile")
        if not self.collections and not self.gkb_projects and not self.datasets:
            raise ValueError("declare at least one source collection or GKB project")
        if bool(self.build_gpu_uuid) != bool(self.build_receipts_root):
            raise ValueError("index construction requires both GPU identity and build receipts")
        if self.bundle_digest != MILVUS_BUNDLE:
            raise ValueError("Milvus bundle has not been qualified")
        return self


class BuildReceipt(BaseModel):
    """Host-local operator attestation backed by a retained evidence file."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str
    collection: str
    gpu_uuid: str
    gpu_constructed: bool
    segment_ids: list[Annotated[int, Field(gt=0, strict=True)]] = Field(
        min_length=1, max_length=8192
    )
    bundle_digest: str
    index_description_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_file: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BuildAdmission:
    def __init__(self, runtime, config):
        self.runtime, self.config = runtime, config

    @contextmanager
    def admit(self, space, stage):
        config = self.config
        control = self.runtime.gpu_control
        if stage != "index" or not config.build_gpu_uuid or control is None:
            raise RetrievalError("DISABLED_CAPABILITY", "index build admission is not configured")
        with control.admission(
            config.build_gpu_uuid, metadata={"kind": "retrieval-index", "space_id": space.id}
        ):
            yield

    def verify(self, collection, batch_id, description):
        config = self.config
        try:
            if not config.build_receipts_root or not re.fullmatch(
                r"index_batch_[0-9a-f]{64}", batch_id
            ):
                raise ValueError("no receipt binding")
            root = config.build_receipts_root.resolve(strict=True)
            path = root / (batch_id + ".json")
            if path.is_symlink() or path.stat().st_size > 256 * 1024:
                raise ValueError("invalid receipt file")
            receipt = BuildReceipt.model_validate_json(path.read_bytes())
            if (
                receipt.batch_id != batch_id
                or receipt.collection != collection
                or receipt.gpu_uuid != config.build_gpu_uuid
                or receipt.bundle_digest != config.bundle_digest
                or receipt.gpu_constructed is not True
                or len(set(receipt.segment_ids)) != len(receipt.segment_ids)
                or receipt.index_description_digest
                != hashlib.sha256(canonical(description).encode()).hexdigest()
            ):
                raise ValueError("receipt differs from construction")
            evidence = root / receipt.evidence_file
            if evidence.is_symlink() or not 0 < evidence.stat().st_size <= 16 * 1024 * 1024:
                raise ValueError("invalid evidence file")
            with evidence.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != receipt.evidence_sha256:
                    raise ValueError("evidence checksum differs")
            return receipt.model_dump()
        except (OSError, ValueError):
            raise RetrievalError(
                "UNQUALIFIED_BUILD", "correlated operator build evidence is unavailable"
            ) from None


def compose_config(parts) -> type[BaseDeploymentConfig]:
    """The configuration model with the keys of ``parts``' retrieval models, in name order."""
    return _compose(
        tuple(parts.retrieval_settings[name]() for name in sorted(parts.retrieval_settings))
    )


@functools.cache
def _compose(models: tuple[type, ...]) -> type[BaseDeploymentConfig]:
    # One class per set of models, so the same parts always give the same model.
    if not models:
        return BaseDeploymentConfig
    return type(
        "DeploymentConfig",
        (BaseDeploymentConfig, *models),
        {"__module__": __name__, "__qualname__": "DeploymentConfig"},
    )


# The deployment's configuration model, for the parts in its parts list.
DeploymentConfig = compose_config(environment_parts())


def load_config(path, parts=None):
    """The configuration at ``path``, with the keys of ``parts``' retrieval models.

    A runtime passes its own parts, which can be fewer than the environment's list for one
    API role, so a key for a model this process cannot serve is refused here, not later.
    """
    path = Path(path)
    if path.stat().st_size > 256 * 1024:
        raise ValueError("retrieval configuration exceeds size limit")
    model = DeploymentConfig if parts is None else compose_config(parts)
    return model.model_validate(json.loads(path.read_text()))


def create_configured_host(runtime, config):
    """Construct API and worker adapters without migrations or background execution."""
    # Sign-in may be off only in an isolated development stack, where every request is
    # the one offline development principal. Every other identity requires sign-in.
    if (
        not runtime.settings.auth_enabled
        and runtime.settings.environment_identity != "isolated-development"
    ):
        raise ValueError("configured retrieval requires Services authentication")
    if config.build_gpu_uuid and config.build_gpu_uuid not in json.loads(
        runtime.settings.gpu_pool_uuids or "[]"
    ):
        raise ValueError("index GPU is outside the configured admission pool")
    if config.gkb_projects and not runtime.settings.gkb_enabled:
        raise ValueError("GKB source policy requires canonical GKB to be enabled")
    from pymilvus import MilvusClient

    registry = PostgresRegistry(runtime.settings.resolve_tools_database_url())
    artifacts = FilesystemArtifacts(config.artifact_root)
    admission = BuildAdmission(runtime, config)
    client = MilvusClient(uri=config.milvus_uri)
    index = MilvusBatchIndex(
        client, registry, artifacts, admit=admission.admit, verify_build=admission.verify
    )

    def authorize(principal, corpus_id, operation):
        principal.require("services:read" if operation == "read" else "tools:execute")

    try:
        host = create_model_host(
            runtime,
            registry,
            artifacts,
            index,
            authorize=authorize,
            catalog_allowed=lambda collection, row: collection in config.collections,
            catalog_scopes=config.collections,
            gkb_scopes=config.gkb_projects,
            gkb_allowed=lambda artifact: (
                artifact.metadata.get("project_id", "default") in config.gkb_projects
            ),
            budget=Budget(prepared_bytes=config.prepared_bytes, lease_seconds=config.lease_seconds),
            allow_vector_imports=config.allow_vector_imports,
            allow_prepared_inputs=config.allow_prepared_inputs,
            external_contracts=[item.contracts() for item in config.external_spaces],
            dataset_sources=DatasetSources(config.datasets) if config.datasets else None,
            **config.model_arguments(),
        )
        if config.datasets:
            from .dataset_corpus import DatasetCorpus

            host.service.dataset_corpora = DatasetCorpus(
                host.service, client, admit=admission.admit, verify_build=admission.verify
            )
    except BaseException:
        client.close()
        raise
    return host, client
