# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Universal contribution interface for arbitrary skills and agents."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from geonemo.core.config import AppConfig, Settings, get_config, get_settings
from geonemo.core.error_reporting import ErrorReporter, Severity
from geonemo.core.run_registry import operation_span, set_span_attributes
from geonemo.core.tracing import get_tracer

from .artifacts import ArtifactDraft, KnowledgeArtifact
from .catalog import IdempotencyConflictError, PostgresArtifactCatalog
from .extensions import ExtensionValidatorRegistry
from .operations import (
    FilesystemIdempotencyJournal,
    IdempotencyReservation,
    draft_request_fingerprint,
    raw_request_fingerprint,
)
from .query import CanonicalKnowledgeReader, KnowledgeReader
from .repository import (
    FilesystemKnowledgeRepository,
    KnowledgeRepository,
)


@dataclass(frozen=True)
class ContributionResult:
    artifact_id: str
    artifact_uri: str
    content_hash: str
    durability: str = "committed"
    projection_state: str = "pending"
    event_sequence: int = 0
    duplicate: bool = False
    warnings: list[str] = field(default_factory=list)
    projections: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "artifact_id": self.artifact_id,
            "artifact_uri": self.artifact_uri,
            "content_hash": self.content_hash,
            "durability": self.durability,
            "projection_state": self.projection_state,
            "event_sequence": self.event_sequence,
            "duplicate": self.duplicate,
            "warnings": list(self.warnings),
            "projections": dict(self.projections),
        }


@runtime_checkable
class KnowledgeSink(Protocol):
    def contribute(
        self,
        draft: ArtifactDraft,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionResult: ...

    def get(self, artifact_id: str) -> KnowledgeArtifact | None: ...

    def contribute_artifact(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionResult: ...


class RepositoryKnowledgeSink:
    def __init__(
        self,
        repository: KnowledgeRepository,
        *,
        catalog: PostgresArtifactCatalog | None = None,
        error_reporter: ErrorReporter | None = None,
        extension_validators: ExtensionValidatorRegistry | None = None,
        writer_guard: Callable[[], object] | None = None,
        writer_access: Callable[[], AbstractContextManager[object]] | None = None,
        idempotency_enabled: bool = True,
    ) -> None:
        self.repository = repository
        self.catalog = catalog
        self.error_reporter = error_reporter
        self.extension_validators = extension_validators or ExtensionValidatorRegistry()
        self.writer_guard = writer_guard
        self.writer_access = writer_access
        root = getattr(repository, "root", None)
        self.idempotency = (
            FilesystemIdempotencyJournal(root) if root is not None and idempotency_enabled else None
        )

    @staticmethod
    def _warnings(draft: ArtifactDraft) -> list[str]:
        warnings: list[str] = []
        for evidence in draft.evidence:
            uri = evidence.uri
            if "://" not in uri and Path(uri).is_absolute():
                warnings.append("canonical artifact contains a non-portable evidence reference")
        return warnings

    def contribute(
        self,
        draft: ArtifactDraft,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionResult:
        access = self.writer_access() if self.writer_access is not None else nullcontext()
        with access:
            return self._contribute_with_access(draft, idempotency_key=idempotency_key)

    def _contribute_with_access(
        self,
        draft: ArtifactDraft,
        *,
        idempotency_key: str | None,
    ) -> ContributionResult:
        if self.writer_guard is not None:
            self.writer_guard()
        reservation = None
        if idempotency_key and self.idempotency is not None:
            reservation = self.idempotency.reserve(
                project_id=draft.project_id,
                idempotency_key=idempotency_key,
                request_fingerprint=draft_request_fingerprint(draft),
                artifact_id=draft.artifact_id,
                created_at=draft.created_at,
            )
            draft = replace(
                draft,
                artifact_id=reservation.artifact_id,
                created_at=reservation.created_at,
            )
        artifact = KnowledgeArtifact.from_draft(draft)
        self.extension_validators.validate(artifact.metadata.get("extensions"))
        tracer = get_tracer("geonemo-services.gkb")
        with operation_span(
            tracer,
            "gkb.operation",
            attributes={
                "geonemo.gkb.operation": "contribute",
                "geonemo.gkb.project_id": str(artifact.metadata.get("project_id") or "default"),
            },
            success_outcome=None,
        ) as span:
            result = self._contribute_artifact(
                artifact,
                idempotency_key=idempotency_key,
                reservation=reservation,
            )
            set_span_attributes(
                span,
                {
                    "geonemo.outcome": result.durability,
                    "geonemo.gkb.projection_state": result.projection_state,
                },
            )
        return ContributionResult(
            **{
                **result.to_dict(),
                "warnings": [*result.warnings, *self._warnings(draft)],
            }
        )

    def contribute_artifact(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None = None,
    ) -> ContributionResult:
        access = self.writer_access() if self.writer_access is not None else nullcontext()
        with access:
            return self._contribute_artifact_entry_with_access(
                artifact,
                idempotency_key=idempotency_key,
            )

    def _contribute_artifact_entry_with_access(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None,
    ) -> ContributionResult:
        if self.writer_guard is not None:
            self.writer_guard()
        self.extension_validators.validate(artifact.metadata.get("extensions"))
        reservation = None
        if idempotency_key and self.idempotency is not None:
            reservation = self.idempotency.reserve(
                project_id=str(artifact.metadata.get("project_id") or "default"),
                idempotency_key=idempotency_key,
                request_fingerprint=raw_request_fingerprint(artifact),
                artifact_id=artifact.artifact_id,
                created_at=datetime.fromisoformat(
                    str(artifact.metadata["created_at"]).replace("Z", "+00:00")
                ),
            )
            if reservation.artifact_id != artifact.artifact_id:
                raise ValueError("raw artifact identity differs from idempotency reservation")
        tracer = get_tracer("geonemo-services.gkb")
        with operation_span(
            tracer,
            "gkb.operation",
            attributes={
                "geonemo.gkb.operation": "contribute_artifact",
                "geonemo.gkb.project_id": str(artifact.metadata.get("project_id") or "default"),
            },
            success_outcome=None,
        ) as span:
            result = self._contribute_artifact(
                artifact,
                idempotency_key=idempotency_key,
                reservation=reservation,
            )
            set_span_attributes(
                span,
                {
                    "geonemo.outcome": result.durability,
                    "geonemo.gkb.projection_state": result.projection_state,
                },
            )
            return result

    def _projection_details(self, artifact_id: str) -> tuple[str, dict[str, dict]]:
        if self.catalog is None:
            return "not_configured", {}
        status = self.catalog.status(artifact_id)
        if status is None:
            return "pending", {}
        projections = {str(row["projection"]): dict(row) for row in status.get("projections", [])}
        outbox_state = str(status.get("outbox_state") or "pending")
        if "artifact-search" not in projections:
            projections["artifact-search"] = {
                "projection": "artifact-search",
                "version": "1",
                "status": "failed" if outbox_state == "dead" else "pending",
                "indexed_at": None,
                "error": None,
            }
        if outbox_state == "complete":
            state = "ready"
        elif outbox_state == "dead":
            state = "failed"
        else:
            state = "pending"
        return state, projections

    def _finish_receipt(
        self,
        reservation: IdempotencyReservation | None,
        result: ContributionResult,
    ) -> None:
        if reservation is not None and self.idempotency is not None:
            self.idempotency.finalize(
                reservation,
                content_hash=result.content_hash,
                artifact_uri=result.artifact_uri,
                event_sequence=result.event_sequence,
            )

    def _contribute_artifact(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None,
        reservation: IdempotencyReservation | None,
    ) -> ContributionResult:
        access = self.writer_access() if self.writer_access is not None else nullcontext()
        with access:
            return self._contribute_artifact_with_access(
                artifact,
                idempotency_key=idempotency_key,
                reservation=reservation,
            )

    def _contribute_artifact_with_access(
        self,
        artifact: KnowledgeArtifact,
        *,
        idempotency_key: str | None,
        reservation: IdempotencyReservation | None,
    ) -> ContributionResult:
        committed_at = datetime.now(UTC)
        receipt_duplicate = bool(reservation and reservation.state == "committed")
        # Filesystem receipts replace the database preflight for operational
        # repositories. This keeps PostgreSQL out of the canonical durability
        # boundary and lets a retry resume catalog registration after an outage.
        if self.catalog is not None and self.idempotency is None:
            existing = self.catalog.preflight(
                artifact,
                idempotency_key=idempotency_key,
            )
            if existing is not None:
                projection_state, projections = self._projection_details(existing.artifact_id)
                result = ContributionResult(
                    artifact_id=existing.artifact_id,
                    artifact_uri=existing.artifact_uri,
                    content_hash=existing.content_hash,
                    projection_state=projection_state,
                    event_sequence=existing.event_sequence,
                    duplicate=True,
                    projections=projections,
                )
                self._finish_receipt(reservation, result)
                return result
        uri = self.repository.commit(
            artifact,
            committed_at=committed_at,
            history_checked=self.catalog is not None,
        )
        if self.catalog is None:
            result = ContributionResult(
                artifact_id=artifact.artifact_id,
                artifact_uri=uri,
                content_hash=artifact.content_hash,
                projection_state="not_configured",
                duplicate=receipt_duplicate,
            )
            self._finish_receipt(reservation, result)
            return result
        try:
            committed = self.catalog.register(
                artifact,
                uri,
                idempotency_key=idempotency_key,
                committed_at=committed_at,
            )
        except IdempotencyConflictError:
            raise
        except Exception as exc:  # noqa: BLE001 - canonical commit remains acknowledged
            if self.error_reporter is not None:
                self.error_reporter.capture(
                    exc,
                    component="gkb",
                    operation="catalog:register_fallback",
                    severity=Severity.WARNING,
                )
            record_orphan = getattr(self.repository, "record_catalog_orphan", None)
            if record_orphan is not None:
                record_orphan(
                    artifact,
                    uri,
                    f"{type(exc).__name__}: {exc}",
                )
            result = ContributionResult(
                artifact_id=artifact.artifact_id,
                artifact_uri=uri,
                content_hash=artifact.content_hash,
                projection_state="pending",
                duplicate=receipt_duplicate,
                warnings=["canonical Markdown is durable; catalog reconciliation is pending"],
                projections={
                    "catalog-registration": {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                },
            )
            self._finish_receipt(reservation, result)
            return result
        update_state = getattr(self.repository, "update_state", None)
        if update_state is not None and committed.event_sequence:
            update_state(latest_committed_sequence=committed.event_sequence)
        resolve_orphan = getattr(self.repository, "resolve_catalog_orphan", None)
        if resolve_orphan is not None:
            resolve_orphan(artifact.artifact_id)
        projection_state, projections = self._projection_details(committed.artifact_id)
        result = ContributionResult(
            artifact_id=committed.artifact_id,
            artifact_uri=committed.artifact_uri,
            content_hash=committed.content_hash,
            projection_state=projection_state,
            event_sequence=committed.event_sequence,
            duplicate=committed.duplicate or receipt_duplicate,
            projections=projections,
        )
        self._finish_receipt(reservation, result)
        return result

    def get(self, artifact_id: str) -> KnowledgeArtifact | None:
        if self.catalog is not None:
            try:
                status = self.catalog.status(artifact_id)
                if status is not None:
                    return self.repository.get_uri(status["artifact_uri"])
            except Exception as exc:  # noqa: BLE001 - canonical read survives catalog outage
                if self.error_reporter is not None:
                    self.error_reporter.capture(
                        exc,
                        component="gkb",
                        operation="catalog:read_fallback",
                        severity=Severity.WARNING,
                    )
        return self.repository.get(artifact_id)


def build_knowledge_repository(
    config: AppConfig | None = None,
    settings: Settings | None = None,
) -> KnowledgeRepository:
    config = config or get_config()
    settings = settings or get_settings()
    return FilesystemKnowledgeRepository(settings.gkb_root)


def build_knowledge_sink(
    config: AppConfig | None = None,
    settings: Settings | None = None,
) -> KnowledgeSink | None:
    config = config or get_config()
    settings = settings or get_settings()
    if not config.gkb.enabled:
        return None
    from .writer_lease import FilesystemWriterSetLease

    writer_lease = FilesystemWriterSetLease(
        settings.gkb_root,
        writer_set_id=settings.gkb_writer_set_id,
        ttl_seconds=settings.gkb_writer_lease_ttl_seconds,
        refresh_seconds=settings.gkb_writer_lease_refresh_seconds,
    )
    with writer_lease.write_access():
        repository = FilesystemKnowledgeRepository(
            settings.gkb_root,
            writer_access=writer_lease.write_access,
        )
        catalog = PostgresArtifactCatalog(settings.resolve_gkb_database_url())
    return RepositoryKnowledgeSink(
        repository,
        catalog=catalog,
        writer_guard=writer_lease.ensure_active,
        writer_access=writer_lease.write_access,
    )


def build_knowledge_reader(
    config: AppConfig | None = None,
    settings: Settings | None = None,
    *,
    embedder=None,
) -> KnowledgeReader | None:
    config = config or get_config()
    settings = settings or get_settings()
    if not config.gkb.enabled:
        return None
    return CanonicalKnowledgeReader(
        build_knowledge_repository(config, settings),
        catalog=PostgresArtifactCatalog(settings.resolve_gkb_database_url()),
        embedder=embedder,
    )
