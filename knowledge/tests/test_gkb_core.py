# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import io
import json
import shutil
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from geonemo.core.idempotency import FilesystemIdempotencyStore, IdempotencyConflictError
from geonemo.knowledge.gkb import (
    ArtifactDraft,
    EvidenceRef,
    FilesystemKnowledgeRepository,
    KnowledgeArtifact,
    RepositoryKnowledgeSink,
    Source,
)
from geonemo.knowledge.gkb.backup import S3KnowledgeBackup
from geonemo.knowledge.gkb.compaction import compact_day
from geonemo.knowledge.gkb.extensions import ExtensionSchemaRegistry
from geonemo.knowledge.gkb.repository import ArtifactConflictError


def bundled_extensions(tmp_path: Path) -> Path:
    """The toolkit's extension registry, as the server image starts /app/extensions.

    The image then adds each installed part's schemas (P68); the maritime pack's and deploy
    tests check that.
    """
    repository = Path(__file__).resolve().parents[2]
    root = tmp_path / "bundled-extensions"
    shutil.copytree(repository / "knowledge/gkb/extensions", root)
    shutil.copy(repository / "contracts/schemas/gkb/gkb.review-v1.schema.json", root)
    return root


def _artifact(*, finding: str = "The shoreline moved inland.") -> KnowledgeArtifact:
    return KnowledgeArtifact.from_draft(
        ArtifactDraft(
            artifact_id="gkb_01J00000000000000000000000",
            kind="observation",
            title="Shoreline movement",
            summary="A deterministic migration fixture.",
            source=Source("contract-test", "1"),
            confidence=0.8,
            finding=finding,
            evidence=[EvidenceRef("s3://evidence/scene.tif")],
            limitations=["Synthetic evidence."],
            project_id="coast",
            created_at=datetime(2026, 7, 24, 12, tzinfo=UTC),
        )
    )


def test_client_artifact_is_the_server_canonical_model() -> None:
    from geonemo.client.artifacts import KnowledgeArtifact as ClientArtifact

    artifact = _artifact()
    assert isinstance(artifact, ClientArtifact)
    assert KnowledgeArtifact.parse(artifact.markdown.replace("\n", "\r\n")) == artifact
    assert artifact.content_hash == hashlib.sha256(artifact.markdown.encode()).hexdigest()


def test_repository_is_immutable_and_retry_safe(tmp_path: Path) -> None:
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    artifact = _artifact()
    first_uri = repository.commit(artifact)
    assert repository.commit(artifact) == first_uri
    assert repository.get(artifact.artifact_id) == artifact
    with pytest.raises(ArtifactConflictError):
        repository.commit(_artifact(finding="Different canonical bytes."))


def test_sink_persists_idempotency_receipts_across_instances(tmp_path: Path) -> None:
    root = tmp_path / "gkb"
    artifact = _artifact()
    first = RepositoryKnowledgeSink(FilesystemKnowledgeRepository(root)).contribute_artifact(
        artifact,
        idempotency_key="test-retry",
    )
    second = RepositoryKnowledgeSink(FilesystemKnowledgeRepository(root)).contribute_artifact(
        artifact,
        idempotency_key="test-retry",
    )
    assert first.content_hash == second.content_hash
    assert second.duplicate is True


def test_versioned_extension_schema_registry_is_data_only(tmp_path: Path) -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {"score": {"type": "number", "minimum": 0, "maximum": 1}},
        "required": ["score"],
        "additionalProperties": False,
    }
    encoded = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
    registry = ExtensionSchemaRegistry()
    registry.register_schema(
        namespace="skills.example/score-v1",
        version="1.0.0",
        document=schema,
        expected_sha256=hashlib.sha256(encoded).hexdigest(),
    )
    assert registry.inspect({"skills.example/score-v1": {"score": 0.5}})[0].status == "valid"
    with pytest.raises(ValueError, match="invalid recognized extension"):
        registry.validate({"skills.example/score-v1": {"score": 2}})
    assert registry.inspect({"future.example/v1": {"opaque": True}})[0].status == "unverified"


def test_bundled_review_extension_is_pinned_and_validated(tmp_path: Path) -> None:
    root = bundled_extensions(tmp_path)
    registry = ExtensionSchemaRegistry.from_directory(root)
    assert registry.namespaces() == ("gkb.review/v1",)
    valid = {
        "gkb.review/v1": {
            "target_artifact_id": "gkb_01J00000000000000000000000",
            "state": "reviewed",
            "reviewer": "contract-test",
        }
    }
    assert registry.inspect(valid)[0].status == "valid"
    with pytest.raises(ValueError, match="invalid recognized extension"):
        registry.validate(
            {
                "gkb.review/v1": {
                    **valid["gkb.review/v1"],
                    "state": "unrecognized",
                }
            }
        )

    copied = tmp_path / "extensions"
    copied.mkdir()
    (copied / "manifest.yaml").write_bytes((root / "manifest.yaml").read_bytes())
    schema = json.loads((root / "gkb.review-v1.schema.json").read_text())
    schema["properties"]["state"]["enum"].append("tampered")
    (copied / "gkb.review-v1.schema.json").write_text(json.dumps(schema))
    with pytest.raises(ValueError, match="digest mismatch"):
        ExtensionSchemaRegistry.from_directory(copied)


def test_catalog_idempotency_receipts_are_durable_and_conflict_safe(tmp_path: Path) -> None:
    store = FilesystemIdempotencyStore(tmp_path / "state")
    calls = 0

    def operation() -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"accepted": 1}

    first, duplicate = store.execute(key="catalog-key", fingerprint="one", operation=operation)
    second, replay = store.execute(key="catalog-key", fingerprint="one", operation=operation)
    assert first == second == {"accepted": 1}
    assert duplicate is False and replay is True and calls == 1
    with pytest.raises(IdempotencyConflictError):
        store.execute(key="catalog-key", fingerprint="two", operation=operation)


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, dict[str, str]]] = {}

    def put_object(self, *, Key, Body, Metadata, **_kwargs):
        data = Body.read() if hasattr(Body, "read") else bytes(Body)
        self.objects[Key] = (data, dict(Metadata))

    def upload_file(self, filename, _bucket, key, ExtraArgs):
        self.objects[key] = (Path(filename).read_bytes(), dict(ExtraArgs["Metadata"]))

    def head_object(self, *, Key, **_kwargs):
        data, metadata = self.objects[Key]
        return {"ContentLength": len(data), "Metadata": metadata}

    def get_object(self, *, Key, **_kwargs):
        data, metadata = self.objects[Key]
        return {"Body": io.BytesIO(data), "Metadata": metadata}

    def download_fileobj(self, _bucket, key, stream):
        stream.write(self.objects[key][0])


def test_backup_restore_preserves_canonical_hashes(tmp_path: Path) -> None:
    committed_at = datetime(2026, 7, 24, 18, tzinfo=UTC)
    source = FilesystemKnowledgeRepository(
        tmp_path / "source",
        clock=lambda: committed_at,
    )
    artifact = _artifact()
    source.commit(artifact, committed_at=committed_at)
    compact_day(
        source,
        project_id="coast",
        day=date(2026, 7, 24),
        sequences={artifact.artifact_id: 1},
        closure_sequence=1,
        now=datetime(2026, 7, 25, tzinfo=UTC),
    )
    backup = S3KnowledgeBackup(bucket="test", prefix="fixture", client=_FakeS3())
    backup.backup_closed_day(
        source,
        project_id="coast",
        day=date(2026, 7, 24),
        latest_sequence=1,
    )
    restored = backup.restore(tmp_path / "restored")
    recovered = restored.get(artifact.artifact_id)
    assert recovered is not None
    assert recovered.markdown == artifact.markdown
    assert recovered.content_hash == artifact.content_hash
