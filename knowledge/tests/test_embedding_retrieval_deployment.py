# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configured deployment preserves private admission and explicit provisioning."""

import hashlib
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from geonemo.core import parts
from geonemo.core.config import Settings
from geonemo.core.runtime import ServiceRuntime
from geonemo.knowledge.embedding_retrieval import commands, deployment
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError, canonical

GPU = "GPU-11111111-2222-3333-4444-555555555555"

# A fake pack's part and retrieval model, so these tests run without packs/ (design
# section 2.7). A model's keys in the configuration file come from its pack (decision
# P133), and each pack's tests check its own keys (for example packs/nemotron/tests/).
FAKE_PART = "geonemo_fake_retrieval_part"
FAKE_PART_SOURCE = """
from pydantic import BaseModel, Field, model_validator


def check_arguments(*, profile_id=None, window=None):
    if window is not None and not profile_id:
        raise ValueError("a fake window requires an enabled fake profile")


class FakeRetrievalSettings(BaseModel):
    fake_profile_id: str | None = None
    fake_window: int | None = Field(default=None, gt=0, strict=True)

    @model_validator(mode="after")
    def enabled_fake(self):
        check_arguments(profile_id=self.fake_profile_id, window=self.fake_window)
        return self

    def retrieval_arguments(self):
        return {"fake_profile_id": self.fake_profile_id, "fake_window": self.fake_window}


def register(registry):
    registry.add_retrieval_model("fake", __name__, settings=lambda: FakeRetrievalSettings)
"""
# An import-only producer's space, which enables a deployment without a model.
EXTERNAL_SPACE = {
    "model": "producer",
    "weights_sha256": "b" * 64,
    "preparation_revision": "c" * 40,
    "preparation_json": "{}",
    "dimension": 8,
    "output": "pooled",
}


@pytest.fixture
def fake_part(monkeypatch, tmp_path_factory):
    """The parts with the fake part, whose module is importable by name."""
    root = tmp_path_factory.mktemp("parts")
    (root / f"{FAKE_PART}.py").write_text(FAKE_PART_SOURCE)
    monkeypatch.syspath_prepend(str(root))
    return parts.load_parts((FAKE_PART,))


@pytest.fixture
def config(fake_part, tmp_path):
    return deployment.compose_config(fake_part)(
        milvus_uri="http://milvus.invalid:19530",
        artifact_root=tmp_path / "vectors",
        collections=["imagery"],
        fake_profile_id="fake",
    )


@pytest.mark.parametrize(
    "change",
    [
        {"milvus_uri": "https://user:password@milvus.invalid"},
        {"milvus_uri": "file:///private/database"},
        {"artifact_root": "relative"},
        {"collections": ["../private"]},
        {"collections": []},
        {"fake_profile_id": None},
        {"bundle_digest": "sha256:" + "a" * 64},
        {"build_gpu_uuid": GPU},
        {"factory": "arbitrary.module:function"},
        {"clay_profile_id": "clay-s2"},
        {"fake_window": 0},
        {"fake_window": "64"},
    ],
)
def test_config_rejects_implicit_or_unqualified_contracts(config, change):
    with pytest.raises(ValueError):
        type(config).model_validate(config.model_dump() | change)


def test_config_keeps_each_models_own_checks(config):
    """The composed configuration checks a model's keys as its pack does (P133)."""
    external = config.model_dump() | {"fake_profile_id": None, "external_spaces": [EXTERNAL_SPACE]}
    assert type(config).model_validate(external).model_arguments() == {
        "fake_profile_id": None,
        "fake_window": None,
    }
    with pytest.raises(ValueError, match="a fake window requires an enabled fake profile"):
        type(config).model_validate(external | {"fake_window": 64})


@pytest.mark.parametrize("window", [None, 64])
def test_configured_host_keeps_source_policy_and_provider_admission(config, monkeypatch, window):
    config = config.model_copy(update={"fake_window": window})
    calls = []
    client = SimpleNamespace(close=lambda: calls.append("close"))
    monkeypatch.setitem(sys.modules, "pymilvus", SimpleNamespace(MilvusClient=lambda **_: client))
    captured = {}

    def compose(runtime, registry, artifacts, index, **kwargs):
        captured.update(kwargs)
        assert registry.database_url == "postgresql://private/tools"
        assert index.client is client
        assert artifacts is index.store
        return SimpleNamespace(service=object())

    monkeypatch.setattr(deployment, "create_model_host", compose)
    runtime = SimpleNamespace(
        settings=Settings(auth_enabled=True, tools_database_url="postgresql://private/tools"),
        gpu_control=None,
    )
    host, owned_client = deployment.create_configured_host(runtime, config)
    assert host.service and owned_client is client
    assert captured["allow_prepared_inputs"] is False
    assert captured["fake_profile_id"] == "fake" and captured["fake_window"] == window
    assert captured["catalog_allowed"]("imagery", None)
    assert not captured["catalog_allowed"]("outside", None)
    assert not captured["gkb_allowed"](SimpleNamespace(metadata={"project_id": "default"}))
    principal = SimpleNamespace(require=lambda scope: calls.append(scope))
    captured["authorize"](principal, "shared", "read")
    captured["authorize"](principal, "shared", "execute")
    assert calls == ["services:read", "tools:execute"]
    # A configured host has not migrated a schema, created a collection or acquired a GPU.
    assert not config.artifact_root.joinpath("metadata.json").exists()
    # An isolated development stack may serve configured retrieval with sign-in off.
    runtime.settings = Settings(
        auth_enabled=False,
        environment_identity="isolated-development",
        tools_database_url="postgresql://private/tools",
    )
    host, _ = deployment.create_configured_host(runtime, config)
    assert host.service


def test_runtime_rejects_disabled_auth_or_out_of_pool_gpu(config):
    assert Settings(retrieval_config_file="").retrieval_config_file is None
    # Settings refuse sign-in off outside isolated development; check the guard directly.
    production = Settings.model_construct(auth_enabled=False, environment_identity="production")
    runtime = SimpleNamespace(settings=production, gpu_control=None)
    with pytest.raises(ValueError, match="authentication"):
        deployment.create_configured_host(runtime, config)
    runtime.settings = Settings(auth_enabled=True)
    configured = config.model_copy(update={"build_gpu_uuid": GPU})
    with pytest.raises(ValueError, match="admission pool"):
        deployment.create_configured_host(runtime, configured)


def test_index_admission_uses_existing_private_gpu_authority(config):
    calls = []

    @contextmanager
    def admission(device, *, metadata):
        calls.append((device, metadata))
        yield
        calls.append("finished")

    runtime = SimpleNamespace(gpu_control=SimpleNamespace(admission=admission))
    guard = deployment.BuildAdmission(runtime, config)
    with pytest.raises(RetrievalError, match="not configured"):
        with guard.admit(SimpleNamespace(id="space"), "index"):
            pytest.fail("unconfigured index execution")
    guard.config = config.model_copy(update={"build_gpu_uuid": GPU})
    with guard.admit(SimpleNamespace(id="space"), "index"):
        assert calls == [(GPU, {"kind": "retrieval-index", "space_id": "space"})]
    assert calls[-1] == "finished"


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "batch_id",
        "collection",
        "gpu_uuid",
        "gpu_constructed",
        "bundle_digest",
        "index_description_digest",
        "evidence",
        "missing",
        "symlink",
    ],
)
def test_publication_requires_matching_private_attestation_and_retained_evidence(
    config, tmp_path, mutation
):
    batch = "index_batch_" + "a" * 64
    description = {"state": "Finished", "indexed_rows": 1024, "pending_index_rows": 0}
    evidence = tmp_path / "builder.log"
    evidence.write_bytes(b"operator-reviewed correlated collection/segment GPU construction log")
    receipt = {
        "batch_id": batch,
        "collection": "space_collection",
        "gpu_uuid": GPU,
        "gpu_constructed": True,
        "segment_ids": [123],
        "bundle_digest": deployment.MILVUS_BUNDLE,
        "index_description_digest": hashlib.sha256(canonical(description).encode()).hexdigest(),
        "evidence_file": evidence.name,
        "evidence_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
    }
    if mutation in receipt:
        receipt[mutation] = False if mutation == "gpu_constructed" else "wrong"
    elif mutation == "evidence":
        evidence.write_bytes(b"changed")
    elif mutation == "symlink":
        target = tmp_path / "unreviewed.log"
        evidence.rename(target)
        evidence.symlink_to(target)
    path = tmp_path / (batch + ".json")
    if mutation != "missing":
        path.write_text(json.dumps(receipt))
    guard = deployment.BuildAdmission(
        SimpleNamespace(gpu_control=None),
        config.model_copy(update={"build_gpu_uuid": GPU, "build_receipts_root": tmp_path}),
    )
    if mutation is None:
        assert guard.verify("space_collection", batch, description) == receipt
    else:
        with pytest.raises(RetrievalError) as exc:
            guard.verify("space_collection", batch, description)
        assert exc.value.code == "UNQUALIFIED_BUILD"
        assert str(tmp_path) not in str(exc.value)


def test_worker_and_provision_commands_have_separate_effects(monkeypatch):
    calls = []
    host = SimpleNamespace(
        spaces={"space": "contract"},
        lifecycle=SimpleNamespace(
            registry=SimpleNamespace(migrate=lambda: calls.append("migrate"))
        ),
        index=SimpleNamespace(provision=lambda space: calls.append(("provision", space))),
        run_once=lambda **kwargs: calls.append(kwargs) or [],
    )
    runtime = SimpleNamespace(
        retrieval_host=host,
        close=lambda: calls.append("close"),
        status_store=None,
        telemetry_store=None,
        settings=SimpleNamespace(status_poll_interval_seconds=30, status_stale_after_seconds=90),
    )
    monkeypatch.setattr(commands, "configured_runtime", lambda: runtime)
    runner = CliRunner()
    result = runner.invoke(commands.app, ["worker", "--once", "--no-build-indexes", "--limit", "2"])
    assert result.exit_code == 0, result.output
    assert calls == [{"limit": 2, "build_indexes": False}, "close"]
    calls.clear()
    result = runner.invoke(commands.app, ["provision"])
    assert result.exit_code == 0, result.output
    assert calls == ["migrate", ("provision", "contract"), "close"]


def test_database_migrate_retrieval_uses_the_tools_migration_role(monkeypatch):
    # The runtime role cannot create schemas, so the host-local command migrates the
    # registry as the tools migrator, without a retrieval configuration.
    from geonemo.knowledge import commands as knowledge_commands
    from geonemo.knowledge.embedding_retrieval import registry

    urls = []

    class Registry:
        def __init__(self, url):
            urls.append(url)

        def migrate(self):
            urls.append("migrate")

    monkeypatch.setattr(registry, "PostgresRegistry", Registry)
    settings = SimpleNamespace(
        resolve_tools_migration_database_url=lambda: "postgresql://migrator/tools"
    )
    monkeypatch.setattr(knowledge_commands, "get_settings", lambda: settings)
    knowledge_commands.database_migrate_retrieval()
    assert urls == ["postgresql://migrator/tools", "migrate"]


def test_runtime_constructs_and_closes_configured_host(config, monkeypatch, tmp_path):
    # The runtime loads the fake part alone, and reads the file with its model's keys.
    monkeypatch.setenv(parts.PARTS_ENV, FAKE_PART)
    path = tmp_path / "retrieval.json"
    path.write_text(config.model_dump_json())
    calls = []
    host = SimpleNamespace(service=object())
    client = SimpleNamespace(close=lambda: calls.append("close"))

    def create(runtime, selected):
        assert runtime.embedding_service is not None
        assert selected == config
        calls.append("configured")
        return host, client

    monkeypatch.setattr(deployment, "create_configured_host", create)
    settings = Settings(
        _env_file=None,
        auth_enabled=True,
        gkb_enabled=False,
        gkb_root=tmp_path / "canonical",
        state_root=tmp_path / "state",
        extension_registry_root=tmp_path / "extensions",
        retrieval_config_file=path,
        catalog_database_url="postgresql://fixture@127.0.0.1:1/catalog",
    )
    runtime = ServiceRuntime.from_environment(settings=settings)
    assert runtime.retrieval_host is host and runtime.retrieval_service is host.service
    assert calls == ["configured"]
    runtime.close()
    assert calls == ["configured", "close"]
