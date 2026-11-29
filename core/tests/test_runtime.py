# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest

from geonemo.core.config import Settings
from geonemo.core.runtime import CATALOG_CACHE_SIZE, ServiceRuntime


def test_disabled_gkb_runtime_does_not_initialize_or_enable_writes(tmp_path) -> None:
    gkb_root = tmp_path / "canonical-gkb"
    settings = Settings(
        gkb_enabled=False,
        gkb_projection_enabled=True,
        gkb_root=gkb_root,
        state_root=tmp_path / "state",
        extension_registry_root=tmp_path / "extensions",
        catalog_database_url="postgresql://runtime@127.0.0.1:1/catalog",
        gkb_database_url="postgresql://runtime@127.0.0.1:1/gkb",
        telemetry_database_url="postgresql://runtime@127.0.0.1:1/telemetry",
    )

    retrieval = SimpleNamespace(service=object())
    runtime = ServiceRuntime.from_environment(settings=settings, retrieval_host=retrieval)
    try:
        assert runtime.retrieval_service is retrieval.service
        assert not gkb_root.exists()
        assert runtime.writer_lease is None
        assert runtime.artifact_catalog is None
        assert runtime.knowledge_sink.idempotency is None
        assert runtime.knowledge_sink.writer_guard is not None
        with pytest.raises(RuntimeError, match="GKB is disabled"):
            runtime.knowledge_sink.writer_guard()
        assert not gkb_root.exists()
    finally:
        runtime.close()


def _settings(tmp_path, **changes) -> Settings:
    return Settings(
        _env_file=None,
        gkb_enabled=False,
        state_root=tmp_path / "state",
        extension_registry_root=tmp_path / "extensions",
        catalog_database_url="postgresql://runtime@127.0.0.1:1/catalog",
        gkb_database_url="postgresql://runtime@127.0.0.1:1/gkb",
        telemetry_database_url="postgresql://runtime@127.0.0.1:1/telemetry",
        **changes,
    )


def test_the_toolkit_has_no_embedding_profiles_until_the_deployment_names_its_file(
    tmp_path, monkeypatch
) -> None:
    # A profile's adapter and input types may come from packs, so the default names no file
    # and each deployment names its own (rule R3).
    monkeypatch.delenv("GEONEMO_EMBEDDING_MODELS_FILE", raising=False)
    assert Settings(_env_file=None).embedding_models_file is None
    monkeypatch.setenv("GEONEMO_EMBEDDING_MODELS_FILE", "")
    assert Settings(_env_file=None).embedding_models_file is None
    monkeypatch.delenv("GEONEMO_EMBEDDING_MODELS_FILE")
    retrieval = SimpleNamespace(service=object())
    runtime = ServiceRuntime.from_environment(
        settings=_settings(tmp_path), retrieval_host=retrieval
    )
    try:
        assert runtime.embedding_service.profiles == {}
    finally:
        runtime.close()

    profiles = tmp_path / "embedding-models.yaml"
    profiles.write_text(
        "profiles:\n"
        "  - {id: text, name: Text, model_id: provider/text, model_identity: text,\n"
        "     model_revision: '1', preprocessing_revision: '1', dimension: 4,\n"
        "     input_types: [text], adapter: openai-text, gateway_id: nvidia-build}\n"
    )
    runtime = ServiceRuntime.from_environment(
        settings=_settings(tmp_path, embedding_models_file=profiles), retrieval_host=retrieval
    )
    try:
        assert list(runtime.embedding_service.profiles) == ["text"]
    finally:
        runtime.close()


class _Catalogs:
    """Like knowledge's SpatialCatalogs: validate refuses a private name, open gives a handle."""

    rejected = "geonemo_emb_" + "0" * 64

    def __init__(self) -> None:
        self.opened: list[str] = []

    def validate(self, collection: str) -> None:
        if collection == self.rejected:
            raise ValueError("internal embedding collections cannot be accessed directly")

    def open(self, collection: str) -> SimpleNamespace:
        self.opened.append(collection)
        return SimpleNamespace(collection=collection)


def _catalog_runtime(tmp_path) -> tuple[ServiceRuntime, _Catalogs, SimpleNamespace]:
    catalogs = _Catalogs()
    runtime = ServiceRuntime(settings=_settings(tmp_path), config=None, catalogs=catalogs)
    default = SimpleNamespace(collection="imagery")
    runtime.remember_catalog("imagery", default)
    return runtime, catalogs, default


def test_a_new_collection_opens_after_the_catalog_cache_is_full(tmp_path) -> None:
    # The cache used to refuse the 65th collection until restart.
    runtime, catalogs, default = _catalog_runtime(tmp_path)
    names = [f"collection-{index}" for index in range(CATALOG_CACHE_SIZE + 1)]

    for name in names:
        assert runtime.catalog_for_collection(name).collection == name

    # The least recently used catalogs made room; the configured default stayed.
    cached = runtime.catalog_collections()
    assert len(cached) == CATALOG_CACHE_SIZE
    assert runtime.catalog_for_collection("imagery") is default
    assert names[0] not in cached
    assert names[-1] in cached
    # An evicted collection opens again.
    assert runtime.catalog_for_collection(names[0]).collection == names[0]
    assert catalogs.opened.count(names[0]) == 2
    assert "imagery" not in catalogs.opened


def test_a_recently_used_catalog_is_kept_over_an_older_one(tmp_path) -> None:
    runtime, catalogs, _ = _catalog_runtime(tmp_path)
    names = [f"collection-{index}" for index in range(CATALOG_CACHE_SIZE - 1)]
    for name in names:
        runtime.catalog_for_collection(name)
    first = runtime.catalog_for_collection(names[0])

    runtime.catalog_for_collection("one-more")

    assert runtime.catalog_for_collection(names[0]) is first
    assert names[1] not in runtime.catalog_collections()
    assert catalogs.opened.count(names[0]) == 1


def test_a_rejected_collection_name_is_still_refused(tmp_path) -> None:
    runtime, catalogs, _ = _catalog_runtime(tmp_path)
    for index in range(CATALOG_CACHE_SIZE + 1):
        runtime.catalog_for_collection(f"collection-{index}")

    with pytest.raises(ValueError, match="internal embedding collections"):
        runtime.catalog_for_collection(catalogs.rejected)

    assert catalogs.rejected not in catalogs.opened
    assert catalogs.rejected not in runtime.catalog_collections()
