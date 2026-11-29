# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from cugeo.pipeline.chipper import ChipSpec
from cugeo.pipeline.geo_ingestor import GeoIngestor, create_geo_ingestor
from cugeo.pipeline.pipeline import RequireEmbeddingsOperator


def test_geo_ingestor_has_independent_configuration() -> None:
    first = (
        create_geo_ingestor(show_progress=False)
        .chip(size=256, limit=3)
        .embed(
            api_key="test-key",
            embedding_endpoint="https://example.test/v1/embeddings",
            embed_model="example/geo-embed",
        )
        .vdb_upload(uri="./geo-db", table_name="geo", overwrite=False)
    )
    second = create_geo_ingestor(show_progress=False)

    assert first.config.chip == ChipSpec(size=256, limit=3)
    assert first.config.embedding_endpoint == "https://example.test/v1/embeddings"
    assert first.config.embed_model == "example/geo-embed"
    assert first.config.db_uri == "./geo-db"
    assert first.config.table_name == "geo"
    assert first.config.overwrite is False
    assert second.config.chip == ChipSpec()
    assert second.config.backend == "cuvs"
    assert second.config.resolved_db_uri == "./cuvs_store"
    assert second.config.table_name != first.config.table_name
    assert second.run_mode == "batch"


def test_geo_ingestor_batch_mode_builds_ray_executor() -> None:
    from nemo_retriever.graph import RayDataExecutor
    from nemo_retriever.graph.pipeline_graph import Graph

    ingestor = create_geo_ingestor(run_mode="batch", show_progress=False)
    executor = ingestor.build_executor(Graph())

    assert isinstance(executor, RayDataExecutor)
    assert ingestor.batch_size == 1
    assert ingestor.workers == 1


def _stub_geo_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_retriever.graph import graph_pipeline_registry

    from cugeo.pipeline.geo_ingestor import CPU_STAGE_NAME, EMBED_STAGE_NAME, VDB_STAGE_NAME

    nodes = [
        SimpleNamespace(name=CPU_STAGE_NAME, operator_class=type("Chip", (), {})),
        SimpleNamespace(name="CollapseContentToPageRows", operator_class=type("Collapse", (), {})),
        SimpleNamespace(name=EMBED_STAGE_NAME, operator_class=type("Embed", (), {})),
        SimpleNamespace(
            name="RequireEmbeddingsOperator",
            operator_class=type("Require", (), {"REQUIRES_GLOBAL_BATCH": True}),
        ),
        SimpleNamespace(
            name=VDB_STAGE_NAME,
            operator_class=type("Vdb", (), {"REQUIRES_GLOBAL_BATCH": True}),
        ),
    ]
    monkeypatch.setattr(graph_pipeline_registry, "collect_nodes", lambda _graph: nodes)


def test_cugeo_raster_stage_shares_the_worker_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_retriever.graph import graph_pipeline_registry

    from cugeo.pipeline.geo_ingestor import EMBED_STAGE_NAME, RASTER_STAGE_NAME, VDB_STAGE_NAME

    nodes = [
        SimpleNamespace(name=RASTER_STAGE_NAME, operator_class=type("Raster", (), {})),
        SimpleNamespace(name="CollapseContentToPageRows", operator_class=type("Collapse", (), {})),
        SimpleNamespace(name=EMBED_STAGE_NAME, operator_class=type("Embed", (), {})),
        SimpleNamespace(
            name="RequireEmbeddingsOperator",
            operator_class=type("Require", (), {"REQUIRES_GLOBAL_BATCH": True}),
        ),
        SimpleNamespace(
            name=VDB_STAGE_NAME,
            operator_class=type("Vdb", (), {"REQUIRES_GLOBAL_BATCH": True}),
        ),
    ]
    monkeypatch.setattr(graph_pipeline_registry, "collect_nodes", lambda _graph: nodes)
    ingestor = create_geo_ingestor(workers=1, num_cpus=16, num_gpus=1, show_progress=False)

    overrides = ingestor._batch_node_overrides(object())
    cpus, gpus = ingestor.planned_resources(object())

    assert overrides[RASTER_STAGE_NAME]["num_cpus"] == 16
    assert overrides[RASTER_STAGE_NAME]["num_gpus"] == 0.5
    assert overrides[EMBED_STAGE_NAME]["num_gpus"] == 0.5
    assert overrides[VDB_STAGE_NAME]["num_gpus"] == 0
    assert cpus == 20
    assert gpus == 1


def test_worker_budget_goes_to_one_stage_not_every_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    from cugeo.pipeline.geo_ingestor import CPU_STAGE_NAME, EMBED_STAGE_NAME, VDB_STAGE_NAME

    _stub_geo_nodes(monkeypatch)
    ingestor = create_geo_ingestor(workers=1, num_cpus=16, num_gpus=1, show_progress=False)
    graph = object()

    overrides = ingestor._batch_node_overrides(graph)
    cpus, gpus = ingestor.planned_resources(graph)

    assert overrides[CPU_STAGE_NAME]["num_cpus"] == 16
    assert overrides["CollapseContentToPageRows"]["num_cpus"] == 1
    assert overrides[EMBED_STAGE_NAME]["num_gpus"] == 1
    assert overrides[VDB_STAGE_NAME]["num_gpus"] == 0
    assert overrides["RequireEmbeddingsOperator"]["concurrency"] == 1
    # 16 for the chip stage plus one token CPU for each of the four others.
    assert cpus == 20
    assert gpus == 1


def test_worker_count_scales_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_geo_nodes(monkeypatch)
    ingestor = create_geo_ingestor(workers=2, num_cpus=16, num_gpus=1, show_progress=False)

    cpus, gpus = ingestor.planned_resources(object())

    # 2 x 16 chipping, 2 x 1 for each of two parallel pass-throughs, 1 for each global-batch stage.
    assert cpus == 38
    assert gpus == 2


def test_hosted_embed_budget_preserves_native_raster_gpu_reservations() -> None:
    ingestor = create_geo_ingestor(workers=2, num_cpus=40, num_gpus=1, show_progress=False)
    ingestor.fit_hosted_embed_budget(64)
    cpus, gpus = ingestor.planned_resources()
    assert cpus <= 64
    assert 0 < gpus == ingestor.workers * ingestor.num_gpus


def test_default_nim_graph_reserves_a_gpu_for_native_decode() -> None:
    ingestor = create_geo_ingestor(show_progress=False)
    assert ingestor.planned_resources()[1] > 0


def test_native_ray_graph_refuses_zero_gpu_reservation_before_executor_start() -> None:
    ingestor = create_geo_ingestor(num_gpus=0, show_progress=False)
    with pytest.raises(ValueError, match="Native raster decoding requires a positive Ray GPU reservation"):
        ingestor.build_executor(ingestor.build_graph())


def test_gpus_never_land_on_a_global_batch_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ray rejects map_batches with GPUs when batch_size is None, which global-batch stages force."""
    _stub_geo_nodes(monkeypatch)
    ingestor = create_geo_ingestor(workers=1, num_cpus=8, num_gpus=2, show_progress=False)

    overrides = ingestor._batch_node_overrides(object())

    for name, entry in overrides.items():
        if name in {"RequireEmbeddingsOperator", "IngestVdbOperator"}:
            assert entry["num_gpus"] == 0, f"{name} is a global-batch stage and cannot reserve GPUs"
    assert sum(entry["num_gpus"] for entry in overrides.values()) == 2


def test_geo_ingestor_uses_injected_executor(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    seen: dict[str, object] = {}

    class Executor:
        def ingest(self, source: pd.DataFrame) -> pd.DataFrame:
            seen["source"] = source
            return pd.DataFrame([{"metadata": {"embedding": [1.0, 0.0]}}])

    ingestor = GeoIngestor(executor_factory=lambda graph: seen.setdefault("graph", graph) and Executor())
    ingestor.vdb_upload(uri=str(tmp_path / "store"))
    ingestor.products("/tmp/example.SAFE")

    product = SimpleNamespace(root="/tmp/example.SAFE", image_files={}, tci_path=tmp_path / "tci.jp2")
    monkeypatch.setattr("cugeo.pipeline.geo_ingestor.SafeProduct.from_dir", lambda path: product)
    monkeypatch.setattr(ingestor, "_preflight", lambda: None)
    graph = object()
    monkeypatch.setattr(ingestor, "build_graph", lambda: graph)

    result = ingestor.ingest()

    assert seen["graph"] is graph
    assert seen["source"].to_dict("records") == [{"path": "/tmp/example.SAFE"}]
    assert len(result) == 1
    assert ingestor.last_report is not None
    assert ingestor.last_report.embeddings == 1


def test_geo_ingestor_requires_products(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    ingestor = create_geo_ingestor().vdb_upload(uri=str(tmp_path / "store"))
    monkeypatch.setattr(ingestor, "_preflight", lambda: None)

    with pytest.raises(ValueError, match="No SAFE products configured"):
        ingestor.ingest()


def test_require_embeddings_stops_before_vdb() -> None:
    operator = RequireEmbeddingsOperator()
    failed = pd.DataFrame([{"metadata": {"error": "HTTP 401"}}])
    succeeded = pd.DataFrame([{"metadata": {"embedding": [0.1, 0.2]}}])

    with pytest.raises(RuntimeError, match="vector store was not modified"):
        operator.run(failed)

    assert operator.run(succeeded) is succeeded


def test_require_embeddings_rejects_partial_batches():
    operator = RequireEmbeddingsOperator()
    partial = pd.DataFrame([{"metadata": {"embedding": [0.1, 0.2]}}, {"metadata": {"error": "HTTP 503"}}])
    with pytest.raises(RuntimeError, match="vector store was not modified"):
        operator.run(partial)
