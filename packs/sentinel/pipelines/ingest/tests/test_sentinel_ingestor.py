# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from cugeo.pipeline import SentinelIngestor, create_sentinel_ingestor
from cugeo.pipeline.sentinel_pipeline import (
    FUSED_STAGE_NAME,
    build_sentinel_graph,
    chip_origins,
    resolve_sentinel_metadata,
)


def test_create_sentinel_ingestor() -> None:
    instance = create_sentinel_ingestor(view="20m", num_gpus=1)

    assert isinstance(instance, SentinelIngestor)
    assert instance.RUN_MODE == "sentinel"
    assert instance.view == "20m"
    assert instance.num_gpus == 1


def test_chip_origins_cover_full_clay_windows_only() -> None:
    assert chip_origins(8, 6, 4) == [(0, 0), (4, 0)]
    assert chip_origins(8, 6, 256) == []


def test_chip_origins_with_32px_overlap():
    origins = chip_origins(10980, 10980, 256, stride=224)
    assert len(origins) == 2304
    assert origins[:2] == [(0, 0), (0, 224)]
    assert origins[-1] == (10528, 10528)
    assert len(set(origins)) == 2304
    with pytest.raises(ValueError, match="stride"):
        chip_origins(10980, 10980, 256, stride=0)


def test_each_gpu_actor_receives_one_file_list() -> None:
    ingestor = create_sentinel_ingestor(workers=2, num_cpus=30, num_gpus=1)
    overrides = ingestor._fused_node_overrides()[FUSED_STAGE_NAME]
    compute = overrides["compute"]

    assert overrides["concurrency"] == 2
    assert (compute.min_size, compute.max_size, compute.max_tasks_in_flight_per_actor) == (2, 2, 1)


def test_fused_graph_has_one_stage() -> None:
    from nemo_retriever.graph.graph_pipeline_registry import collect_nodes

    nodes = list(collect_nodes(build_sentinel_graph(view="10m")))

    assert [node.name for node in nodes] == [FUSED_STAGE_NAME]


def _write_granule(root: Path, name: str) -> Path:
    granule = root / name
    granule.mkdir(parents=True)
    (granule / "IMG_DATA").mkdir()
    (granule / "IMG_DATA" / "band.jp2").write_bytes(b"jp2")
    (granule / "MTD_MSIL2A.xml").write_text("<xml/>")
    return granule


def test_products_expand_a_nested_l2a_corpus(tmp_path: Path) -> None:
    first = _write_granule(tmp_path / "uuid-a", "GRANULE_A")
    second = _write_granule(tmp_path / "uuid-b", "GRANULE_B")
    first_file = str((first / "MTD_MSIL2A.xml").resolve())
    second_file = str((second / "MTD_MSIL2A.xml").resolve())

    ingestor = create_sentinel_ingestor(run_mode="inprocess", show_progress=False).products(tmp_path)
    assigned = create_sentinel_ingestor(run_mode="batch", workers=2, show_progress=False).products(tmp_path)

    assert ingestor.configured_files() == [first_file, second_file]
    assert ingestor.file_assignments() == [[first_file, second_file]]
    assert assigned.file_assignments() == [[first_file], [second_file]]
    assert assigned.source_dataframe()["files"].tolist() == [[first_file], [second_file]]
    with pytest.raises(ValueError, match="2 Sentinel products"):
        resolve_sentinel_metadata(tmp_path)


def test_ingestor_runs_the_fused_reader_in_process(monkeypatch, tmp_path):
    metadata = tmp_path / "MTD_MSIL2A.xml"
    metadata.write_text("<root/>")
    monkeypatch.setattr("cugeo.pipeline.sentinel_l2a.read_l2a", lambda actor, path: {"embeddings": 3})
    ingestor = create_sentinel_ingestor(
        run_mode="inprocess", show_progress=False, cuvs_uri=str(tmp_path / "store"),
    ).products(tmp_path)
    result = ingestor.ingest()
    assert len(result) == 1
    assert result.loc[0, "embeddings"] == 3
    assert ingestor.last_reads is result


@pytest.mark.parametrize("method", ["chip", "raster", "embed", "vdb_upload"])
def test_later_sentinel_stages_remain_unimplemented(method: str) -> None:
    with pytest.raises(NotImplementedError):
        getattr(SentinelIngestor(), method)()


def test_fused_payload_preserves_precise_geographic_centers_and_acquisition_identity(tmp_path):
    from dataclasses import replace

    from pyproj import Transformer
    from safe_fixture import make_safe

    from cugeo.pipeline.safe import SafeProduct
    from cugeo.pipeline.sentinel_pipeline import cuvs_payload_rows

    product = SafeProduct.from_dir(make_safe(tmp_path))
    lon, lat = Transformer.from_crs(32619, 4326, always_xy=True).transform(302560, 4697480)
    records = cuvs_payload_rows(
        [(0, 0, lat, lon)],
        metadata_path=product.metadata_path,
        sensing_time=product.sensing_time,
        page_start=0,
        chip_size=512,
    )
    assert records[0]["center_lon"] == pytest.approx(lon, abs=1e-9)
    assert records[0]["center_lat"] == pytest.approx(lat, abs=1e-9)
    assert records[0]["sensing_time"] == product.sensing_time
    for changed in (
        replace(product, processing_baseline="05.13"),
        replace(product, sensing_time="2026-09-12T16:00:00Z"),
        replace(product, generation_time="2026-09-12T20:00:00Z"),
        replace(product, tile_id="S2A_T19TCG_OTHER"),
    ):
        other = cuvs_payload_rows(
            [(0, 0, lat, lon)],
            metadata_path=changed.metadata_path,
            sensing_time=changed.sensing_time,
            page_start=0,
            chip_size=512,
            product=changed,
        )
        assert records[0]["chip_id"] != other[0]["chip_id"]


@pytest.mark.parametrize("manifest", ["reference_manifest", "l1b_manifest"])
def test_ingestor_rejects_a_bounding_box_with_a_manifest(manifest):
    from cugeo.pipeline.sentinel_ingestor import create_sentinel_ingestor

    with pytest.raises(ValueError, match="chip_bbox applies to L2A products without a manifest"):
        create_sentinel_ingestor(run_mode="inprocess", chip_bbox=(0.0, 0.0, 1.0, 1.0), **{manifest: "manifest.json"})
