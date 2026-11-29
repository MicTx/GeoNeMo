# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from cugeo.pipeline.ingest_report import (
    IngestReport,
    _format_bytes,
    collect_source_stats,
    summarize_result,
)
from cugeo.pipeline.vectorstore import count_store


def test_format_bytes_uses_binary_units() -> None:
    assert _format_bytes(512) == "512 B"
    assert _format_bytes(2048) == "2.00 KiB"
    assert _format_bytes(1024 * 1024) == "1.00 MiB"


def test_ingest_report_lists_files_embeddings_and_store() -> None:
    report = IngestReport(
        products=["/data/tile.SAFE"],
        source_files=14,
        source_bytes=100 * 1024 * 1024,
        tci_files=1,
        tci_bytes=50 * 1024 * 1024,
        chips=10,
        embeddings=10,
        embedding_dim=2048,
        backend="lancedb",
        db_uri="./lancedb",
        table_name="sentinel2_chips",
        rows_written=10,
        rows_in_store=10,
        store_bytes=3 * 1024 * 1024,
    )
    text = report.format()

    assert "Products" in text and "1" in text
    assert "14" in text and "100.00 MiB" in text
    assert "Embeddings" in text and "dim 2048" in text
    assert "lancedb  ./lancedb::sentinel2_chips" in text
    assert "Chips produced" in text and "10" in text
    assert "Rows written" in text


def test_summarize_result_counts_nested_embeddings() -> None:
    import pandas as pd

    rows = pd.DataFrame(
        [
            {"metadata": {"embedding": [0.1, 0.2, 0.3]}},
            {"metadata": {"error": "failed"}},
        ]
    )
    chips, embeddings, dim = summarize_result(rows)
    assert chips == 2
    assert embeddings == 1
    assert dim == 3


@pytest.mark.parametrize("level", ["L1C", "L2A"])
def test_source_totals_include_spectral_assets_and_tci(tmp_path, level):
    from safe_fixture import make_safe, require_native_raster

    from cugeo.pipeline.safe import SafeProduct

    require_native_raster()
    root = make_safe(tmp_path, level=level)
    expected = list(root.rglob("*.jp2"))
    for path in expected:
        path.write_bytes(path.name.encode())
    tci = SafeProduct.from_dir(root).tci_path
    products, count, size, tci_count, tci_size = collect_source_stats([root])
    assert products == [str(root)]
    assert count == len(expected)
    assert size == sum(path.stat().st_size for path in expected)
    assert tci_count == 1
    assert tci_size == tci.stat().st_size


def test_source_totals_include_accepted_l1b_directory(tmp_path):
    from test_l1b import XML

    from cugeo.pipeline.geo_ingestor import create_geo_ingestor

    root = tmp_path / "granule"
    images = root / "IMG_DATA"
    images.mkdir(parents=True)
    files = {root / "MTD_L1B_GR.xml": XML.encode(), images / "B02.jp2": b"spectral pixels"}
    for path, content in files.items():
        path.write_bytes(content)
    source = create_geo_ingestor().products(root).source_dataframe()
    assert source["path"].tolist() == [str(root)]
    assert collect_source_stats(source["path"].tolist()) == (
        [str(root)], len(files), sum(map(len, files.values())), 0, 0,
    )


def test_lancedb_totals_exclude_other_tables_and_unrelated_files(tmp_path):
    import lancedb

    db = lancedb.connect(str(tmp_path))
    table = db.create_table("chips", [{"vector": [1.0, 0.0], "chip_id": "first"}])
    expected_bytes = sum(path.stat().st_size for path in (tmp_path / "chips.lance").rglob("*") if path.is_file())
    assert count_store("lancedb", str(tmp_path), "chips") == (1, expected_bytes)
    db.create_table("unrelated", [{"vector": [0.0, 1.0], "content": "unrelated data" * 1000}])
    (tmp_path / "unrelated.bin").write_bytes(b"other" * 1000)
    assert count_store("lancedb", str(tmp_path), "chips") == (1, expected_bytes)
    assert count_store("lancedb", str(tmp_path), "missing") == (0, 0)
    table.add([{"vector": [0.0, 1.0], "chip_id": "second"}])
    expected_bytes = sum(path.stat().st_size for path in (tmp_path / "chips.lance").rglob("*") if path.is_file())
    assert count_store("lancedb", str(tmp_path), "chips") == (2, expected_bytes)
