# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write a small synthetic vector table in the layout of ``cugeo-pipeline pipeline``.

It stands in for step 1 when no GPU, L1B granules or auxiliary data are at hand. The
table has 12 chips of one granule on a 2 x 6 grid, in three fragments of four rows.
Chips in the same pair of columns share a group: their vectors are near one random
direction, so a search finds the query chip's group first. The vectors are random,
not Clay embeddings, and the embedding contract says so.

Requires pyarrow, as ``retrieval_config.py`` does.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

DIMENSION = 1024
ROWS, COLUMNS, CHIP = 2, 6, 128
FRAGMENT_ROWS = 4
PRODUCT = "S2B_OPER_MSI_L1B_GR_SAMPLE"
SENSING_TIME = "2026-08-01T18:55:19Z"
# Centre of chip (0, 0) and the step between chip centres, about 1.28 km at 10 m.
ORIGIN_LAT, ORIGIN_LON = 37.8000, -122.3855
STEP_LAT, STEP_LON = -0.0115, 0.01452
CONTRACT = {
    "version": 1,
    "sensor": "synthetic",
    "model_repo": "none",
    "model_file": "random-vectors",
    "preprocessing": "synthetic-groups/v1",
    "precision": "fp32",
    "encoder_impl": "none",
    "chip_size": CHIP,
    "vector_dim": DIMENSION,
    "vector_normalization": "l2",
}


def unit(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("db_uri", type=Path, help="directory to hold the table, like --db-uri")
    parser.add_argument("--table", default="sentinel2_l1b", help="table name, like --table")
    parser.add_argument("--seed", type=int, default=82, help="random seed for the vectors")
    args = parser.parse_args()
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("install pyarrow to write the table")

    root = args.db_uri.resolve() / args.table
    if root.exists():
        sys.exit(f"{root} exists; the table is immutable once pinned, so choose a new path")
    (root / "parts").mkdir(parents=True)

    rng = random.Random(args.seed)
    groups = [unit([rng.gauss(0, 1) for _ in range(DIMENSION)]) for _ in range(COLUMNS // 2)]
    contract = json.dumps(CONTRACT, sort_keys=True)
    rows = []
    for row in range(ROWS):
        for column in range(COLUMNS):
            centre = groups[column // 2]
            vector = unit([c + 0.02 * rng.gauss(0, 1) for c in centre])
            chip_row, chip_col = row * CHIP, column * CHIP
            rows.append(
                {
                    "vector": vector,
                    "chip_id": f"{PRODUCT}:r{chip_row}_c{chip_col}_s{CHIP}",
                    "center_lat": round(ORIGIN_LAT + row * STEP_LAT, 6),
                    "center_lon": round(ORIGIN_LON + column * STEP_LON, 6),
                    "chip_row": chip_row,
                    "chip_col": chip_col,
                    "chip_size": CHIP,
                    "gsd": 10.0,
                    "sensing_time": SENSING_TIME,
                    "preprocessing": CONTRACT["preprocessing"],
                    "precision": "fp32",
                    "embedding_contract": contract,
                    "metadata_json": json.dumps(
                        {"product_uri": f"/data/raw/{PRODUCT}", "synthetic": True}
                    ),
                }
            )

    schema = pa.schema(
        [
            ("vector", pa.list_(pa.float32(), DIMENSION)),
            ("chip_id", pa.string()),
            ("center_lat", pa.float64()),
            ("center_lon", pa.float64()),
            ("chip_row", pa.int32()),
            ("chip_col", pa.int32()),
            ("chip_size", pa.int32()),
            ("gsd", pa.float64()),
            ("sensing_time", pa.string()),
            ("preprocessing", pa.string()),
            ("precision", pa.string()),
            ("embedding_contract", pa.string()),
            ("metadata_json", pa.string()),
        ]
    )
    fragments = []
    for start in range(0, len(rows), FRAGMENT_ROWS):
        name = f"part-{start // FRAGMENT_ROWS:05d}.parquet"
        batch = rows[start : start + FRAGMENT_ROWS]
        pq.write_table(pa.Table.from_pylist(batch, schema=schema), root / "parts" / name)
        fragments.append(name)

    manifest = {
        "vector_dim": DIMENSION,
        "metric": "sqeuclidean",
        "rows": len(rows),
        "parts": len(fragments),
        "fragments": fragments,
        "generation": f"synthetic-{args.seed}",
        "stale": True,
        "embedding_contract": CONTRACT,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"{root}: {len(rows)} chips in {len(fragments)} fragments", file=sys.stderr)


if __name__ == "__main__":
    main()
