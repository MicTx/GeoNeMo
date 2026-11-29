# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin a cugeo-pipeline vector table as a GeoNeMo Services retrieval dataset.

Reads ``<table>/manifest.json`` written by ``cugeo-pipeline pipeline --db-uri DIR
--table NAME`` and prints a complete retrieval configuration: one pinned dataset and
one import-only Clay space, with the Milvus endpoint and artifact root of the
development stack (``deploy/development/dev.sh up --retrieval``). An operator with an
existing ``GEONEMO_RETRIEVAL_CONFIG_FILE`` merges the dataset and space into it and
keeps its own endpoint and artifact root.

Requires pyarrow to check fragment sizes. When ``geonemo.knowledge`` is importable, the
space and profile IDs that Services will derive from this configuration are printed
to stderr; the operator passes the space ID to ``retrieval dataset-provision``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MAX_FRAGMENT_ROWS = 256  # Services imports one fragment per request
FLAT_ROW_LIMIT = 1024  # FLAT builds on CPU below this; larger releases need AISAQ on a GPU
REVISION = re.compile(r"^(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})$")
# The development stack's Milvus service and a directory in its state volume.
DEVELOPMENT_MILVUS = "http://milvus:19530"
DEVELOPMENT_ARTIFACTS = "/var/lib/geonemo/state/retrieval/artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("table", type=Path, help="the pipeline table directory, <db-uri>/<table>")
    parser.add_argument("--dataset-id", required=True, help="dataset and corpus name in Services")
    parser.add_argument(
        "--producer-revision",
        required=True,
        help="40-hex commit (or sha256:<hex>) of the pipeline code that wrote the vectors",
    )
    parser.add_argument(
        "--owner-id",
        action="append",
        help="account allowed to import and search the dataset; repeat for more. "
        "Omit to allow every signed-in user.",
    )
    parser.add_argument(
        "--milvus-uri", default=DEVELOPMENT_MILVUS, help="Milvus endpoint the server reaches"
    )
    parser.add_argument(
        "--artifact-root",
        default=DEVELOPMENT_ARTIFACTS,
        help="absolute server path for retrieval artifacts",
    )
    return parser.parse_args()


def fragment_rows(table: Path, names: list[str]) -> dict[str, int] | None:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None
    return {name: pq.ParquetFile(table / "parts" / name).metadata.num_rows for name in names}


def main() -> None:
    args = parse_args()
    table = args.table.resolve()
    if not REVISION.fullmatch(args.producer_revision):
        sys.exit("--producer-revision must be a 40-hex commit or sha256:<64 hex>")

    raw = (table / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    contract = manifest.get("embedding_contract")
    if not isinstance(contract, dict):
        sys.exit("manifest.json has no embedding_contract: the table has no committed product")
    fragments = manifest["fragments"]
    missing = [name for name in fragments if not (table / "parts" / name).is_file()]
    if missing:
        sys.exit(f"manifest lists fragments that are missing from parts/: {missing[:3]}")
    rows = fragment_rows(table, fragments)
    if rows is None:
        sys.exit(
            "install pyarrow: every table needs its fragment sizes checked, because "
            f"fragments above {MAX_FRAGMENT_ROWS} rows are rejected at import"
        )
    if max(rows.values(), default=0) > MAX_FRAGMENT_ROWS:
        sys.exit(
            f"a fragment has more than {MAX_FRAGMENT_ROWS} rows; rerun step 1 with a "
            f"smaller --clay-batch-size"
        )

    digest = hashlib.sha256(raw).hexdigest()
    dataset = {
        "id": args.dataset_id,
        "root": str(table),
        "manifest_sha256": digest,
        "index_type": "FLAT" if manifest["rows"] < FLAT_ROW_LIMIT else "AISAQ",
    }
    if args.owner_id:
        dataset["allowed_user_ids"] = args.owner_id
    space = {
        "model": "clay-v1.5",
        "dataset_revision": digest,
        "preparation_revision": args.producer_revision,
        "preparation_json": json.dumps({"embedding_contract": contract}, sort_keys=True),
        "dimension": manifest["vector_dim"],
        "output": "l2-normalized-cls",
        "metric": "squared_l2",
    }
    json.dump(
        {
            "milvus_uri": args.milvus_uri,
            "artifact_root": args.artifact_root,
            "allow_vector_imports": True,
            "datasets": [dataset],
            "external_spaces": [space],
        },
        sys.stdout,
        indent=2,
    )
    print()

    print(
        f"{manifest['rows']} chips in {len(fragments)} fragments; index {dataset['index_type']}",
        file=sys.stderr,
    )
    if dataset["index_type"] == "AISAQ":
        print(
            "1024 or more chips: the operator also needs build_gpu_uuid and "
            "build_receipts_root for the GPU index build",
            file=sys.stderr,
        )
    try:
        from geonemo.knowledge.embedding_retrieval.deployment import ExternalSpaceConfig
        from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile
    except ImportError:
        print(
            "Install geonemo-server to print the space ID; the operator can also read it "
            "from GET /v1/retrieval/contracts",
            file=sys.stderr,
        )
        return
    _, built = ExternalSpaceConfig(**space).contracts()
    profile = RetrievalProfile((built.id,), group_by="representation")
    print(f"space_id   {built.id}\nprofile_id {profile.id}", file=sys.stderr)


if __name__ == "__main__":
    main()
