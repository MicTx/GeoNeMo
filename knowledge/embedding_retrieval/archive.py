# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local conversion of neutral historical vectors into pinned source-backed datasets.

No historical backend adapter is installed or invoked here. The caller supplies
an immutable private JSONL export and its actual storage/provenance declarations.
Unknown model identities stay isolated in import-only snapshot spaces.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from geonemo.client import validate_project_id

from .contracts import canonical
from .datasets import FLAT_MAX_ROWS, DatasetConfig
from .deployment import ExternalSpaceConfig

FORMAT = "geonemo-vector-archive/v1"
MAX_LINE_BYTES = 1024 * 1024


def _signature(value):
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


class ArchiveHeader(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    format: str
    dataset_id: str
    owner_id: str | None = Field(max_length=256)
    project_id: str | None
    producer: str = Field(min_length=1, max_length=256)
    producer_revision: str = Field(pattern=r"^(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})$")
    model_label: str = Field(min_length=1, max_length=256)
    legacy_space_id: str | None
    dimension: int = Field(ge=1, le=65536)
    stored_metric: str
    stored_output: str = Field(min_length=1, max_length=256)

    @field_validator("format")
    @classmethod
    def version(cls, value):
        if value != FORMAT:
            raise ValueError("unsupported neutral archive format")
        return value

    @field_validator("dataset_id", "project_id")
    @classmethod
    def identifiers(cls, value):
        return validate_project_id(value) if value is not None else None

    @field_validator("owner_id", "legacy_space_id")
    @classmethod
    def bounded_identity(cls, value):
        if value is not None and not 0 < len(value) <= 1024:
            raise ValueError("invalid historical identity")
        return value

    @field_validator("stored_metric")
    @classmethod
    def metric(cls, value):
        if value not in {"cosine", "dot", "euclid"}:
            raise ValueError("unknown historical storage metric")
        return value


def _object(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ValueError("archive lines must be JSON objects")
    return value


def _rows(stream):
    while raw := stream.readline(MAX_LINE_BYTES + 1):
        if len(raw) > MAX_LINE_BYTES:
            raise ValueError("archive row exceeds byte budget")
        yield _object(raw)


def _row(row, header):
    if set(row) != {"id", "vector", "payload", "provenance"}:
        raise ValueError("neutral row requires ID, vector, payload and provenance")
    if not isinstance(row["id"], str) or not 0 < len(row["id"]) <= 4096:
        raise ValueError("historical ID must be a bounded string")
    for field in ("payload", "provenance"):
        value = row[field]
        if not isinstance(value, dict):
            raise ValueError("historical payload/provenance must be objects")
        for key in ("owner_id", "project_id"):
            if key in value and value[key] != getattr(header, key):
                raise ValueError("row scope conflicts with archive scope")
    vector = row["vector"]
    if (
        not isinstance(vector, list)
        or len(vector) != header.dimension
        or any(type(value) not in {int, float} or not math.isfinite(value) for value in vector)
    ):
        raise ValueError("historical vector violates dimension/finiteness")
    with np.errstate(over="ignore"):
        values = np.asarray(vector, dtype="<f4")
    if any(
        float(converted) != original for converted, original in zip(values, vector, strict=True)
    ):
        raise ValueError("historical components must round-trip exactly through FP32")
    if header.stored_metric == "cosine" and not np.any(values):
        raise ValueError("zero original has no cosine interpretation")
    return values


def convert_archive(source: Path, output: Path, *, run=False, shared=False, index_type=None):
    """Validate or convert one scope/space archive; never mutate input or existing output."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if index_type not in {None, "FLAT"}:
        raise ValueError("only the explicit bounded FLAT override is supported")
    if source.is_symlink() or not source.is_file():
        raise ValueError("neutral export must be a regular file")
    before = source.stat()
    with source.open("rb") as stream:
        if _signature(os.fstat(stream.fileno())) != _signature(before):
            raise ValueError("neutral export changed before conversion")
        source_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        rows = _rows(stream)
        header = ArchiveHeader.model_validate(next(rows))
        if index_type == "FLAT" and (
            header.dimension != 2048 or header.stored_metric not in {"cosine", "euclid"}
        ):
            raise ValueError("explicit FLAT requires 1024..250000 2048D cosine/Euclid originals")
        if shared and header.owner_id is not None:
            raise ValueError("owned historical vectors cannot opt into shared visibility")
        contract = {
            "format": FORMAT,
            "origin_snapshot_sha256": source_digest,
            "identity": "producer-reported; weights/preparation not independently verified",
            "stored_metric": header.stored_metric,
            "stored_output": header.stored_output,
            "index_projection": (
                "fp64-l2-unit-fp32-v1" if header.stored_metric == "cosine" else "identity"
            ),
            "dtype": "float32",
        }
        if run:
            output.mkdir(mode=0o700, exist_ok=False)
            (output / "parts").mkdir(mode=0o700)
        seen, batch, names, count, batch_bytes = set(), [], [], 0, 0
        vector_digest = hashlib.sha256()
        mapping = (output / "origin-map.jsonl").open("x", encoding="utf-8") if run else None

        def flush():
            nonlocal batch_bytes
            if not batch:
                return
            name = f"part-{len(names):08x}.parquet"
            if run:
                table = pa.table(
                    {
                        "vector": pa.FixedSizeListArray.from_arrays(
                            pa.array(np.concatenate([value[1] for value in batch])),
                            header.dimension,
                        ),
                        "chip_id": [value[0]["id"] for value in batch],
                        "embedding_contract": [canonical(contract)] * len(batch),
                        "metadata_json": [
                            canonical(
                                {
                                    "origin_id": value[0]["id"],
                                    "payload": value[0]["payload"],
                                    "provenance": value[0]["provenance"],
                                }
                            )
                            for value in batch
                        ],
                    }
                )
                pq.write_table(table, output / "parts" / name, compression="zstd")
                if (output / "parts" / name).stat().st_size > 8 * 1024 * 1024:
                    raise ValueError("neutral fragment exceeds source admission budget")
                for ordinal, (row, values) in enumerate(batch):
                    mapping.write(
                        canonical(
                            {
                                "id": row["id"],
                                "fragment": name,
                                "row": ordinal,
                                "vector_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                            }
                        )
                        + "\n"
                    )
            names.append(name)
            batch.clear()
            batch_bytes = 0

        try:
            for row in rows:
                if index_type == "FLAT" and count >= FLAT_MAX_ROWS:
                    raise ValueError("explicit FLAT exceeds its bounded row inventory")
                values = _row(row, header)
                if row["id"] in seen:
                    raise ValueError("duplicate historical ID")
                seen.add(row["id"])
                encoded_bytes = len(canonical(row).encode()) + values.nbytes
                if batch and (
                    len(batch) == min(256, 1048576 // header.dimension)
                    or batch_bytes + encoded_bytes > 4 * 1024 * 1024
                ):
                    flush()
                batch.append((row, values))
                batch_bytes += encoded_bytes
                vector_digest.update(values.tobytes())
                count += 1
            flush()
        finally:
            if mapping:
                mapping.close()
        finished = os.fstat(stream.fileno())
    if _signature(finished) != _signature(before) or _signature(source.stat()) != _signature(
        before
    ):
        raise ValueError("neutral export changed during conversion")
    if not count:
        raise ValueError("neutral export contains no vectors")
    if index_type == "FLAT" and not (
        header.dimension == 2048
        and 1024 <= count <= FLAT_MAX_ROWS
        and header.stored_metric in {"cosine", "euclid"}
    ):
        raise ValueError("explicit FLAT requires 1024..250000 2048D cosine/Euclid originals")
    result = {
        "status": "converted" if run else "preflight",
        "rows": count,
        "fragments": len(names),
        "source_sha256": source_digest,
        "vector_stream_sha256": vector_digest.hexdigest(),
        "serving_supported": header.stored_metric in {"cosine", "euclid"},
        "searchable": False,
        "index_qualification": "not_run",
        "pending_reasons": []
        + ([] if header.dimension in {32, 1024, 2048} else ["dimension_not_qualified"])
        + ([] if header.stored_metric != "dot" else ["inner_product_serving_not_qualified"]),
        "query_policy": (
            "preserve raw originals; normalize index/query copies using FP64 L2 norms "
            "then FP32 projection; cosine distance is projected squared-L2 divided by two"
            if header.stored_metric == "cosine"
            else "stored metric recorded; no query encoding inferred"
        ),
        "normalization": "original bytes preserved exactly; index projection recorded separately",
        "visibility": (
            "operator-confirmed-historically-shared" if shared else "owner-only-or-denied"
        ),
    }
    if not run:
        return result
    manifest = {
        "rows": count,
        "fragments": names,
        "vector_dim": header.dimension,
        "embedding_contract": contract,
        "archive_header": header.model_dump(),
    }
    path = output / "manifest.json"
    with path.open("x", encoding="utf-8") as destination:
        destination.write(canonical(manifest) + "\n")
    manifest_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dataset = DatasetConfig(
        id=header.dataset_id,
        root=output.resolve(),
        manifest_sha256=manifest_digest,
        allowed_user_ids=None if shared else [header.owner_id] if header.owner_id else [],
        project_id=header.project_id,
        index_type=index_type or ("FLAT" if count < 1024 else "AISAQ"),
    )
    configuration = {"datasets": [dataset.model_dump(mode="json")], "external_spaces": []}
    if result["serving_supported"]:
        external = ExternalSpaceConfig(
            model="archived-" + hashlib.sha256(header.model_label.encode()).hexdigest()[:16],
            dataset_revision=manifest_digest,
            preparation_revision=header.producer_revision,
            preparation_json=canonical({"embedding_contract": contract}),
            dimension=header.dimension,
            output="stored-original",
            metric="cosine" if header.stored_metric == "cosine" else "squared_l2",
        )
        configuration["external_spaces"] = [external.model_dump(mode="json", exclude_none=True)]
    else:
        configuration["blocked_reason"] = (
            "stored inner-product ranking has no qualified serving route"
        )
    with (output / "retrieval-config-fragment.json").open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(configuration, indent=2) + "\n")
    with (output / "conversion-receipt.json").open("x", encoding="utf-8") as destination:
        destination.write(
            json.dumps(result | {"manifest_sha256": manifest_digest}, indent=2) + "\n"
        )
    return result
