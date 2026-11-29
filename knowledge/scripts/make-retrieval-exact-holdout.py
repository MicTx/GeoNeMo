#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze fresh geographically separated queries and compute a CPU exact L2 oracle.

Host-local, read-only dataset access; no model, GPU, service or network calls.
The default is metadata preflight. --run creates a new private output directory;
--run --resume restarts the oracle from existing frozen queries without resampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MAX_MANIFEST_BYTES = 64 * 1024 * 1024


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def array_digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


@contextmanager
def exclusive_output(path, *, binary=False):
    # Publish only complete files. Interrupted oracle writes leave the frozen
    # queries available for --resume; link never replaces an existing output.
    with NamedTemporaryFile(
        dir=path.parent,
        prefix="." + path.name,
        suffix=".tmp",
        mode="wb" if binary else "w",
        encoding=None if binary else "utf-8",
        delete=False,
    ) as temporary:
        try:
            yield temporary
            temporary.flush()
            os.link(temporary.name, path)
        finally:
            Path(temporary.name).unlink()


def write_json(path, value):
    with exclusive_output(path) as destination:
        destination.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_npz(path, **values):
    with exclusive_output(path, binary=True) as destination:
        np.savez(destination, **values)


def signature(value):
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


class Release:
    def __init__(self, root, manifest_sha256):
        self.root = root.resolve(strict=True)
        self.manifest_sha256 = manifest_sha256
        with (self.root / "manifest.json").open("rb") as source:
            raw = source.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES or hashlib.sha256(raw).hexdigest() != manifest_sha256:
            raise ValueError("source manifest differs from immutable pin")
        manifest = json.loads(raw)
        self.names, self.rows = manifest["fragments"], manifest["rows"]
        if (
            not isinstance(self.names, list)
            or not self.names
            or any(
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".parquet")
                for name in self.names
            )
            or len(set(self.names)) != len(self.names)
            or type(self.rows) is not int
            or self.rows < 1
        ):
            raise ValueError("invalid fragment inventory")
        self.dimension = len(self.table(0, ["vector"])["vector"][0].as_py())
        if not 1 <= self.dimension <= 65536:
            raise ValueError("invalid vector dimension")

    def table(self, ordinal, columns, *, capture_digest=False):
        path = self.root / "parts" / self.names[ordinal]
        if path.is_symlink() or path.resolve(strict=True).parent != (self.root / "parts"):
            raise ValueError("fragment escapes immutable source root")
        before = path.stat()
        with path.open("rb") as source:
            if signature(os.fstat(source.fileno())) != signature(before):
                raise ValueError("fragment changed before read")
            table = pq.ParquetFile(source).read(columns=columns)
            if capture_digest:
                source.seek(0)
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            finished = os.fstat(source.fileno())
        if signature(before) != signature(finished) or signature(before) != signature(path.stat()):
            raise ValueError("fragment changed during read")
        if not 1 <= len(table) <= 256:
            raise ValueError("fragment row count exceeds identity encoding")
        return (table, digest) if capture_digest else table

    def vectors(self, ordinal, expected_digest=None):
        if expected_digest is None:
            table = self.table(ordinal, ["vector"])
        else:
            table, digest = self.table(ordinal, ["vector"], capture_digest=True)
            if digest != expected_digest:
                raise ValueError("frozen contributor fragment changed")
        column = table["vector"].combine_chunks()
        if column.null_count or column.values.null_count:
            raise ValueError("null source vector")
        values = column.values.to_numpy()
        if values.dtype != np.dtype("float32") or len(values) != len(column) * self.dimension:
            raise ValueError("source requires original FP32 vectors")
        if not pa.types.is_fixed_size_list(column.type):
            if not np.all(np.diff(column.offsets.to_numpy()) == self.dimension):
                raise ValueError("source vector dimensions differ")
        values = values.reshape(-1, self.dimension)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite source vector")
        return values, ordinal * 256 + np.arange(len(values), dtype=np.int64)


def geographic_group(lat, lon):
    if (
        not math.isfinite(lat)
        or not math.isfinite(lon)
        or not -90 < lat < 90
        or not -180 <= lon <= 180
    ):
        raise ValueError("invalid source coordinates")
    return math.floor(lat), math.floor(lon)


def prior_exposure(release, prior_reference):
    with np.load(prior_reference, allow_pickle=False) as prior:
        keys = prior["query_pks"]
        if keys.ndim != 1 or keys.dtype.kind not in "iu" or not len(keys):
            raise ValueError("prior reference requires all original query_pks contributors")
        keys = [int(value) for value in keys]
    if len(set(keys)) != len(keys):
        raise ValueError("prior contributor identities must be unique")
    ordinals, groups, fragments = set(), set(), {}
    for key in keys:
        ordinal, row = divmod(key, 256)
        if not 0 <= ordinal < len(release.names):
            raise ValueError("prior contributor is outside source release")
        table, digest = release.table(ordinal, ["center_lat", "center_lon"], capture_digest=True)
        if str(ordinal) in fragments and fragments[str(ordinal)] != digest:
            raise ValueError("prior contributor fragment changed during freeze")
        fragments[str(ordinal)] = digest
        if row >= len(table):
            raise ValueError("prior contributor row is outside source fragment")
        groups.add(
            geographic_group(
                float(table["center_lat"][row].as_py()), float(table["center_lon"][row].as_py())
            )
        )
        ordinals.add(ordinal)
    return keys, ordinals, groups, fragments


def freeze(release, prior_reference, output, *, seed, queries, k, vector_stream_sha256):
    prior_digest = sha256(prior_reference)
    old_keys, old_ordinals, old_groups, fragments = prior_exposure(release, prior_reference)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little")
    )
    selected, used = [], set(old_groups)
    for raw_ordinal in rng.permutation(len(release.names)):
        ordinal = int(raw_ordinal)
        if ordinal in old_ordinals:
            continue
        table, digest = release.table(
            ordinal, ["center_lat", "center_lon", "vector"], capture_digest=True
        )
        row = int(rng.integers(len(table)))
        lat, lon = float(table["center_lat"][row].as_py()), float(table["center_lon"][row].as_py())
        block = geographic_group(lat, lon)
        if block in used or min(lat - block[0], block[0] + 1 - lat) < 0.02:
            continue
        if min(lon - block[1], block[1] + 1 - lon) * math.cos(math.radians(lat)) < 0.02:
            continue
        vector = np.asarray(table["vector"][row].as_py(), dtype=np.float32)
        if vector.shape != (release.dimension,) or not np.isfinite(vector).all():
            raise ValueError("invalid selected source vector")
        used.add(block)
        fragments[str(ordinal)] = digest
        selected.append((ordinal, row, block, vector))
        if len(selected) == queries * 3 // 2:
            break
    if len(selected) != queries * 3 // 2:
        raise ValueError(
            "insufficient fresh fragments/geographic groups; do not change frozen seed"
        )
    half = queries // 2
    vectors = np.stack(
        [v[3] for v in selected[:half]]
        + [0.6 * selected[half + i][3] + 0.4 * selected[queries + i][3] for i in range(half)]
    )
    norms = np.linalg.norm(vectors[half:], axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("mixed query has zero norm")
    vectors[half:] /= norms
    contributors = [[v[0] * 256 + v[1], -1] for v in selected[:half]] + [
        [
            selected[half + i][0] * 256 + selected[half + i][1],
            selected[queries + i][0] * 256 + selected[queries + i][1],
        ]
        for i in range(half)
    ]
    if sha256(prior_reference) != prior_digest:
        raise ValueError("prior exposure reference changed during freeze")
    plan = {
        "kind": "fresh_engineering_ANN_holdout",
        "seed": seed,
        "source_manifest_sha256": release.manifest_sha256,
        "vector_stream_sha256": vector_stream_sha256,
        "prior_reference_sha256": prior_digest,
        "prior_exposure_sha256": hashlib.sha256(
            json.dumps(old_keys, separators=(",", ":")).encode()
        ).hexdigest(),
        "corpus_rows": release.rows,
        "dimension": release.dimension,
        "queries": queries,
        "stored_queries": half,
        "mixed_queries": half,
        "k": k,
        "contributors": [list(filter(lambda value: value >= 0, row)) for row in contributors],
        "geographic_groups": [list(v[2]) for v in selected],
        "source_fragment_sha256": fragments,
        "source_provenance_sha256": hashlib.sha256(encoded(fragments).encode()).hexdigest(),
        "geographic_policy": (
            "unique1degreeblocks;excludeallpriorcontributorsblocks;2kmcenterboundarybuffer"
        ),
        "new_source_fragments": len(selected),
        "previous_exposed_source_fragments": len(old_ordinals),
        "query_recipe": "originalFP32;L2normalized0.6/0.4mixtureswithallcontributorsnew",
        "metric": "squared_l2",
        "model_training_exclusion": "unknown",
        "scientific_relevance": "notestablished",
        "no_tuning_after_freeze": True,
    }
    write_npz(
        output / "frozen-queries.npz",
        queries=vectors,
        contributors=np.asarray(contributors, dtype=np.int64),
        plan_json=np.asarray(encoded(plan)),
    )
    plan["queries_sha256"] = sha256(output / "frozen-queries.npz")
    write_json(output / "frozen-plan.json", plan)
    return plan


def frozen_plan(output):
    """Recover a missing JSON receipt from the complete immutable query envelope."""
    path = output / "frozen-queries.npz"
    with np.load(path, allow_pickle=False) as frozen:
        plan = json.loads(str(frozen["plan_json"].item()))
        queries, contributors = frozen["queries"], frozen["contributors"]
        if (
            queries.dtype != np.dtype("float32")
            or queries.shape != (plan["queries"], plan["dimension"])
            or not np.isfinite(queries).all()
            or contributors.shape != (plan["queries"], 2)
            or contributors.tolist()
            != [row + [-1] * (2 - len(row)) for row in plan["contributors"]]
        ):
            raise ValueError("invalid frozen query envelope")
    plan["queries_sha256"] = sha256(path)
    receipt = output / "frozen-plan.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != plan:
            raise ValueError("frozen plan receipt differs from query envelope")
    else:
        write_json(receipt, plan)
    return plan


def report_base(plan):
    return {
        key: value
        for key, value in plan.items()
        if key not in {"contributors", "geographic_groups", "source_fragment_sha256"}
    }


def verify_provenance(release, plan):
    fragments = plan["source_fragment_sha256"]
    if hashlib.sha256(encoded(fragments).encode()).hexdigest() != plan["source_provenance_sha256"]:
        raise ValueError("frozen source provenance differs")
    for ordinal, digest in fragments.items():
        release.vectors(int(ordinal), expected_digest=digest)


def recover_reference(release, output, plan):
    """Validate a committed oracle envelope and recover only its missing receipt."""
    path = output / "exact-reference.npz"
    if (output / "exact-reference.json").exists():
        raise ValueError("exact reference already exists; never overwrite or resample")
    with np.load(output / "frozen-queries.npz", allow_pickle=False) as frozen:
        queries = frozen["queries"].copy()
    with np.load(path, allow_pickle=False) as reference:
        report = json.loads(str(reference["report_json"].item()))
        ids, distances, actual_queries = (
            reference["ids"],
            reference["distances"],
            reference["queries"],
        )
        if (
            any(report.get(key) != value for key, value in report_base(plan).items())
            or report.get("reference_complete") is not True
            or report.get("source_provenance_verified") is not True
            or ids.dtype != np.dtype("int64")
            or distances.dtype != np.dtype("float64")
            or ids.shape != (plan["queries"], plan["k"])
            or distances.shape != ids.shape
            or not np.array_equal(queries, actual_queries)
            or not np.isfinite(distances).all()
            or np.any(distances < 0)
            or np.any(ids < 0)
            or np.any(ids // 256 >= len(release.names))
            or np.any(np.diff(distances, axis=1) < 0)
            or any(len(set(row.tolist())) != plan["k"] for row in ids)
            or array_digest(ids) != report.get("ids_sha256")
            or array_digest(distances) != report.get("distances_sha256")
        ):
            raise ValueError("invalid completed oracle envelope")
    # This bounded recheck covers only recorded query/prior contributors. The
    # completed full-stream commitment is retained; no exhaustive rescan occurs.
    verify_provenance(release, plan)
    report["reference_sha256"] = sha256(path)
    write_json(output / "exact-reference.json", report)
    return report


def oracle(release, output, plan):
    if frozen_plan(output) != plan:
        raise ValueError("oracle plan differs from frozen query envelope")
    query_file = output / "frozen-queries.npz"
    if sha256(query_file) != plan["queries_sha256"]:
        raise ValueError("frozen query bytes changed")
    with np.load(query_file, allow_pickle=False) as frozen:
        queries = frozen["queries"].copy()
    if queries.shape != (plan["queries"], release.dimension) or not np.isfinite(queries).all():
        raise ValueError("invalid frozen query contract")
    q = queries.astype(np.float64)
    qnorm = (q * q).sum(axis=1)[:, None]
    k = plan["k"]
    best = np.full((len(q), k), np.inf)
    best_ids = np.full((len(q), k), -1, dtype=np.int64)
    digest, rows, started = hashlib.sha256(), 0, time.monotonic()
    fragments = plan["source_fragment_sha256"]

    def read(ordinal):
        return release.vectors(ordinal, expected_digest=fragments.get(str(ordinal)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(release.names), 32):
            batches = list(pool.map(read, range(start, min(start + 32, len(release.names)))))
            raw = np.concatenate([x for x, _ in batches])
            ids = np.concatenate([keys for _, keys in batches])
            digest.update(raw.tobytes())
            x = raw.astype(np.float64)
            distances = np.maximum(0, (x * x).sum(axis=1)[None, :] + qnorm - 2 * (q @ x.T))
            # Resolve cutoff ties by primary key, rather than depending on argpartition order.
            for i, distance in enumerate(distances):
                count = min(k, len(ids))
                cutoff = np.partition(distance, count - 1)[count - 1]
                below, ties = np.flatnonzero(distance < cutoff), np.flatnonzero(distance == cutoff)
                nearest = np.concatenate((below, ties[: count - len(below)]))
                values = np.concatenate((best[i], distance[nearest]))
                keys = np.concatenate((best_ids[i], ids[nearest]))
                order = np.lexsort((keys, values))[:k]
                best[i], best_ids[i] = values[order], keys[order]
            rows += len(ids)
    if (
        rows != release.rows
        or digest.hexdigest() != plan["vector_stream_sha256"]
        or sha256(release.root / "manifest.json") != release.manifest_sha256
    ):
        raise ValueError("exact source stream differs from immutable release pins")
    if np.any(best_ids < 0):
        raise ValueError("source corpus has fewer rows than k")
    report = report_base(plan)
    report.update(
        arithmetic="FP64exhaustivenormsandmatrixmultiplyoveroriginalFP32",
        elapsed_seconds=time.monotonic() - started,
        gpu_used=False,
        model_used=False,
        reference_complete=True,
        query_source_fragments_disjoint=True,
        query_geographic_groups_disjoint=True,
        source_provenance_verified=True,
        ids_sha256=array_digest(best_ids),
        distances_sha256=array_digest(best),
        ANN_run=False,
    )
    write_npz(
        output / "exact-reference.npz",
        queries=queries,
        ids=best_ids,
        distances=best,
        report_json=np.asarray(encoded(report)),
    )
    report["reference_sha256"] = sha256(output / "exact-reference.npz")
    write_json(output / "exact-reference.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--prior-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--vector-stream-sha256", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        not 2 <= args.queries <= 128
        or args.queries % 2
        or not 1 <= args.k <= 240
        or not 1 <= len(args.seed) <= 256
        or any(
            not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in (args.manifest_sha256, args.vector_stream_sha256)
        )
    ):
        raise ValueError("invalid frozen query/oracle parameters")
    if args.resume and not args.run:
        raise ValueError("resume requires explicit --run")
    release = Release(args.source_root, args.manifest_sha256)
    if not args.run:
        print(
            json.dumps(
                {
                    "status": "preflight",
                    "source_rows": release.rows,
                    "dimension": release.dimension,
                    "will_not_run": True,
                }
            )
        )
        return
    if args.resume:
        status = args.output.lstat()
        if (
            not stat.S_ISDIR(status.st_mode)
            or status.st_uid != os.getuid()
            or status.st_mode & 0o077
        ):
            raise ValueError("resume requires an owned private output directory")
        plan = frozen_plan(args.output)
        if any(
            plan[key] != value
            for key, value in (
                ("source_manifest_sha256", args.manifest_sha256),
                ("vector_stream_sha256", args.vector_stream_sha256),
                ("prior_reference_sha256", sha256(args.prior_reference)),
                ("seed", args.seed),
                ("queries", args.queries),
                ("k", args.k),
            )
        ):
            raise ValueError("resume parameters differ from frozen plan")
    else:
        args.output.mkdir(mode=0o700, parents=False, exist_ok=False)
        plan = freeze(
            release,
            args.prior_reference,
            args.output,
            seed=args.seed,
            queries=args.queries,
            k=args.k,
            vector_stream_sha256=args.vector_stream_sha256,
        )
    if args.resume and (args.output / "exact-reference.npz").exists():
        report = recover_reference(release, args.output, plan)
    elif (args.output / "exact-reference.json").exists():
        raise ValueError("exact reference already exists; never overwrite or resample")
    else:
        report = oracle(release, args.output, plan)
    print(json.dumps({"reference_sha256": report["reference_sha256"], "reference_complete": True}))


if __name__ == "__main__":
    main()
