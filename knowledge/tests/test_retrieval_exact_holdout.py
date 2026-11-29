# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A tiny independent Parquet oracle makes the real-data holdout reproducible offline."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

spec = importlib.util.spec_from_file_location(
    "make_retrieval_exact_holdout",
    Path(__file__).resolve().parents[2] / "knowledge/scripts/make-retrieval-exact-holdout.py",
)
holdout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(holdout)


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "source"
    (root / "parts").mkdir(parents=True)
    rng = np.random.default_rng(194)
    vectors, keys, groups, names = [], [], [], []
    for ordinal in range(20):
        values = rng.normal(size=(3, 8)).astype(np.float32)
        # Real duplicate vectors exercise deterministic distance/primary-key ties.
        if ordinal == 1:
            values[1] = vectors[0][0]
        lat, lon = 35.5, -120 + ordinal + 0.5
        if ordinal == 5:
            lon = -119.5  # Another fragment in the previously exposed block.
        name = f"part-{ordinal:03d}.parquet"
        pq.write_table(
            pa.table(
                {
                    "vector": pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 8),
                    "center_lat": [lat] * 3,
                    "center_lon": [lon] * 3,
                }
            ),
            root / "parts" / name,
        )
        names.append(name)
        vectors.append(values)
        keys.extend(ordinal * 256 + row for row in range(3))
        groups.append(holdout.geographic_group(lat, lon))
    raw = json.dumps({"fragments": names, "rows": 60}).encode()
    (root / "manifest.json").write_bytes(raw)
    prior = tmp_path / "prior.npz"
    # IDs are authoritative; these intentionally do not match legacy seed20 reconstruction.
    np.savez(prior, query_pks=np.asarray([1, 2 * 256], dtype=np.int64))
    return {
        "root": root,
        "prior": prior,
        "values": np.concatenate(vectors),
        "keys": np.asarray(keys),
        "groups": groups,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "vector_stream_sha256": hashlib.sha256(np.concatenate(vectors).tobytes()).hexdigest(),
    }


def args(release, output):
    return [
        "make-retrieval-exact-holdout",
        "--source-root",
        str(release["root"]),
        "--prior-reference",
        str(release["prior"]),
        "--output",
        str(output),
        "--manifest-sha256",
        release["manifest_sha256"],
        "--vector-stream-sha256",
        release["vector_stream_sha256"],
        "--seed",
        "frozen-parquet-engineering-holdout-v1",
        "--queries",
        "4",
        "--k",
        "3",
    ]


def test_fresh_holdout_exact_oracle_and_disjoint_provenance(release, tmp_path, monkeypatch):
    output = tmp_path / "output"
    arguments = args(release, output)
    monkeypatch.setattr(sys, "argv", arguments)
    holdout.main()
    assert not output.exists()  # Default preflight cannot freeze/select or write data.
    monkeypatch.setattr(sys, "argv", arguments + ["--run"])
    holdout.main()
    plan = json.loads((output / "frozen-plan.json").read_text())
    report = json.loads((output / "exact-reference.json").read_text())
    assert plan["new_source_fragments"] == 6
    ordinals = [pk // 256 for row in plan["contributors"] for pk in row]
    assert len(set(ordinals)) == 6 and not set(ordinals) & {0, 2}
    blocks = {tuple(block) for block in plan["geographic_groups"]}
    assert len(blocks) == 6
    assert not blocks & {release["groups"][0], release["groups"][2]}
    assert plan["prior_exposure_sha256"] == hashlib.sha256(b"[1,512]").hexdigest()
    assert report["reference_complete"] and not report["ANN_run"]
    assert report["model_training_exclusion"] == "unknown"
    assert report["scientific_relevance"] == "notestablished"
    assert not report["gpu_used"] and not report["model_used"]
    with np.load(output / "exact-reference.npz") as result:
        for index, query in enumerate(result["queries"]):
            contributors = plan["contributors"][index]
            inputs = [
                release["values"][np.flatnonzero(release["keys"] == key)[0]] for key in contributors
            ]
            expected_query = inputs[0].copy()
            if len(inputs) == 2:
                expected_query = 0.6 * inputs[0] + 0.4 * inputs[1]
                expected_query /= np.linalg.norm(expected_query)
            np.testing.assert_array_equal(query, expected_query)
            # Independent FP64 direct subtraction, no norm/dot-product identity.
            distances = np.sum(
                (release["values"].astype(np.float64) - query.astype(np.float64)) ** 2, axis=1
            )
            order = np.lexsort((release["keys"], distances))[:3]
            np.testing.assert_array_equal(result["ids"][index], release["keys"][order])
            np.testing.assert_allclose(result["distances"][index], distances[order], atol=1e-12)
    before = holdout.sha256(output / "frozen-queries.npz")
    with pytest.raises(FileExistsError):
        holdout.main()
    assert holdout.sha256(output / "frozen-queries.npz") == before


def test_interrupted_oracle_resumes_frozen_queries_without_resampling(
    release, tmp_path, monkeypatch
):
    output = tmp_path / "interrupted"
    arguments = args(release, output)
    actual_oracle = holdout.oracle
    monkeypatch.setattr(
        holdout, "oracle", lambda *_: (_ for _ in ()).throw(RuntimeError("interrupted"))
    )
    monkeypatch.setattr(sys, "argv", arguments + ["--run"])
    with pytest.raises(RuntimeError, match="interrupted"):
        holdout.main()
    before = holdout.sha256(output / "frozen-queries.npz")
    monkeypatch.setattr(holdout, "oracle", actual_oracle)
    monkeypatch.setattr(
        holdout, "freeze", lambda *_args, **_kwargs: pytest.fail("resampled queries")
    )
    monkeypatch.setattr(sys, "argv", arguments + ["--run", "--resume"])
    holdout.main()
    assert holdout.sha256(output / "frozen-queries.npz") == before
    with pytest.raises(ValueError, match="already exists"):
        holdout.main()


def test_source_stream_mismatch_cannot_publish_reference(release, tmp_path):
    source = holdout.Release(release["root"], release["manifest_sha256"])
    output = tmp_path / "mismatch"
    output.mkdir()
    plan = holdout.freeze(
        source,
        release["prior"],
        output,
        seed="frozen-test",
        queries=4,
        k=3,
        vector_stream_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="immutable release pins"):
        holdout.oracle(source, output, plan)
    assert (output / "frozen-queries.npz").exists()
    assert not (output / "exact-reference.npz").exists()
    assert not (output / "exact-reference.json").exists()


def test_partial_output_is_not_published_and_existing_output_cannot_be_replaced(
    tmp_path, monkeypatch
):
    target = tmp_path / "reference.npz"

    def interrupted(destination, **_values):
        destination.write(b"partial")
        raise RuntimeError("interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(holdout.np, "savez", interrupted)
        with pytest.raises(RuntimeError, match="interrupted write"):
            holdout.write_npz(target, queries=np.ones((2, 8)))
    assert not target.exists()
    holdout.write_npz(target, queries=np.ones((2, 8)))
    digest = holdout.sha256(target)
    with pytest.raises(FileExistsError):
        holdout.write_npz(target, queries=np.zeros((2, 8)))
    assert holdout.sha256(target) == digest


def test_resume_recovers_frozen_plan_receipt_without_resampling(release, tmp_path, monkeypatch):
    output = tmp_path / "freeze-receipt-interrupted"
    arguments = args(release, output)
    actual_write = holdout.write_json

    def interrupted(path, value):
        if path.name == "frozen-plan.json":
            raise RuntimeError("freeze receipt interrupted")
        return actual_write(path, value)

    monkeypatch.setattr(holdout, "write_json", interrupted)
    monkeypatch.setattr(sys, "argv", arguments + ["--run"])
    with pytest.raises(RuntimeError, match="freeze receipt interrupted"):
        holdout.main()
    assert not (output / "frozen-plan.json").exists()
    query_digest = holdout.sha256(output / "frozen-queries.npz")
    monkeypatch.setattr(holdout, "write_json", actual_write)
    monkeypatch.setattr(
        holdout, "freeze", lambda *_args, **_kwargs: pytest.fail("resampled queries")
    )
    monkeypatch.setattr(sys, "argv", arguments + ["--run", "--resume"])
    holdout.main()
    assert holdout.sha256(output / "frozen-queries.npz") == query_digest
    assert (output / "frozen-plan.json").exists() and (output / "exact-reference.json").exists()


def test_resume_recovers_oracle_receipt_without_full_source_rescan(release, tmp_path, monkeypatch):
    output = tmp_path / "oracle-receipt-interrupted"
    arguments = args(release, output)
    actual_write = holdout.write_json

    def interrupted(path, value):
        if path.name == "exact-reference.json":
            raise RuntimeError("oracle receipt interrupted")
        return actual_write(path, value)

    monkeypatch.setattr(holdout, "write_json", interrupted)
    monkeypatch.setattr(sys, "argv", arguments + ["--run"])
    with pytest.raises(RuntimeError, match="oracle receipt interrupted"):
        holdout.main()
    assert not (output / "exact-reference.json").exists()
    query_digest = holdout.sha256(output / "frozen-queries.npz")
    reference_digest = holdout.sha256(output / "exact-reference.npz")
    monkeypatch.setattr(holdout, "write_json", actual_write)
    monkeypatch.setattr(holdout, "oracle", lambda *_: pytest.fail("repeated full source scan"))
    read, calls = holdout.Release.vectors, []

    def track(self, ordinal, expected_digest=None):
        calls.append(ordinal)
        return read(self, ordinal, expected_digest=expected_digest)

    monkeypatch.setattr(holdout.Release, "vectors", track)
    monkeypatch.setattr(sys, "argv", arguments + ["--run", "--resume"])
    holdout.main()
    assert holdout.sha256(output / "frozen-queries.npz") == query_digest
    assert holdout.sha256(output / "exact-reference.npz") == reference_digest
    assert len(calls) == 8  # Six new and two prior contributor fragments, not all twenty.
    report = json.loads((output / "exact-reference.json").read_text())
    assert report["reference_sha256"] == reference_digest
    assert report["source_provenance_verified"]


def test_corrupt_oracle_envelope_cannot_recreate_success_receipt(release, tmp_path, monkeypatch):
    output = tmp_path / "corrupt-reference"
    monkeypatch.setattr(sys, "argv", args(release, output) + ["--run"])
    holdout.main()
    (output / "exact-reference.json").unlink()
    path = output / "exact-reference.npz"
    with np.load(path, allow_pickle=False) as reference:
        arrays = {key: reference[key].copy() for key in reference.files}
    arrays["distances"][0, -1] += 0.5
    np.savez(path, **arrays)  # Deliberate corruption outside the utility.
    monkeypatch.setattr(sys, "argv", args(release, output) + ["--run", "--resume"])
    with pytest.raises(ValueError, match="invalid completed oracle envelope"):
        holdout.main()
    assert not (output / "exact-reference.json").exists()


def test_freeze_snapshot_cannot_be_restored_to_other_source_bytes_before_oracle(release, tmp_path):
    source = holdout.Release(release["root"], release["manifest_sha256"])
    original_files = {}
    for path in (release["root"] / "parts").glob("*.parquet"):
        original_files[path] = path.read_bytes()
        table = pq.ParquetFile(path).read()
        values = np.asarray(table["vector"].to_pylist(), dtype=np.float32) + np.float32(0.25)
        pq.write_table(
            table.set_column(
                0,
                "vector",
                pa.FixedSizeListArray.from_arrays(
                    pa.array(values.ravel()),
                    8,
                ),
            ),
            path,
        )
    output = tmp_path / "restored-snapshot"
    output.mkdir(mode=0o700)
    plan = holdout.freeze(
        source,
        release["prior"],
        output,
        seed="frozen-test",
        queries=4,
        k=3,
        vector_stream_sha256=release["vector_stream_sha256"],
    )
    for path, original in original_files.items():
        path.write_bytes(original)
    # The original vector stream would match its pin; the captured query sources do not.
    with pytest.raises(ValueError, match="frozen contributor fragment changed"):
        holdout.oracle(source, output, plan)
    assert not (output / "exact-reference.npz").exists()


@pytest.mark.parametrize("unsafe", ["public-directory", "symlink"])
def test_resume_rejects_nonprivate_or_symlink_output(release, tmp_path, monkeypatch, unsafe):
    output = tmp_path / "unsafe"
    if unsafe == "public-directory":
        output.mkdir(mode=0o755)
        output.chmod(0o755)
    else:
        target = tmp_path / "private"
        target.mkdir(mode=0o700)
        output.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(sys, "argv", args(release, output) + ["--run", "--resume"])
    with pytest.raises(ValueError, match="owned private output directory"):
        holdout.main()


def test_prior_exposure_reference_change_during_selection_cannot_freeze(
    release, tmp_path, monkeypatch
):
    source = holdout.Release(release["root"], release["manifest_sha256"])
    actual_exposure = holdout.prior_exposure

    def changed_prior(*arguments):
        exposure = actual_exposure(*arguments)
        np.savez(release["prior"], query_pks=np.asarray([3 * 256], dtype=np.int64))
        return exposure

    monkeypatch.setattr(holdout, "prior_exposure", changed_prior)
    output = tmp_path / "changed-prior"
    output.mkdir(mode=0o700)
    with pytest.raises(ValueError, match="prior exposure reference changed during freeze"):
        holdout.freeze(
            source,
            release["prior"],
            output,
            seed="frozen-test",
            queries=4,
            k=3,
            vector_stream_sha256=release["vector_stream_sha256"],
        )
    assert not (output / "frozen-queries.npz").exists()
    assert not (output / "frozen-plan.json").exists()
