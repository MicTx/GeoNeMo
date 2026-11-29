# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from uuid import uuid4

import pytest

from geonemo.packs.maritime.vessel_detection.input_cleanup import (
    InputCleanupIntent,
    InputCleanupQueue,
    remove_staged_product,
)
from geonemo.packs.maritime.vessel_detection.runtime_contract import RuntimeContractError


def staged(tmp_path):
    run = uuid4()
    name = f"geonemo-vsl-s1-{run.hex}-1"
    attempt = tmp_path / "jobs" / "default" / name
    product = attempt / "input" / "product"
    product.mkdir(parents=True)
    (product / "image.tif").write_bytes(b"large staged image")
    encoded = b'{"immutable":"request"}'
    (attempt / "input" / "request.json").write_bytes(encoded)
    (attempt / "output").mkdir()
    (attempt / "output" / "result.json").write_bytes(b"durable result")
    intent = InputCleanupIntent(
        run_id=run,
        project_id="default",
        job_name=name,
        input_sha256=hashlib.sha256(encoded).hexdigest(),
    )
    return attempt, product, intent


def test_cleanup_preserves_request_results_source_and_presentation(tmp_path):
    attempt, product, intent = staged(tmp_path)
    source = tmp_path / "source.tif"
    source.write_bytes(b"original source")
    presentation = tmp_path / "presentation.png"
    presentation.write_bytes(b"GKB presentation")
    parts = tuple(attempt.relative_to(tmp_path).parts)
    remove_staged_product(tmp_path, parts, input_sha256=intent.input_sha256)
    remove_staged_product(tmp_path, parts, input_sha256=intent.input_sha256)
    assert not product.exists()
    assert (attempt / "input" / "request.json").is_file()
    assert (attempt / "output" / "result.json").read_bytes() == b"durable result"
    assert source.read_bytes() == b"original source"
    assert presentation.read_bytes() == b"GKB presentation"


@pytest.mark.parametrize("component", ["job", "input", "product", "request"])
def test_cleanup_refuses_symlink_paths_without_touching_target(tmp_path, component):
    attempt, product, intent = staged(tmp_path)
    target = tmp_path / "protected"
    target.mkdir()
    protected = target / "source.tif"
    protected.write_bytes(b"must survive")
    if component == "job":
        attempt.rename(attempt.with_name("original"))
        attempt.symlink_to(target, target_is_directory=True)
    elif component == "input":
        (attempt / "input").rename(attempt / "original-input")
        (attempt / "input").symlink_to(target, target_is_directory=True)
    elif component == "product":
        product.rename(product.with_name("original-product"))
        product.symlink_to(target, target_is_directory=True)
    else:
        request = attempt / "input" / "request.json"
        request.unlink()
        request.symlink_to(protected)
    with pytest.raises((OSError, RuntimeContractError)):
        remove_staged_product(
            tmp_path,
            tuple(attempt.relative_to(tmp_path).parts),
            input_sha256=intent.input_sha256,
        )
    assert protected.read_bytes() == b"must survive"


def test_cleanup_rejects_changed_input_identity(tmp_path):
    attempt, product, intent = staged(tmp_path)
    (attempt / "input" / "request.json").write_bytes(b"other attempt")
    with pytest.raises(RuntimeContractError, match="identity changed"):
        remove_staged_product(
            tmp_path,
            tuple(attempt.relative_to(tmp_path).parts),
            input_sha256=intent.input_sha256,
        )
    assert (product / "image.tif").is_file()


def test_durable_intent_survives_restart_and_acknowledgment(tmp_path):
    _, _, intent = staged(tmp_path)
    InputCleanupQueue(tmp_path).prepare(intent)
    recovered = InputCleanupQueue(tmp_path)
    assert recovered.pending() == [intent]
    recovered.acknowledge(intent)
    recovered.acknowledge(intent)
    assert InputCleanupQueue(tmp_path).pending() == []


def test_bad_intent_does_not_starve_bounded_retries(tmp_path):
    _, _, intent = staged(tmp_path)
    queue = InputCleanupQueue(tmp_path)
    queue.prepare(intent)
    (tmp_path / "input-cleanup" / "broken.json").write_text("invalid")
    for _ in range(3):
        if queue.pending(limit=1) == [intent]:
            break
    else:
        pytest.fail("valid cleanup intent was starved")
    assert InputCleanupQueue(tmp_path).pending(limit=32) == [intent]


def test_intent_must_bind_job_to_exact_run(tmp_path):
    _, _, intent = staged(tmp_path)
    payload = json.loads(intent.model_dump_json())
    payload["run_id"] = str(uuid4())
    with pytest.raises(ValueError, match="committed run"):
        InputCleanupIntent.model_validate(payload)
