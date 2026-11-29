# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private invocation validation and handle-owned enrichment across threads."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from geonemo_agents.trace_context import (
    _CURRENT,
    _HANDLES,
    bind,
    invocation_identity,
    patch_emitter,
)

RUN_ID = "3bde1876-8d53-4fee-beea-3091d2d313c9"


def test_dynamic_metadata_cannot_override_deployment_scope():
    valid = {"schema_version": 1, "conversation_id": "conversation", "run_id": RUN_ID}
    assert invocation_identity(valid, RUN_ID) == valid
    for name in ("agent_id", "deployment_id", "project_id", "endpoint", "api_key"):
        with pytest.raises(ValueError):
            invocation_identity({**valid, name: "untrusted"}, RUN_ID)
    with pytest.raises(ValueError):
        invocation_identity({**valid, "run_id": "mismatched"}, RUN_ID)


def test_enrichment_preserves_native_payload_and_metadata_and_cleans_thread_handles():
    calls = []
    count = 0

    def native(name, payload=None, **kwargs):
        nonlocal count
        count += 1
        calls.append((name, payload, kwargs))
        return SimpleNamespace(uuid=f"handle-{count}")

    module = SimpleNamespace(emit=native)
    patch_emitter(module, "emit", get_handle=lambda: None)
    wrapped = module.emit
    patch_emitter(module, "emit", get_handle=lambda: None)
    assert wrapped is module.emit
    first = {"agent_id": "agent-A", "run_id": RUN_ID}
    payload = object()
    metadata = {"existing": {"native": True}, "geonemo": {"agent_id": "untrusted"}}
    with bind(first):
        handle = module.emit("agent", payload, metadata=metadata)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(module.emit, "tool", payload, handle=handle).result()
        assert calls[0][1] is payload
        assert calls[0][2]["metadata"] == {"existing": {"native": True}, "geonemo": first}
        assert calls[1][2]["metadata"]["geonemo"] == first
        assert metadata["geonemo"]["agent_id"] == "untrusted"
    assert not _HANDLES and _CURRENT.get() is None
    module.emit("after", payload, handle=handle)
    assert "metadata" not in calls[-1][2]
    module.emit(
        "delayed-completion",
        payload,
        handle=handle,
        metadata={"geonemo": {"run_id": "wrong"}, "native": "kept"},
    )
    assert calls[-1][2]["metadata"] == {"native": "kept"}


def test_failed_or_cancelled_binding_does_not_leak_to_next_invocation():
    with pytest.raises(asyncio.CancelledError), bind({"run_id": RUN_ID}):
        raise asyncio.CancelledError
    assert _CURRENT.get() is None


def test_end_uses_handle_owner_and_does_not_adopt_a_later_invocation():
    calls = []
    handle = SimpleNamespace(uuid="old-handle")
    module = SimpleNamespace(start=lambda **kw: handle, end=lambda h, **kw: calls.append(kw))
    patch_emitter(module, "start", get_handle=lambda: None)
    patch_emitter(module, "end", get_handle=lambda: None, start=False)
    old = {"run_id": "old-run"}
    with bind(old):
        module.start()
        with bind({"run_id": "new-run"}):
            module.end(handle)
            assert calls[-1]["metadata"]["geonemo"] == old
    with bind({"run_id": "next-run"}):
        module.end(handle, metadata={"geonemo": {"run_id": "spoof"}, "native": "kept"})
        assert calls[-1]["metadata"] == {"native": "kept"}


def test_multiple_memberships_are_bounded_owned_and_do_not_change_scope():
    valid = {
        "schema_version": 1,
        "conversation_id": "conversation",
        "run_id": RUN_ID,
        "workflow_execution_ids": ["source-A", "source-B"],
        "workflow_execution_count": 2,
    }
    parsed = invocation_identity(valid, RUN_ID)
    valid["workflow_execution_ids"].append("changed-by-caller")
    assert parsed["workflow_execution_ids"] == ["source-A", "source-B"]
    for invalid in (["same", "same"], ["too many"] * 129, [""], "string"):
        with pytest.raises(ValueError):
            invocation_identity({**valid, "workflow_execution_ids": invalid}, RUN_ID)
