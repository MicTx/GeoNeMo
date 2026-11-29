# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Managed launch preserves explicit intent, effective limits, and safe controls."""

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from geonemo.reference.orchestration.agent_service.api.agent_instances import (
    LaunchAgentInstanceRequest,
    submit_task,
)
from geonemo.reference.orchestration.agent_service.api.agents import CreateRunRequest
from test_agent_instances import body, launch, launch_instance

pytest_plugins = ["test_agent_instances"]


def managed_body(runtime, **overrides):
    request = body(runtime).model_dump()
    request.pop("ttl_seconds")
    request.update(work_mode="collection_vessel_reports", publication_requested=True)
    request.update(overrides)
    return LaunchAgentInstanceRequest.model_validate(request)


def test_managed_lifetime_default_is_unlimited_but_explicit_duration_is_respected(runtime):
    assert managed_body(runtime).ttl_seconds is None
    assert managed_body(runtime, ttl_seconds=3600).ttl_seconds == 3600
    assert managed_body(runtime, ttl_seconds=None).ttl_seconds is None
    assert body(runtime).ttl_seconds == 28_800


def test_managed_launch_requires_publication_intent(runtime):
    with pytest.raises(ValidationError, match="explicit publication intent"):
        managed_body(runtime, publication_requested=False)


def test_disabled_managed_launch_cannot_create_instance_or_deployment(runtime):
    before = len(runtime.agent_store.list_instances()[0])
    with pytest.raises(HTTPException) as caught:
        launch_instance(managed_body(runtime), runtime, "managed-disabled")
    assert caught.value.status_code == 409
    assert "relaunch" in caught.value.detail
    assert len(runtime.agent_store.list_instances()[0]) == before


def test_managed_instance_rejects_interactive_followup(runtime):
    view = launch(runtime)
    stored = runtime.agent_store.instances[view.id]
    stored.work_mode = "collection_vessel_reports"
    with pytest.raises(HTTPException) as caught:
        submit_task(
            view.id, CreateRunRequest(message="unrelated task"), runtime, "followup-managed"
        )
    assert caught.value.status_code == 409


def test_managed_stage_tokens_are_redacted_from_public_prompt_and_output():
    import json

    from geonemo.reference.orchestration.agent_service.api.agent_instances import (
        _public_output,
        _public_prompt,
    )

    token = "s" * 64
    prompt = json.dumps(
        {
            "schema_version": "geonemo-collection-task/v1",
            "work_id": "work",
            "stage": "start_detection",
            "assignment_token": token,
        }
    )
    assert token not in _public_prompt(prompt)
    assert "assignment_token" not in _public_prompt(prompt)
    assert json.loads(_public_prompt(prompt))["work_id"] == "work"
    assert _public_output("Token " + token, prompt) == "Token [redacted]"
    assert _public_prompt("ordinary prompt") == "ordinary prompt"
