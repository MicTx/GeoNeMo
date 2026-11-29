# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public diagnostics explain known failures without returning exception payloads."""

import pytest

from geonemo.reference.orchestration.agent_service.failures import explain_failure


@pytest.mark.parametrize(
    ("error", "stage", "code"),
    [
        ("Fabric runtime startup failed", "execution", "runtime_startup_failed"),
        ("worker_interrupted", "execution", "worker_interrupted"),
        ("ReadTimeout: timed out", "execution", "execution_timeout"),
        ("RateLimitError", "execution", "request_rate_limited"),
        ("Agents gateway HTTP 401", "execution", "request_not_authorized"),
        ("AuthenticationError", "execution", "request_not_authorized"),
        ("GraphRecursionError", "execution", "step_limit_reached"),
        ("context_length_exceeded", "execution", "model_context_exceeded"),
        ("Agents gateway HTTP 502", "execution", "agent_request_failed"),
        ("opaque error", "execution", "task_failed"),
        ("session unavailable", "session", "session_provisioning_failed"),
        ("image pull failed", "deployment", "deployment_failed"),
    ],
)
def test_failure_explanations_never_echo_private_evidence(error, stage, code):
    failure = explain_failure(
        error + " http://private.invalid /private/path Bearer SECRET assignment_token=PRIVATE",
        stage=stage,
    )
    assert failure.code == code
    assert failure.summary
    assert failure.recovery
    payload = failure.model_dump_json()
    for private in ("private.invalid", "/private/path", "SECRET", "PRIVATE"):
        assert private not in payload


def test_empty_scope_alone_does_not_misclassify_an_unrelated_failure():
    assert explain_failure("ReadTimeout", missing_collections=True).code == "execution_timeout"
