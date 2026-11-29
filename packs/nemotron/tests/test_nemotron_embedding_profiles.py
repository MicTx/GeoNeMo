# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's embedding admission tests, run with the real Nemotron VL adapter.

The toolkit's tests use a fixture model adapter that sends the same OpenAI-compatible request;
here the embedding fixture's profiles use this pack's adapter instead.
"""

from geonemo.packs.nemotron.adapter import NemotronVLAdapter
from test_embedding_profiles import (
    system,
    test_bad_vectors_and_duplicate_indices_are_rejected,
    test_caller_credentials_body_and_image_inputs_are_isolated,
    test_failures_are_sanitized_without_retry_or_fallback,
    test_injected_client_auth_and_cookies_cannot_supply_global_credentials,
    test_invocation_rechecks_rotation_disable_and_workload_override,
    test_missing_connection_never_falls_back_and_local_no_auth_is_explicit,
    test_no_auth_gateway_rejects_incompatible_protocol_without_provider_call,
)

# The embedding fixture's profiles use this adapter.
EMBEDDING_ADAPTER = "nemotron-vl"

__all__ = [
    "system",
    "test_bad_vectors_and_duplicate_indices_are_rejected",
    "test_caller_credentials_body_and_image_inputs_are_isolated",
    "test_failures_are_sanitized_without_retry_or_fallback",
    "test_injected_client_auth_and_cookies_cannot_supply_global_credentials",
    "test_invocation_rechecks_rotation_disable_and_workload_override",
    "test_missing_connection_never_falls_back_and_local_no_auth_is_explicit",
    "test_no_auth_gateway_rejects_incompatible_protocol_without_provider_call",
]


def test_the_embedding_fixture_uses_the_nemotron_adapter(system):
    profile = system.embedding.profiles["demo"]
    assert profile.adapter == EMBEDDING_ADAPTER
    assert type(system.embedding.adapters[profile.adapter]) is NemotronVLAdapter
