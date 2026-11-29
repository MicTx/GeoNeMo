# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's embedding credential tests, run against the agent service's connections.

Embeddings use a user's own provider connection through ``InferenceGateways.connections``,
which this part provides. The toolkit's tests use a fake of that port; here the same tests
run against the real ``ConnectionService``.
"""

from geonemo.knowledge.inference_gateways import InferenceGateways
from geonemo.reference.orchestration.agent_service.connections import ConnectionService
from test_embedding_profiles import (
    system,
    test_bad_vectors_and_duplicate_indices_are_rejected,
    test_caller_credentials_body_and_image_inputs_are_isolated,
    test_failures_are_sanitized_without_retry_or_fallback,
    test_injected_client_auth_and_cookies_cannot_supply_global_credentials,
    test_invocation_rechecks_rotation_disable_and_workload_override,
    test_missing_connection_never_falls_back_and_local_no_auth_is_explicit,
    test_no_auth_gateway_rejects_incompatible_protocol_without_provider_call,
    test_profile_adapters_come_only_from_the_parts_list,
    test_profile_file_loads_multiple_independent_model_contracts,
)
from test_embedding_setups import (
    api,
    test_configuration_scope_validation_and_workload_denial,
    test_default_conversion_reuses_keys_and_keeps_legacy_wire_contract,
    test_existing_defaults_are_reusable_without_writes_or_secret_reads,
    test_named_setup_reuses_rotated_credentials_but_workloads_keep_captured_binding,
    test_setup_crud_default_and_owner_scope,
)
from test_hosted_embedding_admission import (
    test_hosted_key_cannot_follow_a_changed_gateway_or_replace_private_admission,
    test_hosted_model_needs_no_owned_connection_and_rereads_operator_key,
)


def attached_connections(access, secrets, registry, adapters=None):
    """The real connection service on knowledge's registered gateways, as the part attaches it."""
    return ConnectionService.attach(InferenceGateways(access, registry, adapters), secrets)


# The embedding fixtures build their user connections with this factory.
USER_CONNECTIONS = attached_connections


def test_the_embedding_fixtures_use_the_real_connection_service(system, api):
    assert type(system.inference) is ConnectionService
    assert type(api.runtime.inference) is ConnectionService


__all__ = [
    "api",
    "system",
    "test_bad_vectors_and_duplicate_indices_are_rejected",
    "test_caller_credentials_body_and_image_inputs_are_isolated",
    "test_configuration_scope_validation_and_workload_denial",
    "test_default_conversion_reuses_keys_and_keeps_legacy_wire_contract",
    "test_existing_defaults_are_reusable_without_writes_or_secret_reads",
    "test_failures_are_sanitized_without_retry_or_fallback",
    "test_hosted_key_cannot_follow_a_changed_gateway_or_replace_private_admission",
    "test_hosted_model_needs_no_owned_connection_and_rereads_operator_key",
    "test_injected_client_auth_and_cookies_cannot_supply_global_credentials",
    "test_invocation_rechecks_rotation_disable_and_workload_override",
    "test_missing_connection_never_falls_back_and_local_no_auth_is_explicit",
    "test_named_setup_reuses_rotated_credentials_but_workloads_keep_captured_binding",
    "test_no_auth_gateway_rejects_incompatible_protocol_without_provider_call",
    "test_profile_adapters_come_only_from_the_parts_list",
    "test_profile_file_loads_multiple_independent_model_contracts",
    "test_setup_crud_default_and_owner_scope",
]
