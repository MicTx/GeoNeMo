# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's conversation routes in the API description.

Moved from core/tests/test_openapi_snapshot.py.
"""

from __future__ import annotations

from geonemo.core.api.app import create_app


def test_conversation_session_contract_does_not_expose_private_platform_identity() -> None:
    snapshot = create_app().openapi()
    properties = snapshot["components"]["schemas"]["ConversationSessionView"]["properties"]
    assert "platform_session_id" not in properties
    assert "platform_session_name" not in properties


def test_ag_ui_adapter_is_a_bounded_conversation_scoped_sse_contract() -> None:
    snapshot = create_app().openapi()
    operation = snapshot["paths"]["/v1/conversations/{conversation_id}/ag-ui"]["post"]
    request_schema = operation["requestBody"]["content"]["application/json"]["schema"]
    assert request_schema == {"$ref": "#/components/schemas/AgUiRunRequest"}
    assert "text/event-stream" in operation["responses"]["200"]["content"]

    properties = snapshot["components"]["schemas"]["AgUiRunRequest"]["properties"]
    assert {"threadId", "runId", "messages", "forwardedProps"}.issubset(properties)
    forwarded = snapshot["components"]["schemas"]["AgUiForwardedProps"]["properties"]
    assert set(forwarded) == {"references"}
