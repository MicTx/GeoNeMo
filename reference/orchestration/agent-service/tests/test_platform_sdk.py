# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contracts for the private NeMo Platform 0.5 SDK boundary."""

from __future__ import annotations

import httpx
import pytest

from geonemo.reference.orchestration.agent_service.nemo_platform.compatibility import (
    PLATFORM_REVISION,
    installed_sdk_version,
    validate_compatibility,
)
from geonemo.reference.orchestration.agent_service.nemo_platform.errors import (
    PlatformAuthenticationError,
    PlatformConflict,
    PlatformNotFound,
    PlatformPermissionError,
    PlatformProtocolError,
    PlatformRateLimited,
    PlatformTimeout,
    PlatformUnavailable,
    PlatformUpstreamError,
    PlatformValidationError,
)
from geonemo.reference.orchestration.agent_service.nemo_platform.gateway_stream import (
    GatewayCancelled,
    GatewayProtocolError,
    safe_gateway_detail,
    stream_chat,
)
from geonemo.reference.orchestration.agent_service.nemo_platform.sdk import create_sdk
from geonemo.reference.orchestration.agent_service.platform import SdkNeMoPlatformClient


def test_exact_sdk_and_reviewed_server_revision_are_required() -> None:
    assert installed_sdk_version() == "0.5.0"
    validate_compatibility({"platform_version": "0.0.0", "revision": PLATFORM_REVISION})
    with pytest.raises(ValueError, match="reviewed release"):
        validate_compatibility({"platform_version": "0.5.0", "revision": "unreviewed"})


def test_sdk_factory_disables_automatic_mutation_retries() -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json={}))
    http_client = httpx.Client(transport=transport)
    sdk = create_sdk(
        base_url="http://platform.invalid",
        workspace="test-workspace",
        access_token=None,
        timeout_seconds=10,
        http_client=http_client,
    )
    try:
        assert sdk.workspace == "test-workspace"
        assert sdk.max_retries == 0
    finally:
        sdk.close()


def test_agents_sdk_gap_uses_official_custom_request_and_maps_status() -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(404, json={"detail": "x"}))
    http_client = httpx.Client(transport=transport)
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=http_client,
    )
    with pytest.raises(PlatformNotFound, match="Agents API request"):
        platform._request("GET", "/apis/agents/v2/workspaces/default/agents/missing")
    platform.close()
    assert not http_client.is_closed
    http_client.close()


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, PlatformValidationError),
        (401, PlatformAuthenticationError),
        (403, PlatformPermissionError),
        (404, PlatformNotFound),
        (409, PlatformConflict),
        (422, PlatformValidationError),
        (429, PlatformRateLimited),
        (500, PlatformUpstreamError),
        (418, PlatformProtocolError),
    ],
)
def test_custom_requests_map_every_reviewed_status_without_response_detail(
    status: int,
    expected: type[Exception],
) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            status,
            json={"detail": "api_key=must-not-escape"},
        )
    )
    http_client = httpx.Client(transport=transport)
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=http_client,
    )
    with pytest.raises(expected, match="Agents API request") as raised:
        platform._request("GET", "/private")
    assert "must-not-escape" not in str(raised.value)
    http_client.close()


@pytest.mark.parametrize(
    ("transport_error", "expected"),
    [
        (httpx.ReadTimeout("timeout"), PlatformTimeout),
        (httpx.ConnectError("connection"), PlatformUnavailable),
    ],
)
def test_custom_requests_map_transport_failures(
    transport_error: Exception,
    expected: type[Exception],
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        if isinstance(transport_error, httpx.RequestError):
            transport_error.request = request
        raise transport_error

    http_client = httpx.Client(transport=httpx.MockTransport(fail))
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=http_client,
    )
    with pytest.raises(expected, match="Agents API request"):
        platform._request("GET", "/private")
    http_client.close()


def test_adapter_closes_owned_stream_transport_when_sdk_close_fails(monkeypatch) -> None:
    class FailingCloseSdk:
        def close(self) -> None:
            raise RuntimeError("close failed")

    sdk = FailingCloseSdk()
    monkeypatch.setattr(
        "geonemo.reference.orchestration.agent_service.platform.create_sdk",
        lambda **_kwargs: sdk,
    )
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
    )
    with pytest.raises(RuntimeError, match="close failed"):
        platform.close()
    assert platform.client.is_closed


def test_gateway_stream_supports_multiline_sse_and_requires_done() -> None:
    complete = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                text=(
                    'data: {"choices":[\n'
                    'data: {"delta":{"content":"hello"}}]}\n\n'
                    ": keepalive\n\n"
                    "data: [DONE]\n\n"
                ),
            )
        )
    )
    assert list(
        stream_chat(complete, url="http://platform.invalid/chat", headers={}, messages=[])
    ) == ["hello"]

    truncated = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            )
        )
    )
    with pytest.raises(GatewayProtocolError, match=r"without \[DONE\]"):
        list(stream_chat(truncated, url="http://platform.invalid/chat", headers={}, messages=[]))


@pytest.mark.parametrize("completed", [True, False])
def test_gateway_internal_step_comments_preserve_completion_contract(completed: bool) -> None:
    wire = ": progress\n\n" * 100
    if completed:
        wire += 'data: {"choices":[{"delta":{"content":"saved finding"}}]}\n\n'
        wire += "data: [DONE]\n\n"
    with httpx.Client(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, text=wire))
    ) as client:
        if completed:
            assert list(
                stream_chat(client, url="http://platform.invalid/chat", headers={}, messages=[])
            ) == ["saved finding"]
        else:
            with pytest.raises(GatewayProtocolError, match=r"without \[DONE\]"):
                list(
                    stream_chat(client, url="http://platform.invalid/chat", headers={}, messages=[])
                )


def test_gateway_cancels_during_internal_progress_without_assistant_output() -> None:
    requested = False
    closed = False

    class ProgressStream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal requested
            yield b": progress\n\n"
            requested = True
            yield b": progress\n\n"
            raise AssertionError("cancellation must stop reading internal steps")

        def close(self):
            nonlocal closed
            closed = True

    with httpx.Client(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, stream=ProgressStream()))
    ) as client:
        with pytest.raises(GatewayCancelled, match="cancellation requested"):
            list(
                stream_chat(
                    client,
                    url="http://platform.invalid/chat",
                    headers={},
                    messages=[],
                    cancelled=lambda: requested,
                )
            )
    assert closed


def test_gateway_stream_redacts_diagnostics_and_cancels_before_request() -> None:
    assert (
        safe_gateway_detail(
            "provider https://private.invalid/path?token=query api_key=secret Bearer credential"
        )
        == "provider [redacted-url] api_key=[redacted] Bearer [redacted]"
    )

    def unexpected_request(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("cancelled stream must not start an HTTP request")

    client = httpx.Client(transport=httpx.MockTransport(unexpected_request))
    with pytest.raises(GatewayCancelled, match="cancellation requested"):
        list(
            stream_chat(
                client,
                url="http://platform.invalid/chat",
                headers={},
                messages=[],
                cancelled=lambda: True,
            )
        )
