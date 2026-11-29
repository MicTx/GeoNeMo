# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-free checks of the narrow native serving compatibility boundary."""

import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from geonemo_agents import fabric_compat

RUN_ID = "3bde1876-8d53-4fee-beea-3091d2d313c9"


@dataclass(frozen=True)
class NativeRequest:
    input: Any
    request_id: str | None = None
    caller_context: dict[str, Any] = field(default_factory=dict)
    timeout_seconds: float | None = None


def test_adapter_changes_only_uuid_and_is_idempotent():
    native = NativeRequest(
        input="user: fixture\n\nuser: follow-up",
        caller_context={"session_id": "session-1", "other": {"kept": True}},
        timeout_seconds=23,
    )
    calls = []

    def original(request, *, session_id):
        calls.append((request, session_id))
        return native

    server = SimpleNamespace(_to_fabric_invocation_request=original)
    fabric_compat.patch_serving_adapter(server)
    wrapped = server._to_fabric_invocation_request
    fabric_compat.patch_serving_adapter(server)
    assert server._to_fabric_invocation_request is wrapped
    body = SimpleNamespace(request_id=RUN_ID.upper())
    result = wrapped(body, session_id="session-1")
    assert result.request_id == RUN_ID
    assert result.input == native.input
    assert result.caller_context is native.caller_context
    assert result.timeout_seconds == native.timeout_seconds
    assert native.request_id is None
    assert calls == [(body, "session-1")]
    assert wrapped(SimpleNamespace(), session_id="session-1") is native
    assert wrapped(SimpleNamespace(request_id=None), session_id="session-1") is native


@pytest.mark.parametrize("value", ["not-a-uuid", "", "0" * 32, 42, {}, True])
def test_invalid_correlation_has_a_fixed_safe_error(value):
    with pytest.raises(ValueError, match=r"^request_id must be a nonzero UUID$"):
        fabric_compat.canonical_request_id(value)


def test_install_ignores_an_unreviewed_native_release(monkeypatch):
    monkeypatch.setattr(fabric_compat, "version", lambda name: "0.6.0")
    # No native plugin import is needed in the source-only contract environment.
    fabric_compat.install()


def test_serving_fails_closed_if_the_locked_translator_changes():
    server = SimpleNamespace(_to_fabric_invocation_request=lambda unexpected: None)
    with pytest.raises(RuntimeError, match="signature changed"):
        fabric_compat.patch_serving_adapter(server)


@pytest.mark.parametrize("value", ["invalid-secret", RUN_ID.upper(), 123, "0" * 32, {}])
def test_serving_validation_preserves_safe_errors_and_canonicalizes_uuid(value, monkeypatch):
    # Thin bridge installs do not carry FastAPI; the mandatory native serving
    # fixture verifies the real 422 response in packaged agent runtimes.
    class HTTPException(Exception):
        def __init__(self, status_code, detail):
            self.status_code, self.detail = status_code, detail

    monkeypatch.setitem(sys.modules, "fastapi", SimpleNamespace(HTTPException=HTTPException))

    def original(request, *, session_id):
        return NativeRequest(input="private input", caller_context={"session_id": session_id})

    server = SimpleNamespace(_to_fabric_invocation_request=original)
    fabric_compat.patch_serving_adapter(server)
    body = SimpleNamespace(request_id=value)
    if value == RUN_ID.upper():
        assert server._to_fabric_invocation_request(body, session_id="s").request_id == RUN_ID
    else:
        with pytest.raises(HTTPException) as error:
            server._to_fabric_invocation_request(body, session_id="s")
        assert error.value.status_code == 422
        assert error.value.detail == "request_id must be a nonzero UUID"
