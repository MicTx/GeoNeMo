# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Construction and exception mapping for the official Platform 0.5 SDK.

The agent service's own copy of tools' ``platform/sdk.py`` (decision P154): the part
pins the same SDK itself (``nemo-platform`` in its ``pyproject.toml``) and does not import
tools (rule R1). ``tests/test_platform_parity.py`` checks the two copies agree.
"""

from __future__ import annotations

from typing import NoReturn

import httpx
from nemo_platform import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    NeMoPlatform,
)

from .errors import (
    PlatformAuthenticationError,
    PlatformConflict,
    PlatformError,
    PlatformNotFound,
    PlatformPermissionError,
    PlatformProtocolError,
    PlatformRateLimited,
    PlatformTimeout,
    PlatformUnavailable,
    PlatformUpstreamError,
    PlatformValidationError,
)


def create_sdk(
    *,
    base_url: str,
    workspace: str,
    access_token: str | None,
    timeout_seconds: float,
    http_client: httpx.Client | None = None,
) -> NeMoPlatform:
    """Create a direct, explicitly configured SDK client.

    Supplying an HTTP client disables the SDK's auth bootstrap. Tests that
    inject a MockTransport must therefore provide their Authorization header
    on that client; production passes the access token without a custom client.
    Mutations default to no retry. Application code performs only deliberate,
    identity-checked reconciliation after ambiguous failures.
    """

    kwargs: dict[str, object] = {
        "base_url": base_url.rstrip("/"),
        "workspace": workspace,
        "timeout": httpx.Timeout(timeout_seconds),
        "max_retries": 0,
    }
    if http_client is None:
        kwargs["access_token"] = access_token
    else:
        kwargs["http_client"] = http_client
    return NeMoPlatform(**kwargs)  # type: ignore[arg-type]


def raise_mapped(error: Exception, operation: str) -> NoReturn:
    """Translate SDK failures without leaking endpoints, bodies, or headers."""

    message = f"private NeMo Platform {operation} failed"
    if isinstance(error, PlatformError):
        raise error
    if isinstance(error, APITimeoutError):
        raise PlatformTimeout(message) from error
    if isinstance(error, APIConnectionError | httpx.RequestError):
        raise PlatformUnavailable(message) from error
    if isinstance(error, APIStatusError):
        status = error.status_code
        if status in {400, 422}:
            mapped: type[PlatformError] = PlatformValidationError
        elif status == 401:
            mapped = PlatformAuthenticationError
        elif status == 403:
            mapped = PlatformPermissionError
        elif status == 404:
            mapped = PlatformNotFound
        elif status == 409:
            mapped = PlatformConflict
        elif status == 429:
            mapped = PlatformRateLimited
        elif status >= 500:
            mapped = PlatformUpstreamError
        else:
            mapped = PlatformProtocolError
        raise mapped(message) from error
    raise PlatformProtocolError(message) from error
