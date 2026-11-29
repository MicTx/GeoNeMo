# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared synchronous HTTP transport for the versioned service clients."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

import httpx
from pydantic import TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from .errors import (
    ServicesClientError,
    ServicesConflictError,
    ServicesNotFoundError,
    ServicesProtocolError,
    ServicesTimeoutError,
    ServicesUnavailableError,
    ServicesValidationError,
)

T = TypeVar("T")


class HttpTransport:
    """Credential-aware, bounded transport shared by all service-area clients.

    ``base_url`` is the service origin or an origin plus a deployment path. Client
    methods append explicit ``/v1/...`` routes; the transport never invents an
    ``/api`` prefix. Credentials in URLs are rejected, redirects are not followed,
    and raised errors never include the base URL, headers, request body, or response
    body.
    """

    def __init__(
        self,
        base_url: str,
        *,
        project_id: str = "default",
        token: str | None = None,
        timeout: float | httpx.Timeout = 10.0,
        client: httpx.Client | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self._base_url = _normalize_base_url(base_url)
        self._project_id = validate_project_id(project_id)
        self._timeout = _normalize_timeout(timeout)
        self._headers = _normalize_headers(token=token, headers=headers)
        self._local_credentials = token is None and not any(
            k.lower() == "authorization" for k in self._headers
        )
        if any(key.casefold() == "x-geonemo-project-id" for key in self._headers):
            raise ValueError("set project_id instead of overriding X-GeoNemo-Project-ID")
        self._headers["X-GeoNemo-Project-ID"] = self._project_id
        self._client = client or httpx.Client(follow_redirects=False)
        self._owns_client = client is None

    @property
    def base_url(self) -> str:
        """Return the normalized, credential-free service base URL."""

        return str(self._base_url)

    @property
    def project_id(self) -> str:
        """The project identifier sent as ``X-GeoNemo-Project-ID``."""
        return self._project_id

    def request(
        self,
        method: str,
        path: str,
        *,
        operation: str,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        allow_not_found: bool = False,
        accepted_statuses: Sequence[int] = (),
    ) -> httpx.Response:
        """Make one request and map transport/status failures to typed errors."""

        request_headers = {**self._headers, **dict(headers or {})}
        if self._local_credentials and not any(
            k.lower() == "authorization" for k in request_headers
        ):
            from .credentials import load_credentials

            credential = load_credentials(str(self._base_url).rstrip("/")).get("access_token")
            if credential:
                request_headers["Authorization"] = "Bearer " + credential
        url = self._url(path)
        try:
            response = self._client.request(
                method,
                url,
                params=params,
                json=json,
                headers=request_headers,
                timeout=self._timeout,
                follow_redirects=False,
            )
        except httpx.TimeoutException:
            raise ServicesTimeoutError(
                f"GeoNeMo Services {operation} timed out",
                retryable=True,
                operation=operation,
            ) from None
        except httpx.RequestError:
            raise ServicesUnavailableError(
                f"GeoNeMo Services {operation} is unavailable",
                retryable=True,
                operation=operation,
            ) from None

        if allow_not_found and response.status_code == 404:
            return response
        if response.status_code in accepted_statuses:
            return response
        _raise_for_status(response.status_code, operation=operation)
        return response

    def request_json(
        self,
        method: str,
        path: str,
        response_type: Any,
        *,
        operation: str,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
        allow_not_found: bool = False,
        accepted_statuses: Sequence[int] = (),
    ) -> T | None:
        """Request JSON and validate it against a Pydantic-compatible type."""

        response = self.request(
            method,
            path,
            operation=operation,
            params=params,
            json=json,
            headers=headers,
            allow_not_found=allow_not_found,
            accepted_statuses=accepted_statuses,
        )
        if allow_not_found and response.status_code == 404:
            return None
        try:
            payload = response.json()
        except ValueError:
            raise ServicesProtocolError(
                f"GeoNeMo Services {operation} returned invalid JSON",
                status_code=response.status_code,
                operation=operation,
            ) from None
        try:
            return TypeAdapter(response_type).validate_python(payload)
        except (PydanticValidationError, TypeError, ValueError):
            raise ServicesProtocolError(
                f"GeoNeMo Services {operation} returned an invalid response",
                status_code=response.status_code,
                operation=operation,
            ) from None

    @contextmanager
    def stream(
        self,
        method: str,
        path: str,
        *,
        operation: str,
        params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
        headers: Mapping[str, str] | None = None,
        accepted_statuses: Sequence[int] = (),
    ) -> Iterator[httpx.Response]:
        """Stream one response while retaining the transport's safety and error mapping."""

        request_headers = {**self._headers, **dict(headers or {})}
        if self._local_credentials and not any(
            k.lower() == "authorization" for k in request_headers
        ):
            from .credentials import load_credentials

            credential = load_credentials(str(self._base_url).rstrip("/")).get("access_token")
            if credential:
                request_headers["Authorization"] = "Bearer " + credential
        url = self._url(path)
        try:
            with self._client.stream(
                method,
                url,
                params=params,
                headers=request_headers,
                timeout=self._timeout,
                follow_redirects=False,
            ) as response:
                if response.status_code not in accepted_statuses:
                    _raise_for_status(response.status_code, operation=operation)
                yield response
        except ServicesClientError:
            raise
        except httpx.TimeoutException:
            raise ServicesTimeoutError(
                f"GeoNeMo Services {operation} timed out",
                retryable=True,
                operation=operation,
            ) from None
        except httpx.RequestError:
            raise ServicesUnavailableError(
                f"GeoNeMo Services {operation} is unavailable",
                retryable=True,
                operation=operation,
            ) from None

    def close(self) -> None:
        """Close only an HTTP client created by this transport."""

        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HttpTransport:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _url(self, path: str) -> httpx.URL:
        if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
            raise ValueError("path must be an origin-relative service route")
        if "?" in path or "#" in path:
            raise ValueError("path must not contain a query or fragment")
        prefix = self._base_url.path.rstrip("/")
        return self._base_url.copy_with(path=f"{prefix}{path}" or "/")


def _normalize_base_url(base_url: str) -> httpx.URL:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty HTTP(S) URL")
    try:
        url = httpx.URL(base_url.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("base_url must be a valid HTTP(S) URL") from exc
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("base_url must be an absolute HTTP(S) URL")
    if url.username or url.password:
        raise ValueError("base_url must not contain credentials")
    if url.query or url.fragment:
        raise ValueError("base_url must not contain a query or fragment")
    path = url.path.rstrip("/")
    return url.copy_with(path=path or "/")


def validate_project_id(project_id: str) -> str:
    """Validate organizational metadata; this is deliberately not authorization."""

    if (
        not isinstance(project_id, str)
        or not project_id
        or len(project_id) > 128
        or not project_id[0].isalnum()
        or any(
            not (character.isascii() and (character.isalnum() or character in "._-"))
            for character in project_id
        )
    ):
        raise ValueError("project_id must be a 1-128 character ASCII identifier")
    return project_id


def _normalize_timeout(timeout: float | httpx.Timeout) -> httpx.Timeout:
    if isinstance(timeout, httpx.Timeout):
        return timeout
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) <= 0
    ):
        raise ValueError("timeout must define positive finite HTTP limits")
    return httpx.Timeout(float(timeout))


def _normalize_headers(
    *,
    token: str | None,
    headers: Mapping[str, str] | None,
) -> dict[str, str]:
    normalized = {
        "Accept": "application/json",
        "User-Agent": "geonemo-services-client/0.1",
    }
    for key, value in (headers or {}).items():
        if not isinstance(key, str) or not key.strip() or "\n" in key or "\r" in key:
            raise ValueError("header names must be non-empty single-line strings")
        if not isinstance(value, str) or "\n" in value or "\r" in value:
            raise ValueError("header values must be single-line strings")
        normalized[key] = value
    if token is not None:
        if (
            not isinstance(token, str)
            or not token
            or token != token.strip()
            or "\n" in token
            or "\r" in token
        ):
            raise ValueError("token must be a non-empty single-line string")
        normalized["Authorization"] = f"Bearer {token}"
    return normalized


def _raise_for_status(status_code: int, *, operation: str) -> None:
    if 200 <= status_code < 300:
        return
    message = f"GeoNeMo Services {operation} failed with HTTP {status_code}"
    kwargs = {"status_code": status_code, "operation": operation}
    if status_code in {400, 422}:
        raise ServicesValidationError(message, **kwargs)
    if status_code == 404:
        raise ServicesNotFoundError(message, **kwargs)
    if status_code == 409:
        raise ServicesConflictError(message, **kwargs)
    if status_code in {408, 425, 429} or status_code >= 500:
        raise ServicesUnavailableError(message, retryable=True, **kwargs)
    raise ServicesClientError(message, **kwargs)


__all__ = ["HttpTransport", "validate_project_id"]
