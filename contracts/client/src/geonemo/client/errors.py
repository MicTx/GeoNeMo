# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed, redacted failures raised by GeoNeMo Services clients."""

from __future__ import annotations


class ServicesClientError(RuntimeError):
    """A remote service request failed without exposing request or response secrets."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        operation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.operation = operation


class ServicesValidationError(ServicesClientError):
    """The service rejected a request as invalid."""


class ServicesConflictError(ServicesClientError):
    """The request conflicts with an existing identity or idempotency reservation."""


class ServicesUnavailableError(ServicesClientError):
    """The service is unavailable and the request may be retried."""


class ServicesTimeoutError(ServicesUnavailableError):
    """A bounded service request timed out."""


class ServicesProtocolError(ServicesClientError):
    """A successful response did not satisfy the versioned client contract."""


class ServicesNotFoundError(ServicesClientError):
    """The requested resource does not exist."""


# Concise aliases are convenient at call sites while the qualified names remain
# unambiguous in logs and documentation.
ClientError = ServicesClientError
ValidationError = ServicesValidationError
ConflictError = ServicesConflictError
UnavailableError = ServicesUnavailableError
TimeoutError = ServicesTimeoutError
ProtocolError = ServicesProtocolError
NotFoundError = ServicesNotFoundError


__all__ = [
    "ClientError",
    "ConflictError",
    "NotFoundError",
    "ProtocolError",
    "ServicesClientError",
    "ServicesConflictError",
    "ServicesNotFoundError",
    "ServicesProtocolError",
    "ServicesTimeoutError",
    "ServicesUnavailableError",
    "ServicesValidationError",
    "TimeoutError",
    "UnavailableError",
    "ValidationError",
]
