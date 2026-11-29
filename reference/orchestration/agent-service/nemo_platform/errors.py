# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded domain errors for the agent service's NeMo Platform operations.

SDK exceptions and response objects stop at the adapter boundary. Error text is
deliberately generic unless a higher-level operation has already selected and
redacted a safe detail.

The agent service's own copy of tools' ``platform/errors.py`` (decision P154): a
reference part does not import tools (rule R1). ``tests/test_platform_parity.py`` checks
that the two copies map the same failures to the same errors.
"""

from __future__ import annotations


class PlatformError(RuntimeError):
    """Base error for the private Platform integration."""


class PlatformUnavailable(PlatformError):
    pass


class PlatformTimeout(PlatformError):
    pass


class PlatformValidationError(PlatformError):
    pass


class PlatformAuthenticationError(PlatformError):
    pass


class PlatformPermissionError(PlatformError):
    pass


class PlatformNotFound(PlatformError):
    pass


class PlatformConflict(PlatformError):
    pass


class PlatformRateLimited(PlatformError):
    pass


class PlatformUpstreamError(PlatformError):
    pass


class PlatformProtocolError(PlatformError):
    pass
