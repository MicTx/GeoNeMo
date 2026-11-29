# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned client/server compatibility policy for NeMo Platform 0.5."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

PLATFORM_VERSION = "0.5.0"
PLATFORM_REVISION = "a8b4f52ec31a993c8f4bdc0f0ce2f562a798da72"


def installed_sdk_version() -> str:
    try:
        return version("nemo-platform")
    except PackageNotFoundError:
        return "unavailable"


def validate_compatibility(
    identity: object,
    *,
    expected_version: str = PLATFORM_VERSION,
    expected_revision: str = PLATFORM_REVISION,
) -> None:
    """Fail closed unless both installed SDK and reviewed server build match."""

    if installed_sdk_version() != expected_version:
        raise ValueError("installed NeMo Platform SDK does not match the configured release")
    if not isinstance(identity, dict):
        raise ValueError("NeMo Platform server identity is invalid")
    platform_version = str(identity.get("platform_version") or "")
    revision = str(identity.get("revision") or "")
    # The reviewed 0.5 API image reports 0.0.0 but publishes its immutable
    # source revision. Preserve that upstream compatibility exception.
    if revision != expected_revision or platform_version not in {expected_version, "0.0.0"}:
        raise ValueError("NeMo Platform server does not match the reviewed release")
