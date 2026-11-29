# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed entrypoint for a hosted GeoNemo agent image."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import Settings

DEPLOYED_SCOPE_FILE = Path("/tmp/nemo/geonemo-scope.json")


def validate_deployment_scope(path: Path = DEPLOYED_SCOPE_FILE) -> Settings:
    """Parse the host-injected contract before the agent server becomes healthy."""

    return Settings.from_scope_file(path)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: geonemo-runtime COMMAND [ARG ...]")
    validate_deployment_scope()
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":  # pragma: no cover
    main()
