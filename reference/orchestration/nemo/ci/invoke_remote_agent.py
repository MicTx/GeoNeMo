#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility entry point for the installed Services invocation client."""

import sys

from geonemo_agents.remote import ServicesError, main

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ServicesError as error:
        print(f"geonemo-dev: {error}", file=sys.stderr)
        raise SystemExit(1) from error
