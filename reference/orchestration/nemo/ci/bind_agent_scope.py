#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebind selected non-secret scope endpoints for an isolated CI invocation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope-file", type=Path, required=True)
    parser.add_argument("--services-url")
    parser.add_argument("--vision-base-url")
    parser.add_argument("--vision-model")
    return parser.parse_args()


def http_url(value: str, label: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{label} must be a credential-free absolute HTTP(S) URL")
    return value.rstrip("/")


def main() -> int:
    args = parse_args()
    scope = json.loads(args.scope_file.read_text(encoding="utf-8"))
    if not isinstance(scope, dict) or not scope.get("agent_name"):
        raise ValueError("scope file is not a materialized GeoNeMo agent scope")
    if args.services_url:
        scope["services_url"] = http_url(args.services_url, "services-url")
    if bool(args.vision_base_url) != bool(args.vision_model):
        raise ValueError("vision-base-url and vision-model must be provided together")
    if args.vision_base_url:
        if "vision_base_url" not in scope:
            raise ValueError("vision settings are valid only for ship-analysis scopes")
        scope["vision_base_url"] = http_url(args.vision_base_url, "vision-base-url")
        scope["vision_model"] = args.vision_model
    args.scope_file.write_text(
        json.dumps(scope, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
