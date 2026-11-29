#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronize reviewed agent profiles from protected default-branch CI."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable
from pathlib import Path

import httpx

from ci.validate_agent_catalog import agent_roots, load_catalogs


def sync_catalog(
    *,
    services_url: str,
    roots: Iterable[Path],
    source_revision: str,
    ci_token: str,
    ci_ref: str,
    ci_protected: str,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    if not ci_token:
        raise ValueError("protected CI token must not be empty")
    if ci_protected != "true":
        raise ValueError("catalog synchronization requires a protected ref")
    catalog = load_catalogs(roots)
    payload = {
        "source_revision": source_revision,
        "agents": [catalog[name] for name in sorted(catalog)],
    }
    owned = client is None
    client = client or httpx.Client(timeout=30)
    try:
        response = client.put(
            services_url.rstrip("/") + "/v1/agent-profiles/sync",
            headers={
                **(
                    {"Authorization": "Bearer " + os.environ["GEONEMO_SERVICES_TOKEN"]}
                    if os.environ.get("GEONEMO_SERVICES_TOKEN")
                    else {}
                ),
                "X-GeoNemo-Protected-CI-Token": ci_token,
                "X-GeoNemo-CI-Ref": ci_ref,
                "X-GeoNemo-CI-Protected": ci_protected,
            },
            json=payload,
        )
        response.raise_for_status()
        document = response.json()
        if not isinstance(document, dict):
            raise ValueError("Services returned an invalid catalog synchronization response")
        return document
    finally:
        if owned:
            client.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--services-url", required=True)
    parser.add_argument(
        "--agent-root",
        type=Path,
        action="append",
        help="an agent root with its catalog.yaml; defaults to every reference agent root",
    )
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--ci-token", required=True)
    parser.add_argument("--ci-ref", required=True)
    parser.add_argument("--ci-protected", required=True)
    args = parser.parse_args()
    sync_catalog(
        services_url=args.services_url,
        roots=args.agent_root or agent_roots(Path(".")),
        source_revision=args.source_revision,
        ci_token=args.ci_token,
        ci_ref=args.ci_ref,
        ci_protected=args.ci_protected,
    )


if __name__ == "__main__":
    main()
