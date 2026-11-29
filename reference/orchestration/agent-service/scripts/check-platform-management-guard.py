# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only CI probe run from the isolated runtime network."""

from __future__ import annotations

import argparse

import httpx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    args = parser.parse_args()
    forged = {
        "X-Forwarded-For": "127.0.0.1",
        "X-Forwarded-User": "administrator",
        "Authorization": "Bearer forged",
    }
    with httpx.Client(timeout=10, follow_redirects=False, trust_env=False) as client:
        for path in ("/health/ready", "/apis/secrets/v1/workspaces/default/secrets"):
            for headers in ({}, forged):
                response = client.get(args.endpoint.rstrip("/") + path, headers=headers)
                if response.status_code != 403:
                    raise RuntimeError(
                        f"Platform accepted a runtime peer: {path} ({response.status_code})"
                    )
    print("Runtime peers cannot reach Platform management, including forged principals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
