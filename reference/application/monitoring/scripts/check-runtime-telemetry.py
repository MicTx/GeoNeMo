# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local deployment check executed on the agent runtime network."""

from __future__ import annotations

import argparse
import json

import httpx

from geonemo.reference.application.monitoring.runtime_probe import check_runtime_telemetry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--otlp-endpoint", required=True)
    parser.add_argument("--phoenix-endpoint", required=True)
    parser.add_argument("--project", default="default")
    args = parser.parse_args()
    with httpx.Client(follow_redirects=False, trust_env=False) as client:
        receipt = check_runtime_telemetry(
            args.otlp_endpoint, args.phoenix_endpoint, client=client, project=args.project
        )
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
