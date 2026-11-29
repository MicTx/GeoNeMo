#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify cleanup admission against rendered Compose JSON without Docker access."""

import json
import sys

from image_retention import SUBMITTER_SERVICES, RetentionError
from post_deploy_images import SERVICES, admission_safe


def main():
    document = json.load(sys.stdin)
    admissions = [
        {"service": name, "environment": config.get("environment", {})}
        for name, config in document["services"].items()
        if name in SUBMITTER_SERVICES
    ]
    try:
        admission_safe(
            {"admission": admissions}, {f"{sys.argv[1]}/{role}" for role in SERVICES.values()}
        )
    except RetentionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("Rendered Compose admission excludes automatic cleanup repositories.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
