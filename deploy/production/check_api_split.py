#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check rendered Compose JSON's separate API processes without Docker access (#94).

services-api in the toolkit role forwards to the agent service's and monitoring's own
processes; each must run services-api's image, settings, storage and limits, as the live
rollout admits them.
"""

import json
import sys

from live_services_rollout import (
    API_SPLIT_ROLES,
    RolloutError,
    generation_roles,
    validate_api_split,
    validate_api_split_mirror,
)


def main():
    document = json.load(sys.stdin)
    try:
        validate_api_split(document, generation_roles(document))
        for role in API_SPLIT_ROLES:
            if role in document["services"]:
                validate_api_split_mirror(document, role)
    except RolloutError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("Rendered Compose API processes mirror services-api.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
