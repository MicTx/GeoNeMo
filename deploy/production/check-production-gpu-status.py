# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Require a live, applied production GPU policy without editing its switches."""

import argparse
import json
import time

from production_gpu_controls import POOL, devices, launch_settings


def check(payload):
    selected = {g["uuid"] for g in payload["gpus"] if g["selected"]}
    expected = set(json.loads(launch_settings()[POOL]))
    if (
        selected != expected
        or payload["revision"] < 1
        or payload["revision"] != payload["applied_revision"]
        or payload.get("can_manage") is not False
        or not -5 <= time.time() - payload["observed_at"] <= 45
        or any(not g["present"] for g in payload["gpus"] if g["selected"])
        or (payload["revision"] == 1 and any(
            not g["enabled"] for g in payload["gpus"] if g["selected"]
        ))
    ):
        raise ValueError("production GPU status is missing the reviewed applied launch policy")


def canary_plan(payload):
    check(payload)
    clay = devices()["1"]
    enabled = {g["uuid"] for g in payload["gpus"] if g["selected"] and g["enabled"]}
    return {"clay": clay in enabled, "vessel": bool(enabled - {clay})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status_file")
    parser.add_argument("--canary-plan", action="store_true")
    args = parser.parse_args()
    with open(args.status_file) as stream:
        payload = json.load(stream)
    if args.canary_plan:
        print(json.dumps(canary_plan(payload)))
    else:
        check(payload)
