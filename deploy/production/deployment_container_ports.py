#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a non-secret Docker port snapshot for protected deployment preflight."""

from __future__ import annotations

import json
import re
import subprocess

# Never request Config.Env: container credentials do not belong in deployment receipts.
INSPECT_FORMAT = (
    '{"id":{{json .Id}},"name":{{json .Name}},'
    '"project":{{json (index .Config.Labels "com.docker.compose.project")}},'
    '"running":{{json .State.Running}},"ports":{{json .NetworkSettings.Ports}}}'
)
APPROVED_PROJECTS = {"agent-harness", "geonemo-services-production"}
PROTECTED_PORTS = {"443", "3000", "8000", "8200", "5432", "4000", "6006", "4317"}


def running_ids(runner):
    result = runner(
        ["docker", "ps", "--quiet", "--no-trunc"],
        capture_output=True,
        text=True,
        check=True,
    )
    values = result.stdout.split()
    if len(set(values)) != len(values) or any(
        re.fullmatch(r"[0-9a-f]{64}", v) is None for v in values
    ):
        raise ValueError("Docker returned an invalid running container inventory")
    return set(values)


def snapshot(runner=subprocess.run):
    owners = []
    for container_id in sorted(running_ids(runner)):
        result = runner(
            ["docker", "inspect", "--format", INSPECT_FORMAT, container_id],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            missing = result.stderr.strip() in {
                f"Error: No such object: {container_id}",
                f"Error response from daemon: No such container: {container_id}",
            }
            if missing and container_id not in running_ids(runner):
                continue
            raise RuntimeError("Docker could not inspect an enumerated running container")
        value = json.loads(result.stdout)
        if (
            not isinstance(value, dict)
            or value.get("id") != container_id
            or type(value.get("running")) is not bool
            or not isinstance(value.get("name"), str)
            or not isinstance(value.get("project"), str | type(None))
        ):
            raise ValueError("Docker returned an invalid container identity")
        if not value["running"]:
            continue
        ports = value.get("ports")
        if ports is None:
            ports = {}
        if not isinstance(ports, dict):
            raise ValueError("Docker returned invalid published ports")
        published = set()
        for bindings in ports.values():
            if bindings is None:
                continue
            if not isinstance(bindings, list):
                raise ValueError("Docker returned invalid port bindings")
            for binding in bindings:
                port = binding.get("HostPort") if isinstance(binding, dict) else None
                if (
                    not isinstance(port, str)
                    or not port.isascii()
                    or not port.isdigit()
                    or not 1 <= int(port) <= 65535
                ):
                    raise ValueError("Docker returned an invalid published host port")
                published.add(port)
        owners.append(
            {
                "id": container_id,
                "name": value["name"],
                "project": value["project"] or "",
                "ports": sorted(published),
            }
        )
    return owners


def check_conflicts(owners):
    for owner in owners:
        if owner["project"] in APPROVED_PROJECTS:
            continue
        conflicts = PROTECTED_PORTS.intersection(owner["ports"])
        if conflicts:
            port = sorted(conflicts, key=int)[0]
            raise ValueError(f"host port {port} is owned by unrelated container {owner['name']}")


def main():
    owners = snapshot()
    check_conflicts(owners)
    print(json.dumps(owners, separators=(",", ":")))


if __name__ == "__main__":
    main()
