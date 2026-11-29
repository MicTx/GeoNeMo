#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare admitted vessel images inside Platform, before submitting canary jobs.

Run through ``docker compose exec -T nemo-platform python -`` with this file on
stdin. This works with the retained Platform image and its own Docker credentials.
Only explicitly requested sensors and Platform's existing digest pins are used.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time

import docker
from requests.exceptions import RequestException

PIN = re.compile(r"[^/\s]+/[A-Za-z0-9_./-]+@(sha256:[0-9a-f]{64})")


class PreparationError(RuntimeError):
    pass


def progress(**fields):
    print(json.dumps({"stage": "vessel_image_preparation", **fields}), file=sys.stderr, flush=True)


def prepare(client, sensors, timeout_seconds):
    # Validate every requested pin before performing any network operation.
    images = {}
    for sensor in sensors:
        image = os.environ.get(f"GEONEMO_VESSEL_{sensor}_WORKER_IMAGE", "")
        if not PIN.fullmatch(image):
            raise PreparationError("worker_image_not_pinned")
        images[sensor] = image
    started = time.monotonic()
    state = {"sensor": None, "operation": "checking_registry"}

    def heartbeat(signum, frame):
        elapsed = time.monotonic() - started
        if elapsed >= timeout_seconds:
            raise PreparationError("worker_image_preparation_timeout")
        progress(**state, elapsed_seconds=round(elapsed, 1))
        signal.setitimer(signal.ITIMER_REAL, min(15, timeout_seconds - elapsed))

    previous = signal.signal(signal.SIGALRM, heartbeat)
    # Interrupt even a silent/blocking registry response; never wait indefinitely
    # for Docker's streaming pull API, which has no overall SDK timeout.
    interval = min(15, timeout_seconds)
    signal.setitimer(signal.ITIMER_REAL, interval)
    prepared = []
    try:
        for sensor, image in images.items():
            state.update(sensor=sensor, operation="checking_registry")
            progress(**state)
            digest = image.rsplit("@", 1)[1]
            descriptor = client.api.inspect_distribution(image).get("Descriptor", {})
            if descriptor.get("digest") != digest:
                raise PreparationError("worker_registry_digest_unverified")
            cached = True
            try:
                local = client.images.get(image)
            except docker.errors.ImageNotFound:
                cached = False
                state["operation"] = "pulling"
                progress(**state)
                repository, digest = image.rsplit("@", 1)
                stream = client.api.pull(repository, tag=digest, stream=True, decode=True)
                try:
                    for event in stream:
                        # Docker can return errors inside a successful HTTP stream.
                        # Do not print registry messages, URLs, or credentials.
                        if event.get("error") or event.get("errorDetail"):
                            raise PreparationError("worker_image_pull_failed")
                finally:
                    stream.close()
                local = client.images.get(image)
            if image not in local.attrs.get("RepoDigests", []):
                raise PreparationError("worker_local_digest_unverified")
            prepared.append({"sensor": sensor, "digest": digest, "cached": cached})
            progress(sensor=sensor, operation="ready", cached=cached)
        return {"status": "ready", "images": prepared}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=("S1", "S2"), action="append", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 3600:
        parser.error("timeout must be between 1 and 3600 seconds")
    client = None
    try:
        client = docker.from_env(timeout=30)
        report = prepare(client, args.sensor, args.timeout_seconds)
    except PreparationError as exc:
        report = {"status": "failed", "code": str(exc)}
    except (docker.errors.DockerException, RequestException):
        report = {"status": "failed", "code": "worker_image_transport_failed"}
    finally:
        if client is not None:
            client.close()
    print(json.dumps(report), flush=True)
    if report["status"] != "ready":
        progress(**report)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
