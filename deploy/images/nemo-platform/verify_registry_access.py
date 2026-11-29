#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect private image digests through Platform's actual Docker credentials."""
from __future__ import annotations

import argparse
import json
import re

import docker

IMAGE = re.compile(r"^[^/\s]+/[A-Za-z0-9_./-]+@(sha256:[0-9a-f]{64})$")


class RegistryAccessError(RuntimeError):
    pass


def check_image(image, client):
    match = IMAGE.fullmatch(image)
    if not match:
        raise RegistryAccessError("registry_image_not_pinned")
    try:
        # Distribution inspection checks the registry without pulling layers or
        # trusting an image that happens to be cached on the host.
        result = client.api.inspect_distribution(image)
    except docker.errors.DockerException:
        raise RegistryAccessError("registry_digest_inaccessible") from None
    descriptor = result.get("Descriptor") if isinstance(result, dict) else None
    if not isinstance(descriptor, dict) or descriptor.get("digest") != match[1]:
        raise RegistryAccessError("registry_digest_unverified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    client = None
    try:
        client = docker.from_env()
        for image in args.images:
            check_image(image, client)
        print(json.dumps({"status": "ready", "images_checked": len(args.images)}))
    except RegistryAccessError as exc:
        print(json.dumps({"status": "failed", "code": str(exc)}))
        raise SystemExit(1) from None
    except docker.errors.DockerException:
        print(json.dumps({"status": "failed", "code": "registry_transport_unavailable"}))
        raise SystemExit(1) from None
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
