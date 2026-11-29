# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned, networkless extension execution with bounded output and explicit host admission."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import selectors
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from .contracts import PreparedInput, Representation, RetrievalError, canonical


@dataclass(frozen=True)
class ToolDescriptor:
    id: str
    image: str
    entrypoint: str
    memory_bytes: int = 512 * 1024 * 1024
    scratch_bytes: int = 64 * 1024 * 1024
    cpus: float = 1.0
    timeout_seconds: int = 60
    max_input_bytes: int = 32 * 1024 * 1024
    max_output_bytes: int = 32 * 1024 * 1024

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./:_-]*@sha256:[0-9a-f]{64}", self.image):
            raise ValueError("extension images must use immutable digests")
        if not self.id or not self.entrypoint.startswith("/") or "\0" in self.entrypoint:
            raise ValueError("extension requires an identifier and absolute container entrypoint")
        if not (
            16 * 1024 * 1024 <= self.memory_bytes <= 16 * 1024**3
            and 1 <= self.scratch_bytes <= self.memory_bytes
            and 0 < self.cpus <= 32
            and 1 <= self.timeout_seconds <= 3600
            and 1 <= self.max_input_bytes <= 64 * 1024 * 1024
            and 1 <= self.max_output_bytes <= 64 * 1024 * 1024
        ):
            raise ValueError("extension resource limits must be bounded")


class DockerSandbox:
    """Local daemon only, with caller-supplied expected daemon identity.

    No daemon or container is contacted at construction/import time. GPU/network/
    secret-capable execution needs a separately admitted adapter; this CPU runner
    deliberately cannot silently acquire those capabilities.
    """

    def __init__(
        self, *, expected_daemon_id, host="unix:///var/run/docker.sock", executable="docker"
    ):
        if not expected_daemon_id or not host.startswith("unix:///"):
            raise ValueError("an explicit local daemon identity and socket are required")
        self.expected_daemon_id = expected_daemon_id
        self.command = [executable, "--host", host]

    def __call__(self, descriptor, payload):
        observed = subprocess.run(
            [*self.command, "info", "--format", "{{.ID}}"],
            check=True,
            capture_output=True,
            timeout=10,
            text=True,
        ).stdout.strip()
        if observed != self.expected_daemon_id:
            raise RetrievalError("HOST_MISMATCH", "worker daemon does not match admitted host")
        name = "geonemo-extension-" + uuid4().hex
        process = None
        with tempfile.TemporaryDirectory(prefix="geonemo-extension-") as directory:
            request = Path(directory) / "request.json"
            request.write_bytes(payload)
            arguments = [
                *self.command,
                "run",
                "--rm",
                "--name",
                name,
                "--pull",
                "never",
                "--read-only",
                "--network",
                "none",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--pids-limit",
                "64",
                "--log-driver",
                "none",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--cpus",
                str(descriptor.cpus),
                "--memory",
                str(descriptor.memory_bytes),
                "--memory-swap",
                str(descriptor.memory_bytes),
                "--tmpfs",
                f"/tmp:rw,noexec,nosuid,size={descriptor.scratch_bytes}",
                "--mount",
                f"type=bind,src={request},dst=/input/request.json,readonly",
                "--entrypoint",
                descriptor.entrypoint,
                descriptor.image,
                "/input/request.json",
            ]
            try:
                process = subprocess.Popen(
                    arguments, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
                )
                deadline, output = time.monotonic() + descriptor.timeout_seconds, bytearray()
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise RetrievalError(
                                "WORKER_TIMEOUT", "extension exceeded its deadline"
                            )
                        if not selector.select(min(remaining, 0.25)):
                            continue
                        block = os.read(process.stdout.fileno(), 65536)
                        if not block:
                            break
                        if len(output) + len(block) > descriptor.max_output_bytes:
                            raise RetrievalError(
                                "BUDGET_EXHAUSTED", "extension output exceeds budget"
                            )
                        output.extend(block)
                if process.wait(timeout=max(0.01, deadline - time.monotonic())) != 0:
                    raise RetrievalError("WORKER_FAILED", "extension process failed")
                return bytes(output)
            finally:
                if process is not None:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=10)
                    process.stdout.close()
                # Killing a Docker client does not stop its container. Remove
                # only this invocation's random name on every exit path.
                subprocess.run(
                    [*self.command, "rm", "--force", name],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )


class EnabledTools:
    def __init__(self, descriptors, *, launch, admit):
        self.descriptors = {descriptor.id: descriptor for descriptor in descriptors}
        if len(self.descriptors) != len(descriptors):
            raise ValueError("duplicate tool descriptor")
        self.launch, self.admit = launch, admit
        self.enabled = set(self.descriptors)

    def invoke(self, tool_id, request):
        descriptor = self.descriptors.get(tool_id)
        if descriptor is None or tool_id not in self.enabled:
            raise RetrievalError("DISABLED_CAPABILITY", "extension is not enabled")
        payload = canonical({"protocol": "geonemo-extension-v1", **request}).encode()
        if len(payload) > descriptor.max_input_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "extension input exceeds budget")
        with self.admit(descriptor):
            if tool_id not in self.enabled:
                raise RetrievalError(
                    "DISABLED_CAPABILITY", "extension was disabled before invocation"
                )
            result = self.launch(descriptor, payload)
        if len(result) > descriptor.max_output_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "extension output exceeds budget")
        decoded = json.loads(result)
        if not isinstance(decoded, dict) or decoded.get("protocol") != "geonemo-extension-v1":
            raise ValueError("invalid extension response protocol")
        return decoded


class HostedPreparer:
    def __init__(self, tools, tool_id):
        self.tools, self.tool_id = tools, tool_id

    def prepare(self, source, content, recipe):
        descriptor = self.tools.descriptors.get(self.tool_id)
        if descriptor is None or recipe.package_digest != descriptor.image:
            raise ValueError("recipe is not bound to this pinned preparation package")
        result = self.tools.invoke(
            self.tool_id,
            {
                "operation": "prepare",
                "source": asdict(source),
                "recipe": asdict(recipe),
                "content_base64": base64.b64encode(content).decode(),
            },
        )
        members = result.get("representations")
        if not isinstance(members, list) or not 1 <= len(members) <= 256:
            raise ValueError("extension returned an invalid representation count")
        for member in members:
            value = base64.b64decode(member["content_base64"], validate=True)
            yield PreparedInput(
                Representation(
                    source,
                    recipe.id,
                    canonical(member["locator"]),
                    hashlib.sha256(value).hexdigest(),
                    recipe.output_schema,
                ),
                value,
                canonical({"tool_id": self.tool_id, "image": descriptor.image}),
            )


class HostedEncoder:
    def __init__(self, tools, tool_id):
        self.tools, self.tool_id = tools, tool_id
        self.image = tools.descriptors[tool_id].image

    def execution_descriptor(self):
        return {"tool_id": self.tool_id, "image": self.image}

    def encode(self, inputs, space, *, role):
        descriptor = self.tools.descriptors.get(self.tool_id)
        if descriptor is None or descriptor.image != self.image:
            raise RetrievalError("DISABLED_CAPABILITY", "pinned encoder package changed")
        if role not in space.roles or not 1 <= len(inputs) <= 256:
            raise ValueError("invalid encoder role or batch")
        result = self.tools.invoke(
            self.tool_id,
            {
                "operation": "encode",
                "space": asdict(space),
                "role": role,
                "inputs": [
                    {
                        "representation_id": item.representation.id,
                        "content_base64": base64.b64encode(item.value).decode(),
                    }
                    for item in inputs
                ],
            },
        )
        if result.get("space_id") != space.id:
            raise ValueError("encoder reported a different space")
        vectors = result.get("vectors")
        if not isinstance(vectors, list) or len(vectors) != len(inputs):
            raise ValueError("encoder returned an invalid vector count")
        return [space.vector(vector) for vector in vectors]
