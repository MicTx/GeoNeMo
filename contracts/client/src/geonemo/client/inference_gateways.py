# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An inference gateway's registration and a model's public capabilities (#95, P215).

The toolkit registers the operator's gateways (``knowledge/inference_gateways.py``), and
the agent service keeps each user's private gateways and connections. Both describe a
gateway with ``Gateway``, and the agent service answers the toolkit's connection
resolutions with one, so the model is the contract both import.
"""

from __future__ import annotations

import hashlib
import json
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_CAPABILITIES = frozenset({"chat", "agent_llm", "streaming", "tools", "images", "temperature"})


def model_metadata(row):
    """Copy only public capability flags; never expose arbitrary provider metadata."""
    if isinstance(row, str):
        return {"id": row, "capabilities": {}}
    raw = row.get("capabilities")
    capabilities = {
        name: value
        for name, value in (raw.items() if isinstance(raw, dict) else [])
        if name in MODEL_CAPABILITIES and (type(value) is bool or value is None)
    }
    for name in MODEL_CAPABILITIES - {"agent_llm"}:
        value = row.get("supports_" + name)
        if value is False:
            capabilities[name] = False
        elif value is True:
            capabilities.setdefault(name, value)
    kind = row.get("model_type")
    kind = kind if isinstance(kind, str) else None
    if kind in {"chat", "vlm"}:
        capabilities.setdefault("chat", True)
        if kind == "vlm":
            capabilities.setdefault("images", True)
    elif kind in {"embedding", "ranking", "ranking-vlm", "completions"}:
        capabilities["chat"] = False
    return {"id": row["id"], "capabilities": capabilities}


class Gateway(BaseModel):
    """An inference gateway: an HTTP(S) endpoint that serves models, with its protocol,
    authentication
    and capability flags.

    The base URL must not contain credentials, a query or a fragment.
    """

    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    name: str = Field(min_length=1, max_length=128)
    base_url: str
    protocol: str = "openai-compatible"
    authentication: str = "bearer"
    models_path: str | None = "/models"
    capabilities: dict[str, bool | None] = Field(default_factory=dict)
    model_capabilities: dict[str, dict[str, bool | None]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def safe_destination(self):
        """Reject base URLs that are not credential-free HTTP(S) URLs."""
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or any(ord(character) < 33 for character in self.base_url)
            or "\\" in self.base_url
        ):
            raise ValueError("gateway destination must be a credential-free HTTP(S) URL")
        # Accessing port also validates malformed and out-of-range port values.
        _ = parsed.port
        if self.models_path is not None and (
            not self.models_path.startswith("/")
            or self.models_path.startswith("//")
            or ".." in self.models_path
            or "?" in self.models_path
        ):
            raise ValueError("models_path must be a relative endpoint path")
        return self

    @property
    def revision(self):
        """SHA-256 over the base URL, protocol and authentication."""
        value = [self.base_url.rstrip("/"), self.protocol, self.authentication]
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()

    def public(self):
        """The gateway's public fields (ID, name, revision, protocol, capabilities, whether models
        are
        discoverable); the base URL is not included.
        """
        return {
            "id": self.id,
            "name": self.name,
            "revision": self.revision,
            "protocol": self.protocol,
            "capabilities": self.capabilities,
            "model_discovery": self.models_path is not None,
        }


__all__ = ["MODEL_CAPABILITIES", "Gateway", "model_metadata"]
