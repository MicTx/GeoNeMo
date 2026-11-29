# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-bound embedding adapters with invocation-time credential admission."""

from __future__ import annotations

import base64
import math
import os
from contextlib import nullcontext
from pathlib import Path

import httpx
from fastapi import HTTPException

from geonemo.core import gpu_port
from geonemo.core.parts import environment_parts

from .embedding_models import EmbeddingSelection, load_profiles


class OpenAITextAdapter:
    def body(self, profile, values, *, is_query, images):
        if images:
            raise HTTPException(422, "embedding adapter does not support image inputs")
        return {"model": profile.model_id, "input": values, "encoding_format": "float"}


class BoundEmbedder:
    def __init__(self, service, principal, profile, binding):
        self.service, self.principal, self.profile, self.binding = (
            service,
            principal,
            profile,
            binding,
        )
        self.name, self.dim, self.space_id = profile.space_id, profile.dimension, profile.space_id

    def _embed(self, values, *, is_query=False, images=False):
        if not values:
            return []
        kind = "image" if images else "text"
        if kind not in self.profile.input_types:
            raise HTTPException(422, "embedding profile does not support this input type")
        if len(values) > self.profile.max_batch_size:
            raise HTTPException(422, "embedding batch exceeds the profile limit")
        for value in values:
            if (
                not isinstance(value, str)
                or not value
                or len(value.encode()) > self.profile.max_input_bytes
            ):
                raise HTTPException(422, "embedding input exceeds the profile contract")
            if images:
                if not value.startswith(
                    ("data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,")
                ):
                    raise HTTPException(422, "embedding images must be bounded image data URLs")
                try:
                    if not base64.b64decode(value.split(",", 1)[1], validate=True):
                        raise ValueError("empty image")
                except ValueError as exc:
                    raise HTTPException(422, "embedding image data URL is invalid") from exc
        adapter = self.service.adapters[self.profile.adapter]
        body = adapter.body(self.profile, values, is_query=is_query, images=images)
        response = self._post(body, timeout=getattr(self, "query_timeout", 60) if is_query else 60)
        try:
            data = response.json()["data"]
            if not isinstance(data, list) or len(data) != len(values):
                raise ValueError("count")
            indices = [item["index"] for item in data]
            if any(type(index) is not int for index in indices) or sorted(indices) != list(
                range(len(values))
            ):
                raise ValueError("indices")
            vectors = []
            for item in sorted(data, key=lambda item: item["index"]):
                vector = item["embedding"]
                if not isinstance(vector, list) or len(vector) != self.dim:
                    raise ValueError("dimension")
                if any(
                    type(value) not in {float, int} or not math.isfinite(value) for value in vector
                ):
                    raise ValueError("finite")
                vectors.append([float(value) for value in vector])
            return vectors
        except (ValueError, KeyError, TypeError, OverflowError):
            raise HTTPException(
                502, "embedding provider returned an invalid vector contract"
            ) from None

    def _post(self, body, path="/embeddings", timeout=60.0):
        # Re-admit every request, including each tensor batch. Captured bindings
        # cannot reuse credentials after rotation or disable.
        gateway, credential = self.service._admit(self.principal, self.profile, self.binding)
        headers = {"Authorization": "Bearer " + credential} if credential is not None else {}
        try:
            if self.service.client is not None:
                response = self._request(self.service.client, gateway, body, headers, path, timeout)
            else:
                with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                    response = self._request(client, gateway, body, headers, path, timeout)
        except httpx.HTTPError:
            raise HTTPException(502, "embedding provider is unavailable") from None
        if response.status_code >= 300:
            status = response.status_code if response.status_code in {401, 403, 429} else 502
            raise HTTPException(status, "embedding provider rejected the request")
        return response

    @staticmethod
    def _request(client, gateway, body, headers, path="/embeddings", timeout=60):
        request = client.build_request(
            "POST", gateway.base_url.rstrip("/") + path, json=body, timeout=timeout
        )
        # Even injected clients cannot supply a service/global default credential.
        for name in ("Authorization", "Proxy-Authorization", "X-API-Key", "Cookie"):
            request.headers.pop(name, None)
        request.headers.update(headers)
        return client.send(request, auth=None, follow_redirects=False)

    def embed_text(self, values, *, is_query=False):
        return self._embed(values, is_query=is_query)

    def embed_images(self, data_urls):
        return self._embed(data_urls, images=True)

    def embed_chips(self, chips):
        adapter = self.service.adapters[self.profile.adapter]
        chip_type = getattr(adapter, "chip_input_type", None)
        if chip_type not in self.profile.input_types or not hasattr(adapter, "embed_chips"):
            label = getattr(adapter, "chip_label", "chip")
            raise HTTPException(422, f"embedding profile does not support {label} tensors")
        try:
            with self.service.gpu_admission(self.principal, adapter=self.profile.adapter):
                return adapter.embed_chips(
                    self.profile,
                    chips,
                    lambda body: self._post(body, adapter.path, adapter.timeout),
                )
        except (RuntimeError, KeyError, TypeError, OverflowError):
            raise HTTPException(
                502, "embedding provider returned an invalid vector contract"
            ) from None

    def close(self):
        # Request-local clients are closed immediately, injected clients are owned
        # by the embedding service's caller.
        pass


def _adapters(parts):
    """The built-in adapters, then the parts' (by default, the parts list's)."""
    parts = parts or environment_parts()
    adapters = {"openai-text": OpenAITextAdapter()}
    for name, factory in parts.embedding_adapters.items():
        if name in adapters:
            raise ValueError("duplicate embedding adapter")
        adapters[name] = factory()
    return adapters


class EmbeddingService:
    def admits_gpu(self, profile) -> bool:
        """Whether the profile's adapter runs on a locally admitted GPU."""
        return getattr(self.adapters.get(profile.adapter), "gpu_model", None) is not None

    def unavailable_reason(self, profile) -> str | None:
        """Why the operator has not enabled the profile's adapter, or None."""
        check = getattr(self.adapters.get(profile.adapter), "unavailable_reason", None)
        return check(self.inference.access.settings) if check is not None else None

    def gpu_admission(self, principal, *, adapter, metadata=None):
        """Admit GPU work for ``adapter`` through the attached ``gpu_port.GpuAdmission``."""
        control = getattr(self, "gpu_control", None)
        if control is None:
            return nullcontext()
        hosted = self.adapters[adapter]
        gpu_uuid = getattr(self, "gpu_uuids", {}).get(adapter, "")
        if not gpu_uuid:
            raise HTTPException(503, f"{hosted.gpu_label} GPU admission identity is not configured")

        from contextlib import contextmanager

        @contextmanager
        def admitted():
            origin = dict(metadata or {})
            # A part that runs workloads may name the deployment's owner, such as its agent.
            describe = getattr(self, "workload_origin", None)
            if describe is not None and principal.deployment_id:
                origin.update(describe(principal.deployment_id))
            try:
                with control.admission(
                    gpu_uuid,
                    metadata={
                        "kind": "embedding",
                        "model": hosted.gpu_model,
                        "deployment_id": principal.deployment_id,
                        **origin,
                    },
                ) as receipt:
                    yield receipt
            except gpu_port.GpuUnavailable as exc:
                raise HTTPException(503, {"code": "GPU_UNAVAILABLE", "message": str(exc)}) from exc

        return admitted()

    def __init__(self, inference, profiles, *, client=None, adapters=None):
        self.inference, self.store, self.client = inference, inference.store, client
        self.profiles = {profile.id: profile for profile in profiles}
        if len(self.profiles) != len(profiles):
            raise ValueError("duplicate embedding profile identifiers")
        self.adapters = adapters or _adapters(None)
        if any(profile.adapter not in self.adapters for profile in profiles):
            raise ValueError("embedding profile adapter is not registered")
        if any(
            profile.adapter == "openai-text" and "image" in profile.input_types
            for profile in profiles
        ):
            raise ValueError("OpenAI text profile cannot declare image input")
        for profile in profiles:
            adapter = self.adapters[profile.adapter]
            if hasattr(adapter, "validate_profile"):
                adapter.validate_profile(profile)

    @classmethod
    def from_file(cls, inference, path: Path, *, client=None, parts=None):
        # Adapters come only from the parts that the deployment's parts list enables (R4).
        return cls(inference, load_profiles(path), client=client, adapters=_adapters(parts))

    def default(self, principal):
        row = self.store.get("embedding_default", principal.user_id)
        return EmbeddingSelection.model_validate(row["embedding"]) if row else None

    def set_default(self, principal, selection):
        principal.require("tools:execute")
        if selection is None:
            self.store.delete("embedding_default", principal.user_id)
        else:
            selection = EmbeddingSelection.model_validate(selection)
            self.snapshot(principal, selection)
            self.store.put(
                "embedding_default", principal.user_id, {"embedding": selection.model_dump()}
            )
        return {"embedding": selection}

    def profile(self, identifier):
        profile = self.profiles.get(identifier)
        if profile is None:
            raise HTTPException(404, "embedding profile not found")
        return profile

    def snapshot(self, principal, selection=None):
        selection = selection or self.default(principal)
        if selection is None:
            return None
        selection = EmbeddingSelection.model_validate(selection)
        profile = self.profile(selection.profile_id)
        binding = {
            "owner_id": principal.user_id,
            "profile_id": profile.id,
            "embedding_space_id": profile.space_id,
            "connection_id": selection.connection_id,
        }
        if selection.connection_id:
            binding["connection_binding"] = self.inference.snapshot_connection(
                principal, selection.connection_id
            )
        elif profile.service_credential_env:
            gateway = self.inference.gateway(profile.gateway_id)
            binding["service_gateway_revision"] = gateway.revision
            binding["service_credential_env"] = profile.service_credential_env
        self._admit(principal, profile, binding, read_secret=False)
        return binding

    def _admit(self, principal, profile, binding, *, read_secret=True):
        if (
            binding.get("owner_id") != principal.user_id
            or binding.get("embedding_space_id") != profile.space_id
        ):
            raise HTTPException(409, "embedding binding is no longer authorized")
        connection_id = binding.get("connection_id")
        if connection_id:
            row, gateway = self.inference.resolve_connection(
                principal, connection_id, binding=binding.get("connection_binding")
            )
            if gateway.protocol != getattr(
                self.adapters[profile.adapter], "protocol", "openai-compatible"
            ):
                raise HTTPException(422, "gateway protocol is incompatible with embedding adapter")
            credential = self.inference.credential(row) if read_secret else None
            return gateway, credential
        if not profile.gateway_id:
            raise HTTPException(409, "embedding requires an owned provider connection")
        gateway = self.inference.gateway(profile.gateway_id)
        if gateway.protocol != getattr(
            self.adapters[profile.adapter], "protocol", "openai-compatible"
        ):
            raise HTTPException(422, "gateway protocol is incompatible with embedding adapter")
        if profile.service_credential_env:
            reason = self.unavailable_reason(profile)
            if reason is not None:
                raise HTTPException(503, reason)
            if (
                profile.gateway_id not in self.inference.gateways
                or gateway.authentication != "bearer"
                or binding.get("service_gateway_revision") != gateway.revision
                or binding.get("service_credential_env") != profile.service_credential_env
            ):
                raise HTTPException(409, "hosted embedding gateway binding changed")
            credential = os.environ.get(profile.service_credential_env)
            if not credential:
                raise HTTPException(503, "locally hosted embedding credentials are not configured")
            return gateway, credential if read_secret else None
        if gateway.authentication != "none":
            raise HTTPException(409, "embedding requires an owned provider connection")
        return gateway, None

    def resolve(self, principal, selection=None, binding=None):
        if binding is not None and selection is not None:
            supplied = EmbeddingSelection.model_validate(selection)
            if supplied.profile_id != binding[
                "profile_id"
            ] or supplied.connection_id != binding.get("connection_id"):
                raise HTTPException(403, "workload cannot override its embedding binding")
        binding = binding or self.snapshot(principal, selection)
        if binding is None:
            raise HTTPException(
                409, "semantic embedding unavailable: select an owned embedding connection"
            )
        profile = self.profile(binding["profile_id"])
        self._admit(principal, profile, binding, read_secret=False)
        return BoundEmbedder(self, principal, profile, binding)

    def close(self):
        pass
