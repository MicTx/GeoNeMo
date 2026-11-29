# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enrich the pinned Relay emitters with Services-owned, payload-free identities."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import quote
from uuid import NAMESPACE_URL, UUID, uuid5

_CURRENT: ContextVar[dict | None] = ContextVar("geonemo_trace_identity", default=None)
_HANDLES: dict[str, dict] = {}
_LOCK = threading.RLock()
_DYNAMIC = {"schema_version", "conversation_id", "run_id"}
_MEMBERSHIPS = {"workflow_execution_ids", "workflow_execution_count"}
_STATIC = {
    "schema_version",
    "environment",
    "phoenix_project",
    "project_id",
    "agent_id",
    "agent_instance_id",
    "release_id",
    "deployment_id",
}


def invocation_identity(value, request_id):
    if (
        not isinstance(value, dict)
        or not set(value) >= _DYNAMIC
        or set(value) - _DYNAMIC - _MEMBERSHIPS
        or value.get("schema_version") != 1
        or any(
            not isinstance(value.get(key), str) or not 1 <= len(value[key]) <= 128
            for key in ("conversation_id", "run_id")
        )
    ):
        raise ValueError("invalid GeoNemo trace context")
    if _MEMBERSHIPS & set(value):
        ids, count = value.get("workflow_execution_ids"), value.get("workflow_execution_count")
        if (
            not isinstance(ids, (list, tuple))
            or not 1 <= len(ids) <= 128
            or any(not isinstance(v, str) or not 1 <= len(v) <= 128 for v in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(count, int)
            or isinstance(count, bool)
            or not len(ids) <= count <= 2**31 - 1
        ):
            raise ValueError("invalid GeoNemo trace context")
    try:
        identity = UUID(value["run_id"])
    except ValueError:
        identity = uuid5(NAMESPACE_URL, f"geonemo:run:{value['run_id']}")
    if identity.int == 0 or identity.int & ((1 << 64) - 1) == 0:
        identity = uuid5(NAMESPACE_URL, f"geonemo:run:{value['run_id']}")
    if str(identity) != request_id:
        raise ValueError("invalid GeoNemo trace context")
    return {
        **value,
        **(
            {"workflow_execution_ids": list(value["workflow_execution_ids"])}
            if value.get("workflow_execution_ids")
            else {}
        ),
    }


def deployment_identity(runtime_context, *, plugin_config=None):
    telemetry = runtime_context.telemetry
    config = plugin_config or (telemetry.metadata.get("native_config", {}) if telemetry else {})
    identities = []
    for component in config.get("components", []):
        endpoints = component.get("config", {}).get("opentelemetry", {}).get("endpoints", [])
        for endpoint in endpoints:
            value = endpoint.get("resource_attributes", {}).get("geonemo.trace.identity")
            if value is not None:
                identity = json.loads(value)
                if (
                    not isinstance(identity, dict)
                    or set(identity) - _STATIC
                    or identity.get("schema_version") != 1
                    or not (_STATIC - {"agent_instance_id"}) <= set(identity)
                    or any(
                        not isinstance(v, str) or not 1 <= len(v) <= 256
                        for k, v in identity.items()
                        if k != "schema_version"
                    )
                ):
                    raise ValueError("invalid deployment trace identity")
                identities.append(identity)
    if not identities:
        return None
    if any(identity != identities[0] for identity in identities):
        raise ValueError("conflicting deployment trace identities")
    return identities[0]


def _handle_key(handle):
    return str(handle.uuid) if handle is not None and hasattr(handle, "uuid") else None


@contextmanager
def bind(identity):
    token = _CURRENT.set(identity)
    try:
        yield
    finally:
        with _LOCK:
            for key in [key for key, value in _HANDLES.items() if value is identity]:
                del _HANDLES[key]
        _CURRENT.reset(token)


def patch_emitter(module, name, *, get_handle, start=True):
    original = getattr(module, name)
    if getattr(original, "_geonemo_trace_context", False):
        return

    @wraps(original)
    def emit(*args, **kwargs):
        handle = kwargs.get("handle")
        if handle is None and not start and args:
            handle = args[0]
        if handle is None:
            handle = get_handle()
        with _LOCK:
            identity = _HANDLES.get(_handle_key(handle))
        if identity is None and (start or handle is None):
            identity = _CURRENT.get()
        if identity is not None:
            metadata = kwargs.get("metadata")
            # The pinned emitters accept dictionary metadata; preserve other native forms.
            if metadata is None or isinstance(metadata, dict):
                kwargs["metadata"] = {**(metadata or {}), "geonemo": dict(identity)}
        elif isinstance(kwargs.get("metadata"), dict) and "geonemo" in kwargs["metadata"]:
            # Delayed completions retain the start's reserved identity; never let
            # completion metadata replace it after invocation context is cleared.
            kwargs["metadata"] = {
                key: value for key, value in kwargs["metadata"].items() if key != "geonemo"
            }
        result = original(*args, **kwargs)
        key = _handle_key(result)
        if key is not None and identity is not None:
            with _LOCK:
                _HANDLES[key] = identity
        return result

    emit._geonemo_trace_context = True
    setattr(module, name, emit)


def patch_runtime(runtime_type):
    original = runtime_type.invoke
    if getattr(original, "_geonemo_trace_context", False):
        return

    @wraps(original)
    async def invoke(self, request, runtime_context):
        supplied = request.context.get("geonemo_trace_context")
        static = deployment_identity(
            runtime_context, plugin_config=getattr(self, "_relay_plugin_config", None)
        )
        if supplied is None or static is None:
            return await original(self, request, runtime_context)
        dynamic = invocation_identity(supplied, runtime_context.request_id)
        identity = {**static, **dynamic}
        # Actual session.id is emitted by Services' root. Every native child retains
        # the same conversation identity within its reserved metadata namespace.
        identity["session_id"] = "geonemo:" + ":".join(
            quote(identity[key], safe="")
            for key in ("environment", "project_id", "conversation_id")
        )
        with bind(identity):
            return await original(self, request, runtime_context)

    invoke._geonemo_trace_context = True
    runtime_type.invoke = invoke


def install():
    try:
        if (
            version("nemo-platform") != "0.5.0"
            or version("nemo-fabric") != "0.3.0b1"
            or version("nemo-relay") != "0.7.3"
        ):
            return
        from nemo_fabric_adapters.deepagents.adapter import DeepAgentsRuntime
        from nemo_relay import llm, scope, tools
    except (ImportError, PackageNotFoundError):
        return
    for module, names in (
        (scope, ("_native_push_scope",)),
        (
            llm,
            ("_native_llm_call", "_native_llm_call_execute", "_native_llm_stream_call_execute"),
        ),
        (tools, ("_native_tool_call", "_native_tool_call_execute")),
    ):
        for name in names:
            patch_emitter(module, name, get_handle=scope.get_handle)
    for module, name in (
        (scope, "_native_pop_scope"),
        (llm, "_native_llm_call_end"),
        (tools, "_native_tool_call_end"),
    ):
        patch_emitter(module, name, get_handle=scope.get_handle, start=False)
    patch_runtime(DeepAgentsRuntime)
