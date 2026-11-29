# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private NeMo Platform runtime client.

Only the controller uses this port.  Product clients never receive a Platform
endpoint, credential, entity identifier, or workload address.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import secrets
import tarfile
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx
import yaml
from nemo_platform import APIStatusError, NeMoPlatform

from geonemo.client.agent_runs import AgentTraceContext, request_uuid
from geonemo.client.trace_links import phoenix_trace_url
from geonemo.reference.orchestration.agent_service.client.agent_scope import (
    AgentScopeV1,
    AgentScopeV2,
    AgentScopeV3,
)
from geonemo.reference.orchestration.agent_service.nemo_platform.compatibility import (
    validate_compatibility,
)
from geonemo.reference.orchestration.agent_service.nemo_platform.gateway_stream import (
    GatewayCancelled,
    GatewayHTTPError,
    GatewayProtocolError,
    stream_chat,
)
from geonemo.reference.orchestration.agent_service.nemo_platform.models import (
    PlatformAgentRegistration,
    PlatformDeployment,
    PlatformDeploymentState,
    PlatformInvocation,
    PlatformRuntimeCapabilities,
    PlatformSession,
)
from geonemo.reference.orchestration.agent_service.trace_export import AgentTraceExporter

from .admission import AgentAdmissionError, AgentValidatorUnavailable
from .models import AgentDeployment, AgentRelease, ConversationMessage
from .nemo_platform.errors import PlatformError
from .nemo_platform.sdk import create_sdk, raise_mapped
from .tool_requirements import AGENT_SERVICE, ToolRequirements


class NeMoPlatformError(PlatformError):
    pass


class NeMoPlatformInvocationCancelled(NeMoPlatformError):
    pass


class NeMoPlatformInvocationError(NeMoPlatformError):
    def __init__(self, message: str, *, trace_id: str, trace_url: str | None) -> None:
        super().__init__(message)
        self.trace_id = trace_id
        self.trace_url = trace_url


class NeMoPlatformDeploymentError(NeMoPlatformError):
    def __init__(self, message: str, deployment: PlatformDeployment) -> None:
        super().__init__(message)
        self.deployment = deployment


class SdkNeMoPlatformClient:
    """Platform 0.5 SDK adapter plus a narrow Agents gateway stream."""

    # The configured use cases' tools: their vision tools get the model's endpoint and key.
    tool_requirements: ToolRequirements = AGENT_SERVICE

    def __init__(
        self,
        endpoint: str,
        *,
        services_endpoint: str,
        otlp_endpoint: str,
        public_phoenix_endpoint: str,
        phoenix_endpoint: str | None = None,
        phoenix_project: str = "default",
        environment: str = "development",
        api_key: str | None = None,
        inference_service: Any | None = None,
        tool_requirements: ToolRequirements = AGENT_SERVICE,
        workspace: str = "default",
        expected_version: str = "0.5.0",
        expected_revision: str = "a8b4f52ec31a993c8f4bdc0f0ce2f562a798da72",
        timeout_seconds: float = 600.0,
        poll_seconds: float = 1.0,
        sdk: NeMoPlatform | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.services_endpoint = services_endpoint.rstrip("/")
        self.otlp_endpoint = otlp_endpoint.rstrip("/")
        self.public_phoenix_endpoint = public_phoenix_endpoint.rstrip("/")
        self.phoenix_endpoint = phoenix_endpoint
        self.phoenix_project = phoenix_project
        self.environment = environment
        self._trace_exporters = {}
        self.inference_service = inference_service
        self.tool_requirements = tool_requirements
        self.workspace = workspace
        self.expected_version = expected_version
        self.expected_revision = expected_revision
        self.inference_endpoint = (
            f"{self.endpoint}/apis/inference-gateway/v2/workspaces/"
            f"{quote(workspace, safe='')}/openai/-/v1"
        )
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        # An injected HTTP client remains caller-owned. The SDK wrapper created
        # around it holds no other resource that requires closing.
        self._owned_sdk = sdk is None and client is None
        self._owned_stream_client = client is None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self.client = client or httpx.Client(
            timeout=timeout_seconds,
            headers=headers,
            follow_redirects=False,
        )
        self.sdk = sdk or create_sdk(
            base_url=self.endpoint,
            workspace=workspace,
            access_token=api_key,
            timeout_seconds=timeout_seconds,
            http_client=client,
        )
        self._version_validated = False

    def close(self) -> None:
        for exporter in self._trace_exporters.values():
            exporter.close()
        try:
            if self._owned_sdk:
                self.sdk.close()
        finally:
            if self._owned_stream_client:
                self.client.close()

    def prepare_runtime(self) -> None:
        """Bootstrap shared Platform resources outside deployment reconciliation."""

        self._verify_locked_version()

    def runtime_capabilities(self) -> PlatformRuntimeCapabilities:
        """Return capabilities verified for the immutable Platform 0.5 build."""

        return PlatformRuntimeCapabilities(
            named_agent_environments=True,
            workload_secret_bindings=True,
            inline_environment_compute=True,
        )

    @staticmethod
    def _content_name(prefix: str, payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        return f"geonemo-{prefix}-{digest}"

    def _ensure_named_resource(
        self,
        collection: str,
        payload: dict[str, Any],
    ) -> None:
        path = f"/apis/agents/v2/workspaces/{self.workspace}/{collection}"
        created = self._request("POST", path, allowed_statuses={409}, json=payload)
        if created.status_code in {200, 201}:
            return
        if created.status_code != 409:
            raise NeMoPlatformError(
                f"private NeMo Platform {collection} create returned HTTP {created.status_code}"
            )
        existing = self._request("GET", f"{path}/{quote(str(payload['name']), safe='')}").json()
        if any(existing.get(key) != value for key, value in payload.items()):
            raise NeMoPlatformError(f"Platform {collection} name conflicts with different content")

    def _ensure_deployment_environment(
        self,
        release: AgentRelease,
        deployment: AgentDeployment,
    ) -> str:
        """Create immutable named environment/compute resources supported by 0.5."""

        binding = deployment.inference_binding
        if not deployment.owner_id or not binding or self.inference_service is None:
            raise NeMoPlatformError("deployment requires an owned direct inference connection")
        workload_ref = self.inference_service.workload(
            deployment,
            release.allowed_tools,
            publication=bool(
                deployment.managed_workflow_id or binding.get("publication_requested")
            ),
        )
        policy = {
            "owner_id": deployment.owner_id,
            "connection_revision": binding["connection_revision"],
            "release_digest": release.definition_digest,
            "project_id": deployment.project_id,
            "collections": sorted(deployment.collections),
            "datasets": sorted(deployment.datasets),
            "tools": sorted(release.allowed_tools),
            "services_endpoint": self.services_endpoint,
        }
        environment_spec = {
            "description": "GeoNeMo deployment policy " + release.definition_digest[:16],
            "provider": "local",
            "workspace_path": "./workspace",
            "artifacts_path": "./artifacts",
            "env": {"GEONEMO_MODEL_TIMEOUT_SECONDS": "120", "GEONEMO_MODEL_MAX_RETRIES": "2"},
            "secrets": {
                "NVIDIA_API_KEY": binding["secret_ref"],
                "GEONEMO_SERVICES_TOKEN": workload_ref,
            },
            "model_provider_override": {
                "base_url": binding["base_url"],
                "provider": binding["provider"],
            },
            "metadata": policy,
            "mcp": {
                "geonemo": {
                    "url": "geonemo-tools",
                    "env": {
                        "GEONEMO_MODEL_TIMEOUT_SECONDS": "120",
                        "GEONEMO_MODEL_MAX_RETRIES": "2",
                    },
                    "secrets": {
                        "GEONEMO_SERVICES_TOKEN": workload_ref,
                        **(
                            {"NVIDIA_API_KEY": binding["secret_ref"]}
                            if self.tool_requirements.uses_vision(release.allowed_tools)
                            else {}
                        ),
                    },
                }
            },
        }
        environment_spec["name"] = self._content_name("envspec", environment_spec)

        compute_spec = {
            "description": "GeoNeMo prototype workload ceiling",
            "resources": {
                "requests": {
                    "cpu": "1",
                    "memory": "1Gi",
                },
                "limits": {
                    "cpu": "4",
                    "memory": "8Gi",
                },
            },
        }
        compute_spec["name"] = self._content_name("compute", compute_spec)

        environment = {
            "description": "Immutable GeoNeMo deployment environment",
            "environment_spec": f"{self.workspace}/{environment_spec['name']}",
            "compute_spec": f"{self.workspace}/{compute_spec['name']}",
        }
        environment["name"] = self._content_name("environment", environment)

        self._ensure_named_resource("environment-specs", environment_spec)
        self._ensure_named_resource("compute-specs", compute_spec)
        self._ensure_named_resource("environments", environment)
        return f"{self.workspace}/{environment['name']}"

    def _verify_locked_version(self) -> None:
        """Fail before reads or writes when the runtime is not the reviewed build."""

        if self._version_validated:
            return
        try:
            identity = self._request("GET", "/cluster-info").json()
            validate_compatibility(
                identity,
                expected_version=self.expected_version,
                expected_revision=self.expected_revision,
            )
        except Exception as exc:  # noqa: BLE001 - validation availability boundary
            raise AgentValidatorUnavailable(
                "locked NeMo Platform validator version cannot be verified"
            ) from exc
        self._version_validated = True

    def validate_definition(self, config: dict[str, Any]) -> dict[str, Any]:
        """Run the exact locked Platform validator before GeoNeMo policy checks."""

        self._verify_locked_version()

        validation_name = f"geonemo-validate-{secrets.token_hex(10)}"
        path = f"/apis/agents/v2/workspaces/{self.workspace}/agents"
        created = False
        try:
            try:
                response = self._request(
                    "POST",
                    path,
                    allowed_statuses={400, 422},
                    json={
                        "name": validation_name,
                        "description": "Ephemeral GeoNeMo admission validation",
                        "config_format": "nemo-agents-spec-v1",
                        "config": config,
                    },
                )
            except PlatformError as exc:
                raise AgentValidatorUnavailable(
                    "locked NeMo Platform validator is unavailable"
                ) from exc
            if response.status_code in {400, 422}:
                raise AgentAdmissionError(
                    "agent.yaml was rejected by the locked NeMo Platform 0.5 validator"
                )
            if response.status_code not in {200, 201}:
                raise AgentValidatorUnavailable(
                    "locked NeMo Platform validator returned an unexpected response"
                )
            created = True
            try:
                normalized = response.json().get("config")
            except (TypeError, ValueError) as exc:
                raise AgentValidatorUnavailable(
                    "locked NeMo Platform validator returned an invalid response"
                ) from exc
            if not isinstance(normalized, dict):
                raise AgentValidatorUnavailable(
                    "locked NeMo Platform validator returned no normalized config"
                )
            return normalized
        finally:
            if created:
                try:
                    deleted = self._request(
                        "DELETE",
                        path + "/" + quote(validation_name, safe=""),
                        allowed_statuses={404},
                    )
                except PlatformError as exc:
                    raise AgentValidatorUnavailable(
                        "ephemeral Platform validation entity could not be removed"
                    ) from exc
                if deleted.status_code not in {200, 202, 204, 404}:
                    raise AgentValidatorUnavailable(
                        "ephemeral Platform validation entity could not be removed"
                    )

    @staticmethod
    def _canonical_config_digest(config: dict[str, Any]) -> str:
        payload = json.dumps(
            config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _configs_equivalent(left: dict[str, Any], right: dict[str, Any]) -> bool:
        def normalize(value: Any) -> Any:
            if isinstance(value, float) and value.is_integer():
                return int(value)
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            if isinstance(value, list):
                return [normalize(item) for item in value]
            return value

        def canonical(value: dict[str, Any]) -> str:
            return json.dumps(
                normalize(value),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )

        return canonical(left) == canonical(right)

    @staticmethod
    def _release_agent_name(release: AgentRelease) -> str:
        configured = str(release.config.get("name") or "agent").casefold()
        stem = re.sub(r"[^a-z0-9-]+", "-", configured).strip("-") or "agent"
        digest = release.definition_digest.removeprefix("sha256:")[:12]
        suffix = f"-r{release.sequence}-{digest}"
        stem_limit = 63 - len(suffix)
        if stem_limit < 1:
            raise NeMoPlatformError("release sequence cannot be represented in a Platform name")
        return f"{stem[:stem_limit].rstrip('-') or 'agent'}{suffix}"

    def _stage_immutable_fileset(
        self,
        fileset_path: str,
        fileset_name: str,
        files: dict[str, bytes],
        *,
        definition_digest: str,
        config_digest: str,
    ) -> None:
        marker = {
            "geonemo_definition_digest": definition_digest,
            "geonemo_config_digest": config_digest,
        }
        response = self._request(
            "POST",
            fileset_path,
            allowed_statuses={409},
            json={
                "name": fileset_name,
                "description": f"Immutable package for {fileset_name.removesuffix('-ethos')}",
                "custom_fields": marker,
            },
        )
        created = response.status_code in {200, 201}
        if response.status_code == 409:
            existing = self._request("GET", f"{fileset_path}/{quote(fileset_name, safe='')}").json()
            if not isinstance(existing, dict) or existing.get("custom_fields") != marker:
                raise NeMoPlatformError(
                    "immutable Platform fileset name exists with different provenance"
                )
        elif not created:
            raise NeMoPlatformError(
                "private NeMo Platform immutable fileset create returned "
                f"HTTP {response.status_code}"
            )

        files_path = f"{fileset_path}/{quote(fileset_name, safe='')}"
        actual: dict[str, int] = {}
        if not created:
            listing = self._request("GET", f"{files_path}/files").json()
            entries = listing.get("data") if isinstance(listing, dict) else None
            if not isinstance(entries, list):
                raise NeMoPlatformError("NeMo Platform returned an invalid fileset manifest")
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                    raise NeMoPlatformError("NeMo Platform returned an invalid fileset manifest")
                actual[entry["path"]] = int(entry.get("size", -1))
            if set(actual) - set(files):
                raise NeMoPlatformError(
                    "immutable Platform fileset contains unexpected package files"
                )

        for name in sorted(files):
            path = f"{files_path}/-/{quote(name, safe='/')}"
            if name in actual:
                content_matches = self._request("GET", path).content == files[name]
                if actual[name] != len(files[name]) or not content_matches:
                    raise NeMoPlatformError(
                        "immutable Platform fileset contains different package content"
                    )
                continue
            self._request("PUT", path, content=files[name])

        listing = self._request("GET", f"{files_path}/files").json()
        entries = listing.get("data") if isinstance(listing, dict) else None
        manifest = {
            entry.get("path"): entry.get("size")
            for entry in entries or []
            if isinstance(entry, dict)
        }
        if manifest != {name: len(content) for name, content in files.items()}:
            raise NeMoPlatformError("immutable Platform fileset manifest verification failed")

    def register_release(
        self,
        release: AgentRelease,
        agent_root: bytes,
    ) -> PlatformAgentRegistration:
        """Create or verify the immutable Platform Agent for a release.

        Names contain both the monotonically allocated release sequence and the
        admitted package digest. A conflict is adoptable only when the complete
        canonical Platform configuration is identical.
        """

        agent_name = self._release_agent_name(release)
        fileset_name = f"{agent_name}-ethos"
        config_digest = self._canonical_config_digest(release.config)
        files = self._archive_files(agent_root)
        files["agent.yaml"] = yaml.safe_dump(release.config, sort_keys=False).encode("utf-8")
        files.pop("AGENT-SPEC.md", None)

        fileset_path = f"/apis/files/v2/workspaces/{self.workspace}/filesets"
        self._stage_immutable_fileset(
            fileset_path,
            fileset_name,
            files,
            definition_digest=release.definition_digest,
            config_digest=config_digest,
        )

        agents_path = f"/apis/agents/v2/workspaces/{self.workspace}/agents"
        payload = {
            "name": agent_name,
            "description": release.config.get("description", ""),
            "config_format": "nemo-agents-spec-v1",
            "config": release.config,
        }
        response = self._request("POST", agents_path, allowed_statuses={409}, json=payload)
        if response.status_code == 409:
            existing = self._request("GET", f"{agents_path}/{quote(agent_name, safe='')}").json()
            existing_config = existing.get("config") if isinstance(existing, dict) else None
            if (
                not isinstance(existing_config, dict)
                or existing.get("config_format") != "nemo-agents-spec-v1"
                or not self._configs_equivalent(existing_config, release.config)
            ):
                raise NeMoPlatformError(
                    "immutable Platform Agent name exists with different configuration"
                )
            body = existing
        elif response.status_code in {200, 201}:
            body = response.json()
        else:
            raise NeMoPlatformError(
                f"private NeMo Platform immutable agent create returned HTTP {response.status_code}"
            )
        returned_config = body.get("config") if isinstance(body, dict) else None
        if (
            not isinstance(returned_config, dict)
            or body.get("config_format") != "nemo-agents-spec-v1"
            or not self._configs_equivalent(returned_config, release.config)
        ):
            raise NeMoPlatformError("NeMo Platform returned a different Agent definition")
        platform_id = str(body.get("id") or "") if isinstance(body, dict) else ""
        if not platform_id:
            raise NeMoPlatformError("NeMo Platform returned an Agent without an id")
        return PlatformAgentRegistration(
            id=platform_id,
            name=agent_name,
            fileset_name=fileset_name,
            workspace=self.workspace,
            config_digest=config_digest,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        allowed_statuses: set[int] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Call an Agents endpoint through the SDK custom-request contract.

        The 0.5 Agents plugin SDK is a verified gap: it is sync-only, returns
        untyped dictionaries, and does not propagate the parent SDK's auth or
        transport. These routes remain isolated here until NVIDIA ships a
        generated Agents client.
        """

        try:
            call = getattr(self.sdk, method.casefold())
            call_kwargs: dict[str, Any] = {"cast_to": httpx.Response}
            if "json" in kwargs:
                call_kwargs["body"] = kwargs["json"]
            if "content" in kwargs:
                call_kwargs["content"] = kwargs["content"]
            return call(path, **call_kwargs)
        except APIStatusError as exc:
            if allowed_statuses and exc.status_code in allowed_statuses:
                return exc.response
            raise_mapped(exc, "Agents API request")
        except Exception as exc:  # noqa: BLE001 - SDK boundary
            raise_mapped(exc, "Agents API request")

    def _wait_for_deletion(self, path: str, response: httpx.Response) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        while response.status_code != 404 and time.monotonic() < deadline:
            time.sleep(self.poll_seconds)
            response = self._request("GET", path, allowed_statuses={404})
        if response.status_code != 404:
            raise NeMoPlatformError("private NeMo Platform entity deletion timed out")

    @staticmethod
    def _archive_files(agent_root: bytes) -> dict[str, bytes]:
        files: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(agent_root), mode="r:gz") as container:
            for member in container.getmembers():
                if not member.isfile():
                    continue
                source = container.extractfile(member)
                if source is None:
                    raise NeMoPlatformError("admitted agent root could not be reconstructed")
                files[member.name] = source.read()
        return files

    @classmethod
    def _deployment_files(cls, agent_root: bytes) -> dict[str, bytes]:
        # Keep the full admitted archive for provenance. Skill evaluation
        # fixtures are not runtime inputs and consume the native 900 KB budget.
        return {
            name: content
            for name, content in cls._archive_files(agent_root).items()
            if not (
                name.startswith("workspace/skills/")
                and len(name.split("/")) >= 5
                and name.split("/")[3] == "evals"
            )
        }

    def _render_config(
        self, release: AgentRelease, deployment: AgentDeployment | None = None
    ) -> bytes:
        config = copy.deepcopy(release.config)
        if deployment is not None:
            binding = deployment.inference_binding
            if not binding:
                raise NeMoPlatformError("legacy deployments require stop and relaunch")
            default = config.setdefault("models", {}).setdefault("default", {})
            default.update(
                model=binding["model_id"],
                provider=binding["provider"],
                base_url=binding["base_url"],
                api_key_env="NVIDIA_API_KEY",
            )
            # Harness-specific defaults cannot bypass the selected hosted connection.
            for name, model in config["models"].items():
                if name != "default" and isinstance(model, dict):
                    model.update(default)
        server = config.get("mcp", {}).get("servers", {}).get("geonemo")
        configured_tools = server.get("allowed_tools") if isinstance(server, dict) else None
        if not isinstance(configured_tools, list) or sorted(configured_tools) != sorted(
            release.allowed_tools
        ):
            raise NeMoPlatformError("canonical MCP tool assignment changed before deployment")
        # Fabric 0.3.0b1 does not declare this otherwise-valid native field. The
        # immutable release retains it and the generated scope makes the MCP
        # bridge enforce precisely the admitted set.
        del server["allowed_tools"]
        # The hosted snapshot sets the external destination explicitly; Platform
        # therefore leaves it intact rather than binding its local inference route.
        telemetry = config.setdefault("telemetry", {})
        projection = telemetry.setdefault("opentelemetry", {})
        for endpoint in projection.get("endpoints", []):
            if isinstance(endpoint, dict) and endpoint.get("type") == "openinference":
                endpoint["endpoint"] = self.otlp_endpoint
                # Relay defaults to HTTP/protobuf; our receiver is OTLP/gRPC.
                endpoint["transport"] = "grpc"
                resource_attributes = endpoint.setdefault("resource_attributes", {})
                if not isinstance(resource_attributes, dict):
                    raise NeMoPlatformError("agent OTLP resource attributes must be a mapping")
                resource_attributes["openinference.project.name"] = (
                    deployment.trace_phoenix_project if deployment else None
                ) or self.phoenix_project
                if deployment is not None:
                    resource_attributes["geonemo.trace.identity"] = json.dumps(
                        {
                            "schema_version": 1,
                            "environment": deployment.trace_environment or self.environment,
                            "phoenix_project": deployment.trace_phoenix_project
                            or self.phoenix_project,
                            "agent_id": deployment.agent_id,
                            "release_id": deployment.release_id,
                            "deployment_id": deployment.id,
                            "project_id": deployment.project_id,
                            **(
                                {"agent_instance_id": deployment.managed_instance_id}
                                if deployment.managed_instance_id
                                else {}
                            ),
                        },
                        sort_keys=True,
                    )
                endpoint.setdefault("service_version", release.skills_revision)
        return yaml.safe_dump(config, sort_keys=False).encode("utf-8")

    def _render_scope(self, release: AgentRelease, deployment: AgentDeployment) -> bytes:
        # The public client owns this cross-repository wire contract. It contains
        # authority and provenance, but never credentials or general process config.
        generic = deployment.inference_binding.get("execution_instance_id")
        scope_type = (
            AgentScopeV3
            if generic
            else (AgentScopeV2 if deployment.managed_workflow_id else AgentScopeV1)
        )
        managed = (
            {
                "instance_id": deployment.managed_instance_id,
                "workflow_id": deployment.managed_workflow_id,
                "capabilities": ("gkb.write",),
            }
            if deployment.managed_workflow_id
            else {}
        )
        if generic:
            managed = {
                "instance_id": generic,
                "capabilities": ("gkb.write",)
                if deployment.inference_binding.get("publication_requested")
                else (),
            }
        # A vision tool calls the deployment's model itself, with images.
        vision = self.tool_requirements.uses_vision(release.allowed_tools)
        scope = scope_type(
            services_url=self.services_endpoint,
            project_id=deployment.project_id,
            allowed_collections=tuple(sorted(deployment.collections)),
            allowed_datasets=tuple(sorted(deployment.datasets)),
            allowed_tools=tuple(sorted(release.allowed_tools)),
            skills=tuple(sorted(path.rsplit("/", 1)[-1] for path in release.skill_paths)),
            skills_revision=release.skills_revision,
            skills_root="/tmp/nemo/workspace/skills",
            agent_name=str(release.config["name"]),
            agent_revision=release.definition_digest,
            vision_base_url=deployment.inference_binding.get("base_url") if vision else None,
            vision_model=deployment.inference_binding.get("model_id") if vision else None,
            **managed,
        )
        return scope.to_json_bytes()

    def deploy(
        self,
        release: AgentRelease,
        deployment: AgentDeployment,
        agent_root: bytes,
    ) -> PlatformDeployment:
        suffix = deployment.id.replace("-", "")[:10]
        stem = str(release.config["name"])[:40].rstrip("-")
        agent_name = f"{stem}-{suffix}"
        fileset_name = f"{agent_name}-ethos"
        files = self._deployment_files(agent_root)
        files["agent.yaml"] = self._render_config(release, deployment)
        files["geonemo-scope.json"] = self._render_scope(release, deployment)
        environment_ref = self._ensure_deployment_environment(release, deployment)

        try:
            self.sdk.files.filesets.create(
                name=fileset_name,
                description="GeoNeMo deployment snapshot",
                exist_ok=True,
            )
        except Exception as exc:  # noqa: BLE001 - SDK boundary
            raise_mapped(exc, "fileset create")
        for name in sorted(files):
            if name in {"ETHOS.md", "AGENT-SPEC.md"}:
                continue
            try:
                self.sdk.files.upload_content(
                    content=files[name],
                    remote_path=name,
                    fileset=fileset_name,
                )
            except Exception as exc:  # noqa: BLE001 - SDK boundary
                raise_mapped(exc, "fileset upload")

        agent_path = f"/apis/agents/v2/workspaces/{self.workspace}/agents"
        create_agent = self._request(
            "POST",
            agent_path,
            allowed_statuses={409},
            json={
                "name": agent_name,
                "description": release.config.get("description", ""),
                "config_format": "nemo-agents-spec-v1",
                "config": yaml.safe_load(files["agent.yaml"]),
            },
        )
        if create_agent.status_code == 409:
            # A stopped/retried Services deployment intentionally reuses its
            # version-addressed name. Agent entities are only a rebuildable
            # runtime projection, so replace one that may contain an older
            # controller-generated configuration.
            existing_path = f"{agent_path}/{quote(agent_name, safe='')}"
            removed = self._request("DELETE", existing_path, allowed_statuses={404})
            if removed.status_code not in {200, 202, 204, 404}:
                raise NeMoPlatformError(
                    "private NeMo Platform stale agent projection could not be removed"
                )
            self._wait_for_deletion(existing_path, removed)
            create_agent = self._request(
                "POST",
                agent_path,
                json={
                    "name": agent_name,
                    "description": release.config.get("description", ""),
                    "config_format": "nemo-agents-spec-v1",
                    "config": yaml.safe_load(files["agent.yaml"]),
                },
            )
        if create_agent.status_code not in {200, 201}:
            raise NeMoPlatformError(
                f"private NeMo Platform agent create returned HTTP {create_agent.status_code}"
            )

        deployment_name = f"{agent_name}-deployment"
        deployment_path = f"/apis/agents/v2/workspaces/{self.workspace}/deployments"
        response = self._request(
            "POST",
            deployment_path,
            json={
                "agent": agent_name,
                "name": deployment_name,
                "deployment_mode": "docker",
                "image": release.image_ref,
                "use_image_entrypoint": False,
                "environment": environment_ref,
            },
        )
        body = response.json()
        platform_id = str(body.get("id") or "")
        platform_name = str(body.get("name") or deployment_name)
        if not platform_id:
            raise NeMoPlatformError("NeMo Platform returned a deployment without an id")

        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            status_response = self._request(
                "GET", f"{deployment_path}/{quote(platform_name, safe='')}"
            )
            status_body = status_response.json()
            status = str(status_body.get("status") or "").casefold()
            if status == "running":
                return PlatformDeployment(id=platform_id, name=platform_name)
            if status in {"failed", "deleting"}:
                detail = str(status_body.get("error") or status)[:1_000]
                raise NeMoPlatformDeploymentError(
                    f"NeMo Platform deployment entered {status}: {detail}",
                    PlatformDeployment(id=platform_id, name=platform_name),
                )
            time.sleep(self.poll_seconds)
        raise NeMoPlatformDeploymentError(
            "NeMo Platform deployment readiness timed out",
            PlatformDeployment(id=platform_id, name=platform_name),
        )

    def deployment_state(self, deployment: AgentDeployment) -> PlatformDeploymentState:
        if not deployment.platform_deployment_name:
            return PlatformDeploymentState(
                status="missing", detail="deployment has no private Platform projection"
            )
        path = (
            f"/apis/agents/v2/workspaces/{self.workspace}/deployments/"
            f"{quote(deployment.platform_deployment_name, safe='')}"
        )
        response = self._request("GET", path, allowed_statuses={404})
        if response.status_code == 404:
            return PlatformDeploymentState(
                status="missing", detail="Platform deployment was not found"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise NeMoPlatformError("NeMo Platform returned an invalid deployment status") from exc
        if not isinstance(body, dict):
            raise NeMoPlatformError("NeMo Platform returned an invalid deployment status")
        status = str(body.get("status") or "unknown").casefold()
        detail_value = body.get("error") or body.get("status_message")
        detail = str(detail_value)[:1_000] if detail_value else None
        return PlatformDeploymentState(status=status, detail=detail)

    def revoke_workload(self, deployment: AgentDeployment) -> None:
        if self.inference_service is not None:
            self.inference_service.access.revoke_workload(deployment.id)

    def stop(self, deployment: AgentDeployment) -> None:
        self.revoke_workload(deployment)
        if not deployment.platform_deployment_name:
            return
        path = (
            f"/apis/agents/v2/workspaces/{self.workspace}/deployments/"
            f"{quote(deployment.platform_deployment_name, safe='')}"
        )
        response = self._request("DELETE", path, allowed_statuses={404})
        if response.status_code not in {200, 202, 204, 404}:
            raise NeMoPlatformError(
                f"private NeMo Platform deployment delete returned HTTP {response.status_code}"
            )
        self._wait_for_deletion(path, response)

    def invoke(
        self,
        deployment,
        messages,
        *,
        run_id,
        session_id=None,
        session_name=None,
        on_session=None,
        on_delta=None,
        cancelled=None,
        trace_context=None,
        predecessors=(),
        on_trace=None,
    ):
        kwargs = dict(
            run_id=run_id,
            session_id=session_id,
            session_name=session_name,
            on_session=on_session,
            on_delta=on_delta,
            cancelled=cancelled,
            trace_context=trace_context,
        )
        if trace_context is None:
            return self._invoke(deployment, messages, **kwargs)
        exporter = self._trace_exporters.get(trace_context.phoenix_project)
        if exporter is None:
            try:
                exporter = AgentTraceExporter(self.otlp_endpoint, trace_context.phoenix_project)
                self._trace_exporters[trace_context.phoenix_project] = exporter
            except Exception:
                # Tracing cannot make the primary execution unavailable.
                return self._invoke(deployment, messages, **kwargs)
        with exporter.turn(trace_context, predecessors=predecessors) as span:
            if span is not None and span.is_recording():
                actual = span.get_span_context()
                if on_trace is not None:
                    on_trace(f"{actual.trace_id:032x}", f"{actual.span_id:016x}")
                kwargs["root_traceparent"] = (
                    f"00-{actual.trace_id:032x}-{actual.span_id:016x}-{int(actual.trace_flags):02x}"
                )
            return self._invoke(deployment, messages, **kwargs)

    def _invoke(
        self,
        deployment: AgentDeployment,
        messages: list[ConversationMessage],
        *,
        run_id: str,
        session_id: str | None = None,
        session_name: str | None = None,
        on_session: Callable[[str], None] | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        trace_context: AgentTraceContext | None = None,
        root_traceparent: str | None = None,
    ) -> PlatformInvocation:
        if not deployment.platform_deployment_id or not deployment.platform_deployment_name:
            raise NeMoPlatformError("deployment has no private Platform projection")
        owned_session = session_id is None
        if owned_session:
            legacy = self.ensure_session(deployment, conversation_id=f"run-{run_id}")
            session_id = legacy.id
            resolved_name = legacy.name
        else:
            resolved_name = session_name or ""
        assert session_id is not None
        try:
            if on_session is not None:
                on_session(session_id)
            # The pinned serving adapter needs the body request ID forwarded by
            # geonemo-agents' compatibility guard. Relay roots its trace in that UUID.
            request = request_uuid(run_id)
            request_id = str(request)
            trace_id = request.hex
            trace_url = None
            path = (
                f"/apis/agents/v2/workspaces/{self.workspace}/deployments/"
                f"{quote(deployment.platform_deployment_name, safe='')}/-/v1/chat/completions"
            )
            try:
                chunks: list[str] = []
                for delta in stream_chat(
                    self.client,
                    url=self.endpoint + path,
                    headers={
                        "X-Nemo-Session-Id": session_id,
                        "X-Correlation-ID": run_id,
                        "X-GeoNemo-Run-ID": run_id,
                        **({"traceparent": root_traceparent} if root_traceparent else {}),
                    },
                    messages=[
                        {"role": message.role, "content": message.content}
                        for message in messages
                        if message.role in {"user", "assistant", "system"}
                    ],
                    request_id=request_id,
                    trace_context=trace_context.invocation_context() if trace_context else None,
                    cancelled=cancelled,
                ):
                    chunks.append(delta)
                    if on_delta is not None:
                        on_delta(delta)
                content = "".join(chunks)
            except GatewayCancelled as exc:
                raise NeMoPlatformInvocationCancelled(str(exc)) from exc
            except (GatewayHTTPError, GatewayProtocolError) as exc:
                raise NeMoPlatformInvocationError(
                    str(exc), trace_id=trace_id, trace_url=trace_url
                ) from exc
            except httpx.RequestError as exc:
                raise NeMoPlatformInvocationError(
                    "private NeMo Platform chat failed", trace_id=trace_id, trace_url=None
                ) from exc
        finally:
            if owned_session:
                self._close_session(resolved_name)
        if not content:
            raise NeMoPlatformInvocationError(
                "NeMo Platform returned no assistant message", trace_id=trace_id, trace_url=None
            )
        trace_url = phoenix_trace_url(
            endpoint=self.phoenix_endpoint,
            public_endpoint=self.public_phoenix_endpoint,
            project=trace_context.phoenix_project if trace_context else self.phoenix_project,
            trace_id=trace_id,
        )
        return PlatformInvocation(
            content=content,
            session_id=session_id,
            trace_id=trace_id,
            trace_url=trace_url,
        )

    def _close_session(self, session_name: str) -> None:
        sessions_path = f"/apis/agents/v2/workspaces/{self.workspace}/sessions"
        close_path = f"{sessions_path}/{quote(session_name, safe='')}/close"
        try:
            self._request("POST", close_path)
        except PlatformError:
            pass

    def ensure_session(
        self, deployment: AgentDeployment, *, conversation_id: str
    ) -> PlatformSession:
        if not deployment.platform_deployment_id:
            raise NeMoPlatformError("deployment has no private Platform projection")
        sessions_path = f"/apis/agents/v2/workspaces/{self.workspace}/sessions"
        safe_id = re.sub(r"[^a-zA-Z0-9]", "", conversation_id)[:32]
        session_name = f"conversation-{safe_id or 'unknown'}"
        response = self._request(
            "POST",
            sessions_path,
            allowed_statuses={409},
            json={"deployment_id": deployment.platform_deployment_id, "name": session_name},
        )
        if response.status_code == 409:
            body = self._request("GET", f"{sessions_path}/{quote(session_name, safe='')}").json()
            if not isinstance(body, dict):
                raise NeMoPlatformError("NeMo Platform returned an invalid session")
            bound_deployment = str(body.get("deployment_id") or "")
            if bound_deployment != deployment.platform_deployment_id:
                raise NeMoPlatformError("persistent Platform session deployment cannot be verified")
        elif response.status_code in {200, 201}:
            try:
                body = response.json()
            except ValueError as exc:
                self._close_session(session_name)
                raise NeMoPlatformError("NeMo Platform returned an invalid session") from exc
        else:
            raise NeMoPlatformError(
                f"private NeMo Platform session create returned HTTP {response.status_code}"
            )
        session_id = str(body.get("id") or "") if isinstance(body, dict) else ""
        resolved_name = str(body.get("name") or "") if isinstance(body, dict) else ""
        if not session_id:
            if response.status_code in {200, 201}:
                self._close_session(session_name)
            raise NeMoPlatformError("NeMo Platform returned a session without an id")
        if resolved_name != session_name:
            if response.status_code in {200, 201}:
                self._close_session(session_name)
            raise NeMoPlatformError("NeMo Platform returned an unexpected session name")
        return PlatformSession(id=session_id, name=resolved_name)

    def close_session(self, session_name: str) -> None:
        sessions_path = f"/apis/agents/v2/workspaces/{self.workspace}/sessions"
        close_path = f"{sessions_path}/{quote(session_name, safe='')}/close"
        response = self._request("POST", close_path, allowed_statuses={404})
        if response.status_code not in {200, 202, 204, 404}:
            raise NeMoPlatformError(
                f"private NeMo Platform session close returned HTTP {response.status_code}"
            )

    def close_run(self, run_id: str) -> None:
        self._close_session(f"run-{run_id.replace('-', '')[:24]}")

    @staticmethod
    def _response_content(result: dict[str, Any]) -> str:
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            content = result.get("value") or result.get("output")
        if not isinstance(content, str) or not content:
            raise NeMoPlatformError("NeMo Platform returned no assistant message")
        return content

    def logs(self, deployment: AgentDeployment, *, tail: int = 500) -> list[str]:
        if not deployment.platform_deployment_name:
            return []
        path = (
            f"/apis/agents/v2/workspaces/{self.workspace}/deployments/"
            f"{quote(deployment.platform_deployment_name, safe='')}/logs?tail={tail}"
        )
        response = self._request("GET", path, allowed_statuses={404})
        if response.status_code == 404:
            return []
        body = response.json()
        data = body.get("data", []) if isinstance(body, dict) else []
        return [str(item.get("message", "")) for item in data if isinstance(item, dict)]
