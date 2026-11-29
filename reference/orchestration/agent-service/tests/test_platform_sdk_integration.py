# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in contracts against a disposable, exact NeMo Platform 0.5 instance."""

from __future__ import annotations

import os
import uuid

import pytest

from geonemo.reference.orchestration.agent_service.nemo_platform.sdk import create_sdk
from geonemo.reference.orchestration.agent_service.platform import SdkNeMoPlatformClient

PLATFORM_URL = os.getenv("GEONEMO_TEST_NEMO_PLATFORM_URL")
pytestmark = pytest.mark.skipif(
    not PLATFORM_URL,
    reason="set GEONEMO_TEST_NEMO_PLATFORM_URL for the disposable Platform contract suite",
)


def _native_agent_config() -> dict[str, object]:
    return {
        "config_format": "nemo-agents-spec-v1",
        "name": "issue-33-contract-agent",
        "description": "Disposable Platform SDK contract agent.",
        "default_harness": "deepagents",
        "harnesses": {"deepagents": {"kind": "deepagents", "settings": {"deepagents": {}}}},
        "models": {
            "default": {
                "provider": "nvidia",
                "model": "contract-model",
                "api_key_env": "NVIDIA_API_KEY",
            }
        },
        "skills": {"paths": []},
        "mcp": {"servers": {}},
        "tools": {"blocked": []},
        "runtime": {"timeout_seconds": 60, "max_turns": 2},
        "environment": {"workspace": "./workspace", "artifacts": "./artifacts"},
    }


def test_disposable_server_identity_and_agent_validation_lifecycle() -> None:
    platform = SdkNeMoPlatformClient(
        str(PLATFORM_URL),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://telemetry.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid",
        timeout_seconds=20,
        poll_seconds=0.05,
    )
    try:
        normalized = platform.validate_definition(_native_agent_config())
        assert normalized["name"] == "issue-33-contract-agent"
    finally:
        platform.close()


def test_disposable_typed_secret_and_files_round_trip() -> None:
    suffix = uuid.uuid4().hex[:12]
    secret_name = f"issue-33-secret-{suffix}"
    fileset_name = f"issue-33-files-{suffix}"
    sdk = create_sdk(
        base_url=str(PLATFORM_URL),
        workspace="default",
        access_token=None,
        timeout_seconds=20,
    )
    try:
        secret = sdk.secrets.create(
            name=secret_name,
            value="disposable-contract-value",
            description="Disposable issue 33 contract",
        )
        assert secret.name == secret_name

        fileset = sdk.files.filesets.create(
            name=fileset_name,
            description="Disposable issue 33 contract",
        )
        assert fileset.name == fileset_name
        sdk.files.upload_content(
            content=b"issue-33-platform-sdk\n",
            remote_path="contract.txt",
            fileset=fileset_name,
        )
        assert sdk.files.download_content(
            remote_path="contract.txt", fileset=fileset_name
        ) == b"issue-33-platform-sdk\n"
    finally:
        try:
            sdk.files.filesets.delete(fileset_name)
        except Exception:  # noqa: BLE001 - best-effort disposable cleanup
            pass
        try:
            sdk.secrets.delete(secret_name)
        except Exception:  # noqa: BLE001 - best-effort disposable cleanup
            pass
        sdk.close()
