# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

import compose_stack
from deploy_parts import listed, missing, needs, require

ROOT = Path(__file__).resolve().parents[2]
DEPLOY_SCRIPT = ROOT / "deploy/production/deploy-production.sh"
DEV_SCRIPT = ROOT / "deploy/development/dev.sh"
PRODUCTION_COMPOSE = ROOT / "deploy" / "production" / "compose.yml"
DCGM_EXPORTER_IMAGE = "registry.example/dcgm@sha256:" + "a" * 64


def _production_text() -> str:
    """deploy/production/compose.yml and the parts' production settings that follow it."""
    files = compose_stack.compose_files.stack("production", ["deploy/production/compose.yml"])
    files = files[files.index("deploy/production/compose.yml") :]
    return "\n".join((ROOT / file).read_text(encoding="utf-8") for file in files)


def _stack_text() -> str:
    """deploy/compose.yml, the server template and every part's overlay."""
    files = ["deploy/templates.yml", *compose_stack.compose_files.stack("production")]
    return "\n".join((ROOT / file).read_text(encoding="utf-8") for file in files)


@needs("reference/orchestration")
def test_event_controller_consumes_the_same_durable_gkb_root_as_canonical_writers():
    services = compose_stack.stack()["services"]
    controller = services["agent-controller"]["volumes"]
    for name in ["services-api", "gkb-worker", "gkb-maintenance"]:
        canonical_mount = next(
            mount for mount in services[name]["volumes"] if mount.endswith(":/var/lib/geonemo/gkb")
        )
        assert canonical_mount in controller


# deploy-production.sh requires every part deploy/production/parts.yaml lists.
needs_production_parts = needs(*listed("production"))

PRODUCTION_SECRET_VARIABLES = (
    "GEONEMO_POSTGRES_ADMIN_PASSWORD",
    "GEONEMO_GKB_POSTGRES_MIGRATOR_PASSWORD",
    "GEONEMO_GKB_POSTGRES_RUNTIME_PASSWORD",
    "GEONEMO_CATALOG_POSTGRES_MIGRATOR_PASSWORD",
    "GEONEMO_CATALOG_POSTGRES_RUNTIME_PASSWORD",
    "GEONEMO_TELEMETRY_POSTGRES_MIGRATOR_PASSWORD",
    "GEONEMO_TELEMETRY_POSTGRES_RUNTIME_PASSWORD",
    "GEONEMO_AGENTS_POSTGRES_MIGRATOR_PASSWORD",
    "GEONEMO_AGENTS_POSTGRES_RUNTIME_PASSWORD",
    "GEONEMO_ACCESS_POSTGRES_RUNTIME_PASSWORD",
    "NVIDIA_API_KEY",
    "GEONEMO_AGENT_PROTECTED_CI_TOKEN",
    "GEONEMO_OIDC_CLIENT_SECRET",
    "GEONEMO_MCP_DELEGATION_KEY",
)


_TLS_ENV = {}


@pytest.fixture(scope="module", autouse=True)
def production_tls_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("production-tls")
    key, chain = root / "server.key", root / "fullchain.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=production.example.test",
            "-keyout",
            str(key),
            "-out",
            str(chain),
        ],
        check=True,
        capture_output=True,
    )
    key.chmod(0o600)
    if os.geteuid() == 0:
        os.chown(key, 1000, 1000)
    _TLS_ENV.update(
        GEONEMO_TLS_KEY_FILE=str(key),
        GEONEMO_TLS_CHAIN_FILE=str(chain),
        GEONEMO_TLS_CA_FILE=str(chain),
    )


def _authorization_environment():
    return {
        **_TLS_ENV,
        "GEONEMO_OIDC_ISSUER": "https://identity.example.test",
        "GEONEMO_OIDC_CLIENT_ID": "geonemo-services-client",
        "GEONEMO_PUBLIC_SERVICES_ENDPOINT": "https://production.example.test",
        "GEONEMO_PUBLIC_CONSOLE_ENDPOINT": "https://production.example.test",
        "GEONEMO_PUBLIC_MCP_ENDPOINT": "https://production.example.test/mcp",
        "GEONEMO_OIDC_CALLBACK_URL": "https://production.example.test/api/services/v1/auth/callback",
        "GEONEMO_DIRECT_INFERENCE_CUTOVER_APPROVED": "1",
        # The pipeline supplies the production host and GPU devices; conftest.py sets them here.
        "GEONEMO_PRODUCTION_HOST": os.environ["GEONEMO_PRODUCTION_HOST"],
        "GEONEMO_PRODUCTION_GPU_DEVICES": os.environ["GEONEMO_PRODUCTION_GPU_DEVICES"],
    }


def test_production_does_not_accept_agent_source_token() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    assert "GEONEMO_AGENT_SOURCE_GITLAB_TOKEN" not in script
    assert "required_value GEONEMO_AGENT_PROTECTED_CI_TOKEN" in script
    assert (
        'append_env GEONEMO_AGENT_PROTECTED_CI_TOKEN "$GEONEMO_AGENT_PROTECTED_CI_TOKEN"'
    ) in script


def test_production_requires_immutable_dcgm_exporter_before_docker() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    assert (
        "nvcr.io/nvidia/k8s/dcgm-exporter:4.4.1-4.6.0-ubuntu22.04@sha256:"
        "b7a4241c608253aa829041cc3575ea57082491251a4a626bcdddc68eaf9a3101"
    ) in script
    assert "require_digest_image GEONEMO_DCGM_EXPORTER_IMAGE" in script
    assert 'append_env GEONEMO_DCGM_EXPORTER_IMAGE "$DCGM_EXPORTER_IMAGE"' in script
    assert script.index("require_digest_image GEONEMO_DCGM_EXPORTER_IMAGE") < script.index(
        "compose config --quiet"
    )

    environment = {**_authorization_environment(), "PATH": os.environ["PATH"]}
    for variable in PRODUCTION_SECRET_VARIABLES:
        environment[variable] = f"safe-{variable.lower()}"
    environment["GEONEMO_DCGM_EXPORTER_IMAGE"] = "nvcr.io/nvidia/k8s/dcgm-exporter:mutable"
    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), "/tmp/geonemo-services-test-production.env"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "must be an immutable image@sha256 digest" in result.stderr


def test_production_does_not_stage_dcgm_counters_across_executor_boundary() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    assert "GEONEMO_DCGM_COUNTERS_FILE" not in script
    assert "DCGM_COUNTERS_" not in script
    assert "pinned DCGM Exporter image lacks required collector metrics" in script
    for field in (
        "DCGM_FI_DEV_GPU_UTIL",
        "DCGM_FI_DEV_FB_USED",
        "DCGM_FI_DEV_POWER_USAGE",
        "DCGM_FI_DEV_GPU_TEMP",
        "DCGM_FI_DEV_XID_ERRORS",
    ):
        assert field in script
    assert script.index("pinned DCGM Exporter image lacks required collector metrics") < (
        script.index("# From this point onward failure diagnostics")
    )


@needs("reference/application")
def test_dcgm_exporter_reads_the_counters_its_image_ships() -> None:
    compose = _stack_text()
    assert "/etc/dcgm-exporter/default-counters.csv" in compose
    assert "/etc/dcgm-exporter/counters.csv" not in compose


def test_production_tools_database_reuses_shared_service_credentials() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert "required_database_password GEONEMO_TOOLS_" not in script
    assert (
        "append_env GEONEMO_TOOLS_POSTGRES_MIGRATOR_PASSWORD "
        '"$GEONEMO_AGENTS_POSTGRES_MIGRATOR_PASSWORD"'
    ) in script
    assert (
        "append_env GEONEMO_TOOLS_POSTGRES_RUNTIME_PASSWORD "
        '"$GEONEMO_AGENTS_POSTGRES_RUNTIME_PASSWORD"'
    ) in script


def test_production_platform_inventories_host_pool_for_one_gpu_workloads() -> None:
    platform = compose_stack.load(PRODUCTION_COMPOSE)["services"]["nemo-platform"]
    assert platform["gpus"] == "all"
    assert "device_ids" not in yaml.safe_dump(platform)


def test_production_overlay_reuses_canonical_app_ports_without_reusing_state() -> None:
    overlay = _production_text()
    assert "name: geonemo-services-production" in overlay
    assert "${GEONEMO_SERVICES_PORT:-8000}:8000" in overlay
    assert "5432" in overlay
    for resource in (
        "geonemo-services-production-backend",
        "geonemo-services-production-postgres",
        "geonemo-services-production-state",
        "geonemo-services-production-health",
        "geonemo-services-production-agent-monitor",
        "geonemo-services-production-gkb",
    ):
        assert resource in overlay


@needs("reference/application")
def test_production_console_and_trace_store_reuse_canonical_ports() -> None:
    overlay = _production_text()
    assert "${GEONEMO_CONSOLE_PORT:-3000}:3100" in overlay
    for port in ("6006", "4317"):
        assert port in overlay
    assert "geonemo-services-production-phoenix" in overlay


def test_deploy_script_fails_closed_before_docker_without_secrets() -> None:
    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), "/tmp/geonemo-services-test-production.env"],
        cwd=ROOT,
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "GEONEMO_POSTGRES_ADMIN_PASSWORD is required" in result.stderr


def test_vessel_sensor_activation_is_disabled_by_default_and_fail_closed() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    assert "VESSEL_S1_ENABLED=${GEONEMO_VESSEL_DETECTION_S1_ENABLED:-0}" in script
    assert "VESSEL_S2_ENABLED=${GEONEMO_VESSEL_DETECTION_S2_ENABLED:-0}" in script
    assert "require_digest_image GEONEMO_VESSEL_S1_WORKER_IMAGE" in script
    assert "S1 vessel activation requires license approval" in script
    assert "S1 vessel activation requires explicit azimuth-noise acceptance" in script
    assert "require_vessel_canary S1" in script
    assert "require_vessel_canary S2" in script
    assert "preflight-vessel-products.py" in script
    assert '"$VESSEL_S2_WORKER_IMAGE"' in script
    assert "chown geonemo:geonemo /var/lib/geonemo-vessel-jobs" in script
    assert script.index("chown geonemo:geonemo") < script.index("preflight-vessel-products.py")


def test_s2_deployment_resolves_current_commit_tag_to_repository_digest() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    tag = "${CI_REGISTRY_IMAGE}/vessel-worker-s2:${CI_COMMIT_SHA}"
    assert f'vessel_s2_worker_tag="{tag}"' in script
    assert 'docker pull "$vessel_s2_worker_tag"' in script
    assert "docker image inspect --format" in script
    assert '"${CI_REGISTRY_IMAGE}/vessel-worker-s2"@sha256:*' in script
    assert "require_digest_image VESSEL_S2_WORKER_IMAGE" in script
    assert 'append_env GEONEMO_VESSEL_S2_WORKER_IMAGE "$VESSEL_S2_WORKER_IMAGE"' in script
    assert script.index('docker pull "$vessel_s2_worker_tag"') < script.index(
        "append_env GEONEMO_VESSEL_S2_WORKER_IMAGE"
    )


def test_enabled_s2_deployment_runs_the_production_mcp_visual_canary() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    dockerfile = (ROOT / "deploy/images/server.Dockerfile").read_text(encoding="utf-8")

    assert 'if [ "$VESSEL_S2_ENABLED" = 1 ]; then' in script
    assert "python /app/scripts/canary-production-mcp.py" in script
    assert "--contract /app/contracts/production-mcp.json" not in script
    assert ".catalog.skill_count == 8" not in script
    assert ".catalog.tool_count == 11" not in script
    assert '--collection "$GEONEMO_VESSEL_S2_CANARY_COLLECTION"' in script
    assert '--record-id "$GEONEMO_VESSEL_S2_CANARY_RECORD_ID"' in script
    assert '--deployment-sha "$CI_COMMIT_SHA"' in script
    assert "> artifacts/deployment/production-mcp-canary.json" in script
    assert '\'.status == "passed" and .sensor == "sentinel-2"\'' in script
    assert "COPY contracts/production-mcp.json" not in dockerfile
    assert "COPY deploy/production/canary-production-mcp.py" in dockerfile


def test_deploy_script_rejects_database_passwords_that_break_internal_dsns() -> None:
    environment = {**_authorization_environment(), "PATH": os.environ["PATH"]}
    for variable in PRODUCTION_SECRET_VARIABLES:
        environment[variable] = f"safe-{variable.lower()}"
    environment["GEONEMO_POSTGRES_ADMIN_PASSWORD"] = "unsafe@database-password"
    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), "/tmp/geonemo-services-test-production.env"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "must use only URI-unreserved characters" in result.stderr


@needs_production_parts
def test_deploy_script_requires_drained_playground_confirmation() -> None:
    environment = {**_authorization_environment(), "PATH": os.environ["PATH"]}
    for variable in PRODUCTION_SECRET_VARIABLES:
        environment[variable] = f"safe-{variable.lower()}"
    environment["GEONEMO_DCGM_EXPORTER_IMAGE"] = DCGM_EXPORTER_IMAGE
    environment.update(
        {
            "CI_REGISTRY_IMAGE": "registry.example.test/geonemo/services",
            "GEONEMO_RELEASE_REGISTRY": "registry.example.test/geonemo/services",
            "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX": "registry.example.test/legacy/agents",
            "CI_COMMIT_SHA": "a" * 40,
            "CI_DEFAULT_BRANCH": "main",
            "GEONEMO_PRODUCTION_GKB_ROOT": "/srv/example-geonemo/canonical-gkb",
        }
    )
    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), "/tmp/geonemo-services-test-production.env"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "must confirm retired-and-drained" in result.stderr


@needs_production_parts
def test_deploy_script_rejects_non_normalized_gkb_root_before_docker() -> None:
    environment = {**_authorization_environment(), "PATH": os.environ["PATH"]}
    for variable in PRODUCTION_SECRET_VARIABLES:
        environment[variable] = f"safe-{variable.lower()}"
    environment["GEONEMO_DCGM_EXPORTER_IMAGE"] = DCGM_EXPORTER_IMAGE
    environment.update(
        {
            "CI_REGISTRY_IMAGE": "registry.example.test/geonemo/services",
            "GEONEMO_RELEASE_REGISTRY": "registry.example.test/geonemo/services",
            "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX": "registry.example.test/legacy/agents",
            "CI_COMMIT_SHA": "a" * 40,
            "CI_DEFAULT_BRANCH": "main",
            "GEONEMO_PRODUCTION_GKB_ROOT": "/srv/example-geonemo/../legacy-gkb",
        }
    )
    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), "/tmp/geonemo-services-test-production.env"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "must be a normalized safe absolute path" in result.stderr


@needs_production_parts
def test_deploy_script_rejects_dot_segment_gkb_root_before_docker() -> None:
    environment = {**_authorization_environment(), "PATH": os.environ["PATH"]}
    for variable in PRODUCTION_SECRET_VARIABLES:
        environment[variable] = f"safe-{variable.lower()}"
    environment["GEONEMO_DCGM_EXPORTER_IMAGE"] = DCGM_EXPORTER_IMAGE
    environment.update(
        {
            "CI_REGISTRY_IMAGE": "registry.example.test/geonemo/services",
            "GEONEMO_RELEASE_REGISTRY": "registry.example.test/geonemo/services",
            "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX": "registry.example.test/legacy/agents",
            "CI_COMMIT_SHA": "a" * 40,
            "CI_DEFAULT_BRANCH": "main",
            "GEONEMO_PRODUCTION_GKB_ROOT": "/srv/example-geonemo/./canonical",
        }
    )
    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), "/tmp/geonemo-services-test-production.env"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "must be a normalized safe absolute path" in result.stderr


def test_deploy_script_rejects_enabled_s2_without_canary_before_docker(
    tmp_path: Path,
) -> None:
    test_root = _executable_test_root(tmp_path)
    fake_bin = test_root / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(
        "#!/bin/sh\necho docker-must-not-run >&2\nexit 23\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    environment = _valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}")
    environment.update(
        {
            "GEONEMO_VESSEL_DETECTION_ENABLED": "1",
            "GEONEMO_VESSEL_DETECTION_S2_ENABLED": "1",
        }
    )

    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "enabled vessel sensor S2 requires collection and record ID canaries" in result.stderr
    assert "docker-must-not-run" not in result.stderr


def test_deploy_script_preserves_persistent_state_and_requires_safe_gkb_root() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert "GEONEMO_PRODUCTION_STORAGE_ROOT" in script
    assert "must be a normalized safe absolute path" in script
    assert "geonemo-services-production" in script
    assert "database migrate" in script
    assert "docker compose" in script
    assert " down" not in script
    assert "docker volume rm" not in script
    assert "compose rm" not in script
    assert "compose pull services-api services-mcp console postgres phoenix" in script
    assert "host Docker config is unreadable or has no credentials" in script
    assert "docker run --rm --network none --read-only --gpus all" in script
    assert "pynvml.nvmlDeviceGetCount() > 0" in script
    assert "NVIDIA Container Toolkit did not expose a host GPU" in script
    assert "${AGENT_REGISTRY_AUTH_FILE}:/run/geonemo-registry/config.json:ro" in script
    assert "docker run --rm --network none --read-only --user 0:0" in script
    port_helper = (ROOT / "deploy/production/deployment_container_ports.py").read_text()
    assert "is owned by unrelated container" in port_helper
    assert "container_ports=$(python3 deploy/production/deployment_container_ports.py)" in script
    assert '.project == "agent-harness" or .project == "geonemo-services-production"' in script
    assert "for target_port in 443 3000 8000 8200" in script
    assert "append_env GEONEMO_CONSOLE_PORT 3000" in script
    assert "append_env GEONEMO_SERVICES_PORT 8000" in script
    assert "MEDIA_ROOT=${GEONEMO_PRODUCTION_MEDIA_ROOT:-/storage}" in script
    assert 'append_env GEONEMO_MEDIA_STORAGE_SOURCE "$MEDIA_ROOT"' in script
    assert "append_env GEONEMO_MEDIA_ROOTS '[\"/storage\"]'" in script
    assert "append_env GEONEMO_MEDIA_GATEWAY_ENABLED 1" in script
    assert "GEONEMO_MEDIA_PRODUCT_ROOTS" not in script
    assert "GEONEMO_MEDIA_PREVIEW_PRODUCT_ROOTS" not in script
    assert (
        "COMPOSE_FILES=$(python3 deploy/compose_files.py --require production \\\n"
        "  deploy/production/compose.yml deploy/media.yml)"
    ) in script
    assert 'docker compose --env-file "$ENV_FILE" $COMPOSE_FILES "$@"' in script
    # A missing listed part stops the deployment before any Docker command.
    assert script.index("COMPOSE_FILES=$(") < script.index("docker ")
    assert "src=${MEDIA_ROOT},dst=/storage,readonly" in script
    assert '.name == "media" and .available == true' in script
    assert 'append_env GEONEMO_PUBLIC_CONSOLE_ENDPOINT "$GEONEMO_PUBLIC_CONSOLE_ENDPOINT"' in script
    assert "GEONEMO_CONSOLE_AUTH_MODE" not in script
    assert "approved_container_owner" in script
    assert "replacement port $target_port is already in use" in script
    assert "--network host --user 0 --cap-drop ALL --cap-add NET_BIND_SERVICE" in script
    assert "--read-only --security-opt no-new-privileges" in script
    assert 'append_env GEONEMO_INGRESS_CONFIG_FILE "$GEONEMO_INGRESS_CONFIG_FILE"' in script
    assert 'os.replace(name, root / "nginx.production.conf.template")' in script
    assert '< "$REVIEWED_INGRESS_TEMPLATE"' in script
    assert "content = sys.stdin.buffer.read(65537)" in script
    assert "--remove-orphans" not in script
    assert "deploy/production/live_services_rollout.py" in script
    assert "GEONEMO_PLAYGROUND_RETIREMENT_CONFIRMED" in script
    assert "retired-and-drained" in script
    assert "this pipeline is stale" in script
    assert script.count("verify_current_tip") == 5
    assert 'git ls-remote --exit-code "$CI_REPOSITORY_URL"' in script
    assert "CI_JOB_TOKEN" not in script
    assert "/repository/branches/" not in script
    assert "volume $production_volume is not owned" in script
    assert "production backend network is not owned" in script
    assert (
        "compose stop services-api agent-service-api monitoring-api services-mcp retrieval-worker"
        in script
    )
    assert "append_env GEONEMO_LITELLM_POSTGRES_PASSWORD" not in script
    assert "compose exec -T postgres /docker-entrypoint-initdb.d/01-service-databases.sh" in script
    assert "http://127.0.0.1:4000/key/delete" not in script
    assert 'rm -f -- "$ENV_FILE"' in script
    assert "must use only URI-unreserved characters" in script
    assert "--tail=120" in script
    assert "com.docker.compose.project=agent-harness" in script
    assert "docker stop --time 60" in script
    assert "legacy-containers.jsonl" in script
    assert "legacy-mounts.jsonl" in script
    assert ".Config.Env" not in script
    assert script.index("compose pull services-api") < script.index("docker stop --time 60")
    assert script.index(
        "container_ports=$(python3 deploy/production/deployment_container_ports.py)"
    ) < script.index("docker stop --time 60")
    assert script.index("for target_port in 443 3000 8000 8200") < script.index(
        "docker stop --time 60"
    )
    assert script.index("docker stop --time 60") < script.index("compose up -d postgres phoenix")
    assert script.index("compose stop services-api") < script.index(
        "compose up -d postgres phoenix"
    )
    assert script.index("compose up -d postgres phoenix") < script.index(
        "/docker-entrypoint-initdb.d/01-service-databases.sh"
    )
    assert script.index("/docker-entrypoint-initdb.d/01-service-databases.sh") < script.index(
        "geonemo-services database migrate"
    )


def test_production_backed_development_tunnels_to_canonical_api_port() -> None:
    script = DEV_SCRIPT.read_text(encoding="utf-8")
    tunnel_line = next(line for line in script.splitlines() if "ssh -N" in line)
    assert "127.0.0.1:18100:127.0.0.1:8000" in tunnel_line
    assert "127.0.0.1:8100" not in tunnel_line


def _valid_deploy_environment(path: str) -> dict[str, str]:
    fake_bin = Path(path.split(":", 1)[0])
    jq = fake_bin / "jq"
    jq.write_text("#!/bin/sh\ncat\n", encoding="utf-8")
    jq.chmod(0o755)
    environment = {**_authorization_environment(), "PATH": path}
    # CI extracts jq's libraries into an unprivileged sysroot. Keep its loader
    # path when constructing the isolated, credential-free subprocess environment.
    if "LD_LIBRARY_PATH" in os.environ:
        environment["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    for variable in PRODUCTION_SECRET_VARIABLES:
        environment[variable] = f"safe-{variable.lower()}"
    environment["GEONEMO_DCGM_EXPORTER_IMAGE"] = DCGM_EXPORTER_IMAGE
    environment.update(
        {
            "CI_REGISTRY_IMAGE": "registry.example.test/geonemo/services",
            "GEONEMO_RELEASE_REGISTRY": "registry.example.test/geonemo/services",
            "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX": "registry.example.test/legacy/agents",
            "CI_COMMIT_SHA": "a" * 40,
            "CI_DEFAULT_BRANCH": "main",
            "CI_REPOSITORY_URL": "https://gitlab.example.test/geonemo-services.git",
            "GEONEMO_PRODUCTION_GKB_ROOT": "/srv/example-geonemo/canonical-gkb",
            "GEONEMO_PLAYGROUND_RETIREMENT_CONFIRMED": "retired-and-drained",
            "GEONEMO_DOCKER_GID": "999",
            "GEONEMO_AGENT_REGISTRY_AUTH_FILE": str(
                ROOT / "deploy" / "registry-auth.empty.json"
            ),
        }
    )
    return environment


def _executable_test_root(tmp_path: Path) -> Path:
    override = os.environ.get("GEONEMO_TEST_EXEC_TMPDIR")
    if override is None:
        return tmp_path
    Path(override).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="deploy-", dir=override))


def _deployment_script(tmp_path: Path) -> Path:
    """Exercise the real deployment logic against an isolated media directory."""
    media_root = tmp_path / "media"
    media_root.mkdir(exist_ok=True)
    script = tmp_path / "deploy-production-fixture.sh"
    source = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    assert source.count("MEDIA_ROOT=${GEONEMO_PRODUCTION_MEDIA_ROOT:-/storage}\n") == 1
    # Concurrent offline rollout suites must not share fake rollback receipts.
    for name in (
        "geonemo-s1-previous-production.env",
        "geonemo-s1-previous-production-images.json",
    ):
        source = source.replace(f"/tmp/{name}", shlex.quote(str(tmp_path / name)))
    assert source.count("DEPLOY_DIR=deploy\n") == 1
    source = source.replace(
        "DEPLOY_DIR=deploy\n", f"DEPLOY_DIR={shlex.quote(str(tmp_path / 'deploy'))}\n"
    )
    # The parts list, its reader and the overlays it names (decisions P137, P138).
    for name in ("deploy/parts_list.py", "deploy/production/parts.yaml"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    for overlay in ("packs/clay/compose/production.yml",):
        (tmp_path / overlay).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / overlay, tmp_path / overlay)
    script.write_text(
        source.replace("MEDIA_ROOT=${GEONEMO_PRODUCTION_MEDIA_ROOT:-/storage}\n", f"MEDIA_ROOT={shlex.quote(str(media_root))}\n"),
        encoding="utf-8",
    )
    return script


@needs_production_parts
def test_deploy_script_accepts_authenticated_remote_main_tip(tmp_path: Path) -> None:
    test_root = _executable_test_root(tmp_path)
    fake_bin = test_root / "bin"
    fake_bin.mkdir()
    git = fake_bin / "git"
    git.write_text(
        "#!/bin/sh\nprintf '%s\\trefs/heads/main\\n' \"$CI_COMMIT_SHA\"\n",
        encoding="utf-8",
    )
    git.chmod(0o755)
    docker = fake_bin / "docker"
    docker.write_text(
        "#!/bin/sh\necho docker-preflight-reached >&2\nexit 23\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)

    result = subprocess.run(
        ["sh", str(_deployment_script(tmp_path)), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=_valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}"),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "docker-preflight-reached" in result.stderr
    assert "could not verify the current default-branch tip" not in result.stderr


@needs_production_parts
def test_enabled_s2_passes_only_registry_resolved_digest_to_compose(tmp_path: Path) -> None:
    test_root = _executable_test_root(tmp_path)
    fake_bin = test_root / "bin"
    fake_bin.mkdir()
    git = fake_bin / "git"
    git.write_text(
        "#!/bin/sh\nprintf '%s\\trefs/heads/main\\n' \"$CI_COMMIT_SHA\"\n",
        encoding="utf-8",
    )
    git.chmod(0o755)
    docker = fake_bin / "docker"
    digest = "b" * 64
    expected_image = f"registry.example.test/geonemo/services/vessel-worker-s2@sha256:{digest}"
    docker.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = pull ]; then exit 0; fi\n'
        'if [ "$1 $2" = "image inspect" ]; then\n'
        f"  printf '%s\\n' '{expected_image}'\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = compose ]; then\n'
        "  shift\n"
        '  test "$1" = --env-file\n'
        "  env_file=$2\n"
        f"  grep -Fx 'GEONEMO_VESSEL_S2_WORKER_IMAGE={expected_image}' \"$env_file\" >/dev/null\n"
        "  echo immutable-s2-image-reached-compose >&2\n"
        "  exit 23\n"
        "fi\n"
        "exit 23\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    environment = _valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}")
    environment.update(
        {
            "GEONEMO_VESSEL_DETECTION_ENABLED": "1",
            "GEONEMO_VESSEL_DETECTION_S2_ENABLED": "1",
            "GEONEMO_VESSEL_S2_CANARY_COLLECTION": "sentinel-2",
            "GEONEMO_VESSEL_S2_CANARY_RECORD_ID": "S2A_MSIL2A_CANARY.SAFE",
        }
    )

    result = subprocess.run(
        ["sh", str(_deployment_script(tmp_path)), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "immutable-s2-image-reached-compose" in result.stderr
    assert "did not expose an immutable repository digest" not in result.stderr


@needs_production_parts
def test_deploy_script_rejects_stale_authenticated_remote_tip(tmp_path: Path) -> None:
    test_root = _executable_test_root(tmp_path)
    fake_bin = test_root / "bin"
    fake_bin.mkdir()
    git = fake_bin / "git"
    git.write_text(
        "#!/bin/sh\nprintf '%040d\\trefs/heads/main\\n' 0\n",
        encoding="utf-8",
    )
    git.chmod(0o755)
    docker = fake_bin / "docker"
    docker.write_text(
        "#!/bin/sh\necho docker-must-not-run >&2\nexit 23\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)

    result = subprocess.run(
        ["sh", str(_deployment_script(tmp_path)), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=_valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}"),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "this pipeline is stale" in result.stderr
    assert "docker-must-not-run" not in result.stderr


def _exercise_main_deploy(
    tmp_path: Path,
    s1_canary_passes: bool,
    rollback_mode: str,
    *,
    sensors: tuple[str, ...] = ("sentinel-1", "sentinel-2"),
    failing_sensor: str = "sentinel-1",
    failure: str = "status",
    phoenix_alias: bool = True,
    phoenix_project: str = "default",
    live_rollout: bool = False,
    readiness_fails: bool = False,
    preparation_fails: bool = False,
    gpus_enabled: bool = True,
    retrieval_config: str = "",
    collection_layers: str | None = None,
) -> None:
    """Run deployment through both canaries with every external command replaced."""
    # deploy-production.sh requires every part production lists, among them the maritime
    # pack whose image and S1 release scripts it runs.
    require(*listed("production"))
    test_root = _executable_test_root(tmp_path)
    fake_bin = test_root / "bin"
    fake_bin.mkdir()
    (tmp_path / "deploy/production").mkdir(parents=True, exist_ok=True)
    (tmp_path / "deploy/production/nginx.production.conf.template").write_text(
        (ROOT / "deploy/production/nginx.production.conf.template").read_text()
    )
    (tmp_path / "packs/maritime/scripts").mkdir(parents=True)
    (tmp_path / "packs/maritime/scripts/prepare-vessel-images.py").write_text(
        (ROOT / "packs/maritime/scripts/prepare-vessel-images.py").read_text()
    )
    environment = _valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}")
    environment["CI_JOB_ID"] = "1451"
    # Use the real offline JSON parser; every network/Docker/Git operation below
    # is a fixture. Unexpected waits fail immediately instead of polling.
    (fake_bin / "jq").unlink()
    command_log = tmp_path / "commands.jsonl"
    captured_environment = tmp_path / "compose-environment.json"
    rollback_environment = tmp_path / "rollback-environment.json"
    registry = environment["CI_REGISTRY_IMAGE"]
    s1_image = f"{registry}/vessel-worker-s1@sha256:" + "c" * 64
    s2_image = f"{registry}/vessel-worker-s2@sha256:" + "b" * 64
    environment.update(
        {
            "GEONEMO_VESSEL_DETECTION_ENABLED": "1" if sensors else "0",
            "GEONEMO_VESSEL_DETECTION_S1_ENABLED": str(int("sentinel-1" in sensors)),
            "GEONEMO_VESSEL_DETECTION_S2_ENABLED": str(int("sentinel-2" in sensors)),
            "GEONEMO_VESSEL_S1_WORKER_IMAGE": s1_image,
            "GEONEMO_VESSEL_S1_LICENSE_APPROVED": "1",
            "GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED": "1",
            "GEONEMO_VESSEL_S1_CANARY_COLLECTION": "sentinel-1",
            "GEONEMO_VESSEL_S1_CANARY_RECORD_ID": "S1A_CANARY.SAFE",
            "GEONEMO_VESSEL_S2_CANARY_COLLECTION": "sentinel-2",
            "GEONEMO_VESSEL_S2_CANARY_RECORD_ID": "S2A_MSIL2A_CANARY.SAFE",
            # These legacy protected variables must not hold main's new image
            # set to a prior accepted commit, including after a retry.
            "GEONEMO_S1_RELEASE_PROMOTION": "1",
            "GEONEMO_S1_ACCEPTANCE_EVIDENCE": str(tmp_path / "missing-old-evidence.json"),
            "GEONEMO_S1_ACCEPTANCE_EVIDENCE_SHA256": "d" * 64,
            "GEONEMO_VESSEL_S2_WORKER_IMAGE": f"{registry}/vessel-worker-s2@sha256:" + "e" * 64,
            "GEONEMO_SERVICES_GIT_SHA": "f" * 40,
            "TEST_COMMAND_LOG": str(command_log),
            "TEST_CAPTURE_ENV": str(captured_environment),
            "TEST_ROLLBACK_ENV": str(rollback_environment),
            "TEST_S2_IMAGE": s2_image,
            "TEST_S1_CANARY_PASSES": "1" if s1_canary_passes else "0",
            "TEST_FAILING_SENSOR": failing_sensor,
            "TEST_CANARY_FAILURE": failure,
            "TEST_CANARY_EVENTS": str(tmp_path),
            "TEST_ENABLED_SENSORS": ",".join(sensors),
            "TEST_PHOENIX_ALIAS": str(int(phoenix_alias)),
            "GEONEMO_AGENT_PHOENIX_PROJECT": phoenix_project,
            "GEONEMO_RETRIEVAL_CONFIG_FILE": retrieval_config,
            "TEST_ROLLBACK_MODE": rollback_mode,
            "TEST_LIVE_ROLLOUT": str(int(live_rollout)),
            "TEST_READINESS_FAILS": str(int(readiness_fails)),
            "TEST_PREPARATION_FAILS": str(int(preparation_fails)),
            "TEST_GPUS_ENABLED": str(int(gpus_enabled)),
            "TEST_RELEASE_SCRIPT": str(ROOT / "packs/maritime/scripts/s1_release.py"),
        }
    )
    if rollback_mode == "override":
        environment["GEONEMO_EMBEDDING_MODELS_FILE"] = "/custom/embedding-models.yaml"
    if collection_layers is not None:
        environment["GEONEMO_COLLECTION_LAYERS_ENABLED"] = collection_layers
    docker = fake_bin / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['TEST_COMMAND_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "if args[:2] == ['image', 'inspect']:\n"
        "    print(os.environ['TEST_S2_IMAGE']); sys.exit(0)\n"
        "if args[0] in ('volume', 'network'):\n"
        "    sys.exit(1)\n"
        "if args[0] == 'inspect':\n"
        "    aliases = ['phoenix'] if os.environ['TEST_PHOENIX_ALIAS'] == '1' else None\n"
        "    print(json.dumps([{'NetworkSettings': {'Networks': {\n"
        "        'geonemo-services-production-agent-runtime': {'Aliases': aliases}}}}]))\n"
        "    sys.exit(0)\n"
        "if args[0] == 'compose':\n"
        "    values = dict(line.split('=', 1) for line in Path(args[2]).read_text().splitlines()\n"
        "                  if '=' in line)\n"
        "    if 'logs' in args or any('s1-previous-production-images' in arg for arg in args):\n"
        "        for sensor in os.environ['TEST_ENABLED_SENSORS'].split(','):\n"
        "            if sensor and (Path(os.environ['TEST_CANARY_EVENTS']) / "
        "(sensor + '-started')).exists(): assert (Path(os.environ['TEST_CANARY_EVENTS']) / "
        "(sensor + '-finished')).exists(), 'diagnostics/rollback before sibling finished'\n"
        "    if any('s1-previous-production-images' in arg for arg in args):\n"
        "        assert 'GEONEMO_VESSEL_S2_WORKER_IMAGE' not in os.environ\n"
        "        assert 'GEONEMO_SERVICES_GIT_SHA' not in os.environ\n"
        "        Path(os.environ['TEST_ROLLBACK_ENV']).write_text(json.dumps(values))\n"
        "    else:\n"
        "        assert os.environ['GEONEMO_VESSEL_S2_WORKER_IMAGE'] == "
        "(os.environ['TEST_S2_IMAGE'] if 'sentinel-2' in "
        "os.environ['TEST_ENABLED_SENSORS'].split(',') else '')\n"
        "        assert os.environ['GEONEMO_SERVICES_GIT_SHA'] == os.environ['CI_COMMIT_SHA']\n"
        "        Path(os.environ['TEST_CAPTURE_ENV']).write_text(json.dumps(values))\n"
        "    if 'ps' in args and 'phoenix' in args: print('fixture-phoenix'); sys.exit(0)\n"
        "    if 'ps' in args and 'services-live' in args and "
        "os.environ['TEST_LIVE_ROLLOUT'] == '1': print('fixture-current-api'); sys.exit(0)\n"
        "    if 'migrate' in args:\n"
        "        print(json.dumps({'applied':\n"
        "                          ['gkb', 'catalog', 'telemetry', 'agents', 'tools']}))\n"
        "    elif 'migrate-layers' in args:\n"
        "        print(json.dumps({'applied': ['collection-layers'], 'mode': 'administration'},\n"
        "                         sort_keys=True, indent=2))\n"
        "    elif 'issue-deployment-check' in args:\n"
        "        print(json.dumps({'api': {'token': 'fresh-api-check-token'},\n"
        "                          'mcp': {'token': 'fresh-mcp-check-token'}}))\n"
        "    elif '/app/scripts/preflight-vessel-products.py' in args:\n"
        "        print(json.dumps({'status': 'ready', 'mutations': 0, 'jobs_submitted': 0}))\n"
        "    elif '--timeout-seconds' in args:\n"
        "        assert 'nemo-platform' in args and 'python' in args\n"
        "        assert 'Platform' in sys.stdin.read()\n"
        "        if os.environ['TEST_PREPARATION_FAILS'] == '1': sys.exit(13)\n"
        "        print(json.dumps({'status': 'ready'}))\n"
        "    elif '/app/scripts/canary-production-mcp.py' in args:\n"
        "        sensor = 'sentinel-1' if '--sensor' in args else 'sentinel-2'\n"
        "        events = Path(os.environ['TEST_CANARY_EVENTS'])\n"
        "        (events / (sensor + '-started')).write_text(str(time.monotonic()))\n"
        "        deadline = time.monotonic() + 5\n"
        "        for other in os.environ['TEST_ENABLED_SENSORS'].split(','):\n"
        "            while not (events / (other + '-started')).exists():\n"
        "                assert time.monotonic() < deadline, 'canaries did not overlap'\n"
        "                time.sleep(0.01)\n"
        "        passed = os.environ['TEST_S1_CANARY_PASSES'] == '1' "
        "or sensor != os.environ['TEST_FAILING_SENSOR']\n"
        "        if passed: time.sleep(0.2)\n"
        "        mode = os.environ['TEST_CANARY_FAILURE']\n"
        "        data = {'status': 'passed' if passed or mode != 'status' else 'failed',\n"
        "                'sensor': sensor, 'visual_report': {'resources': ['preview', 'report']}}\n"
        "        if not passed and mode == 'sensor': data['sensor'] = 'unexpected-sensor'\n"
        "        print('{' if not passed and mode == 'malformed' else json.dumps(data))\n"
        "        (events / (sensor + '-finished')).write_text(str(time.monotonic()))\n"
        "        if not passed and mode == 'process': sys.exit(7)\n"
        "    sys.exit(0)\n"
        "if args[0] == 'run' and '--network' in args "
        "and args[args.index('--network') + 1] == 'host':\n"
        "    assert args[args.index('--user') + 1] == '0', 'host-port probe identity'\n"
        "    assert args[args.index('--cap-drop') + 1] == 'ALL'\n"
        "    assert args[args.index('--cap-add') + 1] == 'NET_BIND_SERVICE'\n"
        "    assert '--read-only' in args and 'no-new-privileges' in args\n"
        "if '/app/scripts/check-runtime-telemetry.py' in args:\n"
        "    print(json.dumps({'status': 'ready', 'span_count': 1}))\n"
        "if args[0] in ('pull', 'run', 'ps'):\n"
        "    sys.exit(0)\n"
        "sys.exit('unexpected Docker command: ' + repr(args))\n",
        encoding="utf-8",
    )
    curl = fake_bin / "curl"
    curl.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, os, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]; url = args[-1]\n"
        "if url.endswith('/v1/health/live') and os.environ['TEST_READINESS_FAILS'] == '1':\n"
        "    sys.exit(22)\n"
        "data = {'status': 'ready', 'resources': [], 'tools': [], 'items': []}\n"
        "if '/key/generate' in url: data = {'key': 'sk-offline-canary'}\n"
        "elif '/key/delete' in url: data = {'deleted_keys': ['sk-offline-canary']}\n"
        "elif '/v1/models' in url: data = {'data': [{'id': 'vlm-default'}]}\n"
        "elif '/health/ready' in url: data = {'ready': True}\n"
        "elif '/telemetry/events' in url: data = {'total': 1, 'items': [{'outcome': 'ready'}]}\n"
        "elif '/api/config' in url: data = {'environment': 'production'}\n"
        "elif '/status/gpus' in url:\n"
        "    revision = 1 if os.environ['TEST_GPUS_ENABLED'] == '1' else 2\n"
        "    data = {'revision': revision, 'applied_revision': revision, 'can_manage': False,\n"
        "            'observed_at': time.time(),\n"
        "            'gpus': [{'uuid': u, 'selected': True, 'present': True,\n"
        "                      'enabled': os.environ['TEST_GPUS_ENABLED'] == '1'}\n"
        "                     for u in json.loads(os.environ['GEONEMO_GPU_POOL_UUIDS'])]}\n"
        "elif '/discovery' in url:\n"
        "    data = {'service': 'geonemo-services',\n"
        "            'capabilities': [{'name': 'media', 'available': True}],\n"
        "            'endpoints': {name: 'http://production.example.test:' + port\n"
        "                          for name, port in\n"
        "                          [('mcp', '8200/mcp'),\n"
        "                           ('phoenix', '6006'), ('otlp', '4317')]}}\n"
        "if '/discovery' in url:\n"
        "    data['endpoints']['mcp'] = os.environ['GEONEMO_PUBLIC_MCP_ENDPOINT']\n"
        "if '-o' in args:\n"
        "    Path(args[args.index('-o') + 1]).write_text(json.dumps(data)); print('200')\n"
        "else: print(json.dumps(data))\n",
        encoding="utf-8",
    )
    git = fake_bin / "git"
    git.write_text(
        '#!/bin/sh\nprintf "%s\\trefs/heads/main\\n" "$CI_COMMIT_SHA"\n',
        encoding="utf-8",
    )
    sleep = fake_bin / "sleep"
    sleep.write_text(
        '#!/bin/sh\n[ "$TEST_READINESS_FAILS" != 1 ] || exit 0\n'
        "echo unexpected-deployment-wait >&2\nexit 42\n"
    )
    python = fake_bin / "python3"
    python.write_text(
        f"#!{sys.executable}\n"
        "import importlib.util, json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['TEST_COMMAND_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(['python3', *args]) + '\\n')\n"
        "if args[0] in ('deploy/compose_files.py', "
        "'deploy/production/production_gpu_controls.py', "
        "'deploy/production/check-production-gpu-status.py', "
        "'deploy/production/retrieval_production.py', "
        "'deploy/production/deployment_container_ports.py'):\n"
        "    import runpy\n"
        "    repository = Path(os.environ['TEST_RELEASE_SCRIPT']).parents[3]\n"
        "    folder = repository / Path(args[0]).parent\n"
        "    sys.path.insert(0, str(folder))\n"
        "    sys.argv = [str(folder / Path(args[0]).name), *args[1:]]\n"
        "    runpy.run_path(sys.argv[0], run_name='__main__'); sys.exit(0)\n"
        "if args[0] == 'deploy/production/live_services_rollout.py':\n"
        "    output = Path(args[args.index('--output') + 1])\n"
        "    output.parent.mkdir(parents=True, exist_ok=True)\n"
        "    if '--install-reconciler' in args:\n"
        "        receipt = {'status': 'reconciler_installed'}\n"
        "    elif '--accept' in args or '--rollback' in args:\n"
        "        receipt = {'status': 'accepted' if '--accept' in args else 'rolled_back'}\n"
        "    else:\n"
        "        assert os.environ['TEST_LIVE_ROLLOUT'] == '1'\n"
        "        Path(args[args.index('--execution-config') + 1]).write_text('{}')\n"
        "        Path(args[args.index('--check-tokens') + 1]).write_text(json.dumps({\n"
        "            'api': {'token': 'fresh-api-check-token'},\n"
        "            'mcp': {'token': 'fresh-mcp-check-token'}}))\n"
        "        receipt = {'status': 'serving', 'names': {\n"
        "            role: 'live-' + role for role in "
        "('services-api', 'services-mcp', 'console')}}\n"
        "    output.write_text(json.dumps(receipt)); sys.exit(0)\n"
        "if args[0].endswith('/parts_list.py'):\n"
        "    import runpy\n"
        "    sys.argv = list(args)\n"
        "    runpy.run_path(args[0], run_name='__main__')\n"
        "assert args[0] == 'packs/maritime/scripts/s1_release.py'\n"
        "spec = importlib.util.spec_from_file_location('release', "
        "os.environ['TEST_RELEASE_SCRIPT'])\n"
        "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n"
        "command = args[1]; output = Path(args[args.index('--output') + 1])\n"
        "mode = os.environ['TEST_ROLLBACK_MODE']\n"
        "if command == 'capture-rollback':\n"
        "    if mode == 'unavailable': sys.exit(1)\n"
        "    images = {name: 'registry.example.test/prior/' + name + '@sha256:' + '9' * 64\n"
        "              for name in module.IMAGE_ENV}\n"
        "    module.write_json(output, {'schema_version': module.SCHEMA, 'main_sha': '8' * 40,\n"
        "                               'images': images, 'jobs_volume': 'production-jobs',\n"
        "                               'rollback_settings_default': True})\n"
        "elif command == 'rollback-compatibility':\n"
        "    module.write_json(output, {'status': mode})\n"
        "elif command == 'prepare-rollback':\n"
        "    snapshot = module.read_json(Path(args[args.index('--snapshot') + 1]))\n"
        "    module.prepare_rollback(snapshot, "
        "Path(args[args.index('--environment') + 1]), output)\n"
        "elif command == 'image-overlay':\n"
        "    snapshot = module.read_json(Path(args[args.index('--images') + 1]))\n"
        "    module.write_json(output, module.image_overlay(snapshot['images']))\n"
        "elif command == 'stop-rollback-workers':\n"
        "    module.write_json(output, {'status': 'passed', 'stopped_s1_workers': []})\n"
        "else: sys.exit('unexpected release command: ' + command)\n",
        encoding="utf-8",
    )
    for command in (docker, curl, git, sleep, python):
        command.chmod(0o755)

    env_file = tmp_path / "production.env"
    result = subprocess.run(
        ["sh", str(_deployment_script(tmp_path)), str(env_file)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )

    expected_success = s1_canary_passes and not readiness_fails and not preparation_fails
    assert (result.returncode == 0) == expected_success, result.stderr
    if preparation_fails:
        assert "vessel worker image preparation failed" in result.stderr
        commands = [json.loads(line) for line in command_log.read_text().splitlines()]
        assert not any("/app/scripts/canary-production-mcp.py" in cmd for cmd in commands)
        assert not any("--accept" in cmd for cmd in commands)
        assert not env_file.exists()
        return
    if readiness_fails:
        assert "services-api did not become ready" in result.stderr
        commands = [json.loads(line) for line in command_log.read_text().splitlines()]
        assert any("--rollback" in command for command in commands)
        assert not any("--accept" in command for command in commands)
        assert not any("/app/scripts/canary-production-mcp.py" in command for command in commands)
        assert not env_file.exists()
        assert "fresh-api-check-token" not in result.stdout + result.stderr
        assert "fresh-mcp-check-token" not in result.stdout + result.stderr
        return
    if not s1_canary_passes:
        message = f"production MCP {failing_sensor.title()} visual-report canary failed"
        assert message in result.stderr
    assert "accepted commit" not in result.stderr
    assert "diagnostics/rollback before sibling finished" not in result.stderr
    assert not env_file.exists()
    values = json.loads(captured_environment.read_text())
    assert values["GEONEMO_RETRIEVAL_CONFIG_FILE"] == retrieval_config
    assert values["GEONEMO_COLLECTION_LAYERS_ENABLED"] == (collection_layers or "0")
    for name, variable in (
        ("services", "GEONEMO_SERVICES_IMAGE"),
        ("console", "GEONEMO_CONSOLE_IMAGE"),
        ("postgres", "GEONEMO_POSTGRES_IMAGE"),
        ("nemo-platform", "GEONEMO_NEMO_PLATFORM_IMAGE"),
    ):
        assert values[variable] == f"{registry}/{name}:{environment['CI_COMMIT_SHA']}"
    assert values["GEONEMO_SERVICES_GIT_SHA"] == environment["CI_COMMIT_SHA"]
    assert values["GEONEMO_VESSEL_DETECTION_S1_ENABLED"] == str(int("sentinel-1" in sensors))
    assert values["GEONEMO_VESSEL_S1_WORKER_IMAGE"] == s1_image
    assert values["GEONEMO_VESSEL_S2_WORKER_IMAGE"] == (s2_image if "sentinel-2" in sensors else "")
    commands = [json.loads(line) for line in command_log.read_text().splitlines()]
    if live_rollout:
        assert not any("migrate" in cmd for cmd in commands)
        assert not any("stop" in cmd and "services-api" in cmd for cmd in commands)
        rollout = "deploy/production/live_services_rollout.py"
        transitions = [cmd for cmd in commands if rollout in cmd]
        assert any("--execution-config" in cmd for cmd in transitions)
        assert any("--accept" in cmd for cmd in transitions) == s1_canary_passes
        assert any("--rollback" in cmd for cmd in transitions) == (not s1_canary_passes)
        assert any("--install-reconciler" in cmd for cmd in transitions) == s1_canary_passes
        migration_index = None
    else:
        migration_index = next(i for i, cmd in enumerate(commands) if "migrate" in cmd)
        runtime_index = next(
            i for i, cmd in enumerate(commands) if "up" in cmd and "services-api" in cmd
        )
        assert migration_index < runtime_index
        layer_runs = [i for i, cmd in enumerate(commands) if "migrate-layers" in cmd]
        if collection_layers == "1":
            assert len(layer_runs) == 1 and migration_index < layer_runs[0] < runtime_index
        else:
            assert layer_runs == []
    recreated = [cmd for cmd in commands if "--force-recreate" in cmd and "phoenix" in cmd]
    assert len(recreated) == int(not phoenix_alias)
    if recreated:
        assert "--no-deps" in recreated[0] and recreated[0][-1] == "phoenix"
    telemetry_checks = [
        (i, cmd)
        for i, cmd in enumerate(commands)
        if "/app/scripts/check-runtime-telemetry.py" in cmd
    ]
    if live_rollout:
        assert not telemetry_checks
    else:
        assert len(telemetry_checks) == 1 and telemetry_checks[0][0] < migration_index
        assert "geonemo-services-production-agent-runtime" in telemetry_checks[0][1]
        command = telemetry_checks[0][1]
        assert command[command.index("--project") + 1] == phoenix_project
    assert values["GEONEMO_AGENT_PHOENIX_PROJECT"] == phoenix_project
    assert not any(cmd[-2:] == ["up", "-d"] for cmd in commands[:migration_index])
    check_commands = [cmd for cmd in commands if "issue-deployment-check" in cmd]
    assert len(check_commands) == int(not live_rollout)
    if check_commands:
        assert "--publication" in check_commands[0]
    assert not any("DEPLOYMENT_API_TOKEN" in key or "DEPLOYMENT_MCP_TOKEN" in key for key in values)
    assert "fresh-api-check-token" not in result.stdout + result.stderr
    assert "fresh-mcp-check-token" not in result.stdout + result.stderr
    preflights = [cmd for cmd in commands if "/app/scripts/preflight-vessel-products.py" in cmd]
    assert len(preflights) == int(bool(sensors) and not live_rollout)
    if preflights:
        for sensor in sensors:
            assert f"--s{sensor[-1]}-record-id" in preflights[0]
    canaries = [cmd for cmd in commands if "/app/scripts/canary-production-mcp.py" in cmd]
    assert len(canaries) == (len(sensors) if gpus_enabled else 0)
    preparations = [cmd for cmd in commands if "--timeout-seconds" in cmd]
    assert len(preparations) == int(bool(sensors) and gpus_enabled)
    if canaries:
        assert commands.index(preparations[0]) < commands.index(canaries[0])
        assert preparations[0].count("--sensor") == len(sensors)
    for cmd in canaries:
        assert cmd[cmd.index("--deployment-job-id") + 1] == "1451"
        assert "GEONEMO_MCP_TOKEN=fresh-mcp-check-token" in cmd
        if "--sensor" in cmd:
            assert "sentinel-1" in cmd and "--all-results" in cmd
        else:
            assert "sentinel-2" in sensors
    if len(sensors) == 2 and gpus_enabled:
        starts = [float((tmp_path / f"{sensor}-started").read_text()) for sensor in sensors]
        finishes = [float((tmp_path / f"{sensor}-finished").read_text()) for sensor in sensors]
        assert max(starts) < min(finishes), "both canaries must start before either finishes"
    for sensor in sensors:
        assert (tmp_path / f"{sensor}-finished").exists() == gpus_enabled
    assert all("s1-production-images" not in " ".join(cmd) for cmd in commands)
    rollout_commands = [cmd for cmd in commands if cmd[0] == "compose" and "--wait" not in cmd]
    assert all("s1-previous-production" not in " ".join(cmd) for cmd in rollout_commands)
    rolled_back = (
        not live_rollout
        and not s1_canary_passes
        and rollback_mode == "compatible"
        and len(sensors) == 2
    )
    assert rollback_environment.exists() == rolled_back, result.stderr
    if rolled_back:
        prior = json.loads(rollback_environment.read_text())
        assert prior["GEONEMO_VESSEL_DETECTION_S1_ENABLED"] == "0"
        assert prior["GEONEMO_VESSEL_S1_WORKER_IMAGE"] == ""
        assert prior["GEONEMO_SERVICES_GIT_SHA"] == "8" * 40
        assert prior["GEONEMO_VESSEL_S2_WORKER_IMAGE"].endswith("@sha256:" + "9" * 64)
        assert "prior production image digests restored" in result.stderr
    elif not s1_canary_passes:
        assert "prior production image digests restored" not in result.stderr
    if rollback_mode == "override":
        assert all("capture-rollback" not in cmd for cmd in commands)
    assert not (tmp_path / "geonemo-s1-previous-production.env").exists()
    assert not (tmp_path / "geonemo-s1-previous-production-images.json").exists()


@pytest.mark.parametrize("s1_canary_passes", [True, False])
@pytest.mark.parametrize("rollback_mode", ["compatible", "incompatible", "unavailable", "override"])
def test_main_deploy_keeps_s1_enabled_without_historical_promotion_evidence(
    tmp_path: Path, s1_canary_passes: bool, rollback_mode: str
) -> None:
    _exercise_main_deploy(tmp_path, s1_canary_passes, rollback_mode)


def test_deployment_accepts_operator_disabled_gpus_without_submitting_canaries(tmp_path):
    _exercise_main_deploy(tmp_path, True, "unavailable", live_rollout=True, gpus_enabled=False)
    for name in ("production-mcp-canary.json", "production-mcp-s1-canary.json"):
        receipt = json.loads((tmp_path / "artifacts/deployment" / name).read_text())
        assert receipt == {
            "status": "skipped",
            "reason": "GPU admission disabled by operator",
            "sensor": "sentinel-1" if "s1-" in name else "sentinel-2",
        }


@pytest.mark.parametrize("canary_passes", [True, False])
def test_live_upgrade_checks_readiness_and_accepts_or_restores_routes(tmp_path, canary_passes):
    _exercise_main_deploy(tmp_path, canary_passes, "unavailable", live_rollout=True)


def test_live_upgrade_restores_routes_when_readiness_never_succeeds(tmp_path):
    _exercise_main_deploy(tmp_path, True, "unavailable", live_rollout=True, readiness_fails=True)


@pytest.mark.parametrize("sensors", [("sentinel-1",), ("sentinel-2",), ()])
def test_deploy_canaries_accept_single_or_disabled_sensors(tmp_path: Path, sensors) -> None:
    _exercise_main_deploy(tmp_path, True, "unavailable", sensors=sensors)


@pytest.mark.parametrize("failing_sensor", ["sentinel-1", "sentinel-2"])
@pytest.mark.parametrize("failure", ["status", "process", "malformed", "sensor"])
@pytest.mark.parametrize("rollback_mode", ["compatible", "incompatible"])
def test_deploy_waits_for_both_canaries_before_failure_and_rollback(
    tmp_path: Path, failing_sensor: str, failure: str, rollback_mode: str
) -> None:
    _exercise_main_deploy(
        tmp_path, False, rollback_mode, failing_sensor=failing_sensor, failure=failure
    )


def test_runtime_images_are_overridable_by_commit_addressed_deployment_refs() -> None:
    compose = _stack_text()
    assert "${GEONEMO_SERVICES_IMAGE:-geonemo-services:local}" in compose
    if not missing("reference/application"):
        assert "${GEONEMO_CONSOLE_IMAGE:-geonemo-services-console:local}" in compose
    assert "${GEONEMO_POSTGRES_IMAGE:-geonemo-services/postgres:" in compose
    assert "GEONEMO_LITELLM_IMAGE" not in compose


@pytest.mark.parametrize(
    ("codes", "ready"),
    [(["000", "500", "401"], True), (["502", "200"], True), (["500", "503", "500"], False)],
)
def test_forwarded_readiness_waits_through_every_server_error(tmp_path, codes, ready) -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")
    start = script.index("wait_for_forwarded() {")
    function = script[start : script.index("\n}\n", start) + 3]
    answers = tmp_path / "answers"
    answers.write_text("\n".join(codes) + "\n")
    curl = tmp_path / "curl"
    curl.write_text('#!/bin/sh\nhead -n 1 "$ANSWERS"; sed -i 1d "$ANSWERS"\n')
    curl.chmod(0o755)
    result = subprocess.run(
        [
            "sh",
            "-c",
            'fail() { echo "$1" >&2; exit 1; }\nsleep() { :; }\n'
            + function
            + "\nwait_for_forwarded monitoring-api http://api/v1/agent-monitoring "
            + str(len(codes)),
        ],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ANSWERS": str(answers)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is ready, result.stderr


def test_production_deployment_publishes_and_checks_the_mcp_surface() -> None:
    script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

    assert "compose pull services-api services-mcp console" in script
    assert "services-api agent-service-api monitoring-api services-mcp gkb-worker" in script
    # The agent service's and monitoring's processes answer through services-api (#94).
    for check in (
        "wait_for_forwarded agent-service-api ${API_CHECK_ENDPOINT}/v1/agents",
        "wait_for_forwarded monitoring-api ${API_CHECK_ENDPOINT}/v1/agent-monitoring",
    ):
        assert script.index("wait_for_http services-api") < script.index(check)
    assert "append_env GEONEMO_MCP_BIND_ADDRESS 127.0.0.1" in script
    assert "append_env GEONEMO_MCP_PORT 8200" in script
    assert 'append_env GEONEMO_PUBLIC_MCP_ENDPOINT "$GEONEMO_PUBLIC_MCP_ENDPOINT"' in script
    assert "wait_for_http services-mcp ${MCP_CHECK_ENDPOINT}/readyz" in script
    assert "wait_for_http services-mcp-public ${MCP_CHECK_ENDPOINT}/readyz" in script
    assert "curl -fsS ${MCP_CHECK_ENDPOINT}/catalogz" in script
    assert '--arg mcp "$GEONEMO_PUBLIC_MCP_ENDPOINT"' in script
    assert ".endpoints.mcp == $mcp" in script
    assert "/api/services/v1/console/mcp/catalog" in script
    assert '"gkb", "catalog", "telemetry", "agents", "tools"' in script


@needs_production_parts
def test_production_https_rejects_an_unregistered_origin_before_docker(tmp_path):
    fake_bin = _executable_test_root(tmp_path) / "bin"
    fake_bin.mkdir()
    environment = _valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}")
    environment["GEONEMO_PUBLIC_CONSOLE_ENDPOINT"] = "https://different.example.test"
    result = subprocess.run(
        ["sh", str(DEPLOY_SCRIPT), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "public origins and callback must match" in result.stderr


@needs_production_parts
def test_production_accepts_entra_client_secret_tildes(tmp_path):
    fake_bin = _executable_test_root(tmp_path) / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text("#!/bin/sh\necho oidc-preflight-reached >&2\nexit 23\n")
    docker.chmod(0o755)
    git = fake_bin / "git"
    git.write_text('#!/bin/sh\nprintf "%s\\trefs/heads/main\\n" "$CI_COMMIT_SHA"\n')
    git.chmod(0o755)
    environment = _valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}")
    environment["GEONEMO_OIDC_CLIENT_SECRET"] = "entra-client~secret"
    result = subprocess.run(
        ["sh", str(_deployment_script(tmp_path)), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "oidc-preflight-reached" in result.stderr
    assert "unsafe for a Compose environment" not in result.stderr


@pytest.mark.parametrize("phoenix_alias", [True, False])
@pytest.mark.parametrize("phoenix_project", ["default", "host-project"])
def test_deployment_repairs_missing_phoenix_alias_before_runtime_probe(
    tmp_path, phoenix_alias, phoenix_project
):
    _exercise_main_deploy(
        tmp_path,
        True,
        "unavailable",
        sensors=(),
        phoenix_alias=phoenix_alias,
        phoenix_project=phoenix_project,
    )


@pytest.mark.parametrize("manifest_case", ["valid", "missing", "mutable", "duplicate", "overrides"])
def test_clay_deployment_resolves_or_rejects_pipeline_images(tmp_path, manifest_case):
    # Execute the actual preflight through Clay configuration, before any Docker
    # operations. A missing/malformed publication must never start production.
    prefix = DEPLOY_SCRIPT.read_text().split("for vessel_boolean in", 1)[0]
    script = tmp_path / "preflight.sh"
    script.write_text(
        prefix + '\nprintf "%s\\n" "$GEONEMO_CLAY_IMAGE" "$GEONEMO_CLAY_GATEWAY_IMAGE"\n'
    )
    worker = "registry.example/clay@sha256:" + "a" * 64
    gateway = "registry.example/clay-gateway@sha256:" + "b" * 64
    lines = [f"clay\t{worker}", f"clay-gateway\t{gateway}"]
    if manifest_case == "missing":
        lines.pop()
    if manifest_case == "mutable":
        lines[0] = "clay\tregistry.example/clay:main"
    if manifest_case == "duplicate":
        lines.append(lines[0])
    if manifest_case != "overrides":
        manifest = tmp_path / "artifacts/ci-images/releases.tsv"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("\n".join(lines) + "\n")
    env = {**_authorization_environment(), "PATH": os.environ["PATH"]}
    env.update({key: "safe-" + key.lower() for key in PRODUCTION_SECRET_VARIABLES})
    env.update(
        GEONEMO_CLAY_ENABLED="1",
        GEONEMO_CLAY_ACTIVATION="1",
        GEONEMO_CLAY_GATEWAY_API_KEY="private-fixture-key",
        GEONEMO_CLAY_GPU_UUID="GPU-00000000-0000-0000-0000-000000000009",
        GEONEMO_CLAY_CHECKPOINT="/durable/clay.ckpt",
        GEONEMO_CLAY_CANARY_COLLECTION="clay-production-canary",
        GEONEMO_CLAY_CANARY_RECORD_ID="approved-scene",
        GEONEMO_CLAY_CANARY_SEARCH_CORPUS="qualified-index-corpus",
    )
    if manifest_case == "overrides":
        env.update(GEONEMO_CLAY_IMAGE=worker, GEONEMO_CLAY_GATEWAY_IMAGE=gateway)
    result = subprocess.run(
        ["sh", str(script), str(tmp_path / "private.env")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if manifest_case in {"valid", "overrides"}:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [worker, gateway]
    else:
        assert result.returncode != 0
        assert not result.stdout
    assert not (tmp_path / "private.env").exists()


@pytest.mark.parametrize("path", ["", "/var/lib/geonemo/state/retrieval/production.json"])
def test_retrieval_config_survives_generated_production_environment(tmp_path, path):
    _exercise_main_deploy(
        tmp_path, True, "unavailable", sensors=(), live_rollout=True, retrieval_config=path
    )


@pytest.mark.parametrize("live_rollout", [False, True])
def test_image_preparation_failure_prevents_canaries_and_acceptance(tmp_path, live_rollout):
    _exercise_main_deploy(
        tmp_path, True, "unavailable", live_rollout=live_rollout, preparation_fails=True
    )


@pytest.mark.parametrize("live_rollout", [False, True])
@pytest.mark.parametrize("enabled", [None, "0", "1"])
def test_collection_layer_setting_reaches_production_and_migrates_first_installs(
    tmp_path, live_rollout, enabled
):
    _exercise_main_deploy(
        tmp_path,
        True,
        "unavailable",
        sensors=(),
        live_rollout=live_rollout,
        collection_layers=enabled,
    )


@needs_production_parts
def test_collection_layer_setting_rejects_other_values_before_docker(tmp_path):
    fake_bin = _executable_test_root(tmp_path) / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "docker-invoked"
    docker = fake_bin / "docker"
    docker.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\n", encoding="utf-8")
    docker.chmod(0o755)
    environment = _valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}")
    environment["GEONEMO_COLLECTION_LAYERS_ENABLED"] = "true"
    result = subprocess.run(
        ["sh", str(_deployment_script(tmp_path)), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "GEONEMO_COLLECTION_LAYERS_ENABLED must be 0 or 1" in result.stderr
    assert not marker.exists()


@needs_production_parts
@pytest.mark.parametrize(
    ("variable", "value", "message"),
    [
        ("GEONEMO_RELEASE_REGISTRY", None, "GEONEMO_RELEASE_REGISTRY CI/CD variable"),
        ("GEONEMO_RELEASE_REGISTRY", "registry.example.test/other", "GEONEMO_RELEASE_REGISTRY"),
        ("GEONEMO_LEGACY_AGENT_IMAGE_PREFIX", None, "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX"),
    ],
)
def test_release_variables_are_checked_before_docker(tmp_path, variable, value, message):
    # The reconciler install after the cutover reads the release registry, so a missing or
    # wrong value must stop the deploy before it touches Docker.
    fake_bin = _executable_test_root(tmp_path) / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "docker-invoked"
    docker = fake_bin / "docker"
    docker.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\n", encoding="utf-8")
    docker.chmod(0o755)
    environment = _valid_deploy_environment(f"{fake_bin}:{os.environ['PATH']}")
    if value is None:
        environment.pop(variable, None)
    else:
        environment[variable] = value
    result = subprocess.run(
        ["sh", str(_deployment_script(tmp_path)), str(tmp_path / "production.env")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert message in result.stderr
    assert not marker.exists()


def test_the_deploy_script_assigns_every_internal_variable_it_expands() -> None:
    # set -u stops the script at an unassigned variable, and branches the offline deploy
    # test does not take, such as Clay's overlay, would not show it. GEONEMO_* and
    # CI_* names come from the protected CI environment; every other upper-case name is the
    # script's own, so it must be assigned in the script.
    code = "\n".join(
        line for line in DEPLOY_SCRIPT.read_text().splitlines() if not line.lstrip().startswith("#")
    )
    code = re.sub(r"'[^'\n]*'", "''", code)  # nothing expands in single quotes
    expanded = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]*)", code))
    defaulted = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*):?[-?=+]", code))
    assigned = set(re.findall(r"(?:^|[\s;(|&])(?:export\s+)?([A-Z][A-Z0-9_]*)=", code, re.M))
    assigned |= set(re.findall(r"\bfor\s+([A-Z][A-Z0-9_]*)\s+in\b", code))
    internal = {
        name for name in expanded if not name.startswith(("GEONEMO_", "CI_")) and name != "HOME"
    }
    unassigned = internal - defaulted - assigned
    assert not unassigned, sorted(unassigned)
    # The overlay ships with the Clay pack; the standalone toolkit check runs without packs/.
    if (ROOT / "packs/clay").is_dir():
        assert (ROOT / "packs/clay/compose/production.yml").is_file()
