# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from pathlib import Path

import yaml

import compose_stack
from deploy_parts import listed, needs, present, require

ROOT = Path(__file__).resolve().parents[2]


def _compose() -> dict[str, object]:
    # deploy/compose.yml with the overlays of every part production lists.
    return compose_stack.stack()


def _stack_text() -> str:
    # The stack's files and the server template they extend.
    files = ["deploy/templates.yml", *compose_stack.compose_files.stack("production")]
    return "\n".join((ROOT / file).read_text(encoding="utf-8") for file in files)


def test_only_production_selects_the_packaged_gkb_scope() -> None:
    production = yaml.load(
        (ROOT / "deploy/production/compose.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    path = production["services"]["services-mcp"]["environment"]["GEONEMO_MCP_SCOPE_FILE"]
    # The image copies production's scope to the path production names (L22).
    assert path == "/app/configs/mcp-production-scope.json"
    dockerfile = (ROOT / "deploy/images/server.Dockerfile").read_text(encoding="utf-8")
    assert f"COPY deploy/production/mcp-scope.json .{path.removeprefix('/app')}\n" in dockerfile
    assert (ROOT / "deploy/production/mcp-scope.json").is_file()
    assert "GEONEMO_MCP_SCOPE_FILE" not in _compose()["services"]["services-mcp"]["environment"]


def test_production_ingress_uses_one_bounded_tmpfs_and_persistent_host_config() -> None:
    production = yaml.load(
        (ROOT / "deploy/production/compose.yml").read_text(), Loader=yaml.BaseLoader
    )
    ingress = production["services"]["web-ingress"]
    assert ingress["tmpfs"] == ["/tmp:rw,noexec,nosuid,size=16m"]
    config = next(v for v in ingress["volumes"] if v["target"] == "/run/nginx.conf.template")
    assert config["type"] == "bind"
    assert "GEONEMO_INGRESS_CONFIG_FILE" in config["source"]
    assert config["read_only"] == "true"
    assert config["bind"]["create_host_path"] == "false"
    assert "GEONEMO_TLS_UID" in ingress["user"]
    assert ingress["cap_drop"] == ["ALL"]


def test_mcp_delegation_and_audiences_match_api_without_backend_credentials() -> None:
    services = _compose()["services"]
    bridge = services["services-mcp"]["environment"]
    api = services["services-api"]["environment"]
    for name in (
        "GEONEMO_MCP_DELEGATION_KEY",
        "GEONEMO_PUBLIC_SERVICES_ENDPOINT",
        "GEONEMO_PUBLIC_MCP_ENDPOINT",
    ):
        assert bridge[name] == api[name]
    assert not any("POSTGRES" in name or "OIDC_CLIENT_SECRET" in name for name in bridge)


def test_production_deploy_checks_mcp_readiness_without_fixed_inventory_counts() -> None:
    script = (ROOT / "deploy/production/deploy-production.sh").read_text(encoding="utf-8")
    assert "/catalogz" in script
    assert "'.status == \"ready\"'" in script
    assert ".catalog.tool_count ==" not in script
    assert ".catalog.skill_count ==" not in script


def test_compose_declares_the_complete_service_plane() -> None:
    services = _compose()["services"]
    assert {
        "services-api",
        "postgres",
        "retrieval-worker",
        "gkb-worker",
        "gkb-maintenance",
        "health-monitor",
        "nemo-platform",
        "database-admin",
        "gkb-backup",
    } | present(
        {
            "reference/application": {"phoenix", "telemetry-retention"},
            "reference/orchestration": {"agent-controller"},
        }
    ) <= set(services)
    assert services["gkb-backup"]["profiles"] == ["gkb-backup"]
    assert services["database-admin"]["profiles"] == ["administration"]
    assert services["database-admin"]["restart"] == "no"
    assert services["gkb-backup"]["restart"] == "no"


@needs("reference/application")
def test_console_receives_only_the_deployed_service_revision() -> None:
    expected = "${GEONEMO_SERVICES_GIT_SHA:-unknown}"
    assert _compose()["services"]["console"]["environment"]["GEONEMO_SERVICES_GIT_SHA"] == expected


@needs("reference/application/console")
def test_standalone_console_receives_only_the_deployed_service_revision() -> None:
    expected = "${GEONEMO_SERVICES_GIT_SHA:-unknown}"
    standalone = yaml.safe_load(
        (ROOT / "reference" / "application" / "console" / "compose.yml").read_text(
            encoding="utf-8"
        )
    )
    assert standalone["services"]["console"]["environment"]["GEONEMO_SERVICES_GIT_SHA"] == expected


@needs("reference/application")
def test_phoenix_image_is_explicitly_versioned() -> None:
    assert re.fullmatch(
        r"arizephoenix/phoenix:version-\d+\.\d+\.\d+",
        _compose()["services"]["phoenix"]["image"],
    )


def test_backing_images_are_explicitly_versioned() -> None:
    services = _compose()["services"]
    assert services["postgres"]["image"].endswith("16-postgis-3.4}")
    postgres_dockerfile = (
        ROOT / "deploy" / "images" / "postgres" / "Dockerfile"
    ).read_text()
    assert (
        "imresamu/postgis:16-3.4@sha256:6da75969915039b7356058b4310d43fde88c275ada982c2dfee29da68445ff4d"
        in postgres_dockerfile
    )
    assert "postgresql-16=16.15-1.pgdg12+2" in postgres_dockerfile
    assert "postgresql-client-16=16.15-1.pgdg12+2" in postgres_dockerfile
    assert "postgresql-16-pgvector" not in postgres_dockerfile
    default_base = re.search(
        r"^ARG GEONEMO_POSTGRES_BASE_IMAGE=(.+)$", postgres_dockerfile, re.M
    ).group(1)
    image_builder = (ROOT / "ci/server/build-smoke-images.sh").read_text()
    assert f"resolve_base {default_base}\npostgres_base=$resolved_base" in image_builder
    assert '--build-arg "GEONEMO_POSTGRES_BASE_IMAGE=$postgres_base"' in image_builder


def test_postgres_uses_separate_least_privilege_service_domains() -> None:
    postgres = _compose()["services"]["postgres"]
    environment = postgres["environment"]
    assert environment["POSTGRES_USER"] == "${GEONEMO_POSTGRES_ADMIN_USER:-geonemo_admin}"
    assert environment["POSTGRES_DB"] == "postgres"
    for domain in ("GKB", "CATALOG", "TELEMETRY"):
        assert f"GEONEMO_{domain}_POSTGRES_OWNER" in environment
        assert f"GEONEMO_{domain}_POSTGRES_MIGRATOR_USER" in environment
        assert f"GEONEMO_{domain}_POSTGRES_MIGRATOR_PASSWORD" in environment
        assert f"GEONEMO_{domain}_POSTGRES_RUNTIME_USER" in environment
        assert f"GEONEMO_{domain}_POSTGRES_RUNTIME_PASSWORD" in environment
        assert f"GEONEMO_{domain}_POSTGRES_DB" in environment
    assert not any("LITELLM" in name for name in environment)

    shared_environment = compose_stack.shared_environment()
    for domain in ("GKB", "CATALOG", "TELEMETRY"):
        database_url = shared_environment[f"GEONEMO_{domain}_DATABASE_URL"]
        default_name = f"geonemo_{domain.lower()}"
        assert (
            f"${{GEONEMO_{domain}_POSTGRES_RUNTIME_USER:-{default_name}_runtime}}" in database_url
        )
        assert f"${{GEONEMO_{domain}_POSTGRES_DB:-{default_name}}}" in database_url

    admin_environment = _compose()["services"]["database-admin"]["environment"]
    for domain in ("GKB", "CATALOG", "TELEMETRY"):
        assert f"GEONEMO_{domain}_MIGRATION_DATABASE_URL" in admin_environment
        assert f"GEONEMO_{domain}_MIGRATION_DATABASE_URL" not in shared_environment

    init_script = (
        ROOT / "deploy" / "images" / "postgres" / "initdb" / "01-service-databases.sh"
    ).read_text(encoding="utf-8")
    assert "NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION" in init_script
    assert "REVOKE ALL ON DATABASE" in init_script
    assert "NOLOGIN NOSUPERUSER" in init_script
    assert "REVOKE CREATE ON SCHEMA" in init_script
    assert "ALTER DEFAULT PRIVILEGES" in init_script
    assert "CREATE EXTENSION IF NOT EXISTS postgis" in init_script
    assert "CREATE EXTENSION IF NOT EXISTS vector" not in init_script
    assert "DROP EXTENSION" not in init_script
    assert "provision-litellm" not in init_script
    assert "DROP DATABASE" not in init_script


def test_provider_credentials_are_never_shared_compose_environment() -> None:
    assert "GEONEMO_AGENT_INFERENCE_API_KEY" not in _stack_text()
    assert "LITELLM" not in _stack_text()


@needs("reference/orchestration/agent-service")
def test_agent_launches_read_provider_credentials_from_their_connection_secret() -> None:
    source = (ROOT / "reference/orchestration/agent-service/platform.py").read_text()
    assert "inference_service" in source
    assert "secret_ref" in source


def test_gateway_registry_has_distinct_destinations_and_no_credentials() -> None:
    gateways = yaml.safe_load(
        (ROOT / "deploy/configs/inference-gateways.yaml").read_text()
    )["gateways"]
    assert {g["base_url"] for g in gateways} == {
        "https://integrate.api.nvidia.com/v1",
        "http://local-gateway:4000/local-embeddings/v1",
        "http://local-gateway:4000/clay",
    }
    assert all(g["protocol"] in {"openai-compatible", "triton-v2"} for g in gateways)
    clay = next(g for g in gateways if g["id"] == "local-clay")
    assert clay["protocol"] == "triton-v2"
    assert clay["authentication"] == "bearer"
    assert clay["models_path"] is None
    assert clay["capabilities"]["chat"] is False
    assert all("api_key" not in g for g in gateways)
    assert "litellm" not in _compose()["services"]


def test_clay_poc_gateway_retains_shared_routes():
    base = yaml.safe_load((ROOT / "deploy/configs/gateway-poc.yaml").read_text())
    clay = yaml.safe_load((ROOT / "deploy/configs/clay-gateway-poc.yaml").read_text())
    assert clay["routes"][:-1] == base["routes"]
    route = clay["routes"][-1]
    assert route["matches"] == [
        {"path": {"exact": "/clay/v2/models/clay_s2/infer"}, "method": "POST"}
    ]
    assert route["policies"]["apiKey"] == {
        "mode": "strict",
        "keys": [{"key": "$GEONEMO_CLAY_GATEWAY_API_KEY"}],
    }
    assert route["backends"] == [{"host": "clay:8000"}]


@needs("packs/clay")
def test_clay_poc_overlay_keeps_the_worker_private() -> None:
    overlay = yaml.safe_load((ROOT / "packs/clay/compose/poc.yml").read_text())
    assert "clay-gateway" not in overlay["services"]
    assert not overlay["services"]["clay"].get("ports")


def test_only_client_interfaces_can_bind_beyond_loopback() -> None:
    services = _compose()["services"]
    api_ports = services["services-api"]["ports"]
    assert any("GEONEMO_SERVICES_PORT" in port and port.endswith(":8000") for port in api_ports)

    for service_name in ("postgres",):
        for port in services[service_name].get("ports", []):
            assert port.startswith("127.0.0.1:"), (service_name, port)

    shared_environment = compose_stack.shared_environment()
    for variable in (
        "GEONEMO_PUBLIC_PHOENIX_ENDPOINT",
        "GEONEMO_PUBLIC_OTLP_ENDPOINT",
    ):
        assert variable in shared_environment

    assert "ports" not in services["health-monitor"]
    assert "expose" not in services["health-monitor"]
    assert services["health-monitor"]["command"] == [
        "geonemo-services",
        "health-monitor",
        "--poll-seconds",
        "${GEONEMO_STATUS_POLL_INTERVAL_SECONDS:-60}",
    ]


@needs("reference/application")
def test_trace_store_binds_loopback_and_retention_publishes_no_port() -> None:
    services = _compose()["services"]
    assert services["phoenix"]["ports"] == [
        "${GEONEMO_PHOENIX_BIND_ADDRESS:-127.0.0.1}:${GEONEMO_PHOENIX_HTTP_PORT:-6006}:6006",
        "${GEONEMO_OTLP_BIND_ADDRESS:-127.0.0.1}:${GEONEMO_PHOENIX_GRPC_PORT:-4317}:4317",
    ]
    retention = services["telemetry-retention"]
    assert "ports" not in retention
    assert "expose" not in retention
    assert retention["command"] == ["geonemo-services", "telemetry-retention"]
    assert retention["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    assert retention["volumes"] == services["gkb-worker"]["volumes"]


def test_trusted_network_interfaces_default_to_loopback() -> None:
    services = _compose()["services"]
    assert services["services-api"]["ports"] == [
        "${GEONEMO_SERVICES_BIND_ADDRESS:-127.0.0.1}:${GEONEMO_SERVICES_PORT:-8100}:8000"
    ]
    assert services["services-mcp"]["ports"] == [
        "${GEONEMO_MCP_BIND_ADDRESS:-127.0.0.1}:${GEONEMO_MCP_PORT:-8200}:8200"
    ]
    environment = (ROOT / "deploy/toolkit.env.example").read_text(encoding="utf-8")
    assert "GEONEMO_SERVICES_BIND_ADDRESS=127.0.0.1" in environment
    assert "GEONEMO_MCP_BIND_ADDRESS=127.0.0.1" in environment
    assert 'GEONEMO_CORS_ORIGINS=["http://localhost:3000","http://localhost:3001"]' in environment


def test_shared_compose_secrets_fail_closed_and_disposable_values_are_isolated() -> None:
    compose_text = _stack_text()
    example = (ROOT / "deploy/toolkit.env.example").read_text(encoding="utf-8")
    disposable = (ROOT / "deploy" / "disposable" / "disposable.env").read_text(
        encoding="utf-8"
    )
    required = (
        "GEONEMO_POSTGRES_ADMIN_PASSWORD",
        "GEONEMO_GKB_POSTGRES_MIGRATOR_PASSWORD",
        "GEONEMO_GKB_POSTGRES_RUNTIME_PASSWORD",
        "GEONEMO_CATALOG_POSTGRES_MIGRATOR_PASSWORD",
        "GEONEMO_CATALOG_POSTGRES_RUNTIME_PASSWORD",
        "GEONEMO_TELEMETRY_POSTGRES_MIGRATOR_PASSWORD",
        "GEONEMO_TELEMETRY_POSTGRES_RUNTIME_PASSWORD",
        "GEONEMO_MCP_DELEGATION_KEY",
    )
    for variable in required:
        assert f"${{{variable}:?" in compose_text
        assert f"{variable}=\n" in example
        assert f"{variable}=" in disposable
    assert "replace-with-a-" not in compose_text
    assert "127.0.0.1" in disposable


def test_external_backup_configuration_fails_at_profile_runtime_not_compose_parse() -> None:
    services = _compose()["services"]
    compose_text = _stack_text()
    for variable in ("GEONEMO_GKB_S3_ACCESS_KEY", "GEONEMO_GKB_S3_SECRET_KEY"):
        assert f"${{{variable}:-}}" in compose_text
        assert f"${{{variable}:?" not in compose_text

    entrypoint = "\n".join(services["gkb-backup"]["entrypoint"])
    for variable_name in (
        "GEONEMO_GKB_S3_ACCESS_KEY",
        "GEONEMO_GKB_S3_SECRET_KEY",
        "GEONEMO_GKB_S3_ENDPOINT",
        "GEONEMO_GKB_S3_BUCKET",
    ):
        assert f'test -n "$${variable_name}"' in entrypoint
    assert 'exec "$$@"' in entrypoint
    assert services["gkb-backup"]["depends_on"] == {"postgres": {"condition": "service_healthy"}}


def test_optional_media_mount_is_explicit_and_read_only() -> None:
    # deploy/media.yml and the parts' mirrors of it.
    files = compose_stack.compose_files.stack("production", ["deploy/media.yml"])
    override = {"services": {}}
    for file in files[files.index("deploy/media.yml") :]:
        override["services"].update(compose_stack.load(ROOT / file)["services"])
    consumers = {"services-api"} | present(
        {"packs/maritime": {"vessel-controller"}, "reference/orchestration": {"agent-controller"}}
    )
    for consumer in consumers:
        assert override["services"][consumer]["volumes"] == [
            "${GEONEMO_MEDIA_STORAGE_SOURCE:?set an approved absolute media source}:/storage:ro"
        ]
    environment = _compose()["services"]["services-api"]["environment"]
    assert "GEONEMO_MEDIA_ROOTS" in environment
    assert "GEONEMO_MEDIA_PRODUCT_ROOTS" in environment
    assert "GEONEMO_MEDIA_PREVIEW_PRODUCT_ROOTS" in environment


def test_api_liveness_uses_the_stable_v1_contract() -> None:
    api = _compose()["services"]["services-api"]
    healthcheck = " ".join(str(part) for part in api["healthcheck"]["test"])
    assert "/v1/health/live" in healthcheck
    assert "/api/health/live" not in healthcheck


def test_runtime_image_is_cpu_first_and_non_root() -> None:
    dockerfile = (ROOT / "deploy/images/server.Dockerfile").read_text(encoding="utf-8")
    lowered = dockerfile.lower()
    assert "python:3.12.12-slim-bookworm" in lowered
    assert "from nvidia/" not in lowered
    assert "nvidia/cuda" not in lowered
    assert "nvidia_visible_devices" not in lowered
    assert "user geonemo" in lowered
    assert "ghcr.io/astral-sh/uv:0.12.5" in lowered
    assert "uv sync --frozen --no-dev --no-editable" in lowered
    assert "uv.lock" in lowered


def test_runtime_consumes_the_exact_tested_monorepo_skills_catalog() -> None:
    dockerfile = (ROOT / "deploy/images/server.Dockerfile").read_text(encoding="utf-8")
    compose = _compose()
    script = (ROOT / "ci/server/build-smoke-images.sh").read_text()
    assert "COPY core/mcp/src/geonemo/mcp/_skills ./skills" in dockerfile
    assert "GEONEMO_MCP_SKILLS_ROOT=/app/skills" in dockerfile
    assert "GEONEMO_SKILLS_CATALOG_IMAGE" not in dockerfile
    build_arguments = compose["services"]["services-api"]["build"]["args"]
    assert "GEONEMO_SKILLS_CATALOG_IMAGE" not in build_arguments
    assert "--install-tested-catalog core/mcp/src/geonemo/mcp/_skills" in script
    assert script.index("--install-tested-catalog") < script.index("ci_image_build services")
    assert "--input core " in script
    assert not (ROOT / "core" / "mcp_server" / "skills").exists()


# /app/extensions in the server image before the manifest was split by part (P68), file name
# -> SHA-256. The image assembles the same folder from the toolkit's and the parts' manifests.
    # Adding the SPDX header changed the README's digest.
IMAGE_EXTENSIONS = {
    "README.md": "8596efc288f8efe3f2025fc832a47f460a80b625633fe4be8e72ee68cbe1d81d",
    "manifest.yaml": "d06edf485f3b19538d5cbff2424cdf17bb3ec8f1a722047ee3626e069792bade",
    "gkb.review-v1.schema.json": (
        "68507278d15430a6300c0af6041f8fa19165528dece1879f961b925f798dda54"
    ),
    "geonemo.ship-detection-v4.schema.json": (
        "e8b233e1c2fe773c8ba57f1b98ba9dd19cdcb3dac74c0705b8f6bc98711f175c"
    ),
    "geonemo.ship-observation-v4.schema.json": (
        "d435c2f802ce79072a37f17090162c9527447f54dfc341b9d7cbd6cc033d07eb"
    ),
}


def test_extension_registry_is_baked_into_the_runtime_image(tmp_path: Path) -> None:
    import hashlib
    import shutil

    from geonemo.core.parts import load_parts
    from geonemo.knowledge.gkb.extensions import ExtensionSchemaRegistry, assemble_parts

    dockerfile = (ROOT / "deploy/images/server.Dockerfile").read_text(encoding="utf-8")
    assert "GEONEMO_EXTENSION_REGISTRY_ROOT=/app/extensions" in dockerfile
    steps = [
        "COPY knowledge/gkb/extensions ./extensions",
        "COPY contracts/schemas/gkb/gkb.review-v1.schema.json ./extensions/",
        'RUN .venv/bin/python -c "from geonemo.knowledge.gkb.extensions import assemble_parts; '
        "assemble_parts('extensions')\"",
        "chmod -R a+rX ./extensions",
    ]
    assert all(step in dockerfile for step in steps)
    assert sorted(steps, key=dockerfile.index) == steps

    shared_environment = compose_stack.shared_environment()
    assert shared_environment["GEONEMO_EXTENSION_REGISTRY_ROOT"] == "/app/extensions"

    # Build the folder as the image does, with every part the image installs.
    require(*listed("production"))
    image = tmp_path / "extensions"
    shutil.copytree(ROOT / "knowledge/gkb/extensions", image)
    shutil.copy(ROOT / "contracts/schemas/gkb/gkb.review-v1.schema.json", image)
    assemble_parts(image)
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in image.iterdir()
    } == IMAGE_EXTENSIONS

    # The runtime loads the folder and then each part's manifest: the same registry.
    parts = load_parts().gkb_extensions
    registry = ExtensionSchemaRegistry.from_directory(image)
    assert ExtensionSchemaRegistry.from_directory(image, parts=parts).describe() == (
        registry.describe()
    )
    assert registry.namespaces() == (
        "geonemo.ship-detection/v4",
        "geonemo.ship-observation/v4",
        "gkb.review/v1",
    )


def test_health_monitor_reads_but_cannot_write_canonical_gkb() -> None:
    monitor = _compose()["services"]["health-monitor"]
    assert monitor["environment"]["GEONEMO_GKB_ENABLED"] == "0"
    assert any(volume.endswith(":/var/lib/geonemo/gkb:ro") for volume in monitor["volumes"])
    assert monitor["depends_on"] == {
        "services-api": {"condition": "service_healthy"},
        "postgres": {"condition": "service_healthy"},
    }
    assert (
        compose_stack.shared_environment()["GEONEMO_SERVICES_API_ENDPOINT"]
        == "${GEONEMO_SERVICES_API_ENDPOINT:-http://services-api:8000}"
    )


def test_writer_set_and_embedding_contract_are_explicit() -> None:
    environment = compose_stack.shared_environment()
    assert "COMPOSE_PROJECT_NAME" in environment["GEONEMO_GKB_WRITER_SET_ID"]
    assert environment["GEONEMO_GKB_WRITER_LEASE_TTL_SECONDS"].endswith(":-30}")
    assert environment["GEONEMO_GKB_WRITER_LEASE_REFRESH_SECONDS"].endswith(":-10}")
    assert environment["GEONEMO_EMBEDDING_MODELS_FILE"] == (
        "${GEONEMO_EMBEDDING_MODELS_FILE:-/app/configs/embedding-models.yaml}"
    )
    assert not {"GEONEMO_EMBEDDING_MODEL", "GEONEMO_EMBEDDING_DIMENSION"}.intersection(environment)


# The configured profiles' input types and adapters come from these packs.
@needs("packs/sentinel", "packs/clay", "packs/nemotron")
def test_each_configured_profile_has_its_own_geometry() -> None:
    # Producer geometry comes from each actual configured profile, rather than
    # a single ignored process-wide model/dimension pair.
    from geonemo.knowledge.embedding_models import load_profiles

    profiles = {
        profile.id: profile
        for profile in load_profiles(ROOT / "deploy/configs/embedding-models.yaml")
    }
    assert profiles["clay-s2"].dimension == 1024
    assert profiles["nemotron-vl"].dimension == 2048
    assert profiles["clay-s2"].space_id != profiles["nemotron-vl"].space_id


def test_persistent_volumes_have_stable_explicit_names() -> None:
    volumes = _compose()["volumes"]
    assert {
        "postgres_data",
        "services_state",
        "collection_assets",
        "health_data",
        "gkb_data",
        "media_data",
        "nemo_platform_data",
        "nemo_jobs_data",
        "agent_monitor_exchange",
    } | present({"reference/application": {"phoenix_data"}}) == set(volumes)
    for volume in volumes.values():
        assert "name" in volume
        assert "geonemo-services-" in volume["name"]


def test_collection_asset_volume_is_limited_to_api_and_read_only_retrieval_worker():
    services = _compose()["services"]
    mount = "collection_assets:/var/lib/geonemo/collection-assets"
    assert mount in services["services-api"]["volumes"]
    assert mount + ":ro" in services["retrieval-worker"]["volumes"]
    for name in {"gkb-worker"} | present({"reference/application": {"telemetry-retention"}}):
        assert mount not in services[name]["volumes"]


def test_platform_docker_workloads_are_hardened() -> None:
    platform = _compose()["services"]["nemo-platform"]
    assert platform["command"][0] == "--services"
    assert "nemo" not in platform["command"]
    assert platform["environment"]["PYTHONPATH"] == "/opt/geonemo-platform-patches"
    assert platform["build"]["dockerfile"] == "deploy/images/nemo-platform/Dockerfile"
    assert not any("sitecustomize.py" in volume for volume in platform["volumes"])
    assert "nemo_jobs_data:/var/lib/nemo-jobs" in platform["volumes"]
    assert "agent_monitor_exchange:/var/lib/geonemo/agent-monitor" in platform["volumes"]

    dockerfile = (ROOT / "deploy/images/nemo-platform/Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "nmp-api:0.5.0@sha256:" in dockerfile
    assert "COPY --chmod=0444 deploy/images/nemo-platform/nemo-platform.yaml" in dockerfile
    assert "nemo-platform/nemo-platform-job-capabilities.json" in dockerfile
    assert "COPY --chmod=0444 deploy/images/nemo-platform/sitecustomize.py" in dockerfile
    assert "COPY --chmod=0444 deploy/images/nemo-platform/gpu_policy.py" in dockerfile
    assert "COPY --chmod=0444 deploy/images/nemo-platform/resource_snapshot.py" in dockerfile
    assert "verify_agent_environment_compatibility.py" in dockerfile
    assert "verify_jobs_compatibility.py" in dockerfile
    assert dockerfile.index("verify_agent_environment_compatibility.py") < dockerfile.index(
        "verify_jobs_compatibility.py"
    )
    assert "RUN PYTHONPATH=/opt/geonemo-platform-patches" in dockerfile

    compatibility_gate = (
        ROOT / "deploy" / "images" / "nemo-platform" / "verify_jobs_compatibility.py"
    ).read_text(encoding="utf-8")
    assert "GPUDockerJobBackend.configure_container" in compatibility_gate

    hook = (ROOT / "deploy" / "images" / "nemo-platform" / "sitecustomize.py").read_text(
        encoding="utf-8"
    )
    assert 'name: ("127.0.0.1", binding)' in hook
    assert 'name: [("127.0.0.1", binding)]' not in hook
    assert 'run_kwargs["user"] = "1000:1000"' in hook
    assert 'run_kwargs["cap_drop"] = ["ALL"]' in hook
    assert 'run_kwargs["security_opt"] = ["no-new-privileges:true"]' in hook
    assert "validate_single_gpu_request(run_kwargs, required=True)" in hook
    assert 'self._executor_config.endpoint_mode != "network"' in hook
    assert 'get("ExposedPorts")' in hook
    assert "DockerDeploymentBackend._extract_host_ports =" in hook
    assert "DockerDeploymentBackend.init = _scoped_deployment_backend_init" in hook
    assert '"GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE"' in hook
    assert "DockerGPUPool.allocate_gpu = _idempotent_allocate_gpu" in hook
    assert "backend._geonemo_hardened = True" in hook
    compatibility = (
        ROOT / "deploy" / "images" / "nemo-platform" / "verify_jobs_compatibility.py"
    ).read_text(encoding="utf-8")
    assert "platform_config.docker.get_reserved_gpu_ids() is not None" in compatibility


@needs("reference/application")
def test_agent_monitoring_services_do_not_receive_the_docker_socket() -> None:
    services = _compose()["services"]
    monitor = services["agent-monitor"]
    dcgm = services["dcgm-exporter"]
    assert monitor["profiles"] == ["agent-monitoring"]
    assert dcgm["profiles"] == ["agent-monitoring"]
    assert not any("docker.sock" in volume for volume in monitor["volumes"])
    assert not any("docker.sock" in volume for volume in dcgm["volumes"])
    assert dcgm["cap_drop"] == ["ALL"]
    assert dcgm["cap_add"] == ["SYS_ADMIN"]
    assert dcgm["command"][:2] == [
        "--collectors",
        "/etc/dcgm-exporter/default-counters.csv",
    ]
    assert not any(isinstance(volume, dict) for volume in dcgm["volumes"])
    assert "agent_monitor_exchange:/var/lib/geonemo/agent-monitor:ro" in monitor["volumes"]
    assert "agent_monitor_exchange:/var/lib/geonemo/agent-monitor:ro" in dcgm["volumes"]


def test_production_deploy_starts_and_gates_agent_monitoring() -> None:
    script = (ROOT / "deploy/production/deploy-production.sh").read_text(encoding="utf-8")
    overlay = (ROOT / "deploy" / "production" / "compose.yml").read_text(encoding="utf-8")

    assert "require_digest_image GEONEMO_DCGM_EXPORTER_IMAGE" in script
    assert (
        "nvcr.io/nvidia/k8s/dcgm-exporter:4.4.1-4.6.0-ubuntu22.04@sha256:"
        "b7a4241c608253aa829041cc3575ea57082491251a4a626bcdddc68eaf9a3101" in script
    )
    assert "--profile agent-monitoring" in script
    assert "nemo-platform agent-controller dcgm-exporter agent-monitor" in script
    assert "DCGM Exporter did not expose GPU metrics" in script
    assert "NeMo Platform did not publish a fresh agent resource snapshot" in script
    assert "the agent monitor did not publish a process heartbeat" in script
    assert "  agent_monitor_exchange:" in overlay
    assert (
        "name: ${GEONEMO_AGENT_MONITOR_VOLUME:-geonemo-services-production-agent-monitor}"
        in overlay
    )
    assert "${API_CHECK_ENDPOINT}/v1/agent-monitoring" in script
    assert "${CONSOLE_CHECK_ENDPOINT}/api/services/v1/agent-monitoring" in script
    assert "${API_CHECK_ENDPOINT}/v1/agent-definitions" in script
    assert "${CONSOLE_CHECK_ENDPOINT}/api/services/v1/agent-definitions" in script
    assert "${API_CHECK_ENDPOINT}/v1/agents?limit=1" in script
    assert "${CONSOLE_CHECK_ENDPOINT}/api/services/v1/agents?limit=1" in script


def test_platform_jobs_use_the_bounded_docker_plane() -> None:
    compose = _compose()
    platform = compose["services"]["nemo-platform"]
    config = yaml.safe_load((ROOT / "deploy/images/nemo-platform/nemo-platform.yaml").read_text())

    controllers = platform["command"][platform["command"].index("--controllers") + 1]
    assert "jobs" in controllers.split(",")
    assert config["platform"]["docker"] == {}
    assert config["jobs"]["enable_subprocess_executor"] is False
    docker = config["jobs"]["executor_defaults"]["docker"]
    assert docker["ttl_seconds_before_active"] == 300
    assert docker["ttl_seconds_active"] == 3600
    assert docker["ttl_seconds_after_finished"] == 86400
    assert docker["cleanup_completed_jobs_immediately"] is False
    assert "@sha256:" in docker["default_task_image"]
    assert "@sha256:" in docker["storage"]["volume_permissions_image"]
    assert platform["environment"]["NEMO_JOBS_DEFAULT_DOCKER_NETWORK"] == (
        "${GEONEMO_AGENT_RUNTIME_NETWORK:?set GEONEMO_AGENT_RUNTIME_NETWORK}"
    )
    assert platform["environment"]["GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE"] == (
        "${GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE:?set GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE}"
    )
    assert platform["environment"]["GEONEMO_NEMO_JOBS_VOLUME"] == (
        "${GEONEMO_NEMO_JOBS_VOLUME:?set GEONEMO_NEMO_JOBS_VOLUME}"
    )
    assert platform["environment"]["GEONEMO_NEMO_JOBS_TASK_IMAGE"] == docker["default_task_image"]
    assert (
        platform["environment"]["GEONEMO_NEMO_JOBS_HELPER_IMAGE"]
        == docker["storage"]["volume_permissions_image"]
    )


def test_agent_deployment_resource_scopes_are_stack_specific() -> None:
    def value(path: Path, name: str) -> str:
        prefix = f"{name}="
        return next(
            line.removeprefix(prefix)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith(prefix)
        )

    scopes = {
        value(ROOT / "deploy/toolkit.env.example", "GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE"),
        value(
            ROOT / "deploy/development/development.env",
            "GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE",
        ),
        value(
            ROOT / "deploy/disposable/disposable.env",
            "GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE",
        ),
    }
    assert scopes == {
        "geonemo-services-local-agents",
        "geonemo-services-dev-agents",
        "geonemo-services-disposable-agents",
    }
    deploy_script = (ROOT / "deploy/production/deploy-production.sh").read_text(
        encoding="utf-8"
    )
    assert (
        "append_env GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE geonemo-services-production-agents"
    ) in deploy_script


def test_agent_source_token_is_not_accepted_or_exposed() -> None:
    example_environment = (ROOT / "deploy/toolkit.env.example").read_text(encoding="utf-8")
    assert "GEONEMO_AGENT_SOURCE_GITLAB_TOKEN" not in example_environment

    compose = _compose()
    for service_name, service in compose["services"].items():
        assert "GEONEMO_AGENT_SOURCE_GITLAB_TOKEN" not in service.get("environment", {}), (
            service_name
        )


def test_retention_is_explicit_in_config_and_compose() -> None:
    config = yaml.safe_load((ROOT / "deploy/configs/services.yaml").read_text())
    assert config["telemetry"] == {
        "error_max_records": 10000,
        "error_retention_days": 30,
        "event_max_records": 50000,
        "event_retention_days": 30,
        "retention_interval_seconds": 3600,
    }
    assert config["status"]["observation_retention_days"] == 30
    assert config["status"]["incident_retention_days"] == 365

    compose_text = _stack_text()
    for variable in (
        "GEONEMO_TELEMETRY_ERROR_MAX_RECORDS",
        "GEONEMO_TELEMETRY_ERROR_RETENTION_DAYS",
        "GEONEMO_TELEMETRY_EVENT_MAX_RECORDS",
        "GEONEMO_TELEMETRY_EVENT_RETENTION_DAYS",
        "GEONEMO_TELEMETRY_RETENTION_INTERVAL_SECONDS",
        "GEONEMO_STATUS_OBSERVATION_RETENTION_DAYS",
        "GEONEMO_STATUS_INCIDENT_RETENTION_DAYS",
    ):
        assert variable in compose_text


def test_ci_has_quality_gates_and_main_only_deployment() -> None:
    pipeline = yaml.safe_load(
        (ROOT / "ci/server/.gitlab-ci.yml").read_text(encoding="utf-8")
    )
    pipeline_text = (ROOT / "ci/server/.gitlab-ci.yml").read_text(encoding="utf-8")
    assert pipeline["stages"] == [
        "validate",
        "package",
        "smoke",
        "build",
        "deploy",
        "post-deploy",
        "publish",
    ]
    assert {
        "python_lint",
        "python_unit",
        "openapi_contract",
        "compose_contract",
        "python_packages",
        "container_smoke",
        "build_deploy_images",
        "deploy_services",
        "publish_client",
    } <= set(pipeline)
    assert "GEONEMO_TELEMETRY_RETENTION_INTERVAL_SECONDS=60" in pipeline_text
    assert "SELECT count(*) FROM gkb_artifacts" in pipeline_text
    assert "cmp contracts/openapi/v1.json artifacts/openapi.json" in pipeline_text
    assert "CI_MERGE_REQUEST_DIFF_BASE_SHA" in pipeline_text
    assert "contracts/tools/fetch_openapi_baseline.py" in pipeline_text
    assert (
        "ci/download_verified_artifact.py"
        in (ROOT / "ci/server/python-env.sh").read_text()
    )
    api_jobs = {name: job for name, job in pipeline.items() if name != "pipeline_contract"}
    assert "apt-get update" not in yaml.safe_dump(api_jobs)
    assert "deploy/disposable/compose.yml" in pipeline_text
    assert "wait_for_litellm_key" not in pipeline_text
    assert "LITELLM_SALT_KEY" not in pipeline_text
    compose_text = _stack_text()
    assert "LITELLM_SALT_KEY" not in compose_text
    assert "minio" not in compose_text.lower()
    smoke_script = pipeline["container_smoke"]["script"][0]
    assert "/api/health" in smoke_script
    assert "/api/auth/" not in smoke_script
    restart_index = smoke_script.index("compose restart postgres phoenix")
    postgres_ready_index = smoke_script.index("wait_for_postgres", restart_index)
    assert restart_index < postgres_ready_index
    assert "compose restart litellm" not in smoke_script
    ci_compose = yaml.safe_load((ROOT / "deploy/disposable/compose.yml").read_text())
    assert set(ci_compose["volumes"]) == {
        "postgres_data",
        "phoenix_data",
        "services_state",
        "collection_assets",
        "health_data",
        "gkb_data",
        "media_data",
        "nemo_jobs_data",
        "gateway_poc_config",
    }
    assert all(
        volume["driver_opts"]["type"] == "tmpfs" for volume in ci_compose["volumes"].values()
    )
    gateway = ci_compose["services"]["local-gateway"]
    gateway_poc = yaml.safe_load((ROOT / "deploy/gateway-poc.yml").read_text())
    assert gateway["image"] == gateway_poc["services"]["local-gateway"]["image"]
    assert gateway["volumes"][0]["target"] == "/config"
    assert gateway["volumes"][0]["read_only"] is True
    assert 'docker cp deploy/configs/gateway-poc.yaml "$volume_anchor:' in smoke_script
    keeper = ci_compose["services"]["ci-state-keeper"]
    assert keeper["restart"] == "no"
    assert len(keeper["volumes"]) == len(ci_compose["volumes"])
    assert ci_compose["services"]["postgres"]["depends_on"] == {
        "ci-state-keeper": {"condition": "service_started"}
    }
    platform = yaml.safe_load((ROOT / "deploy/compose.yml").read_text())["services"][
        "nemo-platform"
    ]
    assert platform["environment"]["NMP_JOBS_DOCKER_OWNER_ID"] == (
        "${GEONEMO_NEMO_JOBS_OWNER_ID:-}"
    )
    assert 'export GEONEMO_NEMO_JOBS_OWNER_ID="$COMPOSE_PROJECT_NAME"' in smoke_script
    assert (
        'export GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE="${COMPOSE_PROJECT_NAME}-agents"'
        in smoke_script
    )
    assert "nmp.nvidia.com/jobs_controller_instance_id=$GEONEMO_NEMO_JOBS_OWNER_ID" in (
        smoke_script
    )
    assert "contracts/tools/check-openapi-compatibility.py" in pipeline_text
    assert pipeline[".python_job"]["variables"]["PIP_USER"] == "1"
    assert pipeline[".python_job"]["variables"]["PYTHONUSERBASE"].endswith(
        "/.cache/python-bootstrap"
    )
    assert pipeline[".python_job"]["variables"]["TMPDIR"] == "$CI_PROJECT_DIR"
    assert pipeline["python_unit"]["variables"]["GEONEMO_TEST_TMPDIR"] == ("/dev/shm/geonemo-tests")
    assert pipeline["python_unit"]["variables"]["GEONEMO_TEST_EXEC_TMPDIR"].endswith(
        "/.cache/test-exec"
    )
    assert all(
        command.startswith("PIP_USER=0 python -m build")
        for command in pipeline["python_packages"]["script"][:2]
    )
    assert ".cache/python-user" not in pipeline[".python_job"]["cache"]["paths"]
    assert ".cache/uv" in pipeline[".python_job"]["cache"]["paths"]
    # The workspace lock lives at the repository root.
    assert pipeline[".python_job"]["cache"]["key"]["files"] == ["uv.lock"]
    assert pipeline[".python_job"]["cache"]["policy"] == "pull"
    # The server and every part it mounts, from the workspace at the repository root.
    assert (
        "uv sync --locked --all-packages --extra dev"
        in (ROOT / "ci/server/python-env.sh").read_text()
    )
    assert pipeline["deploy_services"]["tags"] == ["gpu-deploy"]
    assert pipeline["deploy_services"]["environment"]["name"] == "production"
    assert "CI_COMMIT_REF_PROTECTED" in pipeline_text
    assert "/packages/pypi" in pipeline_text
    publish_script = "\n".join(pipeline["publish_client"]["script"])
    assert 'test "$CI_COMMIT_TAG" =' in publish_script
    assert "client/pyproject.toml" in publish_script


def test_ci_smoke_rehearses_boot_persistence_and_recovery_contracts() -> None:
    pipeline = yaml.safe_load(
        (ROOT / "ci/server/.gitlab-ci.yml").read_text(encoding="utf-8")
    )
    smoke = pipeline["container_smoke"]["script"][0]

    backing_start = "compose up --no-build -d postgres phoenix"
    migration = "database-admin geonemo-services database migrate"
    runtime_start = "compose up --no-build -d \\\n  nemo-platform agent-controller"
    assert smoke.index(backing_start) < smoke.index(migration) < smoke.index(runtime_start)
    assert (
        "services-api gkb-worker gkb-maintenance health-monitor telemetry-retention"
        in smoke[smoke.index(runtime_start) :]
    )

    for contract in (
        "/v1/gkb/artifacts",
        "/v1/gkb/query",
        "/v1/telemetry/errors/batch",
        "/v1/telemetry/events/batch",
        "/v1/health/ready",
        "/v1/status",
        "smoke-shared-retrieval.py --prepare",
        "smoke-shared-retrieval.py",
        "ci-shared-retrieval.json",
        "compose restart postgres phoenix",
        "compose start services-api gkb-worker gkb-maintenance health-monitor telemetry-retention",
        "CREATE TABLE catalog.runtime_ddl_must_fail",
        "ALTER TABLE catalog.image_records",
        "DROP TABLE catalog.image_records",
        "smoke-platform-environments.py",
        "smoke-platform-jobs.py",
        "platform-jobs-smoke.json",
        "compose restart nemo-platform",
        "wait_for_platform_ready",
        "--verify-existing",
        "platform-jobs-restart.json",
    ):
        assert contract in smoke

    for resource in (
        "GEONEMO_BACKEND_NETWORK",
        "GEONEMO_POSTGRES_VOLUME",
        "GEONEMO_PHOENIX_VOLUME",
        "GEONEMO_STATE_VOLUME",
        "GEONEMO_HEALTH_VOLUME",
        "GEONEMO_GKB_VOLUME",
    ):
        assert f'export {resource}="${{COMPOSE_PROJECT_NAME}}-' in smoke
    assert "trap cleanup EXIT" in smoke
    assert "compose down -v --remove-orphans" in smoke


def test_retrieval_configuration_is_limited_to_processes_with_its_state_volume():
    """An enabled operator path must not leak into independent observer containers."""
    services = _compose()["services"]
    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    owners = {name for name, service in services.items() if key in service.get("environment", {})}
    # The agent service API validates a deployment's datasets through retrieval (phase 7).
    assert owners == {"services-api", "retrieval-worker"} | present(
        {"reference/orchestration": {"agent-service-api"}}
    )
    for name in owners:
        assert "services_state:/var/lib/geonemo/state" in services[name]["volumes"]
    assert "health_data:/var/lib/geonemo/state" in services["health-monitor"]["volumes"]
    for name in present({"reference/application": {"agent-monitor"}}):
        assert not any("services_state" in mount for mount in services[name]["volumes"])


def test_production_deploy_checks_its_parts_list_in_the_image() -> None:
    """The deploy script checks the parts list in the image before anything else (#98)."""
    script = (ROOT / "deploy/production/deploy-production.sh").read_text(encoding="utf-8")
    check = script.index('geonemo-services parts check --file - \\\n  < "$DEPLOY_DIR/production')
    assert check < script.index("verify_current_tip\n\n# From this point onward")
    assert check < script.index("geonemo-services database migrate")
