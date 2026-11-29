#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local S1 release administration; never exposed through REST or MCP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SCHEMA = "geonemo-s1-release/v1"
GPU_INDEX = 4


def _acceptance_gpu_uuid() -> str:
    """The UUID of physical GPU 4, from the deployment's GPU device file; else no GPU."""
    try:
        found = json.loads(Path(os.environ["GEONEMO_PRODUCTION_GPU_DEVICES"]).read_text())
        uuid = found[str(GPU_INDEX)]
    except (KeyError, OSError, TypeError, ValueError):
        return ""
    return uuid if is_gpu_uuid(uuid) else ""


def is_gpu_uuid(value) -> bool:
    return isinstance(value, str) and bool(
        re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value)
    )


# The acceptance GPU is a deployment value; an unset or invalid file admits no GPU.
GPU_UUID = _acceptance_gpu_uuid()
# The production Docker host, from the environment; an unset value admits no host.
HOST = os.environ.get("GEONEMO_PRODUCTION_HOST", "")
PROJECT_PREFIX = "geonemo-services-s1-acceptance-"
IMAGE_NAMES = ("services", "console", "postgres", "nemo-platform", "vessel-worker-s2")
IMAGE_ENV = {
    "services": "GEONEMO_SERVICES_IMAGE",
    "console": "GEONEMO_CONSOLE_IMAGE",
    "postgres": "GEONEMO_POSTGRES_IMAGE",
    "nemo-platform": "GEONEMO_NEMO_PLATFORM_IMAGE",
    "vessel-worker-s2": "GEONEMO_VESSEL_S2_WORKER_IMAGE",
    "vessel-worker-s1": "GEONEMO_VESSEL_S1_WORKER_IMAGE",
    "phoenix": "GEONEMO_ACCEPTANCE_PHOENIX_IMAGE",
}
SERVICE_IMAGES = {
    **dict.fromkeys(
        (
            "services-api",
            "services-mcp",
            "retrieval-worker",
            "gkb-worker",
            "gkb-maintenance",
            "health-monitor",
            "telemetry-retention",
            "database-admin",
            "agent-controller",
            "agent-monitor",
            "vessel-controller",
        ),
        "services",
    ),
    **{name: name for name in ("console", "postgres", "nemo-platform", "phoenix")},
}
SHA256 = re.compile(r"^[0-9a-f]{64}$")
DIGEST_IMAGE = re.compile(r"^[A-Za-z0-9._:/-]+@sha256:[0-9a-f]{64}$")
# The S1 worker accepted by the protected, license-approved legacy release
# (tag s1-worker-v0.1.6, pipeline 71128628: s1_worker_publish and s1_acceptance
# passed). Promotion copies this exact manifest into the release registry, so the digest
# and contents are unchanged. Where that release keeps the image, and the registry this
# project releases to, are deployment values.
ACCEPTED_S1_WORKER = {
    "digest": "sha256:794d1628daa87ce087194139e0d5cb0c1ebd67ba49f7404f6a0a0d767c647752",
    "release_tag": "s1-worker-v0.1.6",
    "release_commit": "41ee7d35570aee8c1a53737d6e5dc8a582ab536a",
    "release_pipeline": 71128628,
}
ACCEPTED_S1_WORKER_SOURCE_ENV = "GEONEMO_S1_ACCEPTED_WORKER_SOURCE"
RELEASE_REGISTRY_ENV = "GEONEMO_RELEASE_REGISTRY"
ROLLBACK_ENV_DEFAULTS = {
    "GEONEMO_SERVICES_CONFIG": "/app/configs/services.yaml",
    "GEONEMO_EXTENSION_REGISTRY_ROOT": "/app/extensions",
    "GEONEMO_GKB_ROOT": "/var/lib/geonemo/gkb",
    "GEONEMO_STATE_ROOT": "/var/lib/geonemo/state",
    "GEONEMO_EMBEDDING_MODELS_FILE": "/app/configs/embedding-models.yaml",
}


def run(*args: str, timeout: int = 120) -> str:
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def read_json(path: Path) -> Any:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError(f"expected bounded regular JSON file: {path}")
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def file_identity(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return {"byte_size": path.stat().st_size, "sha256": digest.hexdigest()}


def validate_reservation(receipt: dict, *, host: str, now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    if not HOST or host != HOST or receipt.get("host") != HOST:
        raise ValueError("S1 GPU acceptance is restricted to the production host")
    if not GPU_UUID or receipt.get("gpu_index") != GPU_INDEX or receipt.get("gpu_uuid") != GPU_UUID:
        raise ValueError("reservation must bind physical GPU 4 and its verified UUID")
    if not receipt.get("approved_by") or not receipt.get("approval_reference"):
        raise ValueError("reservation requires a host-administration approval reference")
    mode = receipt.get("mode", "device-exclusion")
    if mode == "device-exclusion":
        if receipt.get("other_allocators_excluded") is not True:
            raise ValueError("production, other stacks and CI must exclude the reserved GPU")
    elif mode == "operator-reservation":
        if receipt.get("operator_reserved") is not True:
            raise ValueError("an explicit operator GPU reservation is required")
        baseline = receipt.get("baseline_containers")
        if not isinstance(baseline, dict) or any(
            not SHA256.fullmatch(key) or not SHA256.fullmatch(value)
            for key, value in baseline.items()
        ):
            raise ValueError("operator reservation must pin baseline container access")
        for pid, usage in receipt.get("baseline_processes_mib", {}).items():
            if not pid.isdecimal() or not isinstance(usage, int) or not 0 < usage <= 1024:
                raise ValueError("only bounded idle baseline CUDA contexts may remain")
    else:
        raise ValueError("unknown GPU reservation mode")
    expires = datetime.fromisoformat(receipt["expires_at"].replace("Z", "+00:00"))
    if expires.tzinfo is None or not now < expires <= now + timedelta(hours=24):
        raise ValueError("reservation must expire within 24 hours and still be valid")


def _environment(container: dict) -> dict[str, str]:
    return dict(item.split("=", 1) for item in container["Config"].get("Env", []) if "=" in item)


def container_access_identity(container: dict) -> str:
    """Pin the running container and its device, visibility and owner configuration."""
    return hashlib.sha256(
        json.dumps(
            {
                "id": container["Id"],
                "host_config": container["HostConfig"],
                "environment": container["Config"].get("Env", []),
                "labels": container["Config"].get("Labels") or {},
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def validate_gpu_isolation(
    containers: list[dict],
    *,
    project: str,
    own_job_id: str = "",
    reservation: dict | None = None,
) -> list[str]:
    """Reject every other running container capable of allocating physical GPU 4."""
    if not re.fullmatch(PROJECT_PREFIX + r"[a-z0-9][a-z0-9-]{0,48}", project):
        raise ValueError("an isolated S1 acceptance project is required")
    owned = []
    operator_mode = (reservation or {}).get("mode") == "operator-reservation"
    baseline = (reservation or {}).get("baseline_containers", {}) if operator_mode else {}
    for container in containers:
        if container["Id"] in baseline:
            if container_access_identity(container) != baseline[container["Id"]]:
                raise ValueError("reserved baseline container configuration changed")
            continue
        labels = container["Config"].get("Labels") or {}
        ci_owned = (
            bool(own_job_id)
            and labels.get("com.gitlab.gitlab-runner.job.id") == own_job_id
            and labels.get("com.gitlab.gitlab-runner.project.id") in {"435729", "629224"}
        )
        if operator_mode and ci_owned:
            # The protected job's Docker CLI can see all GPUs; its CUDA child
            # containers must still request exactly the reserved physical device.
            owned.append(container["Id"])
            continue
        if operator_mode and (
            labels.get("com.gitlab.gitlab-runner.project.id") in {"435729", "629224"}
        ):
            requests = container["HostConfig"].get("DeviceRequests") or []
            allowed = (reservation or {}).get("ci_reserved_device_ids", [])
            if requests and all(
                request.get("Count", 0) == 0
                and request.get("DeviceIDs")
                and set(request["DeviceIDs"]).issubset(allowed)
                and str(GPU_INDEX) not in request["DeviceIDs"]
                and GPU_UUID not in request["DeviceIDs"]
                for request in requests
            ):
                # Operator scheduling exclusion: these runners are assigned
                # other physical devices, even where their Docker CLI is privileged.
                continue
        host_config = container["HostConfig"]
        if host_config.get("Privileged") or host_config.get("Devices"):
            raise ValueError(f"unbounded device access: {container['Name']}")
        env = _environment(container)
        # NVML-only telemetry has no CUDA compute driver capabilities.
        if env.get("NVIDIA_DRIVER_CAPABILITIES") == "utility":
            continue
        requests = host_config.get("DeviceRequests") or []
        visible = env.get("NVIDIA_VISIBLE_DEVICES", "void")
        if not requests:
            if visible in {"all", str(GPU_INDEX), GPU_UUID}:
                raise ValueError(f"unbounded NVIDIA visibility: {container['Name']}")
            continue
        for request in requests:
            ids = request.get("DeviceIDs") or []
            if request.get("Count", 0) != 0 or not ids:
                raise ValueError(f"unbounded GPU request: {container['Name']}")
            if str(GPU_INDEX) not in ids and GPU_UUID not in ids:
                continue
            compose_owned = labels.get("com.docker.compose.project") == project
            worker_owned = (
                labels.get("nmp.nvidia.com/managed_by") == "jobs-controller"
                and labels.get("nmp.nvidia.com/jobs_controller_instance_id") == project
            )
            if not (compose_owned or worker_owned or ci_owned) or ids not in (
                [str(GPU_INDEX)],
                [GPU_UUID],
            ):
                raise ValueError(f"GPU 4 is accessible to another workload: {container['Name']}")
            owned.append(container["Id"])
    return sorted(set(owned))


def gpu_guard(reservation: Path, project: str, utility_image: str | None = None) -> dict:
    if reservation.stat().st_uid != os.getuid() or stat.S_IMODE(reservation.stat().st_mode) & 0o077:
        raise ValueError("reservation receipt must be owned by the caller and private (0600)")
    receipt = read_json(reservation)
    validate_reservation(receipt, host=run("docker", "info", "--format", "{{.Name}}"))
    ids = run("docker", "ps", "-q").split()
    containers = json.loads(run("docker", "inspect", *ids)) if ids else []
    owned = validate_gpu_isolation(
        containers, project=project, own_job_id=os.getenv("CI_JOB_ID", ""), reservation=receipt
    )

    def query(fields: str, *, processes: bool = False) -> str:
        query_args = [
            f"--query-{'compute-apps' if processes else 'gpu'}={fields}",
            "--format=csv,noheader",
        ]
        if utility_image:
            if not DIGEST_IMAGE.fullmatch(utility_image):
                raise ValueError("GPU inventory utility image must be digest-pinned")
            return run(
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--read-only",
                "--pid",
                "host",
                "--gpus",
                "all",
                "-e",
                "NVIDIA_DRIVER_CAPABILITIES=utility",
                "--entrypoint",
                "nvidia-smi",
                utility_image,
                *query_args,
            )
        return run("nvidia-smi", *query_args)

    inventory = [line.split(", ") for line in query("index,uuid").splitlines()]
    if [str(GPU_INDEX), GPU_UUID] not in inventory:
        raise ValueError("physical GPU UUID changed")
    owned_pids = set()
    for container_id in owned:
        owned_pids.update(
            value.strip()
            for value in run("docker", "top", container_id, "-eo", "pid").splitlines()[1:]
        )
    observed_baseline = {}
    baseline_processes = receipt.get("baseline_processes_mib", {})
    for line in query("gpu_uuid,pid,used_memory", processes=True).splitlines():
        uuid, pid, usage = [value.strip() for value in line.split(",")]
        if uuid == GPU_UUID and pid.strip() not in owned_pids:
            memory = int(usage.removesuffix("MiB").strip())
            if receipt.get("mode") != "operator-reservation" or (
                pid not in baseline_processes or memory > baseline_processes[pid]
            ):
                raise ValueError(f"GPU 4 has competing CUDA use: PID {pid}, {memory} MiB")
            observed_baseline[pid] = memory
    return {
        "schema_version": SCHEMA,
        "status": "passed",
        "observed_at": datetime.now(UTC).isoformat(),
        "reservation": receipt,
        "owned_containers": owned,
        "baseline_cuda_contexts_mib": observed_baseline,
        "reservation_mode": receipt.get("mode", "device-exclusion"),
        "device_access_excluded": receipt.get("mode", "device-exclusion") == "device-exclusion",
    }


def resolve_image(reference: str, *, pull: bool = True) -> str:
    if pull:
        run("docker", "pull", reference, timeout=900)
    repository = (
        reference.split("@", 1)[0].rsplit(":", 1)[0]
        if "@" not in reference
        else reference.split("@", 1)[0]
    )
    digests = json.loads(
        run("docker", "image", "inspect", reference, "--format", "{{json .RepoDigests}}")
    )
    matches = [
        item
        for item in (digests or [])
        if item.split("@", 1)[0].removeprefix("docker.io/") == repository.removeprefix("docker.io/")
    ]
    if len(matches) != 1 or not DIGEST_IMAGE.fullmatch(matches[0]):
        raise ValueError(f"image must resolve to exactly one repository digest: {reference}")
    if "@" in reference and matches[0] != reference:
        raise ValueError("requested image digest changed")
    return matches[0]


def registry_manifest_digest(reference: str) -> str:
    """Return the registry manifest digest without pulling image layers."""
    output = run("docker", "buildx", "imagetools", "inspect", reference, timeout=300)
    digests = re.findall(r"^Digest:\s+(sha256:[0-9a-f]{64})\s*$", output, re.MULTILINE)
    if not digests:
        raise ValueError(f"registry did not report a manifest digest: {reference}")
    return digests[0]


def promote_worker(registry: str, environment: dict[str, str] | None = None) -> dict:
    """Copy the accepted S1 worker manifest into the monorepo registry, digest-preserving.

    No image is rebuilt, so the model, code and dependencies are byte-identical to the
    accepted release. The checkpoint licence gate of the release path still applies.
    """
    environment = os.environ if environment is None else environment
    if not registry or registry != environment.get(RELEASE_REGISTRY_ENV):
        raise ValueError("S1 worker promotion only targets the GeoNeMo release registry")
    if (
        environment.get("GEONEMO_S1_CHECKPOINT_LICENSE_APPROVED") != "1"
        or not environment.get("GEONEMO_S1_LICENSE_APPROVAL_REFERENCE", "").strip()
    ):
        raise ValueError("S1 worker promotion requires the reviewed checkpoint licence approval")
    digest = ACCEPTED_S1_WORKER["digest"]
    source = environment.get(ACCEPTED_S1_WORKER_SOURCE_ENV, "")
    if (
        not DIGEST_IMAGE.fullmatch(source)
        or not source.endswith("/vessel-worker-s1@" + digest)
        or source.startswith(registry + "/")
    ):
        raise ValueError(
            "accepted S1 worker must be the accepted immutable image outside the target"
        )
    if registry_manifest_digest(source) != digest:
        raise ValueError("accepted S1 worker digest changed in the source registry")
    destination = f"{registry}/vessel-worker-s1:{ACCEPTED_S1_WORKER['release_tag']}"
    # A single-manifest source must not be wrapped in a new index (which changes the digest).
    run(
        "docker",
        "buildx",
        "imagetools",
        "create",
        "--prefer-index=false",
        "--tag",
        destination,
        source,
        timeout=7200,
    )
    if registry_manifest_digest(destination) != digest:
        raise ValueError("promoted S1 worker digest differs from the accepted release")
    worker = f"{registry}/vessel-worker-s1@{digest}"
    if registry_manifest_digest(worker) != digest:
        raise ValueError("promoted S1 worker is not addressable by its digest")
    return {
        "schema_version": SCHEMA,
        "status": "passed",
        "accepted_release": {
            "release_project": source.split("/", 1)[1].rsplit("/vessel-worker-s1@", 1)[0],
            **{key: value for key, value in ACCEPTED_S1_WORKER.items() if key != "digest"},
        },
        "source_image": source,
        "promoted_tag": destination,
        "worker_image": worker,
    }


def capture_images(registry: str, main_sha: str, worker: str | None) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", main_sha) or (
        worker and not DIGEST_IMAGE.fullmatch(worker)
    ):
        raise ValueError("release requires a main SHA and immutable S1 worker")
    images = {name: resolve_image(f"{registry}/{name}:{main_sha}") for name in IMAGE_NAMES}
    if worker:
        images["vessel-worker-s1"] = resolve_image(worker)
    images["phoenix"] = resolve_image("docker.io/arizephoenix/phoenix:version-19.4.0")
    return {"schema_version": SCHEMA, "main_sha": main_sha, "images": images}


def verify_tree(root: Path, manifest: Any) -> None:
    from geonemo.packs.sentinel.state import canonical_json_sha256

    if not root.is_dir() or root.resolve() != root.absolute():
        raise ValueError("staged SAFE root must be a regular directory without symbolic links")
    expected = {item.safe_relative_path: item for item in manifest.files}
    actual = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("staged SAFE must not contain symbolic links")
        if path.is_dir():
            continue
        name = path.relative_to(root).as_posix()
        if name not in expected or file_identity(path) != {
            "byte_size": expected[name].byte_size,
            "sha256": expected[name].sha256,
        }:
            raise ValueError(f"staged SAFE changed: {name}")
        actual.append(
            {"path": name, "bytes": expected[name].byte_size, "sha256": expected[name].sha256}
        )
    if len(actual) != manifest.total_files or canonical_json_sha256(actual) != manifest.tree_sha256:
        raise ValueError("staged SAFE tree does not match the authoritative tree hash")


def media_discovery(client) -> dict:
    discovery = client.discover()
    media = [item for item in discovery.capabilities if item.name == "media" and item.available]
    if len(media) != 1 or any(
        not any(operation in route for route in media[0].routes)
        for operation in ("product-manifest", "inspect", "download")
    ):
        raise ValueError("authorized Services origin does not advertise the required media routes")
    return discovery.model_dump(mode="json")


def preserved_manifest_pages(client, manifest) -> list[dict]:
    pages, files, cursors = [], [], set()
    cursor = None
    expected = manifest.model_dump(mode="json", exclude={"files"})
    while True:
        page = client.media.product_manifest_page(
            manifest.collection, manifest.record_id, limit=100, cursor=cursor
        ).model_dump(mode="json")
        if {
            key: value for key, value in page.items() if key not in {"files", "next_cursor"}
        } != expected:
            raise ValueError("source manifest identity changed while preserving its pages")
        pages.append(page)
        files.extend(page["files"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
        if cursor in cursors or len(pages) >= 41:
            raise ValueError("unbounded source manifest pagination")
        cursors.add(cursor)
    if files != manifest.model_dump(mode="json")["files"]:
        raise ValueError("source manifest file set changed while preserving its pages")
    return pages


def stage_product(
    source_api: str,
    collection: str,
    record_id: str,
    root: Path,
    *,
    inventory: str,
    tree: str,
) -> dict:
    from geonemo.client import GeoNeMoClient

    if root.resolve() != root.absolute() or root.exists():
        raise ValueError("staging requires a fresh absolute root without symbolic links")
    if not SHA256.fullmatch(inventory) or not SHA256.fullmatch(tree):
        raise ValueError("expected inventory and tree hashes must be pinned")
    with GeoNeMoClient(source_api, timeout=120) as source:
        discovery = media_discovery(source)
        record = source.catalog.get_record(collection, record_id)
        if record is None:
            raise ValueError("source record is unavailable")
        manifest = source.media.product_manifest(collection, record_id)
        pages = preserved_manifest_pages(source, manifest)
        if (
            manifest.collection,
            manifest.record_id,
            manifest.inventory_sha256,
            manifest.tree_sha256,
        ) != (
            collection,
            record_id,
            inventory,
            tree,
        ):
            raise ValueError("source identity changed from the approved inventory")
        root.mkdir(parents=True, mode=0o755)
        product = root / manifest.canonical_safe_name
        receipts = []
        for item in manifest.files:
            receipt = source.media.download_to(
                collection,
                record_id,
                product / item.safe_relative_path,
                asset=item.id,
                expected_byte_size=item.byte_size,
                expected_sha256=item.sha256,
                expected_inventory_sha256=inventory,
                expected_safe_relative_path=item.safe_relative_path,
            )
            Path(receipt.path).chmod(0o444)
            receipts.append(receipt.model_dump(mode="json"))
        if source.media.product_manifest(collection, record_id) != manifest:
            raise ValueError("source manifest changed while staging")
        verify_tree(product, manifest)
        return {
            "schema_version": SCHEMA,
            "source_api": source_api,
            "media_root": str(root),
            "manifest": manifest.model_dump(mode="json"),
            "manifest_pages": pages,
            "discovery": discovery,
            "record": record.model_dump(mode="json"),
            "downloads": receipts,
        }


def ingest_request(stage: dict, *, media_prefix: str = "0") -> Any:
    from geonemo.client.catalog import CatalogIngestRequest
    from geonemo.client.media import ProductManifest

    manifest = ProductManifest.model_validate(stage["manifest"])
    assets = []
    preferred = []
    if not media_prefix.isdigit():
        raise ValueError("media prefix must identify one staged product directory")
    for item in manifest.files:
        inspection = item.role == "measurement" and (
            item.polarization == "VV" or (item.spectral_band == "B04" and item.resolution_m == 10)
        )
        asset = {
            "id": item.id,
            "label": Path(item.safe_relative_path).name,
            "roles": ["download", "inspection"] if inspection else ["download"],
            "relative_path": item.safe_relative_path,
            "semantic_role": item.role,
            "media_type": item.media_type,
            "byte_size": item.byte_size,
            "sha256": item.sha256,
            "polarization": item.polarization,
            "spectral_band": item.spectral_band,
            "resolution_m": item.resolution_m,
        }
        if inspection:
            preferred.append(item.id)
            annotations = [
                file
                for file in manifest.files
                if file.role == "annotation" and file.polarization == item.polarization
            ]
            if item.polarization is not None:
                if len(annotations) != 1:
                    raise ValueError("inspection requires an exact polarization annotation")
                asset.update(
                    georeferencing_required=True,
                    georeferencing_annotation_path=annotations[0].safe_relative_path,
                )
        assets.append(asset)
    if len(preferred) != 1:
        raise ValueError("staged manifest must have one default VV/TCI inspection asset")
    record = {
        key: stage["record"].get(key)
        for key in (
            "id",
            "source_uri",
            "text",
            "metadata",
            "geometry",
            "acquired_at",
        )
    }
    record["media"] = {
        "contract_version": manifest.contract_version,
        "product_root": f"{media_prefix}/{manifest.canonical_safe_name}",
        "assets": assets,
        "default_inspection_asset_id": preferred[0],
        **manifest.model_dump(
            exclude={"files", "total_files", "collection", "record_id", "contract_version"}
        ),
    }
    return CatalogIngestRequest(collection=manifest.collection, records=[record])


def register_product(stage: dict, target_api: str, project: str, media_prefix: str = "0") -> dict:
    from geonemo.client import GeoNeMoClient
    from geonemo.client.media import ProductManifest

    manifest = ProductManifest.model_validate(stage["manifest"])
    verify_tree(Path(stage["media_root"]) / manifest.canonical_safe_name, manifest)
    with GeoNeMoClient(target_api, project_id=project, timeout=120) as target:
        discovery = target.discover_console()
        if discovery.environment != "isolated-development" or discovery.server_identity != project:
            raise ValueError(
                "refusing catalog ingest outside the selected isolated acceptance stack"
            )
        receipt = target.catalog.ingest(
            ingest_request(stage, media_prefix=media_prefix),
            idempotency_key=f"s1-acceptance-stage:{manifest.inventory_sha256}",
        )
        if target.media.product_manifest(manifest.collection, manifest.record_id) != manifest:
            raise ValueError("staging catalog did not preserve the complete product identity")
        return receipt.model_dump(mode="json")


def stack_environment(
    project: str,
    images: dict,
    stages: list[dict],
    registry_auth: Path | None,
    *,
    docker_gid: int = 0,
) -> dict[str, str]:
    if not re.fullmatch(PROJECT_PREFIX + r"[a-z0-9][a-z0-9-]{0,48}", project):
        raise ValueError("isolated S1 acceptance project prefix is required")
    if images.get("schema_version") != SCHEMA or set(images["images"]) != set(IMAGE_ENV):
        raise ValueError("complete release image set is required")
    if any(not DIGEST_IMAGE.fullmatch(value) for value in images["images"].values()):
        raise ValueError("acceptance images must all be digest-pinned")
    product_roots = {stage["manifest"]["collection"]: "/media" for stage in stages}
    env = {
        "COMPOSE_PROJECT_NAME": project,
        "GEONEMO_SERVER_IDENTITY": project,
        "GEONEMO_ENVIRONMENT_IDENTITY": "isolated-development",
        "GEONEMO_BACKEND_NETWORK": project + "-backend",
        "GEONEMO_AGENT_RUNTIME_NETWORK": project + "-runtime",
        "GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE": project + "-agents",
        "GEONEMO_NEMO_JOBS_OWNER_ID": project,
        "GEONEMO_SERVICES_GIT_SHA": images["main_sha"],
        "GEONEMO_SERVICES_BIND_ADDRESS": "127.0.0.1",
        "GEONEMO_SERVICES_PORT": "18000",
        "GEONEMO_MCP_BIND_ADDRESS": "127.0.0.1",
        "GEONEMO_MCP_PORT": "18200",
        "GEONEMO_MCP_PROJECT_ID": project,
        "GEONEMO_POSTGRES_PORT": "18432",
        "GEONEMO_PHOENIX_HTTP_PORT": "18606",
        "GEONEMO_PHOENIX_GRPC_PORT": "18417",
        "GEONEMO_PHOENIX_BIND_ADDRESS": "127.0.0.1",
        "GEONEMO_OTLP_BIND_ADDRESS": "127.0.0.1",
        "GEONEMO_AGENTS_ENABLED": "0",
        "GEONEMO_GKB_ENABLED": "0",
        "GEONEMO_VESSEL_DETECTION_ENABLED": "1",
        "GEONEMO_VESSEL_DETECTION_S1_ENABLED": "1",
        "GEONEMO_VESSEL_DETECTION_S2_ENABLED": "1",
        "GEONEMO_VESSEL_DETECTION_DEVELOPMENT_MODE": "0",
        "GEONEMO_VESSEL_S1_LICENSE_APPROVED": "1",
        "GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED": "1",
        "GEONEMO_MEDIA_GATEWAY_ENABLED": "1",
        "GEONEMO_MEDIA_ROOTS": json.dumps(list(product_roots.values())),
        "GEONEMO_MEDIA_PRODUCT_ROOTS": json.dumps(product_roots),
        "GEONEMO_MEDIA_PREVIEW_PRODUCT_ROOTS": "{}",
        "GEONEMO_DOCKER_GID": str(docker_gid),
        "GEONEMO_AGENT_REGISTRY_AUTH_FILE": str(registry_auth.absolute())
        if registry_auth
        else "/unused/registry.json",
        "NVIDIA_API_KEY": "",
    }
    for name, image in images["images"].items():
        env[IMAGE_ENV[name]] = image
    for suffix in (
        "POSTGRES",
        "PHOENIX",
        "STATE",
        "HEALTH",
        "GKB",
        "MEDIA",
        "NEMO_PLATFORM",
        "NEMO_JOBS",
        "AGENT_MONITOR",
    ):
        env[f"GEONEMO_{suffix}_VOLUME"] = project + "-" + suffix.lower().replace("_", "-")
    env["GEONEMO_POSTGRES_ADMIN_PASSWORD"] = secrets.token_urlsafe(32)
    for domain in ("GKB", "CATALOG", "TELEMETRY", "AGENTS", "TOOLS"):
        for role in ("MIGRATOR", "RUNTIME"):
            env[f"GEONEMO_{domain}_POSTGRES_{role}_PASSWORD"] = secrets.token_urlsafe(32)
    return env


def configure_stack(
    output: Path,
    project: str,
    images: dict,
    stages: list[dict],
    auth: Path | None,
    *,
    media_volume: str | None = None,
    docker_gid: int = 0,
    gpu_uuid: str = GPU_UUID,
) -> None:
    import yaml

    # configure runs in the admin container, which has no GPU device file, so the caller
    # passes the UUID that the runner's guard checked against the reservation.
    if not is_gpu_uuid(gpu_uuid):
        raise ValueError("the acceptance GPU UUID is missing or malformed")

    if output.exists() or output.resolve() != output.absolute():
        raise ValueError("stack configuration directory must be fresh and absolute")
    if not media_volume and (auth is None or auth.is_symlink() or not auth.is_file()):
        raise ValueError("an explicit regular registry-auth file is required")
    if media_volume and media_volume != project + "-inputs":
        raise ValueError("acceptance media volume must belong to the isolated project")
    for stage in stages:
        from geonemo.client.media import ProductManifest

        manifest = ProductManifest.model_validate(stage["manifest"])
        verify_tree(Path(stage["media_root"]) / manifest.canonical_safe_name, manifest)
    env = stack_environment(project, images, stages, auth, docker_gid=docker_gid)
    output.mkdir(parents=True, mode=0o700)
    overlay = {
        "services": {
            "nemo-platform": {
                "environment": {"GEONEMO_NEMO_GPU_DEVICE_MAP": json.dumps({gpu_uuid: GPU_INDEX})},
                "gpus": [
                    {"driver": "nvidia", "device_ids": [str(GPU_INDEX)], "capabilities": ["gpu"]}
                ],
            },
            "phoenix": {"image": images["images"]["phoenix"]},
        }
    }
    for service in ("services-api", "vessel-controller", "services-mcp"):
        entry = overlay["services"].setdefault(service, {})
        entry["environment"] = {
            "GEONEMO_VESSEL_DETECTION_DEVELOPMENT_MODE": "0",
            "GEONEMO_AGENTS_ENABLED": "0",
            "GEONEMO_GKB_ENABLED": "0",
        }
        if service in {"services-api", "vessel-controller"}:
            entry["volumes"] = (
                ["acceptance_inputs:/media:ro,nocopy"]
                if media_volume
                else [
                    {
                        "type": "bind",
                        "source": stage["media_root"],
                        "target": f"/media/{index}",
                        "read_only": True,
                        "bind": {"create_host_path": False},
                    }
                    for index, stage in enumerate(stages)
                ]
            )
    if media_volume:

        class Override(list):
            pass

        yaml.SafeDumper.add_representer(
            Override, lambda dumper, value: dumper.represent_sequence("!override", value)
        )
        overlay["volumes"] = {
            "acceptance_inputs": {"name": media_volume, "external": True},
            "acceptance_registry": {"name": project + "-registry", "external": True},
        }
        overlay["services"]["nemo-platform"]["volumes"] = Override(
            [
                "nemo_platform_data:/var/lib/nemo",
                "nemo_jobs_data:/var/lib/nemo-jobs",
                "agent_monitor_exchange:/var/lib/geonemo/agent-monitor",
                "/var/run/docker.sock:/var/run/docker.sock",
                "acceptance_registry:/run/geonemo-registry:ro,nocopy",
            ]
        )
    with (output / "stack.env").open("x") as stream:
        os.chmod(output / "stack.env", 0o600)
        for key, value in sorted(env.items()):
            # Single quotes preserve literal JSON and prevent Compose expansion.
            if "'" in value or "\n" in value:
                raise ValueError("unsafe environment value")
            stream.write(f"{key}='{value}'\n")
    (output / "stack.yml").write_text(yaml.safe_dump(overlay, sort_keys=True))
    write_json(output / "images.json", images)
    write_json(output / "stages.json", stages)


def validate_promotion(
    evidence: dict, *, main_sha: str, worker: str, canaries: dict | None = None
) -> dict:
    if evidence.get("schema_version") != SCHEMA or evidence.get("status") != "passed":
        raise ValueError("production requires passed S1 release evidence")
    if evidence.get("main_sha") != main_sha or evidence["images"]["vessel-worker-s1"] != worker:
        raise ValueError("accepted commit or S1 worker digest changed")
    accepted_canaries = evidence.get("canaries", {})
    if set(accepted_canaries) != {"sentinel-1", "sentinel-2"} or any(
        set(source) != {"collection", "record_id"}
        or not all(isinstance(value, str) and value for value in source.values())
        for source in accepted_canaries.values()
    ):
        raise ValueError("accepted canary source identities are required")
    if canaries and any(source != accepted_canaries[sensor] for sensor, source in canaries.items()):
        raise ValueError("production canary identifiers differ from the accepted scenes")
    required = {
        "offline",
        "gpu_isolation",
        "bundle",
        "s1_canary",
        "s2_canary",
        "local_report",
        "artifacts",
        "lifecycle",
        "reference",
        "resources",
    }
    if set(evidence.get("checks", {})) != required or any(
        check.get("status") != "passed" for check in evidence["checks"].values()
    ):
        raise ValueError("every release acceptance check must pass")
    if set(evidence.get("images", {})) != set(IMAGE_ENV) or any(
        not DIGEST_IMAGE.fullmatch(image) for image in evidence["images"].values()
    ):
        raise ValueError("accepted image set is incomplete or mutable")
    for name in IMAGE_NAMES:
        repository = evidence["images"][name].split("@", 1)[0]
        if resolve_image(repository + ":" + main_sha) != evidence["images"][name]:
            raise ValueError(f"production tag differs from accepted digest: {name}")
    for name, tag in (("phoenix", "docker.io/arizephoenix/phoenix:version-19.4.0"),):
        if resolve_image(tag).removeprefix("docker.io/") != evidence["images"][name].removeprefix(
            "docker.io/"
        ):
            raise ValueError(f"production dependency differs from accepted digest: {name}")
    return {"status": "passed", "main_sha": main_sha, "images": evidence["images"]}


def image_overlay(images: dict) -> dict:
    if any(not DIGEST_IMAGE.fullmatch(images[name]) for name in set(SERVICE_IMAGES.values())):
        raise ValueError("release Compose images must be immutable")
    return {
        "services": {service: {"image": images[name]} for service, name in SERVICE_IMAGES.items()}
    }


def rollback_settings_default(environment: dict[str, str]) -> bool:
    """Check prior migration settings without returning database credentials."""
    if any(environment.get(name) != value for name, value in ROLLBACK_ENV_DEFAULTS.items()):
        return False
    if "GEONEMO_AGENT_MONITORING_RETENTION_DAYS" in environment:
        return False
    for domain in ("gkb", "catalog", "telemetry", "agents", "tools"):
        try:
            target = urlsplit(environment.get(f"GEONEMO_{domain.upper()}_DATABASE_URL", ""))
            if (
                target.scheme != "postgresql"
                or target.hostname != "postgres"
                or target.port != 5432
                or target.path != f"/geonemo_{domain}"
                or target.query
                or target.fragment
            ):
                return False
        except ValueError:
            return False
    return True


def capture_rollback() -> dict:
    """Read only the current production image set; retain no provider/database secrets."""
    if not HOST or run("docker", "info", "--format", "{{.Name}}") != HOST:
        raise ValueError("production rollback capture is restricted to the production host")
    images, environments = {}, {}
    for service in (
        "services-api",
        "console",
        "postgres",
        "nemo-platform",
        "phoenix",
    ):
        ids = run(
            "docker",
            "ps",
            "-q",
            "--filter",
            "label=com.docker.compose.project=geonemo-services-production",
            "--filter",
            "label=com.docker.compose.service=" + service,
        ).split()
        if len(ids) != 1:
            raise ValueError(f"rollback requires exactly one existing production {service}")
        container = json.loads(run("docker", "inspect", ids[0]))[0]
        images[SERVICE_IMAGES[service]] = resolve_image(container["Config"]["Image"], pull=False)
        environments[service] = _environment(container)
    api = environments["services-api"]
    s2 = api.get("GEONEMO_VESSEL_S2_WORKER_IMAGE", "")
    if not DIGEST_IMAGE.fullmatch(s2):
        raise ValueError("rollback requires the current immutable S2 worker")
    images["vessel-worker-s2"] = s2
    jobs_volume = environments["nemo-platform"].get("GEONEMO_NEMO_JOBS_VOLUME", "")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]+", jobs_volume):
        raise ValueError("rollback requires the production controller's owned job volume")
    sha = api.get("GEONEMO_SERVICES_GIT_SHA", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("rollback requires the current deployed Services SHA")
    return {
        "schema_version": SCHEMA,
        "main_sha": sha,
        "images": images,
        "jobs_volume": jobs_volume,
        "rollback_settings_default": rollback_settings_default(api),
    }


def rollback_program_fingerprint(image: str) -> str:
    """Fingerprint installed code and dependencies without mounting state or credentials."""
    if not DIGEST_IMAGE.fullmatch(image):
        raise ValueError("rollback fingerprint requires an immutable Services image")
    program = """
import hashlib, importlib.metadata, importlib.util, json, platform
from pathlib import Path
inventory = {}
total_bytes = 0
roots = {'deployment_configs': Path('/app/configs'),
         'extension_registry': Path('/app/extensions'),
         'skills_catalog': Path('/app/skills')}
names = ['geonemo_services', 'geonemo_services_client']
manifests = ['uv.lock', 'pyproject.toml', 'services/pyproject.toml',
             'contracts/client/pyproject.toml', 'core/mcp/pyproject.toml']
# Since the server split (phase 5, #88) the server's code is in the geonemo namespace,
# geonemo_services is an alias package, and each part has its own project file. An image
# from before the split keeps exactly its earlier inventory.
try:
    split = importlib.util.find_spec('geonemo.core') is not None
except ModuleNotFoundError:
    split = False
if split:
    names.append('geonemo')
    manifests.remove('services/pyproject.toml')
    manifests += [part + '/pyproject.toml' for part in (
        'packs/sentinel', 'packs/maritime', 'packs/clay', 'packs/nemotron',
        'reference/application/monitoring', 'reference/orchestration/agent-service')]
for name in names:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise ValueError('required installed package missing')
    locations = list(spec.submodule_search_locations)
    if len(locations) != 1:
        raise ValueError('installed package location is ambiguous')
    roots[name] = Path(locations[0])
for name, root in roots.items():
    if root.is_symlink() or not root.is_dir():
        raise ValueError('installed package root must be a regular directory')
    files = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if '__pycache__' in relative.parts or path.suffix in ('.pyc', '.pyo'):
            continue
        if path.is_symlink():
            raise ValueError('installed package contains a symbolic link')
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError('installed package contains an irregular file')
        total_bytes += path.stat().st_size
        if total_bytes > 512 * 1024**2 or len(files) >= 100000:
            raise ValueError('installed package exceeds fingerprint bounds')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024**2), b''):
                digest.update(chunk)
        files[relative.as_posix()] = digest.hexdigest()
    if not files or (name.startswith('geonemo_') and '__init__.py' not in files):
        raise ValueError('installed package inventory is incomplete')
    inventory[name] = files
for name in manifests:
    path = Path('/app') / name
    if path.is_symlink() or not path.is_file():
        raise ValueError('installed dependency provenance missing')
    inventory[name] = hashlib.sha256(path.read_bytes()).hexdigest()
dependencies = []
for distribution in importlib.metadata.distributions():
    name = distribution.metadata.get('Name')
    if not name or not distribution.version:
        raise ValueError('installed dependency identity missing')
    dependencies.append((name.lower().replace('_', '-'), distribution.version))
document = {'packages': inventory, 'dependencies': sorted(dependencies),
            'python': platform.python_version()}
print(hashlib.sha256(json.dumps(document, sort_keys=True,
                               separators=(',', ':')).encode()).hexdigest())
"""
    digest = run(
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--cpus",
        "1",
        "--memory",
        "512m",
        "--pids-limit",
        "64",
        "--entrypoint",
        "python",
        image,
        "-c",
        program,
    )
    if not SHA256.fullmatch(digest):
        raise ValueError("installed program fingerprint is invalid")
    return digest


def rollback_compatibility(
    snapshot: dict, *, registry: str, main_sha: str, worker: str | None
) -> dict:
    """Allow automatic image rollback only when stateful images and code are unchanged.

    This deliberately requires more than schema equivalence: changes to migration
    helpers, constants, dependency versions or data migrations disarm rollback.
    An incompatible receipt does not prevent deploying the current main images.
    """
    required = {"services", "postgres", "nemo-platform", "phoenix"}
    previous = snapshot.get("images", {})
    if (
        snapshot.get("schema_version") != SCHEMA
        or not re.fullmatch(r"[0-9a-f]{40}", str(snapshot.get("main_sha", "")))
        or not isinstance(previous, dict)
        or not required <= previous.keys()
        or any(not DIGEST_IMAGE.fullmatch(str(previous[name])) for name in required)
    ):
        raise ValueError("rollback compatibility requires a complete immutable prior snapshot")
    if snapshot.get("rollback_settings_default") is not True:
        return {
            "schema_version": SCHEMA,
            "status": "incompatible",
            "compatible": False,
            "reason": "previous_settings_not_default",
        }
    current = capture_images(registry, main_sha, worker)["images"]
    changed = sorted(name for name in required - {"services"} if previous[name] != current[name])
    if changed:
        return {
            "schema_version": SCHEMA,
            "status": "incompatible",
            "compatible": False,
            "reason": "stateful_images_changed",
            "changed_images": changed,
        }
    old_program = rollback_program_fingerprint(previous["services"])
    new_program = rollback_program_fingerprint(current["services"])
    compatible = old_program == new_program
    return {
        "schema_version": SCHEMA,
        "status": "compatible" if compatible else "incompatible",
        "compatible": compatible,
        "reason": "unchanged_installed_program" if compatible else "installed_program_changed",
        "previous_program_sha256": old_program,
        "current_program_sha256": new_program,
    }


def prepare_rollback(snapshot: dict, environment: Path, output: Path) -> None:
    if environment.is_symlink() or stat.S_IMODE(environment.stat().st_mode) & 0o077:
        raise ValueError("rollback environment must be a private regular file")
    if snapshot.get("schema_version") != SCHEMA or not re.fullmatch(
        r"[0-9a-f]{40}", snapshot["main_sha"]
    ):
        raise ValueError("invalid rollback image snapshot")
    image_overlay(snapshot["images"])
    if not DIGEST_IMAGE.fullmatch(snapshot["images"]["vessel-worker-s2"]):
        raise ValueError("rollback S2 worker must be immutable")
    overrides = {
        "GEONEMO_VESSEL_DETECTION_S1_ENABLED": "0",
        "GEONEMO_VESSEL_S1_WORKER_IMAGE": "",
        "GEONEMO_VESSEL_S1_LICENSE_APPROVED": "0",
        "GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED": "0",
        "GEONEMO_VESSEL_S2_WORKER_IMAGE": snapshot["images"]["vessel-worker-s2"],
        "GEONEMO_SERVICES_GIT_SHA": snapshot["main_sha"],
    }
    with output.open("x") as stream:
        os.chmod(output, 0o600)
        stream.write(environment.read_text())
        stream.write("\n")
        for key, value in overrides.items():
            stream.write(f"{key}={value}\n")


def stop_rollback_workers(snapshot: dict) -> dict:
    if (
        snapshot.get("schema_version") != SCHEMA
        or not HOST
        or run("docker", "info", "--format", "{{.Name}}") != HOST
    ):
        raise ValueError(
            "rollback worker cleanup requires a production snapshot on the production host"
        )
    ids = run(
        "docker", "ps", "-q", "--filter", "label=nmp.nvidia.com/managed_by=jobs-controller"
    ).split()
    containers = json.loads(run("docker", "inspect", *ids)) if ids else []
    stopped = []
    for container in containers:
        labels = container["Config"].get("Labels") or {}
        if re.fullmatch(
            r"geonemo-vsl-s1-[0-9a-f]{32}-[1-9][0-9]{0,2}", labels.get("nmp.nvidia.com/job_id", "")
        ) and any(
            mount.get("Name") == snapshot["jobs_volume"] for mount in container.get("Mounts", [])
        ):
            run("docker", "stop", container["Id"])
            stopped.append(container["Id"])
    return {"status": "passed", "stopped_s1_workers": stopped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    guard = commands.add_parser("guard")
    guard.add_argument("--reservation", type=Path, required=True)
    guard.add_argument("--project", required=True)
    guard.add_argument("--utility-image")
    images = commands.add_parser("images")
    images.add_argument("--registry", required=True)
    images.add_argument("--main-sha", required=True)
    images.add_argument("--worker-image")
    stage = commands.add_parser("stage")
    stage.add_argument("--source-api", required=True)
    stage.add_argument("--collection", required=True)
    stage.add_argument("--record-id", required=True)
    stage.add_argument("--root", type=Path, required=True)
    stage.add_argument("--inventory", required=True)
    stage.add_argument("--tree", required=True)
    register = commands.add_parser("register")
    register.add_argument("--stage", type=Path, required=True)
    register.add_argument("--target-api", required=True)
    register.add_argument("--project", required=True)
    register.add_argument("--media-prefix", default="0")
    configure = commands.add_parser("configure")
    configure.add_argument("--project", required=True)
    configure.add_argument("--images", type=Path, required=True)
    configure.add_argument("--stage", type=Path, action="append", required=True)
    configure.add_argument("--registry-auth", type=Path)
    configure.add_argument("--media-volume")
    configure.add_argument("--docker-gid", type=int, default=0)
    configure.add_argument("--gpu-uuid", default=GPU_UUID)
    promote = commands.add_parser("verify-promotion")
    promote.add_argument("--evidence", type=Path, required=True)
    promote.add_argument("--main-sha", required=True)
    promote.add_argument("--worker-image", required=True)
    promote.add_argument("--expected-sha256", required=True)
    for sensor in ("s1", "s2"):
        promote.add_argument(f"--{sensor}-collection")
        promote.add_argument(f"--{sensor}-record-id")
    promote_worker_command = commands.add_parser("promote-worker")
    promote_worker_command.add_argument("--registry", required=True)
    snapshot = commands.add_parser("capture-rollback")
    overlay = commands.add_parser("image-overlay")
    overlay.add_argument("--images", type=Path, required=True)
    rollback = commands.add_parser("prepare-rollback")
    rollback.add_argument("--snapshot", type=Path, required=True)
    rollback.add_argument("--environment", type=Path, required=True)
    stop = commands.add_parser("stop-rollback-workers")
    stop.add_argument("--snapshot", type=Path, required=True)
    compatibility = commands.add_parser("rollback-compatibility")
    compatibility.add_argument("--snapshot", type=Path, required=True)
    compatibility.add_argument("--registry", required=True)
    compatibility.add_argument("--main-sha", required=True)
    compatibility.add_argument("--worker-image")
    for command in (
        guard,
        images,
        stage,
        register,
        configure,
        promote,
        promote_worker_command,
        snapshot,
        overlay,
        rollback,
        stop,
        compatibility,
    ):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "guard":
        result = gpu_guard(args.reservation, args.project, args.utility_image)
    elif args.command == "images":
        result = capture_images(args.registry, args.main_sha, args.worker_image)
    elif args.command == "stage":
        result = stage_product(
            args.source_api,
            args.collection,
            args.record_id,
            args.root,
            inventory=args.inventory,
            tree=args.tree,
        )
    elif args.command == "register":
        result = register_product(
            read_json(args.stage), args.target_api, args.project, args.media_prefix
        )
    elif args.command == "promote-worker":
        result = promote_worker(args.registry)
    elif args.command == "capture-rollback":
        result = capture_rollback()
    elif args.command == "image-overlay":
        result = image_overlay(read_json(args.images)["images"])
    elif args.command == "prepare-rollback":
        prepare_rollback(read_json(args.snapshot), args.environment, args.output)
        return
    elif args.command == "stop-rollback-workers":
        result = stop_rollback_workers(read_json(args.snapshot))
    elif args.command == "rollback-compatibility":
        result = rollback_compatibility(
            read_json(args.snapshot),
            registry=args.registry,
            main_sha=args.main_sha,
            worker=args.worker_image,
        )
    elif args.command == "verify-promotion":
        if (
            not SHA256.fullmatch(args.expected_sha256)
            or file_identity(args.evidence)["sha256"] != args.expected_sha256
        ):
            raise ValueError("acceptance evidence hash differs from the approved release")
        result = validate_promotion(
            read_json(args.evidence),
            main_sha=args.main_sha,
            worker=args.worker_image,
            canaries={
                "sentinel-" + sensor[-1]: {
                    "collection": getattr(args, sensor + "_collection"),
                    "record_id": getattr(args, sensor + "_record_id"),
                }
                for sensor in ("s1", "s2")
                if getattr(args, sensor + "_collection") or getattr(args, sensor + "_record_id")
            },
        )
    else:
        configure_stack(
            args.output,
            args.project,
            read_json(args.images),
            [read_json(path) for path in args.stage],
            args.registry_auth,
            media_volume=args.media_volume,
            docker_gid=args.docker_gid,
            gpu_uuid=args.gpu_uuid,
        )
        return
    write_json(args.output, result)


if __name__ == "__main__":
    main()
