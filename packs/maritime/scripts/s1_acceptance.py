#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-scene acceptance against an explicitly isolated Services stack."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from geonemo.client import GeoNeMoClient
from geonemo.client.errors import ServicesClientError
from geonemo.client.media import ProductManifest
from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionClient,
)
from s1_release import (
    SCHEMA,
    file_identity,
    media_discovery,
    preserved_manifest_pages,
    read_json,
    write_json,
)

S1_SAFE = "S1C_IW_GRDH_1SDV_20260809T022248_20260809T022313_008912_011ADB_7BFC_COG.SAFE"
S1_INVENTORY = "2e3a2db6e40f9325f7a1543e190be8810967d3248fd38db121c52d5fc531f129"
S1_TREE = "6fd1cc10c5a8e4f5781b3858946eae334d671e70b9312a16427653a8cd25dffa"


class AcceptanceClient(GeoNeMoClient):
    """The toolkit client plus the maritime pack's vessel detection area."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.vessel_detection = VesselDetectionClient(transport=self.transport)


def exact_pages(client, run_id: str) -> list[dict]:
    pages, cursors, candidates = [], set(), set()
    cursor = None
    while True:
        page = client.vessel_detection.get_result(run_id, cursor=cursor, limit=200).model_dump(
            mode="json"
        )
        if pages and {k: v for k, v in page.items() if k not in {"detections", "next_cursor"}} != {
            k: v for k, v in pages[0].items() if k not in {"detections", "next_cursor"}
        }:
            raise ValueError("result identity changed across pages")
        if page["run_id"] != run_id:
            raise ValueError("result run identity changed")
        for item in page["detections"]:
            if item["id"] in candidates:
                raise ValueError("duplicate result candidate")
            candidates.add(item["id"])
        pages.append(page)
        cursor = page["next_cursor"]
        if cursor is None:
            break
        if cursor in cursors or len(pages) >= 250:
            raise ValueError("unbounded result pagination")
        cursors.add(cursor)
    if len(candidates) != pages[0]["total"]:
        raise ValueError("complete result count mismatch")
    return pages


def verify_report(directory: Path, *, pages: list[dict], staging: Path) -> dict:
    manifest = read_json(directory / "manifest.json")
    if manifest["run_id"] != pages[0]["run_id"] or manifest["source"] != pages[0]["source"]:
        raise ValueError("report source differs from the complete detector result")
    if manifest["counts"]["table_candidates"] != pages[0]["total"]:
        raise ValueError("report table does not cover every candidate")
    checked = []
    for artifact in manifest["artifacts"]:
        path = staging / artifact["file"]
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("report artifact escaped its output directory")
        identity = file_identity(path)
        if identity["sha256"] != artifact["sha256"] or identity["byte_size"] > 384 * 1024**2:
            raise ValueError("report artifact hash or size mismatch")
        checked.append({"name": path.name, **identity})
    if sum(item["byte_size"] for item in checked) > 512 * 1024**2:
        raise ValueError("report exceeded the combined artifact limit")
    html = (directory / "report.html").read_text()
    match = re.search(
        r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S
    )
    if not match:
        raise ValueError("report omitted its searchable findings data")
    data = json.loads(match[1])
    expected = [item for page in pages for item in page["detections"]]
    actual = (
        [{key: item[key] for key in expected[0]} for item in data["detections"]] if expected else []
    )
    if actual != expected or len(data["detections"]) != len(expected):
        raise ValueError("report changed or dropped a detector candidate")
    return {
        "status": "passed",
        "run_id": pages[0]["run_id"],
        "artifacts": checked,
        "manifest": file_identity(directory / "manifest.json"),
    }


def local_report(client, stage: dict, pages: list[dict], output: Path, skills_root: Path) -> dict:
    manifest = ProductManifest.model_validate(stage["manifest"])
    discovery = media_discovery(client)
    original_manifest_pages = preserved_manifest_pages(client, manifest)
    run_source = pages[0]["source"]
    if (
        run_source["canonical_product_name"],
        run_source["inventory_sha256"],
        run_source["tree_sha256"],
    ) != (
        manifest.canonical_safe_name,
        manifest.inventory_sha256,
        manifest.tree_sha256,
    ):
        raise ValueError("result source differs from staged imagery")
    vv = [
        item for item in manifest.files if item.role == "measurement" and item.polarization == "VV"
    ]
    annotation = [
        item for item in manifest.files if item.role == "annotation" and item.polarization == "VV"
    ]
    if len(vv) != 1 or len(annotation) != 1:
        raise ValueError("VV measurement and annotation association is ambiguous")
    inspection = client.media.inspect(manifest.collection, manifest.record_id, asset=vv[0].id)
    if (
        inspection.collection,
        inspection.record_id,
        inspection.selected_asset_id,
    ) != (
        manifest.collection,
        manifest.record_id,
        vv[0].id,
    ) or inspection.georeferencing.method not in {
        "affine_crs",
        "embedded_gcps",
        "safe_annotation_gcps",
    }:
        raise ValueError("VV inspection does not identify the exact supported source asset")
    workspace = output / "local"
    workspace.mkdir(mode=0o700)
    receipts = []
    for asset, name in [(vv[0], "vv.tiff"), (annotation[0], "annotation.xml")]:
        receipt = client.media.download_to(
            manifest.collection,
            manifest.record_id,
            workspace / name,
            asset=asset.id,
            expected_byte_size=asset.byte_size,
            expected_sha256=asset.sha256,
            expected_inventory_sha256=manifest.inventory_sha256,
            expected_safe_relative_path=asset.safe_relative_path,
        )
        receipts.append(receipt.model_dump(mode="json"))
    payload = {
        "result_pages": pages,
        "bands": [
            {
                "band": "VV",
                "collection": manifest.collection,
                "record_id": manifest.record_id,
                "asset_id": vv[0].id,
                "media_contract_version": manifest.contract_version,
                "media_type": "image/tiff",
                "media_role": "source",
                "georeferencing_method": inspection.georeferencing.method,
                "file": "vv.tiff",
                "sha256": vv[0].sha256,
                "annotation": {
                    "file": "annotation.xml",
                    "sha256": annotation[0].sha256,
                    "asset_id": annotation[0].id,
                },
            }
        ],
    }
    write_json(workspace / "inputs.json", payload)
    write_json(
        workspace / "receipts.json",
        {
            "manifest": stage["manifest"],
            "manifest_pages": original_manifest_pages,
            "discovery": discovery,
            "inspection": inspection.model_dump(mode="json"),
            "downloads": receipts,
        },
    )
    renderer = skills_root / "geonemo-sentinel-1-vessel-detection/scripts/render_vessel_report.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(renderer),
            "render",
            "--staging-dir",
            str(workspace),
            "--output-dir",
            "report",
        ],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    response = json.loads(completed.stdout)
    if response.get("status") != "complete":
        raise ValueError("local renderer did not complete")
    result = verify_report(workspace / "report", pages=pages, staging=workspace)
    result["renderer"] = file_identity(renderer)
    return result


def hosted_report(client, run_id: str, output: Path) -> dict:
    report = client.vessel_detection.render_report(run_id)
    cache = client.vessel_detection.render_report(run_id)
    if (
        not cache.cached
        or cache.manifest_sha256 != report.manifest_sha256
        or cache.resources != report.resources
    ):
        raise ValueError("report cache changed the verified artifact set")
    directory = output / "hosted"
    directory.mkdir()
    resources = []
    total = 0
    for resource in report.resources:
        data = client.vessel_detection.get_report_artifact(run_id, resource.name)
        if len(data) != resource.byte_size or hashlib.sha256(data).hexdigest() != resource.sha256:
            raise ValueError("hosted artifact hash or size mismatch")
        total += len(data)
        if len(data) > 384 * 1024**2 or total > 512 * 1024**2:
            raise ValueError("hosted report exceeded artifact bounds")
        (directory / resource.name).write_bytes(data)
        resources.append(resource.model_dump(mode="json"))
    write_json(output / "hosted-report.json", report.model_dump(mode="json"))
    return {"status": "passed", "run_id": run_id, "cache_verified": True, "resources": resources}


def load_canary():
    path = Path(__file__).with_name("canary-production-mcp.py")
    if not path.exists():  # in the repository, not the server image
        path = Path(__file__).resolve().parents[3] / "deploy/production/canary-production-mcp.py"
    spec = importlib.util.spec_from_file_location("s1_release_canary", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_target(client, project: str) -> None:
    discovery = client.discover_console()
    if discovery.environment != "isolated-development" or discovery.server_identity != project:
        raise ValueError("real-scene acceptance requires the selected isolated stack")


def source_change_check(client, stage: dict, reference, key: str) -> dict:
    selected = [
        item
        for item in stage["manifest"]["files"]
        if item["role"] == "calibration" and item["polarization"] == "VV"
    ]
    if len(selected) != 1:
        raise ValueError("source fault check requires the exact VV calibration asset")
    item = selected[0]
    path = (
        Path(stage["media_root"])
        / stage["manifest"]["canonical_safe_name"]
        / item["safe_relative_path"]
    )
    if path.is_symlink() or file_identity(path) != {
        "byte_size": item["byte_size"],
        "sha256": item["sha256"],
    }:
        raise ValueError("source fault check requires unchanged staged bytes")
    original = path.read_bytes()
    try:
        path.chmod(0o644)
        path.write_bytes(original + b"\n")
        rejected = client.vessel_detection.start_sentinel1(
            reference, idempotency_key=key + "-source-change"
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            status = client.vessel_detection.get_status(rejected.id)
            if status.status.value == "failed":
                if status.error is None or status.error.code != "SOURCE_CHANGED":
                    raise ValueError("modified source did not fail with SOURCE_CHANGED")
                return {
                    "status": "passed",
                    "run_id": rejected.id,
                    "expected_failure": status.model_dump(mode="json"),
                }
            if status.status.value in {"running", "succeeded", "cancelled"}:
                raise ValueError("modified source escaped pre-dispatch validation")
            time.sleep(5)
        raise TimeoutError("source-change rejection exceeded its deadline")
    finally:
        path.write_bytes(original)
        path.chmod(0o444)
        if file_identity(path) != {"byte_size": item["byte_size"], "sha256": item["sha256"]}:
            raise ValueError("source fault recovery failed to restore the original bytes")


def renderer_fault_check(args) -> None:
    workflow = read_json(args.workflow)
    with AcceptanceClient(args.api, project_id=args.project, timeout=630) as client:
        validate_target(client, args.project)
        run_id = workflow["run_id"]
        expected = read_json(args.workflow.parent / "result-pages.json")
        if args.phase == "renderer-fault":
            try:
                client.vessel_detection.render_report(run_id)
            except ServicesClientError as error:
                if error.status_code != 503:
                    raise ValueError("renderer fault produced an unexpected API failure") from error
            else:
                raise ValueError("missing renderer unexpectedly succeeded")
            if (
                client.vessel_detection.get_status(run_id).status.value != "succeeded"
                or exact_pages(client, run_id) != expected
            ):
                raise ValueError("renderer failure changed the completed detector result")
            write_json(
                args.output,
                {
                    "status": "passed",
                    "run_id": run_id,
                    "renderer_http_status": 503,
                    "detector_result_unchanged": True,
                },
            )
        else:
            report = client.vessel_detection.render_report(run_id)
            previous = read_json(args.workflow.parent / "hosted-report.json")
            if not report.cached or report.manifest_sha256 != previous["manifest_sha256"]:
                raise ValueError("renderer recovery did not reuse the intact hosted report")
            workflow["checks"]["lifecycle"]["renderer_fault"] = read_json(args.output)
            workflow["checks"]["lifecycle"]["renderer_recovery_cached"] = True
            args.workflow.write_text(json.dumps(workflow, sort_keys=True) + "\n")


def run_acceptance(args) -> None:
    images = read_json(args.images)
    stage = read_json(args.s1_stage)
    s2 = read_json(args.s2_stage)
    source = stage["manifest"]
    if (source["canonical_safe_name"], source["inventory_sha256"], source["tree_sha256"]) != (
        S1_SAFE,
        S1_INVENTORY,
        S1_TREE,
    ):
        raise ValueError("S1 release acceptance requires the approved existing collection scene")
    with AcceptanceClient(args.api, project_id=args.project, timeout=630) as client:
        validate_target(client, args.project)
        reference = CollectionRecordRef(
            collection=source["collection"], record_id=source["record_id"]
        )
        key = f"production-s1-canary-{images['main_sha']}"
        started = client.vessel_detection.start_sentinel1(reference, idempotency_key=key)
        if args.phase == "start":
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                status = client.vessel_detection.get_status(started.id)
                if status.status.value == "running":
                    write_json(args.output, status.model_dump(mode="json"))
                    return
                if status.status.value in {"succeeded", "failed", "cancelled"}:
                    raise ValueError("run became terminal before the in-flight restart check")
                time.sleep(5)
            raise TimeoutError("run did not enter running status before restart deadline")
        args.output.mkdir(mode=0o700)
        canary = load_canary()
        checks = {}
        for sensor, selected in (("sentinel-1", stage), ("sentinel-2", s2)):
            result = asyncio.run(
                canary.check(
                    args.mcp,
                    selected["manifest"]["collection"],
                    selected["manifest"]["record_id"],
                    images["main_sha"],
                    max_polls=720,
                    poll_interval=5,
                    sensor=sensor,
                    all_results=True,
                )
            )
            write_json(args.output / (sensor + "-canary.json"), result)
            checks["s1_canary" if sensor == "sentinel-1" else "s2_canary"] = result
        if client.vessel_detection.start_sentinel1(reference, idempotency_key=key).id != started.id:
            raise ValueError("idempotent start changed its run identity")
        pages = exact_pages(client, started.id)
        if pages[0]["provenance"]["worker_image"] != images["images"]["vessel-worker-s1"]:
            raise ValueError("inference did not use the accepted worker digest")
        if pages[0]["provenance"]["preprocessing_profile"] != "native-grid-calibration-noise-v2":
            raise ValueError("real inference used an unexpected preprocessing profile")
        write_json(args.output / "result-pages.json", pages)
        checks["artifacts"] = hosted_report(client, started.id, args.output)
        checks["local_report"] = local_report(client, stage, pages, args.output, args.skills_root)
        cancelled = client.vessel_detection.start_sentinel1(
            reference, idempotency_key=key + "-cancellation"
        )
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            status = client.vessel_detection.get_status(cancelled.id)
            if status.status.value == "running":
                break
            if status.status.value in {"succeeded", "failed", "cancelled"}:
                raise ValueError("cancellation drill became terminal before running")
            time.sleep(5)
        else:
            raise TimeoutError("cancellation drill did not enter running status")
        client.vessel_detection.cancel(cancelled.id)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            status = client.vessel_detection.get_status(cancelled.id)
            if status.status.value == "cancelled":
                break
            if status.status.value in {"succeeded", "failed"}:
                raise ValueError("cancellation drill did not end cancelled")
            time.sleep(5)
        else:
            raise TimeoutError("cancellation drill exceeded its deadline")
        checks["lifecycle"] = {
            "status": "passed",
            "idempotent_run": started.id,
            "cancelled_run": cancelled.id,
            "cancel_requested_while_running": True,
            "restart": read_json(args.restart),
            "source_change": source_change_check(client, stage, reference, key),
        }
        if checks["lifecycle"]["restart"].get("status") != "passed":
            raise ValueError("in-flight controller restart check did not pass")
        write_json(
            args.output / "workflow.json",
            {
                "schema_version": SCHEMA,
                "main_sha": images["main_sha"],
                "run_id": started.id,
                "checks": checks,
            },
        )


def finalize(images: dict, workflow: dict, extra: dict[str, dict]) -> dict:
    checks = {**workflow["checks"], **extra}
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
    if set(checks) != required or any(item.get("status") != "passed" for item in checks.values()):
        raise ValueError("release evidence is incomplete; no passed manifest can be published")
    if workflow["main_sha"] != images["main_sha"]:
        raise ValueError("workflow was tested against another Services commit")
    summary = {
        name: {
            "status": "passed",
            "file": "checks/" + name + ".json",
            "sha256": hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest(),
        }
        for name, value in checks.items()
    }
    return {
        "schema_version": SCHEMA,
        "status": "passed",
        "main_sha": images["main_sha"],
        "images": images["images"],
        "run_id": workflow["run_id"],
        "canaries": {
            sensor: workflow["checks"][key]["source"]
            for sensor, key in (("sentinel-1", "s1_canary"), ("sentinel-2", "s2_canary"))
        },
        "checks": summary,
    }


def finish(args) -> None:
    images, workflow = read_json(args.images), read_json(args.workflow)
    extra = dict(item.split("=", 1) for item in args.check)
    checks = {name: read_json(Path(path)) for name, path in extra.items()}
    evidence = finalize(images, workflow, checks)
    directory = args.output.parent / "checks"
    directory.mkdir(exist_ok=False)
    for name, value in {**workflow["checks"], **checks}.items():
        write_json(directory / (name + ".json"), value)
        evidence["checks"][name]["sha256"] = file_identity(directory / (name + ".json"))["sha256"]
    write_json(args.output, evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:18000")
    parser.add_argument("--mcp", default="http://127.0.0.1:18200/mcp")
    parser.add_argument("--project", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--s1-stage", type=Path)
    parser.add_argument("--s2-stage", type=Path)
    parser.add_argument("--skills-root", type=Path, default=Path("/app/skills"))
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--workflow", type=Path)
    parser.add_argument("--check", action="append", default=[])
    parser.add_argument(
        "--phase",
        choices=("start", "verify", "finalize", "renderer-fault", "renderer-recovered"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase in {"renderer-fault", "renderer-recovered"}:
        if not args.workflow:
            parser.error("--workflow is required for the renderer fault check")
        renderer_fault_check(args)
        return
    if args.phase == "finalize":
        if not args.workflow:
            parser.error("--workflow and passed acceptance checks are required")
        finish(args)
        return
    if not args.s1_stage or not args.s2_stage:
        parser.error("both staged sensor products are required")
    if args.phase == "verify" and not args.restart:
        parser.error("--restart evidence is required for verification")
    run_acceptance(args)


if __name__ == "__main__":
    main()
