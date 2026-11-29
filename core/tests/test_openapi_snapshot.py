# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checked-in API description is the reviewed public v1 contract."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from geonemo.core.api.app import create_app
from geonemo.core.parts import part_names

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contracts" / "openapi" / "v1.json"


def _every_default_part() -> bool:
    # The parts this checkout's parts list names (deploy/development/parts.yaml).
    for name in part_names()[0]:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            return False
    return True


def test_openapi_v1_snapshot_matches_application() -> None:
    snapshot = json.loads(CONTRACT.read_text(encoding="utf-8"))
    served = create_app().openapi()
    if _every_default_part():
        # The contract is the server with the parts that ship.
        assert snapshot == served
        return
    # Without some optional parts the server serves part of the contract, unchanged
    # (design section 2.7).
    assert {key: value for key, value in served.items() if key not in {"paths", "components"}} == {
        key: value for key, value in snapshot.items() if key not in {"paths", "components"}
    }
    assert served["paths"]
    for path, operations in served["paths"].items():
        assert snapshot["paths"].get(path) == operations, path
    for section, entries in served.get("components", {}).items():
        for name, value in entries.items():
            assert snapshot["components"][section].get(name) == value, (section, name)


def test_openapi_v1_has_no_remote_administration() -> None:
    snapshot = json.loads(CONTRACT.read_text(encoding="utf-8"))
    forbidden = {"admin", "backup", "delete", "migrate", "reconcile", "reset", "restore"}
    for path, operations in snapshot["paths"].items():
        assert not forbidden.intersection(path.casefold().replace("-", "/").split("/"))
        # Owner metadata removal never deletes catalog, vectors, reports, or credentials.
        assert "delete" not in operations or path in {
            "/v1/auth/tokens/{token_id}",
            "/v1/embedding-setups/{setup_id}",
        }


def test_operational_api_success_responses_are_concrete_schemas() -> None:
    snapshot = create_app().openapi()
    prefixes = ("/v1/gkb", "/v1/telemetry", "/v1/health", "/v1/status")
    for path, methods in snapshot["paths"].items():
        if not path.startswith(prefixes):
            continue
        for method, operation in methods.items():
            if method not in {"get", "post"}:
                continue
            for code, response in operation["responses"].items():
                if not code.startswith("2"):
                    continue
                if path.endswith(
                    (
                        "/ship-visualization/artifacts/{name}",
                        "/ship-visualization/tiles/{revision}/{z}/{x}/{y}",
                    )
                ):
                    for media in response["content"].values():
                        assert media["schema"] == {"type": "string", "format": "binary"}
                    assert "X-GeoNemo-Artifact-SHA256" in response["headers"]
                else:
                    schema = response["content"]["application/json"]["schema"]
                    assert schema and "$ref" in schema


def test_media_openapi_has_typed_inspection_and_binary_provenance() -> None:
    snapshot = create_app().openapi()
    prefix = "/v1/media/records/{collection}/{record_id}"
    inspection = snapshot["paths"][f"{prefix}/inspect"]["get"]["responses"]["200"]
    assert inspection["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/MediaInspection"
    }
    for suffix, status, media_type in (
        ("/preview", "200", "image/jpeg"),
        ("/tiles/{z}/{x}/{y}", "200", "image/png"),
        ("/download", "206", "application/octet-stream"),
        ("/georeferenced-window", "200", "image/tiff"),
    ):
        response = snapshot["paths"][f"{prefix}{suffix}"]["get"]["responses"][status]
        assert "application/json" not in response["content"]
        assert response["content"][media_type]["schema"] == {
            "type": "string",
            "format": "binary",
        }
        assert "X-GeoNemo-Media-Asset" in response["headers"]
        assert "X-GeoNemo-Media-Role" in response["headers"]
    download = snapshot["paths"][f"{prefix}/download"]["get"]["responses"]["206"]
    assert "Content-Range" in download["headers"]
    assert "Content-Disposition" in download["headers"]
    georeferenced = snapshot["paths"][f"{prefix}/georeferenced-window"]["get"]["responses"]["200"]
    assert "X-GeoNemo-Media-Georeferencing" in georeferenced["headers"]
    assert snapshot["paths"][f"{prefix}/pixel"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"] == {"$ref": "#/components/schemas/MediaPixel"}
    assert snapshot["paths"][f"{prefix}/histogram"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"] == {"$ref": "#/components/schemas/MediaHistogram"}


def test_openapi_v1_operations_have_summaries_and_path_parameter_descriptions() -> None:
    snapshot = json.loads(CONTRACT.read_text(encoding="utf-8"))
    for path, operations in snapshot["paths"].items():
        for method, operation in operations.items():
            if not isinstance(operation, dict):
                continue
            summary = operation.get("summary", "")
            # FastAPI's fallback is the function name in Title Case; summaries are sentences.
            assert summary and not (summary.istitle() and len(summary.split()) > 1), (
                method,
                path,
                summary,
            )
            for parameter in operation.get("parameters", []):
                if parameter.get("in") == "path":
                    assert parameter.get("description"), (method, path, parameter["name"])
