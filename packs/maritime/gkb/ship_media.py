# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage saved finding imagery through the media service layer that HTTP also uses.

The host calls the paginated manifest, inspection, and download services in process.
The offline renderer receives only staged files and portable receipts.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from geonemo.client.media import _record_path_id
from geonemo.knowledge.media_service import (
    download_media,
    inspect_media,
    media_capability,
)
from geonemo.packs.maritime.client.ship import digest
from geonemo.packs.maritime.vessel_detection.visual_report import VesselVisualReportError
from geonemo.packs.sentinel.product_manifest import product_manifest_page


def stage_media(
    runtime: Any, source: dict[str, Any], staging: Path, *, sensor: str = "sentinel-2"
) -> tuple[list[dict], dict]:
    import time

    deadline = time.monotonic() + runtime.settings.vessel_report_timeout_seconds

    def check_timeout():
        if time.monotonic() > deadline:
            raise VesselVisualReportError(
                "RENDER_TIMEOUT", "media staging timed out", retryable=True
            )

    try:
        capability = media_capability(runtime)
        if not capability["available"]:
            raise VesselVisualReportError("MEDIA_DISABLED", "collection media is unavailable")
        record = _record_path_id(source["record_id"])
        files, pages, seen = [], [], set()
        cursor = None
        reference = None
        while True:
            check_timeout()
            page = product_manifest_page(
                runtime, source["collection"], record, limit=100, cursor=cursor
            ).model_dump(mode="json")
            metadata = {k: v for k, v in page.items() if k not in {"files", "next_cursor"}}
            if reference is not None and metadata != reference:
                raise VesselVisualReportError(
                    "SOURCE_CHANGED", "media manifest changed during pagination"
                )
            reference = metadata
            pages.append(digest(page))
            files.extend(page["files"])
            cursor = page["next_cursor"]
            if cursor is None:
                break
            if cursor in seen or len(pages) > 41:
                raise VesselVisualReportError(
                    "INVALID_PAGINATION", "media manifest pagination is inconsistent"
                )
            seen.add(cursor)
        assert reference is not None
        expected = {
            "collection": reference["collection"],
            "record_id": reference["record_id"],
            "product_type": reference["product_type"],
            "canonical_product_name": reference["canonical_safe_name"],
            "inventory_sha256": reference["inventory_sha256"],
            "tree_sha256": reference["tree_sha256"],
        }
        if (
            expected != source
            or len(files) != reference["total_files"]
            or len({item["id"] for item in files}) != len(files)
        ):
            raise VesselVisualReportError(
                "SOURCE_CHANGED", "complete media manifest does not match the saved source"
            )
        selected = {}
        s1 = sensor == "sentinel-1"
        for band in ("VV",) if s1 else ("B04", "B03", "B02"):
            matches = [
                item
                for item in files
                if item["role"] == "measurement"
                and (
                    item.get("polarization") == band
                    if s1
                    else item.get("spectral_band") == band and item.get("resolution_m") == 10
                )
            ]
            if len(matches) != 1:
                raise VesselVisualReportError(
                    "AMBIGUOUS_BAND" if matches else "MISSING_BAND",
                    f"exactly one {band} measurement is required",
                )
            selected[band] = matches[0]
        if s1:
            annotations = [
                item
                for item in files
                if item["role"] == "annotation" and item.get("polarization") == "VV"
            ]
            if len(annotations) != 1:
                raise VesselVisualReportError(
                    "AMBIGUOUS_ANNOTATION" if annotations else "MISSING_ANNOTATION",
                    "exactly one VV annotation is required",
                )
            selected["annotation-vv"] = annotations[0]
        if (
            sum(item["byte_size"] for item in selected.values())
            > runtime.settings.vessel_report_max_source_bytes
        ):
            raise VesselVisualReportError(
                "SOURCE_LIMIT_EXCEEDED", "source assets exceed the staging limit"
            )
        bands, inspections, downloads = [], [], []
        for band, asset in selected.items():
            annotation = band == "annotation-vv"
            inspection = None
            method = None
            if not annotation:
                inspection = inspect_media(
                    runtime, source["collection"], record, asset=asset["id"]
                ).model_dump(mode="json")
                method = inspection["georeferencing"]["method"]
                allowed = (
                    {"affine_crs", "embedded_gcps", "safe_annotation_gcps"}
                    if s1
                    else {"affine_crs"}
                )
                if (
                    inspection["selected_asset_id"] != asset["id"]
                    or inspection["record_id"] != source["record_id"]
                    or inspection["collection"] != source["collection"]
                    or inspection["byte_size"] != asset["byte_size"]
                    or method not in allowed
                ):
                    raise VesselVisualReportError(
                        "SOURCE_CHANGED", "media inspection does not match the selected source"
                    )
                pixel_limit = (
                    getattr(
                        runtime.settings,
                        "vessel_s1_report_max_source_pixels",
                        runtime.settings.vessel_report_max_source_pixels,
                    )
                    if s1
                    else runtime.settings.vessel_report_max_source_pixels
                )
                if inspection["width"] * inspection["height"] > pixel_limit:
                    raise VesselVisualReportError(
                        "SOURCE_PIXEL_LIMIT_EXCEEDED", "source raster exceeds the pixel limit"
                    )
            suffix = (
                ".xml"
                if annotation
                else {"image/jp2": ".jp2", "image/tiff": ".tif", "image/geotiff": ".tif"}.get(
                    asset["media_type"]
                )
            )
            if suffix is None:
                raise VesselVisualReportError("INVALID_RASTER", "asset media type is unsupported")
            target = staging / (band + suffix)
            verified = {
                "asset_id": asset["id"],
                **({"polarization": "VV"} if s1 else {"spectral_band": band}),
                "semantic_role": asset["role"],
                **({} if s1 else {"resolution_m": asset["resolution_m"]}),
                "sha256": asset["sha256"],
                "byte_size": asset["byte_size"],
            }
            if inspection is not None:
                inspections.append({**verified, "receipt_sha256": digest(inspection)})
            else:
                # XML is inspected by the bounded renderer, not the raster inspection API.
                # Bind its staged identity to the authoritative manifest declaration.
                inspections.append(
                    {**verified, "receipt_sha256": digest(asset), "receipt_source": "manifest"}
                )
            sha, received, ranges = hashlib.sha256(), 0, []
            chunk_limit = min(runtime.settings.max_manifest_media_download_bytes, 16 * 1024 * 1024)
            with target.open("xb") as outgoing:
                while received < asset["byte_size"]:
                    check_timeout()
                    start = received
                    end = min(start + chunk_limit, asset["byte_size"]) - 1
                    response = download_media(
                        runtime,
                        source["collection"],
                        record,
                        range_header=f"bytes={start}-{end}",
                        asset=asset["id"],
                    )
                    headers = response.headers
                    if (
                        response.status_code != 206
                        or headers.get("x-geonemo-media-role") != "manifest"
                        or headers.get("x-geonemo-media-asset") != asset["id"]
                        or headers.get("x-geonemo-asset-sha256") != asset["sha256"]
                        or headers.get("x-geonemo-safe-inventory-sha256")
                        != source["inventory_sha256"]
                        or headers.get("content-range")
                        != f"bytes {start}-{end}/{asset['byte_size']}"
                        or int(headers.get("content-length", -1)) != end - start + 1
                    ):
                        raise VesselVisualReportError(
                            "SOURCE_CHANGED", "media download identity or HTTP role mismatch"
                        )

                    async def consume(response=response, end=end, sha=sha) -> None:
                        nonlocal received
                        async for chunk in response.body_iterator:
                            if not isinstance(chunk, bytes) or received + len(chunk) > end + 1:
                                raise VesselVisualReportError(
                                    "SOURCE_CHANGED", "media download exceeds its declared range"
                                )
                            outgoing.write(chunk)
                            sha.update(chunk)
                            received += len(chunk)

                    asyncio.run(consume())
                    if received != end + 1:
                        raise VesselVisualReportError(
                            "SOURCE_CHANGED", "media download was partial"
                        )
                    ranges.append(digest(dict(headers)))
            if received != asset["byte_size"] or sha.hexdigest() != asset["sha256"]:
                raise VesselVisualReportError("SOURCE_CHANGED", "media download checksum mismatch")
            downloads.append({**verified, "http_role": "manifest", "range_receipt_sha256": ranges})
            if annotation:
                bands[0]["annotation"] = {
                    "file": target.name,
                    "sha256": asset["sha256"],
                    "asset_id": asset["id"],
                }
                continue
            bands.append(
                {
                    "band": band,
                    "collection": source["collection"],
                    "record_id": source["record_id"],
                    "asset_id": asset["id"],
                    "media_contract_version": reference["contract_version"],
                    "media_type": asset["media_type"],
                    "media_role": "source",
                    "georeferencing_method": method,
                    "file": target.name,
                    "sha256": asset["sha256"],
                }
            )
        return bands, {
            "discovery": {
                "media_contract_version": reference["contract_version"],
                "receipt_sha256": digest(capability),
            },
            "manifest": {
                "source": source,
                "complete": True,
                "page_sha256": pages,
                "total_files": len(files),
            },
            "inspection": inspections,
            "downloads": downloads,
        }
    except HTTPException as exc:
        raise VesselVisualReportError(
            "MEDIA_UNAVAILABLE",
            "verified collection media is unavailable",
            retryable=exc.status_code >= 500,
        ) from exc
