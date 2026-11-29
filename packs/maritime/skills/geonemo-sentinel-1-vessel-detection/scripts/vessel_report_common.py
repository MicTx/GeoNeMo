# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared offline vessel-result validation, markers and findings viewer.

Identical copies are shipped in both sensor packages to keep each install standalone.
The package tests require the copies to remain byte-identical.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
from pathlib import Path
from typing import Any

from PIL import ImageDraw

MARKER_WIDTH = 3
MAX_TOTAL_DETECTIONS = 50_000
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class InputError(ValueError):
    pass


def canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError) as exc:
        raise InputError("input must contain finite JSON values") from exc


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require_text(value: Any, label: str, maximum: int = 4096) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise InputError(f"{label} is invalid")
    return value.strip()


def finite_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise InputError(f"{label} must be a finite number")
    return float(value)


def parse_pages(value: Any, sensor: str = "sentinel-2") -> dict[str, Any]:
    if not isinstance(value, list) or not value:
        raise InputError("result_pages must be a non-empty array")
    pages: list[dict[str, Any]] = []
    detections: list[dict[str, Any]] = []
    seen: set[str] = set()
    reference: dict[str, Any] | None = None
    page_hashes: list[str] = []
    shared_keys = (
        "run_id",
        "sensor",
        "source",
        "total",
        "limitations",
        "provenance",
        "completed_at",
    )
    for page_index, page in enumerate(value):
        label = f"result_pages[{page_index}]"
        if not isinstance(page, dict):
            raise InputError(f"{label} must be an object")
        required = {
            "schema_version",
            "run_id",
            "sensor",
            "source",
            "detections",
            "total",
            "next_cursor",
            "limitations",
            "provenance",
            "completed_at",
        }
        if set(page) != required:
            raise InputError(
                f"{label} must be an exact vessel-detection-result/v1 page"
            )
        if (
            page["schema_version"] != "vessel-detection-result/v1"
            or page["sensor"] != sensor
        ):
            raise InputError(
                f"{label} is not a {sensor} vessel-detection-result/v1 page"
            )
        if (
            not isinstance(page["total"], int)
            or isinstance(page["total"], bool)
            or not 0 <= page["total"] <= MAX_TOTAL_DETECTIONS
        ):
            raise InputError(f"{label}.total is invalid")
        if not isinstance(page["detections"], list):
            raise InputError(f"{label}.detections must be an array")
        if not isinstance(page["limitations"], list) or not all(
            isinstance(item, str) for item in page["limitations"]
        ):
            raise InputError(f"{label}.limitations must be an array of strings")
        source = page["source"]
        if not isinstance(source, dict):
            raise InputError(f"{label}.source must be an object")
        for key in (
            "collection",
            "record_id",
            "product_type",
            "canonical_product_name",
            "inventory_sha256",
            "tree_sha256",
        ):
            require_text(source.get(key), f"{label}.source.{key}")
        for key in ("inventory_sha256", "tree_sha256"):
            if not SHA256.fullmatch(source[key]):
                raise InputError(f"{label}.source.{key} must be a lowercase SHA-256")
        if reference is None:
            reference = page
        elif any(
            canonical(page[key]) != canonical(reference[key]) for key in shared_keys
        ):
            raise InputError(f"{label} does not match the first result page")
        cursor = page["next_cursor"]
        if page_index < len(value) - 1:
            require_text(cursor, f"{label}.next_cursor", 512)
        elif cursor is not None:
            raise InputError("the final result page must have next_cursor null")
        for detection_index, detection in enumerate(page["detections"]):
            detection_label = f"{label}.detections[{detection_index}]"
            if not isinstance(detection, dict):
                raise InputError(f"{detection_label} must be an object")
            candidate_id = require_text(
                detection.get("id"), f"{detection_label}.id", 128
            )
            if candidate_id in seen:
                raise InputError(f"duplicate candidate ID: {candidate_id}")
            seen.add(candidate_id)
            if detection.get("classification") != "vessel_candidate":
                raise InputError(f"{detection_label}.classification is invalid")
            geometry = detection.get("geometry")
            if (
                not isinstance(geometry, dict)
                or set(geometry) != {"type", "coordinates"}
                or geometry.get("type") != "Point"
            ):
                raise InputError(f"{detection_label}.geometry must be a GeoJSON Point")
            coordinates = geometry.get("coordinates")
            if not isinstance(coordinates, list) or len(coordinates) != 2:
                raise InputError(f"{detection_label}.geometry.coordinates is invalid")
            longitude = finite_number(coordinates[0], f"{detection_label}.longitude")
            latitude = finite_number(coordinates[1], f"{detection_label}.latitude")
            if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
                raise InputError(f"{detection_label}.geometry is outside WGS84 bounds")
            confidence = finite_number(
                detection.get("confidence"), f"{detection_label}.confidence"
            )
            if not 0 <= confidence <= 1:
                raise InputError(f"{detection_label}.confidence is outside [0, 1]")
            require_text(
                detection.get("score_type"), f"{detection_label}.score_type", 64
            )
            if detection.get("calibrated") is not False:
                raise InputError(f"{detection_label}.calibrated must be false")
            detections.append(detection)
        page_hashes.append(sha256_bytes(canonical(page)))
        pages.append(page)
    assert reference is not None
    if len(detections) != reference["total"]:
        raise InputError(
            "result pages are incomplete: unique detection count does not equal total"
        )
    return {
        "pages": pages,
        "page_hashes": page_hashes,
        "detections": detections,
        "run_id": require_text(reference["run_id"], "result_pages[0].run_id"),
        "source": reference["source"],
        "provenance": reference["provenance"],
        "limitations": reference["limitations"],
        "completed_at": require_text(
            reference["completed_at"], "result_pages[0].completed_at"
        ),
        "total": reference["total"],
    }


def draw_hollow_circle(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    radius: int,
    width: int = MARKER_WIDTH,
) -> None:
    """Draw presentation symbology without changing the candidate center pixel."""

    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        outline=(255, 255, 0),
        width=width,
    )


def markdown_report(manifest: dict[str, Any]) -> str:
    lines = [
        f"# {manifest.get('sensor', 'sentinel-2').title()} vessel-detection visual report",
        "",
        f"Run: `{manifest['run_id']}`",
        "",
        f"Source: `{manifest['source']['collection']}/{manifest['source']['record_id']}`",
        "",
        f"Detector-retained candidates: {manifest['counts']['detector_total']}",
        "",
        f"Rendered markers: {manifest['counts']['rendered_markers']}",
        "",
        "![Detection overview](overview.png)",
        "",
    ]
    for artifact in manifest["artifacts"]:
        if artifact["kind"] == "candidate_sheet":
            lines.extend([f"![Candidate sheet]({Path(artifact['file']).name})", ""])
    lines.extend(["## Warnings", ""])
    lines.extend(f"- {warning}" for warning in manifest["warnings"])
    if not manifest["warnings"]:
        lines.append("- None")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in manifest["limitations"])
    lines.extend(
        [
            "",
            "---",
            "",
            "These overlays visualize existing detector output. They do not independently validate vessel presence, identity, intent, or detector accuracy.",
            "",
        ]
    )
    return "\n".join(lines)


def html_json(value: Any) -> str:
    """Encode JSON for an inert application/json HTML script element."""

    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def html_report(
    markdown: str,
    manifest: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> str:
    viewer_data = {
        "run_id": manifest["run_id"],
        "source": manifest["source"],
        "completed_at": manifest["completed_at"],
        "total": manifest["counts"]["detector_total"],
        "artifact": manifest.get("artifact"),
        "limitations": manifest["limitations"],
        "provenance": manifest["detector_provenance"],
        "display": manifest["display"],
        "detections": [
            {
                "sequence": item["sequence"],
                "source_pixel": (
                    [item["source_column"], item["source_row"]]
                    if item["status"] != "outside_raster"
                    else None
                ),
                "status": item["status"],
                **item["detection"],
            }
            for item in candidates
        ],
        "disclaimer": (
            "Overlays and table rows visualize unchanged detector output and do not "
            "independently validate vessel presence, identity, intent, or detector accuracy."
        ),
    }
    sheet_links = "".join(
        f'<a href="{html.escape(Path(item["file"]).name, quote=True)}">'
        f"{html.escape(Path(item['file']).stem)}</a>"
        for item in manifest["artifacts"]
        if item["kind"] == "candidate_sheet"
    )
    template = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Sentinel-2 vessel-detection visual report</title>
  <style>
    :root { --panel-width: min(54vw, 900px); }
    html,body { height:100%;margin:0;overflow:hidden;background:#111;color:#eee;font:14px system-ui,sans-serif; }
    #toolbar { position:fixed;z-index:2;inset:0 0 auto 0;display:flex;align-items:center;gap:.45rem;padding:.55rem .7rem;background:rgba(20,20,20,.94);border-bottom:1px solid #555; }
    button,a { color:#fff;background:#333;border:1px solid #777;border-radius:4px;padding:.35rem .65rem;text-decoration:none;cursor:pointer; }
    button:hover,a:hover { background:#4b4b4b; }
    #status { margin-left:.5rem;white-space:nowrap; }
    #note { margin-left:auto;color:#ccc; }
    #viewport { position:absolute;inset:45px var(--panel-width) 0 0;overflow:hidden;cursor:grab; }
    body.panel-closed #viewport { right:0; }
    #viewport.dragging { cursor:grabbing; }
    #image { position:absolute;left:0;top:0;max-width:none;transform-origin:0 0;user-select:none;-webkit-user-drag:none;image-rendering:pixelated; }
    #panel { position:fixed;z-index:1;top:45px;right:0;bottom:0;width:var(--panel-width);display:flex;flex-direction:column;background:#181818;border-left:1px solid #555; }
    body.panel-closed #panel { display:none; }
    #summary { padding:.7rem;border-bottom:1px solid #555;max-height:31%;overflow:auto; }
    #summary h1 { margin:0 0 .55rem;font-size:1.1rem; }
    #summary dl { display:grid;grid-template-columns:max-content 1fr;gap:.2rem .65rem;margin:0; }
    #summary dt { color:#aaa; }
    #summary dd { margin:0;overflow-wrap:anywhere; }
    #limitations { margin:.45rem 0 0;padding-left:1.3rem;color:#ddd; }
    #disclaimer { margin:.55rem 0 0;color:#f3c969; }
    #sheet-links { display:flex;flex-wrap:wrap;gap:.3rem;margin-top:.6rem; }
    #table-controls { display:flex;gap:.45rem;padding:.55rem .7rem;border-bottom:1px solid #555; }
    #search { flex:1;min-width:8rem;color:#fff;background:#252525;border:1px solid #777;border-radius:4px;padding:.35rem .5rem; }
    #table-wrap { flex:1;overflow:auto; }
    table { border-collapse:collapse;width:max-content;min-width:100%;font-variant-numeric:tabular-nums; }
    th,td { padding:.36rem .5rem;border-bottom:1px solid #383838;text-align:right;white-space:nowrap; }
    th { position:sticky;top:0;z-index:1;background:#292929;color:#ddd; }
    th:nth-child(2),td:nth-child(2),th:nth-child(4),td:nth-child(4) { text-align:left; }
    tbody tr { cursor:pointer; }
    tbody tr:hover,tbody tr.selected { background:#3c4654; }
    .null { color:#777; }
    #details { padding:.5rem .7rem;border-top:1px solid #555;max-height:24%;overflow:auto; }
    #details pre { white-space:pre-wrap;overflow-wrap:anywhere; }
    @media (max-width:900px) { :root { --panel-width:72vw; } #note { display:none; } }
  </style>
</head>
<body>
  <div id="toolbar">
    <button id="fit">Fit</button><button id="actual">1:1</button><button id="minus">−</button><button id="plus">+</button>
    <button id="toggle-table">Hide findings</button><span id="status">Loading native image…</span>
    <a href="overview.png" download>Download PNG</a><a href="report.md">Markdown</a>
    <span id="note">Wheel: zoom · drag: pan · hollow circles leave target centers visible</span>
  </div>
  <div id="viewport"><img id="image" src="overview.png" alt="Native-resolution Sentinel-2 true-color image with hollow circles around detector candidates" draggable="false"></div>
  <aside id="panel" aria-label="Detector findings">
    <section id="summary"><h1>Sentinel-2 detector findings</h1><dl id="metadata"></dl><ul id="limitations"></ul><p id="disclaimer"></p><div id="sheet-links">__SHEET_LINKS__</div></section>
    <div id="table-controls"><input id="search" type="search" placeholder="Filter ID, score, or coordinates" aria-label="Filter findings"><button id="service-order">Service order</button><button id="confidence-order">Confidence ↓</button></div>
    <div id="table-wrap"><table><thead><tr><th>#</th><th>Candidate ID</th><th>Confidence</th><th>Score type</th><th>Calibrated</th><th>Longitude</th><th>Latitude</th><th>Objectness</th><th>Vessel p</th><th>Fishing p</th><th>Length m</th></tr></thead><tbody id="findings"></tbody></table></div>
    <details id="details"><summary>Report text</summary><pre>__MARKDOWN__</pre></details>
  </aside>
  <script id="report-data" type="application/json">__REPORT_DATA__</script>
  <script>
    const data=JSON.parse(document.querySelector('#report-data').textContent);
    const viewport=document.querySelector('#viewport'),image=document.querySelector('#image'),status=document.querySelector('#status'),findings=document.querySelector('#findings'),search=document.querySelector('#search');
    let scale=1,x=0,y=0,dragging=false,lastX=0,lastY=0,confidenceSort=false,selectedRow=null;
    function render(){image.style.transform=`translate(${x}px, ${y}px) scale(${scale})`;const percent=scale*100;status.textContent=`${percent>=10?percent.toFixed(0):percent.toFixed(2)}% · ${scale>=1?scale.toFixed(2)+' screen px/source px':(1/scale).toFixed(2)+' source px/screen px'}`;}
    function fit(){scale=Math.min(viewport.clientWidth/image.naturalWidth,viewport.clientHeight/image.naturalHeight);x=(viewport.clientWidth-image.naturalWidth*scale)/2;y=(viewport.clientHeight-image.naturalHeight*scale)/2;render();}
    function zoomAt(factor,cx,cy){const next=scale*factor;if(!Number.isFinite(next)||next<=0)return;x=cx-(cx-x)*(next/scale);y=cy-(cy-y)*(next/scale);scale=next;render();}
    function centerOn(sourceX,sourceY){if(scale<4)scale=4;x=viewport.clientWidth/2-sourceX*scale;y=viewport.clientHeight/2-sourceY*scale;render();}
    function addCell(row,value,digits=null){const cell=document.createElement('td');if(value===null||value===undefined){cell.textContent='—';cell.classList.add('null');}else{cell.textContent=digits===null?String(value):Number(value).toFixed(digits);}row.append(cell);}
    function renderFindings(){const query=search.value.trim().toLowerCase();let rows=data.detections.filter(item=>!query||JSON.stringify(item).toLowerCase().includes(query));if(confidenceSort)rows=[...rows].sort((a,b)=>b.confidence-a.confidence||a.sequence-b.sequence);findings.replaceChildren();for(const item of rows){const [longitude,latitude]=item.geometry.coordinates,row=document.createElement('tr');row.dataset.id=item.id;addCell(row,item.sequence);addCell(row,item.id);addCell(row,item.confidence,6);addCell(row,item.score_type);addCell(row,item.calibrated);addCell(row,longitude,7);addCell(row,latitude,7);addCell(row,item.objectness,6);addCell(row,item.vessel_probability,6);addCell(row,item.fishing_probability,6);addCell(row,item.estimated_length_m,2);row.addEventListener('click',()=>{if(selectedRow)selectedRow.classList.remove('selected');selectedRow=row;row.classList.add('selected');if(item.source_pixel)centerOn(item.source_pixel[0],item.source_pixel[1]);});findings.append(row);}}
    function addMetadata(label,value){const list=document.querySelector('#metadata'),term=document.createElement('dt'),detail=document.createElement('dd');term.textContent=label;detail.textContent=value;list.append(term,detail);}
    addMetadata('Candidates',String(data.total));addMetadata('Run',data.run_id);addMetadata('Completed',data.completed_at);addMetadata('Collection',data.source.collection);addMetadata('Record',data.source.record_id);addMetadata('Product',`${data.source.product_type} · ${data.source.canonical_product_name}`);addMetadata('Model',`${data.provenance.model}@${data.provenance.model_revision}`);addMetadata('Score',data.detections[0]?.score_type||'n/a');addMetadata('Raster',`${data.display.source_width} × ${data.display.source_height} · ${data.display.source_crs}`);
    for(const text of data.limitations){const item=document.createElement('li');item.textContent=text;document.querySelector('#limitations').append(item);}document.querySelector('#disclaimer').textContent=data.disclaimer;renderFindings();
    function reportReady(){fit();if(data.artifact&&image.naturalWidth===data.display.source_width&&image.naturalHeight===data.display.source_height&&data.detections.length===data.total)parent.postMessage({type:'geonemo-ship-report-ready',...data.artifact,total:data.total},'*');}
    image.addEventListener('load',reportReady);if(image.complete&&image.naturalWidth)reportReady();window.addEventListener('resize',fit);viewport.addEventListener('wheel',event=>{event.preventDefault();const rect=viewport.getBoundingClientRect();zoomAt(Math.exp(-event.deltaY*.002),event.clientX-rect.left,event.clientY-rect.top);},{passive:false});viewport.addEventListener('pointerdown',event=>{dragging=true;lastX=event.clientX;lastY=event.clientY;viewport.classList.add('dragging');viewport.setPointerCapture(event.pointerId);});viewport.addEventListener('pointermove',event=>{if(!dragging)return;x+=event.clientX-lastX;y+=event.clientY-lastY;lastX=event.clientX;lastY=event.clientY;render();});viewport.addEventListener('pointerup',event=>{dragging=false;viewport.classList.remove('dragging');viewport.releasePointerCapture(event.pointerId);});
    document.querySelector('#fit').addEventListener('click',fit);document.querySelector('#actual').addEventListener('click',()=>zoomAt(1/scale,viewport.clientWidth/2,viewport.clientHeight/2));document.querySelector('#minus').addEventListener('click',()=>zoomAt(.5,viewport.clientWidth/2,viewport.clientHeight/2));document.querySelector('#plus').addEventListener('click',()=>zoomAt(2,viewport.clientWidth/2,viewport.clientHeight/2));document.querySelector('#toggle-table').addEventListener('click',event=>{document.body.classList.toggle('panel-closed');event.currentTarget.textContent=document.body.classList.contains('panel-closed')?'Show findings':'Hide findings';});search.addEventListener('input',renderFindings);document.querySelector('#service-order').addEventListener('click',()=>{confidenceSort=false;renderFindings();});document.querySelector('#confidence-order').addEventListener('click',()=>{confidenceSort=true;renderFindings();});
  </script>
</body>
</html>
"""
    if manifest.get("sensor") == "sentinel-1":
        template = template.replace("Sentinel-2", "Sentinel-1").replace(
            "Native-resolution Sentinel-1 true-color image",
            "Native-resolution Sentinel-1 VV intensity image",
        )
    return (
        template.replace("__REPORT_DATA__", html_json(viewer_data))
        .replace("__SHEET_LINKS__", sheet_links)
        .replace("__MARKDOWN__", html.escape(markdown))
    )
