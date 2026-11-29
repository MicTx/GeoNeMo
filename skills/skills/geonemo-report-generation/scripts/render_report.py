#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render a bounded exact result to deterministic Markdown and standalone HTML."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

MAX_MANIFEST_BYTES = 10 * 1024 * 1024
MAX_MANIFEST_DEPTH = 32
MAX_MANIFEST_NODES = 100_000
MAX_EVIDENCE_FILE_BYTES = 8 * 1024 * 1024
MAX_EVIDENCE_TOTAL_BYTES = 32 * 1024 * 1024
MAX_INPUT_BYTES = 48 * 1024 * 1024
MAX_MARKDOWN_BYTES = 16 * 1024 * 1024
MAX_HTML_BYTES = 32 * 1024 * 1024
MAX_RENDERED_TOTAL_BYTES = 40 * 1024 * 1024


class InputError(ValueError):
    pass


def strict_keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
    extras = sorted(set(value) - allowed)
    if extras:
        raise InputError(f"{label} contains unknown fields: {', '.join(extras)}")


def canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise InputError("manifest must contain finite JSON values") from exc


def validate_manifest_structure(value: dict[str, Any]) -> None:
    """Bound JSON traversal before pretty-print indentation can amplify it."""
    nodes = 0
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > MAX_MANIFEST_NODES:
            raise InputError(
                f"manifest exceeds the {MAX_MANIFEST_NODES:,} JSON node limit"
            )
        if depth > MAX_MANIFEST_DEPTH:
            raise InputError(
                f"manifest exceeds the JSON depth limit of {MAX_MANIFEST_DEPTH}"
            )
        if isinstance(item, dict):
            if nodes + len(stack) + len(item) > MAX_MANIFEST_NODES:
                raise InputError(
                    f"manifest exceeds the {MAX_MANIFEST_NODES:,} JSON node limit"
                )
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            if nodes + len(stack) + len(item) > MAX_MANIFEST_NODES:
                raise InputError(
                    f"manifest exceeds the {MAX_MANIFEST_NODES:,} JSON node limit"
                )
            stack.extend((child, depth + 1) for child in item)


def digest_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def safe_input_file(staging: Path, value: Any, label: str) -> tuple[Path, str, int]:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise InputError(f"{label} must be a bounded relative filename")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise InputError(f"{label} must stay beneath staging")
    candidate = staging / relative
    try:
        info = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise InputError(f"{label} is not a readable staged file") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or not resolved.is_relative_to(staging):
        raise InputError(f"{label} must be a regular non-symlink staged file")
    if info.st_size > MAX_EVIDENCE_FILE_BYTES:
        raise InputError(f"{label} exceeds 8 MiB")
    return resolved, relative.as_posix(), info.st_size


def safe_output(staging: Path, value: str) -> tuple[Path, str]:
    relative = Path(value)
    if (relative.is_absolute() or ".." in relative.parts or not relative.parts
            or len(value) > 512):
        raise InputError("output directory must be a bounded path beneath staging")
    try:
        candidate = staging
        for part in relative.parts:
            candidate /= part
            info = candidate.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise InputError("output directory must be a real directory beneath staging")
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise InputError("output directory must already exist") from exc
    if not resolved.is_dir() or not resolved.is_relative_to(staging):
        raise InputError("output directory must be beneath staging")
    if any(resolved.iterdir()):
        raise InputError("output directory must be empty")
    return resolved, relative.as_posix().rstrip("/")


def exclusive_write(path: Path, value: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise InputError(f"output file already exists: {path.name}") from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def read_input(staging: Path) -> tuple[dict[str, Any], str, list[dict[str, Any]], bytes]:
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds 48 MiB")
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    if not isinstance(payload, dict):
        raise InputError("input must be a JSON object")
    strict_keys(payload, {"manifest", "title", "evidence"}, "input")
    manifest = payload.get("manifest")
    if not isinstance(manifest, dict):
        raise InputError("manifest must be an object")
    validate_manifest_structure(manifest)
    encoded = canonical(manifest)
    if len(encoded) > MAX_MANIFEST_BYTES:
        raise InputError("manifest exceeds 10 MiB")
    title = payload.get("title", manifest.get("title", "GeoNeMo analysis report"))
    if not isinstance(title, str) or not title.strip() or len(title) > 300 or "\n" in title:
        raise InputError("title is invalid")
    evidence = payload.get("evidence", [])
    if not isinstance(evidence, list) or len(evidence) > 24:
        raise InputError("evidence must contain at most 24 entries")
    normalized = []
    total = 0
    for index, item in enumerate(evidence):
        if not isinstance(item, dict):
            raise InputError(f"evidence[{index}] must be an object")
        strict_keys(item, {"file", "label", "media_type"}, f"evidence[{index}]")
        label, media_type = item.get("label"), item.get("media_type")
        if not isinstance(label, str) or not label.strip() or len(label) > 300:
            raise InputError(f"evidence[{index}].label is invalid")
        if media_type not in {"image/png", "image/jpeg", "application/geo+json", "application/json", "text/plain"}:
            raise InputError(f"evidence[{index}].media_type is unsupported")
        path, relative, size = safe_input_file(staging, item.get("file"), f"evidence[{index}].file")
        total += size
        if total > MAX_EVIDENCE_TOTAL_BYTES:
            raise InputError("evidence exceeds 32 MiB total")
        normalized.append({"file": relative, "label": label.strip(), "media_type": media_type,
                           "size_bytes": size, "sha256": digest_file(path)})
    return manifest, title.strip(), normalized, encoded


def fenced_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    longest = max((len(match.group(0)) for match in re.finditer(r"`+", encoded)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}json\n{encoded}\n{fence}"


def markdown_inline(value: str) -> str:
    escaped = html.escape(value, quote=True)
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", escaped)


def markdown_table_cell(value: Any) -> str:
    escaped = html.escape(str(value), quote=True)
    return (escaped.replace("`", "&#96;").replace("|", "\\|")
            .replace("\r", "&#13;").replace("\n", "&#10;"))


def text(value: Any) -> str:
    if value is None:
        return "not supplied"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.8g}"
    if isinstance(value, (dict, list, str)):
        return fenced_json(value)
    return str(value)


def section(lines: list[str], heading: str, value: Any) -> None:
    lines.extend([f"## {heading}", "", text(value), ""])


def markdown_report(manifest: dict[str, Any], title: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str]]:
    schema = str(manifest.get("schema_version", "unknown"))
    lines = [f"# {markdown_inline(title)}", "", f"Schema: {markdown_inline(schema)}", ""]
    warnings: list[str] = []
    if schema == "geo_change.v3":
        ordered = (("Status", "status"), ("Before", "before"), ("After", "after"),
                   ("Quality", "quality"), ("Measurement", "measurement"), ("Regions", "regions"),
                   ("Evidence manifest", "evidence"), ("Uncertainty", "uncertainty"),
                   ("Provenance", "provenance"), ("Limitations", "limitations"),
                   ("Warnings", "warnings"), ("Truncation", "truncated"))
        for heading, key in ordered:
            section(lines, heading, manifest.get(key))
        rendered_keys = {"schema_version", *(key for _heading, key in ordered)}
        additional = {
            key: manifest[key]
            for key in sorted(set(manifest) - rendered_keys)
        }
        if additional:
            section(lines, "Additional manifest fields", additional)
    else:
        warnings.append(f"schema {schema!r} has no specialized renderer; used canonical generic adapter")
        section(lines, "Exact result", manifest)
        for heading, key in (("Status", "status"), ("Uncertainty", "uncertainty"),
                             ("Provenance", "provenance"), ("Limitations", "limitations"),
                             ("Warnings", "warnings"), ("Truncation", "truncated")):
            if key not in manifest:
                section(lines, heading, None)
    lines.extend(["## Staged evidence", ""])
    if evidence:
        lines.extend(["| Label | Media type | Bytes | SHA-256 | Staging file |",
                      "|---|---|---:|---|---|"])
        for item in evidence:
            lines.append(
                f"| {markdown_table_cell(item['label'])} | {markdown_table_cell(item['media_type'])} "
                f"| {item['size_bytes']} | {markdown_table_cell(item['sha256'])} "
                f"| {markdown_table_cell(item['file'])} |"
            )
    else:
        lines.append("No staged evidence supplied.")
    lines.extend(["", "---", "", "Rendering preserves supplied content; it does not independently validate, rerun, publish, or approve the analysis.", ""])
    return "\n".join(lines), warnings


def html_report(title: str, markdown: str) -> str:
    return ("<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
            "content=\"width=device-width,initial-scale=1\"><title>" + html.escape(title) +
            "</title><style>body{font-family:system-ui,sans-serif;max-width:80rem;margin:2rem auto;"
            "padding:0 1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f4f4;padding:1rem}"
            "</style></head><body><h1>" + html.escape(title) + "</h1><pre>" + html.escape(markdown) +
            "</pre></body></html>\n")


def encode_rendered_artifacts(markdown: str, page: str) -> tuple[bytes, bytes]:
    """Encode and validate every rendered byte bound before creating files."""
    markdown_bytes = markdown.encode("utf-8")
    if len(markdown_bytes) > MAX_MARKDOWN_BYTES:
        raise InputError("rendered Markdown exceeds the 16 MiB limit")
    html_bytes = page.encode("utf-8")
    if len(html_bytes) > MAX_HTML_BYTES:
        raise InputError("rendered HTML exceeds the 32 MiB limit")
    if len(markdown_bytes) + len(html_bytes) > MAX_RENDERED_TOTAL_BYTES:
        raise InputError("rendered artifacts exceed the 40 MiB total limit")
    return markdown_bytes, html_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render",))
    parser.add_argument("--staging-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    try:
        staging = Path(args.staging_dir).resolve(strict=True)
        if not staging.is_dir():
            raise InputError("staging directory must be an existing directory")
        output, output_relative = safe_output(staging, args.output_dir)
        manifest, title, evidence, encoded_manifest = read_input(staging)
        markdown, warnings = markdown_report(manifest, title, evidence)
        page = html_report(title, markdown)
        markdown_bytes, html_bytes = encode_rendered_artifacts(markdown, page)
        markdown_path, html_path = output / "report.md", output / "report.html"
        exclusive_write(markdown_path, markdown_bytes)
        try:
            exclusive_write(html_path, html_bytes)
        except Exception:
            markdown_path.unlink(missing_ok=True)
            raise
        prefix = f"{output_relative}/" if output_relative else ""
        data = {"schema_version": str(manifest.get("schema_version", "unknown")),
                "manifest_sha256": hashlib.sha256(encoded_manifest).hexdigest(), "evidence": evidence,
                "outputs": {"markdown": {"file": prefix + "report.md", "sha256": digest_file(markdown_path)},
                            "html": {"file": prefix + "report.html", "sha256": digest_file(html_path)}}}
        print(json.dumps({"ok": True, "status": "complete", "data": data, "warnings": warnings,
                          "truncated": False,
                          "provenance": {"implementation": "render_report.py/2.0.0"}},
                         sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    except (InputError, OSError) as exc:
        print(f"report rendering failed: {exc}", file=sys.stderr)
        print(json.dumps({"ok": False, "status": "error", "data": None, "warnings": [], "truncated": False,
                          "error": {"code": "invalid_input", "message": str(exc)},
                          "provenance": {"implementation": "render_report.py/2.0.0"}},
                         sort_keys=True, separators=(",", ":")))
        raise SystemExit(2)
    except Exception as exc:
        print(f"report rendering failed safely ({type(exc).__name__})", file=sys.stderr)
        print(json.dumps({"ok": False, "status": "error", "data": None, "warnings": [], "truncated": False,
                          "error": {"code": "execution_failed", "message": "report rendering failed safely"},
                          "provenance": {"implementation": "render_report.py/2.0.0"}},
                         sort_keys=True, separators=(",", ":")))
        raise SystemExit(3)


if __name__ == "__main__":
    main()
