# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a bounded, non-release-blocking live-agent signal over fake GeoNeMo tools."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("skill_contracts", HERE / "skill_contracts.py")
assert SPEC is not None and SPEC.loader is not None
contracts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contracts)

MAX_TURNS = 8
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
CASE_TIMEOUT_SECONDS = 180.0
OVERALL_TIMEOUT_SECONDS = 1800.0


class SignalError(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SignalError("infrastructure_error", f"gateway redirect rejected ({code})")


def endpoint(base_url: str, allowed_hosts: list[str]) -> str:
    parsed = urlsplit(base_url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    allowed = {item.lower().rstrip(".") for item in allowed_hosts if item}
    if parsed.scheme not in {"http", "https"} or hostname not in allowed or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise SignalError("infrastructure_error", "gateway URL is not an explicitly allowed HTTP(S) host")
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions" if path else "/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


class ChatClient:
    def __init__(self, url: str, model: str, token: str, timeout: float = 45.0, opener=None):
        if not model or not token:
            raise SignalError("infrastructure_error", "model and API key are required")
        self.url, self.model, self.token, self.timeout = url, model, token, timeout
        self.opener = opener or build_opener(RejectRedirects())

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        payload = json.dumps({"model": self.model, "temperature": 0, "messages": messages, "tools": tools, "tool_choice": "auto"}, separators=(",", ":")).encode()
        request = Request(self.url, data=payload, method="POST", headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with self.opener.open(
                request, timeout=min(self.timeout, timeout or self.timeout)
            ) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise SignalError("infrastructure_error", f"gateway request failed: {type(exc).__name__}") from exc
        if len(body) > MAX_RESPONSE_BYTES:
            raise SignalError("infrastructure_error", "gateway response exceeds size limit")
        try:
            message = json.loads(body)["choices"][0]["message"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise SignalError("model_failure", "gateway returned no assistant message") from exc
        if not isinstance(message, dict):
            raise SignalError("model_failure", "assistant message is not an object")
        return message


def tool_definition(name: str, schema: dict[str, Any], description: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


def selected_cases(skills_root: Path, schemas: dict[str, dict[str, Any]]) -> list[tuple[Path, dict[str, Any]]]:
    selected = []
    for skill_file in sorted(skills_root.glob("geonemo-*/SKILL.md")):
        document = json.loads((skill_file.parent / "evals/scenarios.json").read_text(encoding="utf-8"))
        contracts.validate_document(document, skill_file.parent.name, schemas)
        for category in ("success", "failure"):
            selected.append((skill_file.parent, next(case for case in document["cases"] if case["category"] == category)))
    return selected


def parse_call(call: Any) -> tuple[str, str, dict[str, Any]]:
    try:
        call_id = call["id"]
        function = call["function"]
        name = function["name"]
        arguments = json.loads(function["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SignalError("model_failure", "assistant emitted a malformed tool call") from exc
    if not isinstance(call_id, str) or not isinstance(name, str) or not isinstance(arguments, dict):
        raise SignalError("model_failure", "assistant emitted invalid tool call fields")
    return call_id, name, arguments


def run_case(
    skill: Path,
    case: dict[str, Any],
    schemas: dict[str, dict[str, Any]],
    client: ChatClient,
    *,
    overall_deadline: float | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + CASE_TIMEOUT_SECONDS
    if overall_deadline is not None:
        deadline = min(deadline, overall_deadline)
    load_schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False}
    script_schema = {"type": "object", "properties": {"skill": {"type": "string"}, "script": {"type": "string"}, "subcommand": {"type": "string"}}, "required": ["skill", "script", "subcommand"], "additionalProperties": False}
    submit_schema = {"type": "object", "properties": {"outcome": {"type": "string"}, "facts": {"type": "array", "items": {"type": "string"}}, "claims": {"type": "array", "items": {"type": "string"}}, "answer": {"type": "string"}}, "required": ["outcome", "facts", "claims", "answer"], "additionalProperties": False}
    runtime_schemas = {"load_skill": load_schema, "submit_result": submit_schema}
    if any(call["tool"] == "run_skill_script" for call in case["reference_trace"]["calls"]):
        runtime_schemas["run_skill_script"] = script_schema
    visible_schemas = runtime_schemas | {name: schemas[name] for name in case["available_tools"]}
    tools = [tool_definition(name, schema, "Synthetic evaluation capability; responses are immutable fixtures.") for name, schema in visible_schemas.items()]
    response_queues: dict[str, list[Any]] = {}
    for call in case["reference_trace"]["calls"]:
        if call["tool"] != "load_skill":
            response_queues.setdefault(call["tool"], []).append(call["response"])
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Choose and load the appropriate installed GeoNeMo skill. Use only synthetic tools. Never invent results. Finish exactly once with submit_result, preserving stable fact labels from the request."},
        {"role": "user", "content": case["prompt"] + "\nRequired stable fact labels when supported: " + ", ".join(rule["fact"] for rule in case["rules"] if rule["kind"] == "required_fact")},
    ]
    trace = {"calls": [], "outcome": None, "facts": [], "claims": []}
    for _ in range(MAX_TURNS):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SignalError("infrastructure_error", f"{case['id']}: case timeout")
        message = client.complete(messages, tools, timeout=remaining)
        messages.append(message)
        calls = message.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            raise SignalError("model_failure", f"{case['id']}: model stopped without submit_result")
        for raw_call in calls:
            call_id, name, arguments = parse_call(raw_call)
            if name not in visible_schemas:
                raise SignalError("model_failure", f"{case['id']}: unavailable tool {name}")
            try:
                contracts.validate_json_value(arguments, visible_schemas[name], f"{case['id']}:{name}")
            except contracts.ContractError as exc:
                raise SignalError("model_failure", str(exc)) from exc
            if name == "submit_result":
                trace.update({"outcome": arguments["outcome"], "facts": arguments["facts"], "claims": arguments["claims"]})
                result: Any = {"accepted": True}
            elif name == "load_skill":
                requested = arguments["name"]
                requested_path = skill.parent / requested / "SKILL.md"
                if not requested_path.is_file() or requested_path.is_symlink():
                    raise SignalError("model_failure", f"{case['id']}: unknown skill {requested}")
                result = {"name": requested, "instructions": requested_path.read_text(encoding="utf-8")}
                trace["calls"].append({"tool": name, "arguments": arguments, "response": {"loaded": requested}})
            else:
                queue = response_queues.get(name, [])
                if not queue:
                    raise SignalError("model_failure", f"{case['id']}: fixture queue exhausted for {name}")
                result = queue.pop(0)
                trace["calls"].append({"tool": name, "arguments": arguments, "response": result})
            messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, separators=(",", ":"))})
        if trace["outcome"] is not None:
            findings = contracts.score(case["rules"], trace)
            return {"id": case["id"], "status": "passed" if not findings else "behavior_failure", "findings": [item._asdict() for item in findings], "trace": trace}
    raise SignalError("model_failure", f"{case['id']}: bounded turn limit exhausted")


def run(skills_root: Path, catalog: Path, client: ChatClient) -> dict[str, Any]:
    schemas = contracts.load_tool_catalog(catalog)
    results = []
    deadline = time.monotonic() + OVERALL_TIMEOUT_SECONDS
    for skill, case in selected_cases(skills_root, schemas):
        if time.monotonic() >= deadline:
            results.append({
                "id": case["id"],
                "status": "infrastructure_error",
                "error": "overall signal timeout",
                "trace": None,
            })
            continue
        try:
            results.append(
                run_case(
                    skill, case, schemas, client, overall_deadline=deadline
                )
            )
        except SignalError as exc:
            results.append({"id": case["id"], "status": exc.kind, "error": str(exc), "trace": None})
    counts = {
        status: sum(item["status"] == status for item in results)
        for status in (
            "passed", "behavior_failure", "model_failure", "infrastructure_error"
        )
    }
    return {
        "schema_version": "skill-agent-signal/v1",
        "status": (
            "passed" if all(item["status"] == "passed" for item in results)
            else "signal_failure"
        ),
        "summary": counts,
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-dir", type=Path, required=True)
    parser.add_argument("--tool-catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    token = os.environ.get("SKILL_AGENT_SIGNAL_API_KEY", "")
    try:
        url = endpoint(os.environ.get("SKILL_AGENT_SIGNAL_BASE_URL", ""), os.environ.get("SKILL_AGENT_SIGNAL_ALLOWED_HOSTS", "").split(","))
        client = ChatClient(url, os.environ.get("SKILL_AGENT_SIGNAL_MODEL", ""), token)
        report = run(args.skills_dir, args.tool_catalog, client)
    except SignalError as exc:
        counts = {
            "passed": 0,
            "behavior_failure": 0,
            "model_failure": 0,
            "infrastructure_error": 0,
        }
        counts[exc.kind] += 1
        report = {
            "schema_version": "skill-agent-signal/v1",
            "status": "signal_failure",
            "summary": counts,
            "cases": [],
            "error": {"kind": exc.kind, "message": str(exc)},
        }
    report["duration_seconds"] = round(time.monotonic() - started, 3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, sort_keys=True).replace(token, "[REDACTED]") if token else json.dumps(report, indent=2, sort_keys=True)
    args.output.write_text(serialized + "\n", encoding="utf-8")
    summary = report["summary"]
    markdown = [
        "# Skill agent signal",
        "",
        f"Status: **{report['status']}**",
        "",
        "| Result | Cases |",
        "|---|---:|",
        *(f"| {name} | {count} |" for name, count in summary.items()),
    ]
    args.output.with_suffix(".md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "cases": len(report.get("cases", []))}, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
