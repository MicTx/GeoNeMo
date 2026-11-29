# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from deploy_parts import listed, needs
from geonemo.mcp.catalog import EXPECTED_SKILLS, SkillCatalog
from geonemo.mcp.server import create_server

ROOT = Path(__file__).resolve().parents[2]
CANARY = runpy.run_path(str(ROOT / "deploy/production/canary-production-mcp.py"))
CONTRACT = ROOT / "contracts/mcp/tools-v1.json"
PNG = b"\x89PNG\r\n\x1a\nimage"
HTML = b"<!doctype html><html><body>report</body></html>"


def response(payload, *, error=False):
    return SimpleNamespace(is_error=error, structured_content=payload, content=[])


def _normalize_schema(value):
    # Exact registration contracts stay offline; deployment exercises consumers.
    keys = {
        "additionalProperties",
        "anyOf",
        "format",
        "items",
        "maxItems",
        "maxLength",
        "maxProperties",
        "maximum",
        "minItems",
        "minLength",
        "minimum",
        "prefixItems",
        "properties",
        "required",
        "type",
    }
    if isinstance(value, dict):
        return {
            key: (
                {name: _normalize_schema(schema) for name, schema in item.items()}
                if key == "properties"
                else _normalize_schema(item)
            )
            for key, item in value.items()
            if key in keys
        }
    if isinstance(value, list):
        return [_normalize_schema(item) for item in value]
    return value


# The pinned contract is production's MCP server, with every production part's tools.
@needs(*listed("production"))
def test_pinned_contract_matches_the_local_mcp_registrations_offline(tmp_path: Path) -> None:
    for name in EXPECTED_SKILLS:
        package = tmp_path / name
        package.mkdir()
        (package / "SKILL.md").write_text(f"---\nname: {name}\n---\n", encoding="utf-8")
    server = create_server(catalog=SkillCatalog.load(tmp_path), client_factory=lambda: None)
    contract = json.loads(CONTRACT.read_text())

    async def check():
        assert sorted(str(item.uri) for item in await server.list_resources()) == sorted(
            contract["resources"]
        )
        templates = await server.list_resource_templates()
        assert sorted(str(item.uri_template) for item in templates) == sorted(
            contract["resource_templates"]
        )
        assert {
            item.name: _normalize_schema(item.input_schema) for item in await server.list_tools()
        } == contract["tools"]

    asyncio.run(check())


@pytest.mark.parametrize("budget, expected", [(None, 630), ("900", 930), ("2", 300)])
def test_canary_waits_beyond_the_configured_inner_render_budget(
    monkeypatch: pytest.MonkeyPatch,
    budget: str | None,
    expected: float,
) -> None:
    if budget is None:
        monkeypatch.delenv("GEONEMO_MCP_RENDER_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("GEONEMO_MCP_RENDER_TIMEOUT_SECONDS", budget)
    observed = []

    class StopBeforeInference(Exception):
        pass

    class Client:
        def __init__(self, endpoint, *, read_timeout_seconds):
            observed.append(read_timeout_seconds)

        async def __aenter__(self):
            raise StopBeforeInference

        async def __aexit__(self, *args):
            pass

    monkeypatch.setitem(CANARY["check"].__globals__, "Client", Client)
    with pytest.raises(StopBeforeInference):
        asyncio.run(CANARY["check"](
            "http://unused.invalid", "s2", "record", "a" * 40, deployment_job_id="100",
        ))
    assert observed == [expected]


def test_capabilities_accept_additions_and_changed_schema_metadata():
    tools = [
        SimpleNamespace(name=name, input_schema={"future": True})
        for name in CANARY["REQUIRED_TOOLS"]
    ]
    tools.append(SimpleNamespace(name="new-tool", input_schema={}))
    CANARY["validate_capabilities"](tools)


def test_capabilities_report_missing_required_tool():
    tools = [
        SimpleNamespace(name=name)
        for name in CANARY["REQUIRED_TOOLS"]
        if name != "vessel_detection_render_report"
    ]
    with pytest.raises(RuntimeError, match="required MCP tools unavailable:.*render_report"):
        CANARY["validate_capabilities"](tools)


class ReportClient:
    def __init__(self, *, html=HTML, image=PNG, unavailable=None):
        self.payloads = {"report.html": html, "overview.png": image}
        self.unavailable = unavailable
        self.reads = []
        self.report = {
            "run_id": "run-1",
            "schema_version": "future",
            "manifest": {"future_renderer_metadata": True},
            "resources": [
                {
                    "name": name,
                    "resource_uri": f"vessel-report://run-1/{name}",
                    "byte_size": 156_268_367,
                    "sha256": "metadata owned by Services",
                }
                for name in self.payloads
            ]
            + [{"name": "optional-sheet.png", "resource_uri": "unused"}],
        }

    async def call_tool(self, name, arguments):
        assert name == "vessel_detection_render_report"
        assert arguments == {"run_id": "run-1"}
        return response(self.report)

    async def read_resource(self, uri):
        name = uri.rsplit("/", 1)[-1]
        self.reads.append(name)
        if name == self.unavailable:
            raise RuntimeError("resource unavailable")
        return SimpleNamespace(contents=[SimpleNamespace(blob=self.payloads[name], text=None)])


def test_report_consumes_html_and_image_without_repeating_service_metadata_checks():
    client = ReportClient()
    checked = asyncio.run(CANARY["_verify_visual_report"](client, "run-1"))
    assert client.reads == ["report.html", "overview.png"]
    assert checked["resources"] == [
        {"name": "report.html", "byte_size": len(HTML)},
        {"name": "overview.png", "byte_size": len(PNG)},
    ]


def test_native_image_above_old_canary_limit_is_consumable():
    image = PNG + bytes(33 * 1024 * 1024)
    checked = asyncio.run(CANARY["_verify_visual_report"](ReportClient(image=image), "run-1"))
    assert checked["resources"][1]["byte_size"] == len(image)


@pytest.mark.parametrize("name", ["report.html", "overview.png"])
def test_report_requires_consumer_resource_links(name):
    client = ReportClient()
    client.report["resources"] = [r for r in client.report["resources"] if r["name"] != name]
    with pytest.raises(RuntimeError, match=f"omitted the {name} resource link"):
        asyncio.run(CANARY["_verify_visual_report"](client, "run-1"))


@pytest.mark.parametrize("name", ["report.html", "overview.png"])
def test_report_unavailable_resources_fail_with_the_resource_name(name):
    with pytest.raises(RuntimeError, match=f"{name} could not be read: resource unavailable"):
        asyncio.run(CANARY["_verify_visual_report"](ReportClient(unavailable=name), "run-1"))


@pytest.mark.parametrize("payload, message", [(b"", "PNG"), (b"error page", "PNG")])
def test_report_rejects_unreadable_image(payload, message):
    with pytest.raises(RuntimeError, match=f"not readable {message}"):
        asyncio.run(CANARY["_verify_visual_report"](ReportClient(image=payload), "run-1"))


def test_report_rejects_unreadable_html():
    with pytest.raises(RuntimeError, match="not readable HTML"):
        asyncio.run(CANARY["_verify_visual_report"](ReportClient(html=b"error"), "run-1"))


def test_report_rejects_wrong_run():
    client = ReportClient()
    client.report["run_id"] = "other"
    with pytest.raises(RuntimeError, match="different run"):
        asyncio.run(CANARY["_verify_visual_report"](client, "run-1"))


def test_service_errors_retain_the_operation_and_public_message():
    with pytest.raises(RuntimeError, match="render failed: source unavailable"):
        CANARY["_structured"](
            response({"error": {"message": "source unavailable"}}, error=True), "render"
        )


@pytest.mark.parametrize(
    "content",
    [
        SimpleNamespace(blob=PNG, text=None),
        SimpleNamespace(blob=base64.b64encode(PNG).decode(), text=None),
        SimpleNamespace(blob=None, text="readable text"),
    ],
)
def test_resource_bytes_accepts_supported_mcp_content(content):
    assert CANARY["_resource_bytes"](SimpleNamespace(contents=[content]))


@pytest.mark.parametrize("sensor", ["sentinel-1", "sentinel-2"])
@pytest.mark.parametrize("total", [0, 478])
def test_complete_consumption_canary_samples_results_and_reuses_deployment_key(
    monkeypatch, capsys, total, sensor
):
    report = ReportClient()
    calls = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            names = (CANARY["REQUIRED_TOOLS"] - {"sentinel_2_vessel_detection_start"}) | {
                f"sentinel_{sensor[-1]}_vessel_detection_start"
            }
            return SimpleNamespace(tools=[SimpleNamespace(name=name) for name in names])

        async def call_tool(self, name, arguments):
            calls.append((name, arguments))
            if name == "catalog_get_record":
                return response({"collection": "s2", "id": "record"})
            if name == f"sentinel_{sensor[-1]}_vessel_detection_start":
                return response({"id": "run-1"})
            if name == "vessel_detection_get_status":
                return response(
                    {"status": "succeeded", "source": {"collection": "s2", "record_id": "record"}}
                )
            if name == "vessel_detection_get_result":
                assert arguments == {"run_id": "run-1", "limit": 1}
                return response(
                    {
                        "run_id": "run-1",
                        "total": total,
                        "detections": [{"id": "one"}] if total else [],
                        "next_cursor": "next" if total else None,
                    }
                )
            return await report.call_tool(name, arguments)

        async def read_resource(self, uri):
            return await report.read_resource(uri)

    monkeypatch.setitem(CANARY["check"].__globals__, "Client", Client)
    for job_id in ("100", "100", "101"):
        checked = asyncio.run(
            CANARY["check"](
                "http://unused.invalid", "s2", "record", "commit",
                sensor=sensor, deployment_job_id=job_id,
            )
        )
        assert checked["status"] == "passed"
        assert checked["sensor"] == sensor
        assert checked["result"] == {"total": total, "sample_candidates": int(bool(total))}
        assert set(checked["timings_seconds"]) == {
            "capabilities", "catalog", "detection_submit", "detection_wait", "results",
            "render", "read_report.html", "read_overview.png",
        }
        assert all(value >= 0 for value in checked["timings_seconds"].values())
        captured = capsys.readouterr()
        assert captured.out == ""
        events = [json.loads(line) for line in captured.err.splitlines()]
        assert len(events) == 2 * len(checked["timings_seconds"])
        assert all(event["sensor"] == sensor for event in events)
        assert all(event["outcome"] == "started" for event in events[::2])
        assert all(event["outcome"] == "passed" for event in events[1::2])
    starts = [
        arguments
        for name, arguments in calls
        if name == f"sentinel_{sensor[-1]}_vessel_detection_start"
    ]
    assert (
        starts[0]["idempotency_key"]
        == starts[1]["idempotency_key"]
        == (f"production-s{sensor[-1]}-canary-commit-100")
    )

    assert starts[2]["idempotency_key"] != starts[0]["idempotency_key"]

    async def checked_again(*args, **kwargs):
        assert kwargs["deployment_job_id"] == "100"
        return checked

    monkeypatch.setitem(CANARY["main"].__globals__, "check", checked_again)
    monkeypatch.setattr(
        "sys.argv", ["canary", "--collection", "s2", "--record-id", "record",
                     "--deployment-sha", "commit", "--sensor", sensor,
                     "--deployment-job-id", "100"],
    )
    CANARY["main"]()
    captured = capsys.readouterr()
    assert json.loads(captured.out) == checked
    assert captured.err == ""


def test_stage_timings_are_monotonic_flushed_and_report_failures(monkeypatch):
    import io

    class Progress(io.StringIO):
        flushes = 0

        def flush(self):
            self.flushes += 1

    output = Progress()
    clock = iter([20.0, 22.5])
    monkeypatch.setattr(CANARY["time"],
                        "monotonic", lambda: next(clock))
    monkeypatch.setattr("sys.stderr", output)
    timings = CANARY["_Timings"]("sentinel-1")
    with pytest.raises(RuntimeError, match="private failure"):
        with timings.stage("render"):
            raise RuntimeError("private failure")
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    assert timings.seconds == {"render": 2.5}
    assert [event["outcome"] for event in events] == ["started", "failed"]
    assert events[-1]["seconds"] == 2.5
    assert output.flushes == 2
    assert "private failure" not in output.getvalue()


@pytest.mark.parametrize("sensor", ["sentinel-1", "sentinel-2"])
def test_retry_job_does_not_reuse_previous_terminal_failure(monkeypatch, sensor):
    starts = []

    class Client(ReportClient):
        def __init__(self, *args, **kwargs):
            super().__init__()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            names = CANARY["REQUIRED_TOOLS"] | {f"sentinel_{sensor[-1]}_vessel_detection_start"}
            return SimpleNamespace(tools=[SimpleNamespace(name=name) for name in names])

        async def call_tool(self, name, arguments):
            if name == "catalog_get_record":
                return response({"collection": "collection", "id": "record"})
            if name == f"sentinel_{sensor[-1]}_vessel_detection_start":
                starts.append(arguments["idempotency_key"])
                # The service retains the first CI attempt's failed run forever.
                failed = arguments["idempotency_key"].endswith("-100")
                return response({"id": "failed-run" if failed else "run-1"})
            if name == "vessel_detection_get_status":
                return response({
                    "status": "failed" if arguments["run_id"] == "failed-run" else "succeeded",
                    "source": {"collection": "collection", "record_id": "record"},
                })
            if name == "vessel_detection_get_result":
                return response({"run_id": "run-1", "total": 0, "detections": []})
            return await super().call_tool(name, arguments)

    monkeypatch.setitem(CANARY["check"].__globals__, "Client", Client)
    for job_id in ("100", "100", "101", "101"):
        check = CANARY["check"](
            "offline", "collection", "record", "same-commit",
            deployment_job_id=job_id, sensor=sensor,
        )
        if job_id == "100":
            with pytest.raises(Exception, match="Vessel canary ended in failed"):
                asyncio.run(check)
        else:
            report = asyncio.run(check)
            assert report["run_id"] == "run-1"
            assert report["deployment_job_id"] == job_id
    assert starts[0] == starts[1]
    assert starts[2] == starts[3]
    assert starts[0] != starts[2]


@pytest.mark.parametrize("job_id", ["", "not-a-job", "１２３"])
def test_canary_requires_valid_job_identity_before_connecting(job_id):
    with pytest.raises(ValueError, match="job ID must be numeric"):
        asyncio.run(CANARY["check"](
            "offline", "collection", "record", "same-commit", deployment_job_id=job_id,
        ))


@pytest.mark.parametrize("status", ["failed", "cancelled", "running"])
def test_canary_rejects_failed_or_unfinished_runs(status):
    class Client:
        async def call_tool(self, name, arguments):
            return response({"status": status})

    with pytest.raises(RuntimeError, match="ended in|did not reach"):
        asyncio.run(CANARY["_wait_for_succeeded"](Client(), "run-1", max_polls=1, poll_interval=0))


def test_result_pagination_requires_unique_candidates_and_terminal_count() -> None:
    source = {"collection": "sentinel-2", "record_id": "record-1"}
    provenance = {"model": "fixture"}

    class Client:
        def __init__(self, pages):
            self.pages = list(pages)

        async def call_tool(self, name, arguments):
            assert name == "vessel_detection_get_result"
            return response(self.pages.pop(0))

    pages = [
        {
            "run_id": "run-1",
            "total": 2,
            "source": source,
            "provenance": provenance,
            "detections": [{"id": "a"}],
            "next_cursor": "next",
        },
        {
            "run_id": "run-1",
            "total": 2,
            "source": source,
            "provenance": provenance,
            "detections": [{"id": "b"}],
            "next_cursor": None,
        },
    ]
    assert len(asyncio.run(CANARY["_all_result_pages"](Client(pages), "run-1"))) == 2

    duplicate = [
        {
            "run_id": "run-1",
            "total": 2,
            "source": source,
            "provenance": provenance,
            "detections": [{"id": "a"}],
            "next_cursor": "next",
        },
        {
            "run_id": "run-1",
            "total": 2,
            "source": source,
            "provenance": provenance,
            "detections": [{"id": "a"}],
            "next_cursor": None,
        },
    ]
    with pytest.raises(RuntimeError, match="repeated"):
        asyncio.run(CANARY["_all_result_pages"](Client(duplicate), "run-1"))


@pytest.mark.parametrize("sensor", ["sentinel-1", "sentinel-2"])
@pytest.mark.parametrize("total", [0, 2])
def test_release_acceptance_exhausts_results_for_either_sensor(monkeypatch, sensor, total):
    report = ReportClient()
    source = {"collection": "collection", "record_id": "record"}
    provenance = {"model": "fixture"}
    cursors = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            names = (CANARY["REQUIRED_TOOLS"] - {"sentinel_2_vessel_detection_start"}) | {
                f"sentinel_{sensor[-1]}_vessel_detection_start"
            }
            return SimpleNamespace(tools=[SimpleNamespace(name=n) for n in names])

        async def call_tool(self, name, arguments):
            if name == "catalog_get_record":
                return response({"collection": source["collection"], "id": source["record_id"]})
            if name == f"sentinel_{sensor[-1]}_vessel_detection_start":
                return response({"id": "run-1"})
            if name == "vessel_detection_get_status":
                return response({"status": "succeeded", "source": source})
            if name == "vessel_detection_get_result":
                assert arguments["limit"] == 200
                cursors.append(arguments["cursor"])
                first = arguments["cursor"] is None
                return response(
                    {
                        "run_id": "run-1",
                        "sensor": sensor,
                        "source": source,
                        "provenance": provenance,
                        "total": total,
                        "detections": [{"id": "one" if first else "two"}] if total else [],
                        "next_cursor": "next" if total and first else None,
                    }
                )
            return await report.call_tool(name, arguments)

        async def read_resource(self, uri):
            return await report.read_resource(uri)

    monkeypatch.setitem(CANARY["check"].__globals__, "Client", Client)
    checked = asyncio.run(
        CANARY["check"](
            "offline",
            "collection",
            "record",
            "commit",
            deployment_job_id="100",
            sensor=sensor,
            all_results=True,
        )
    )
    assert checked["result"] == {
        "pages": 2 if total else 1,
        "total": total,
        "source": source,
        "provenance": provenance,
    }
    assert cursors == ([None, "next"] if total else [None])
    assert report.reads == ["report.html", "overview.png"]
