# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic provider-free NeMo Platform v2 fake for disposable verification."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

STATE = Path(os.environ.get("FAKE_PLATFORM_STATE", "/state/platform.json"))
REVISION = "a8b4f52ec31a993c8f4bdc0f0ce2f562a798da72"


def load() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"agents": {}, "filesets": {}, "conflict": False, "mutations": []}


def save(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, sort_keys=True))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("content-length", "0")))

    def reply(
        self,
        status: int,
        value: object = None,
        content_type: str = "application/json",
    ) -> None:
        payload = value if isinstance(value, bytes) else json.dumps(value or {}).encode()
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        state = load()
        path = unquote(urlsplit(self.path).path)
        if path == "/cluster-info":
            return self.reply(200, {"platform_version": "0.5.0", "revision": REVISION})
        if path == "/__test__/state":
            return self.reply(200, state)
        if "/filesets/" in path:
            tail = path.split("/filesets/", 1)[1]
            name = tail.split("/", 1)[0]
            record = state["filesets"].get(name)
            if not record:
                return self.reply(404)
            if tail.endswith("/files"):
                files = [
                    {"path": key, "size": len(bytes.fromhex(value))}
                    for key, value in sorted(record["files"].items())
                ]
                return self.reply(200, {"data": files})
            if "/-/" in tail:
                filename = tail.split("/-/", 1)[1]
                value = record["files"].get(filename)
                if value is None:
                    return self.reply(404)
                return self.reply(200, bytes.fromhex(value), "application/octet-stream")
            return self.reply(200, {"name": name, "custom_fields": record["custom_fields"]})
        if "/agents/" in path:
            name = path.rsplit("/", 1)[1]
            if state["conflict"] and not name.startswith("geonemo-validate-"):
                return self.reply(
                    200,
                    {
                        "id": "conflicting-agent",
                        "name": name,
                        "config_format": "nemo-agents-spec-v1",
                        "config": {"name": "different"},
                    },
                )
            record = state["agents"].get(name)
            return self.reply(200, record) if record else self.reply(404)
        return self.reply(404)

    def do_POST(self) -> None:  # noqa: N802
        state = load()
        path = urlsplit(self.path).path
        if path == "/__test__/conflict":
            state["conflict"] = True
            save(state)
            return self.reply(200)
        if path == "/__test__/clear":
            state["conflict"] = False
            save(state)
            return self.reply(200)
        value = json.loads(self.body() or b"{}")
        if path.endswith("/filesets"):
            name = value["name"]
            if name in state["filesets"]:
                return self.reply(409)
            state["filesets"][name] = {"custom_fields": value.get("custom_fields", {}), "files": {}}
            state["mutations"].append(["POST", "fileset", name])
            save(state)
            return self.reply(200, {"name": name, "custom_fields": value.get("custom_fields", {})})
        if path.endswith("/agents"):
            name = value["name"]
            if state["conflict"] or name in state["agents"]:
                return self.reply(409)
            record = {"id": f"agent-{len(state['agents']) + 1}", **value}
            state["agents"][name] = record
            state["mutations"].append(["POST", "agent", name])
            save(state)
            return self.reply(200, record)
        return self.reply(404)

    def do_PUT(self) -> None:  # noqa: N802
        state = load()
        path = unquote(urlsplit(self.path).path)
        tail = path.split("/filesets/", 1)[1]
        name, filename = tail.split("/-/", 1)
        state["filesets"][name]["files"][filename] = self.body().hex()
        state["mutations"].append(["PUT", "file", f"{name}/{filename}"])
        save(state)
        self.reply(200)

    def do_DELETE(self) -> None:  # noqa: N802
        state = load()
        name = unquote(urlsplit(self.path).path).rsplit("/", 1)[1]
        if name.startswith("geonemo-validate-"):
            state["agents"].pop(name, None)
            save(state)
            return self.reply(204)
        state["mutations"].append(["DELETE", "unexpected", name])
        save(state)
        self.reply(409)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
