#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Invoke a Services-hosted agent and render its durable run for a human."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from typing import Any

TERMINAL = {"succeeded", "failed", "cancelled", "expired"}


class ServicesError(RuntimeError):
    """A public GeoNemo Services request failed."""


class Client:
    def __init__(self, base_url: str, token: str | None, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self._url(path), data=body, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                value = json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise ServicesError(
                f"{method} {path} returned HTTP {error.code}: {detail}"
            ) from error
        except (OSError, ValueError) as error:
            raise ServicesError(f"{method} {path} failed: {error}") from error
        if not isinstance(value, dict):
            raise ServicesError(f"{method} {path} returned a non-object response")
        return value

    def events(self, path: str) -> Iterator[tuple[str, dict[str, Any]]]:
        separator = "&" if "?" in path else "?"
        request = urllib.request.Request(
            self._url(f"{path}{separator}follow=true"),
            headers={
                "Accept": "text/event-stream",
                **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                event_name = "message"
                data: list[str] = []
                for raw_line in response:
                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if not line:
                        if data:
                            value = json.loads("\n".join(data))
                            if isinstance(value, dict):
                                yield event_name, value
                        event_name, data = "message", []
                    elif line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data.append(line[5:].lstrip())
        except (urllib.error.HTTPError, OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ServicesError(f"event stream failed: {error}") from error

    def _url(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        return f"{self.base_url}/{path.lstrip('/')}"


def _identifier(value: dict[str, Any], *paths: tuple[str, ...]) -> str:
    for path in paths:
        current: Any = value
        for key in path:
            current = current.get(key) if isinstance(current, dict) else None
        if isinstance(current, str) and current:
            return current
    raise ServicesError("Services response did not contain the expected identifier")


def _status(value: dict[str, Any]) -> str:
    run = value.get("run") if isinstance(value.get("run"), dict) else value
    return str(run.get("status", "unknown")).lower()


def _final_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        for key in ("final_response", "output", "response", "content", "text", "message"):
            if key in value and (text := _final_text(value[key])):
                return text
        for key in ("result", "run"):
            if key in value and (text := _final_text(value[key])):
                return text
    if isinstance(value, list):
        for item in reversed(value):
            if text := _final_text(item):
                return text
    return None


def _conversation_reply(
    client: Client, conversation_id: str, run: dict[str, Any]
) -> str | None:
    run_value = run.get("run") if isinstance(run.get("run"), dict) else run
    output_message_id = run_value.get("output_message_id")
    response = client.request("GET", f"/v1/conversations/{conversation_id}")
    messages = response.get("messages")
    if not isinstance(messages, list):
        return None
    if isinstance(output_message_id, str):
        for message in messages:
            if isinstance(message, dict) and message.get("id") == output_message_id:
                return _final_text(message)
    for message in reversed(messages):
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and (text := _final_text(message))
        ):
            return text
    return None


def _select_agent(client: Client, name: str) -> dict[str, Any]:
    response = client.request("GET", "/v1/agents")
    items = response.get("items")
    if not isinstance(items, list):
        raise ServicesError("GET /v1/agents did not return an items array")
    matches = [item for item in items if isinstance(item, dict) and item.get("name") == name]
    if len(matches) != 1:
        available = ", ".join(
            sorted(str(item.get("name")) for item in items if isinstance(item, dict))
        )
        raise ServicesError(
            f"expected one agent named {name!r}; found {len(matches)}"
            + (f" (available: {available})" if available else "")
        )
    return matches[0]


def _conversation(
    client: Client,
    agent_id: str,
    project_id: str,
    supplied_id: str | None,
    deployment_id: str | None,
) -> str:
    if supplied_id:
        response = client.request("GET", f"/v1/conversations/{supplied_id}")
        conversation = response.get("conversation", response)
        if not isinstance(conversation, dict) or conversation.get("agent_id") != agent_id:
            raise ServicesError("GEONEMO_CONVERSATION_ID belongs to a different agent")
        return supplied_id
    if not deployment_id:
        raise ServicesError(
            "select your owned deployment with --deployment-id or GEONEMO_DEPLOYMENT_ID"
        )
    response = client.request(
        "POST",
        "/v1/conversations",
        {
            "agent_id": agent_id,
            "project_id": project_id,
            "deployment_id": deployment_id,
            "title": "geonemo-dev CLI",
        },
    )
    return _identifier(response, ("id",), ("conversation", "id"))


def invoke_remote(
    *,
    services_url: str,
    agent_name: str,
    message: str,
    project_id: str,
    conversation_id: str | None = None,
    deployment_id: str | None = None,
    token: str | None = None,
    timeout_seconds: int = 300,
) -> str:
    """Create a durable Services run, follow it, print its reply, and return conversation ID."""

    if timeout_seconds < 1 or timeout_seconds > 3600:
        raise ServicesError("timeout-seconds must be between 1 and 3600")

    client = Client(services_url, token, min(timeout_seconds, 60))
    agent = _select_agent(client, agent_name)
    agent_id = _identifier(agent, ("id",))
    conversation_id = _conversation(
        client, agent_id, project_id, conversation_id, deployment_id
    )
    print(
        f"Conversation: {conversation_id} (set GEONEMO_CONVERSATION_ID to continue it)",
        file=sys.stderr,
    )
    created = client.request(
        "POST", f"/v1/conversations/{conversation_id}/runs", {"message": message}
    )
    run_id = _identifier(created, ("run", "id"), ("id",))
    events_url = created.get("events_url")
    deadline = time.monotonic() + timeout_seconds
    terminal_event: dict[str, Any] | None = None
    if isinstance(events_url, str) and events_url:
        try:
            for event_name, event in client.events(events_url):
                if event_name in {"run.succeeded", "run.failed", "run.cancelled"}:
                    terminal_event = event
                    break
                if time.monotonic() >= deadline:
                    break
        except ServicesError as error:
            print(f"Event stream unavailable; polling run: {error}", file=sys.stderr)

    result = client.request("GET", f"/v1/runs/{run_id}") if terminal_event is not None else None
    while result is None or _status(result) not in TERMINAL:
        if time.monotonic() >= deadline:
            raise ServicesError(f"run {run_id} did not finish within {timeout_seconds}s")
        result = client.request("GET", f"/v1/runs/{run_id}")
        if _status(result) not in TERMINAL:
            time.sleep(1)
    status = _status(result)
    text = _conversation_reply(client, conversation_id, result) or _final_text(result)
    if text:
        print(text)
    if status != "succeeded":
        raise ServicesError(f"run {run_id} finished with status {status}")
    if not text:
        print(f"Run {run_id} succeeded without a textual response.")
    return conversation_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--services-url", required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--conversation-id")
    parser.add_argument("--deployment-id", default=os.getenv("GEONEMO_DEPLOYMENT_ID"))
    parser.add_argument("--token")
    parser.add_argument("--timeout-seconds", type=int, default=300)
    args = parser.parse_args(argv)
    invoke_remote(
        services_url=args.services_url,
        agent_name=args.agent,
        message=args.message,
        project_id=args.project_id,
        conversation_id=args.conversation_id,
        deployment_id=args.deployment_id,
        token=args.token,
        timeout_seconds=args.timeout_seconds,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ServicesError as error:
        print(f"geonemo-dev: {error}", file=sys.stderr)
        raise SystemExit(1) from error
