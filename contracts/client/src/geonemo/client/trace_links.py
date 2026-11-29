# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional private Phoenix project lookup for its project-qualified browser route.

Core's settings name the trace store (``phoenix_endpoint``, ``public_phoenix_endpoint``).
The agent service and monitoring both link runs to their traces through these helpers, so
they live in the contracts beside the run trace identity (``agent_runs``) and neither
reference part imports core or the other part for them.
"""

from __future__ import annotations

from urllib.parse import quote, urlsplit, urlunsplit

import httpx


def phoenix_trace_url(
    *,
    endpoint: str | None,
    public_endpoint: str,
    project: str,
    trace_id: str | None,
) -> str | None:
    """Build the browser URL of a trace in Phoenix.

    Args:
        endpoint: Private Phoenix endpoint used for the lookup; ``None`` disables links.
        public_endpoint: Public Phoenix URL the link is built on.
        project: Phoenix project name.
        trace_id: Trace to link to.

    Returns:
        The URL, or ``None`` if links are disabled, the trace is unknown or the endpoints are
        unusable.
    """
    if not endpoint or not trace_id:
        return None
    try:
        # A separate request deliberately carries no Platform/provider credentials.
        parsed_public = urlsplit(public_endpoint)
        if (
            parsed_public.scheme not in {"http", "https"}
            or not parsed_public.hostname
            or parsed_public.username
            or parsed_public.password
            or parsed_public.query
            or parsed_public.fragment
        ):
            return None
        response = httpx.get(
            f"{endpoint.rstrip('/')}/v1/projects/{quote(project, safe='')}",
            timeout=2,
        )
        response.raise_for_status()
        project_id = response.json()["data"]["id"]
        if not isinstance(project_id, str) or not project_id:
            return None
        return (
            f"{public_endpoint.rstrip('/')}/projects/{quote(project_id, safe='')}/traces/"
            f"{quote(trace_id, safe='')}"
        )
    except Exception:
        # Optional observability never replaces the completed primary result.
        return None


def project_url_from_trace_url(trace_url: str | None) -> str | None:
    """Derive the Phoenix project URL from a trace URL.

    Returns:
        The project URL, or ``None`` if ``trace_url`` is empty or not a plain HTTP(S) URL.
    """
    if not trace_url:
        return None
    try:
        parsed = urlsplit(trace_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            return None
        path, marker, trace_id = parsed.path.rpartition("/traces/")
        if not marker or not trace_id or "/projects/" not in path:
            return None
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    except ValueError:
        return None


def phoenix_session_url(
    *, endpoint: str | None, public_endpoint: str, session_id: str
) -> str | None:
    """Build the browser URL of a Phoenix session.

    Args:
        endpoint: Private Phoenix endpoint used for the lookup; ``None`` disables links.
        public_endpoint: Public Phoenix URL the link is built on.
        session_id: Session ID, such as ``AgentTraceContext.session_id``.

    Returns:
        The URL, or ``None`` if links are disabled, the session is unknown or the endpoints are
        unusable.
    """
    if not endpoint:
        return None
    try:
        parsed_public = urlsplit(public_endpoint)
        if (
            parsed_public.scheme not in {"http", "https"}
            or not parsed_public.hostname
            or parsed_public.username
            or parsed_public.password
            or parsed_public.query
            or parsed_public.fragment
        ):
            return None
        response = httpx.get(
            f"{endpoint.rstrip('/')}/v1/sessions/{quote(session_id, safe='')}", timeout=2
        )
        response.raise_for_status()
        data = response.json()["data"]
        project_id, identifier = data["project_id"], data["id"]
        if (
            not isinstance(project_id, str)
            or not project_id
            or not isinstance(identifier, str)
            or not identifier
            or data.get("session_id") != session_id
        ):
            return None
        return (
            f"{public_endpoint.rstrip('/')}/projects/{quote(project_id, safe='')}/"
            f"sessions/{quote(identifier, safe='')}"
        )
    except Exception:
        return None
