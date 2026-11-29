# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Browser-once or personal-token login without service-plane dependencies."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib
import json
import secrets
import sys
import time
import webbrowser
from base64 import urlsafe_b64encode
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from .client import GeoNeMoClient
from .credentials import load_credentials, save_credentials


def _authorization_metadata(client, endpoint):
    discovery = client.get(endpoint + "/.well-known/oauth-authorization-server")
    discovery.raise_for_status()
    metadata = discovery.json()
    # The OAuth server serializes its root issuer as an absolute URL ending in '/'.
    if metadata["issuer"].rstrip("/") != endpoint:
        raise ValueError("Authorization issuer does not match Services")
    for field in ("registration_endpoint", "authorization_endpoint", "token_endpoint"):
        if (
            urlsplit(metadata[field]).netloc != urlsplit(endpoint).netloc
            or urlsplit(metadata[field]).scheme != urlsplit(endpoint).scheme
        ):
            raise ValueError("Authorization endpoints must belong to Services")
    return metadata


def browser_login(endpoint):
    """Sign in through the browser with OAuth authorization code and PKCE.

    Opens the authorization page, waits up to five minutes for the redirect on a
    loopback port, and exchanges the code for tokens.

    Args:
        endpoint: GeoNeMo server base URL, such as ``https://geonemo.example.com``.

    Returns:
        The token response plus ``client_id``, ``token_endpoint`` and ``expires_at``.

    Raises:
        ValueError: If the authorization server's endpoints do not belong to the
            server, or sign-in times out.
        httpx.HTTPError: If a request to the authorization server fails.
    """
    result = {}
    state = secrets.token_urlsafe(32)

    class Callback(BaseHTTPRequestHandler):
        def do_GET(self):
            params = parse_qs(urlsplit(self.path).query)
            if params.get("state") != [state] or not params.get("code"):
                self.send_error(400, "Invalid authorization callback")
                return
            result["code"] = params["code"][0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"GeoNeMo sign-in complete. You can close this window.")

        def log_message(self, *_):
            pass

    with (
        HTTPServer(("127.0.0.1", 0), Callback) as server,
        httpx.Client(timeout=15, follow_redirects=False) as client,
    ):
        redirect = f"http://127.0.0.1:{server.server_port}/callback"
        metadata = _authorization_metadata(client, endpoint)
        response = client.post(
            metadata["registration_endpoint"],
            json={
                "client_name": "GeoNeMo CLI",
                "redirect_uris": [redirect],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        response.raise_for_status()
        client_id = response.json()["client_id"]
        verifier = secrets.token_urlsafe(48)
        challenge = (
            urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        )
        url = (
            metadata["authorization_endpoint"]
            + "?"
            + urlencode(
                {
                    "client_id": client_id,
                    "redirect_uri": redirect,
                    "response_type": "code",
                    "state": state,
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "resource": endpoint,
                    "scope": (
                        "services:read tools:execute agents:control gkb:publish connections:manage"
                    ),
                }
            )
        )
        print("Opening browser for GeoNeMo authorization…")
        webbrowser.open(url)
        server.timeout = 1
        deadline = time.monotonic() + 300
        while not result and time.monotonic() < deadline:
            server.handle_request()
        if not result:
            raise ValueError("Sign-in timed out; headless users can use login --token")
        response = client.post(
            metadata["token_endpoint"],
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "redirect_uri": redirect,
                "code": result["code"],
                "code_verifier": verifier,
                "resource": endpoint,
            },
        )
        response.raise_for_status()
        row = response.json()
        row.update(
            client_id=client_id,
            token_endpoint=metadata["token_endpoint"],
            expires_at=time.time() + row["expires_in"],
        )
        return row


# Optional parts' client areas that add commands to this CLI, loaded by module name; a
# missing area is skipped, so the toolkit's commands work without it. The agent service's
# inference area has the connection commands (P39).
COMMAND_AREAS = ("geonemo.reference.orchestration.agent_service.client.inference",)


def _command_areas():
    found = []
    for name in COMMAND_AREAS:
        try:
            found.append(importlib.import_module(name))
        except ModuleNotFoundError as exc:
            # The area, or a package above it, is not installed.
            if exc.name is None or not (name == exc.name or name.startswith(exc.name + ".")):
                raise
    return found


def build_parser():
    """Build the ``geonemo`` command-line parser.

    Returns:
        An ``argparse.ArgumentParser`` with ``login``, ``logout`` and ``whoami``,
        plus the commands of any installed optional client area.
    """
    parser = argparse.ArgumentParser(
        prog="geonemo", description="Sign in to a GeoNeMo server and call it from the shell."
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Public GeoNeMo server URL, such as https://geonemo.example.com",
    )
    commands = parser.add_subparsers(dest="command", required=True, help="Command to run")
    login = commands.add_parser("login", help="Sign in through the browser, or with a token")
    login.add_argument("--token", action="store_true", help="Read a personal token without echo")
    commands.add_parser("logout", help="Revoke and forget the saved sign-in")
    commands.add_parser("whoami", help="Show the identity the server sees")
    # Optional areas add their commands (the agent service's inference connections today).
    for area in _command_areas():
        area.add_commands(commands)
    return parser


def main():
    """Run the ``geonemo`` command line: parse arguments and run one command.

    Exits with status 1 and a short message on any request failure.
    """
    parser = build_parser()
    areas = _command_areas()
    args = parser.parse_args()
    endpoint = args.url.rstrip("/")
    parsed = urlsplit(endpoint)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
        parser.error("--url must be a credential-free Services URL")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        parser.error("HTTPS is required except for loopback development")
    try:
        if args.command == "login":
            row = (
                {"access_token": getpass.getpass("GeoNeMo personal token: ")}
                if args.token
                else browser_login(endpoint)
            )
            with GeoNeMoClient(endpoint, token=row["access_token"]) as client:
                client.transport.request("GET", "/v1/auth/me", operation="sign-in verification")
            save_credentials(endpoint, row)
            print("Signed in.")
        elif args.command == "logout":
            row = load_credentials(endpoint)
            if row.get("refresh_token"):
                with httpx.Client(timeout=15, follow_redirects=False) as client:
                    client.post(
                        endpoint + "/revoke",
                        data={"token": row["refresh_token"], "client_id": row["client_id"]},
                    )
            save_credentials(endpoint, None)
            print("Signed out.")
        else:
            with GeoNeMoClient(endpoint) as client:
                if args.command == "whoami":
                    value = client.transport.request_json(
                        "GET", "/v1/auth/me", dict, operation="identity"
                    )
                else:
                    area = next(area for area in areas if args.command in area.COMMANDS)
                    value = area.run_command(args, client.transport)
                print(json.dumps(value, indent=2))
    except Exception:
        print("GeoNeMo request failed. Check sign-in and service availability.", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
