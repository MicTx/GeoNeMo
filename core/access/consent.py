# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CSP for browser consent and the registered OAuth callback redirect."""

import ipaddress
import re
from urllib.parse import urlsplit


def consent_policy(redirect_uri: str) -> str:
    """Allow only self and the concrete callback origin, never URL path/query data."""
    if any(ord(char) < 33 or ord(char) == 127 for char in redirect_uri):
        raise ValueError("invalid consent callback")
    parsed = urlsplit(redirect_uri)
    host = parsed.hostname or ""
    if parsed.username is not None or parsed.password is not None or parsed.fragment or not host:
        raise ValueError("invalid consent callback")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and host in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("invalid consent callback")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        host = host.encode("idna").decode("ascii")
        if not re.fullmatch(r"[A-Za-z0-9.-]+", host):
            raise ValueError("invalid consent callback") from None
    else:
        host = f"[{address}]" if address.version == 6 else str(address)
    origin = f"{parsed.scheme}://{host}"
    if parsed.port is not None:
        origin += f":{parsed.port}"
    return f"default-src 'none'; form-action 'self' {origin}; frame-ancestors 'none'"
