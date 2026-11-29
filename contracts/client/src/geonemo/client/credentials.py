# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private local authorization cache shared by the CLI, Python and stdio clients."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx

try:
    import fcntl
except ImportError:  # Explicit token= clients do not depend on the POSIX local cache.
    fcntl = None


def credential_path():
    """Return the path of the local credentials file, ``$XDG_CONFIG_HOME/geonemo/credentials.json``
    (default ``~/.config/geonemo/credentials.json``).
    """
    return (
        Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
        / "geonemo"
        / "credentials.json"
    )


def _read(path):
    if not path.exists():
        return {}
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor) as source:
        status = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(status.st_mode)
            or status.st_uid != os.getuid()
            or status.st_mode & 0o077
        ):
            raise ValueError("GeoNeMo credential file must be owned by you with mode 0600")
        return json.load(source)


@contextmanager
def _locked():
    if fcntl is None:
        raise ValueError("local GeoNeMo login requires a POSIX host; use an explicit bearer token")
    path = credential_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.is_symlink() or path.parent.stat().st_uid != os.getuid():
        raise ValueError("unsafe GeoNeMo credential directory")
    if path.parent.stat().st_mode & 0o077:
        raise ValueError("GeoNeMo credential directory must have mode 0700")
    lock = os.open(path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield path
    finally:
        os.close(lock)


def _write(path, rows):
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w") as destination:
            json.dump(rows, destination)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_credentials(endpoint, value):
    """Store, or with ``value=None`` remove, the credentials saved for an endpoint.

    Args:
        endpoint: Service base URL; a trailing slash is ignored.
        value: Credential record to save, or ``None`` to delete it.
    """
    with _locked() as path:
        rows = _read(path)
        if value is None:
            rows.pop(endpoint.rstrip("/"), None)
        else:
            rows[endpoint.rstrip("/")] = value
        _write(path, rows)


def load_credentials(endpoint):
    # No file means no implicit login; credential-free fixture clients stay offline.
    """Load the credentials saved for an endpoint, refreshing an expired access token.

    Args:
        endpoint: Service base URL; a trailing slash is ignored.

    Returns:
        The saved record, or an empty dict when there is no credentials file or no entry.

    Raises:
        ValueError: If the token is expired and cannot be refreshed; run ``geonemo login``.
    """
    if not credential_path().exists():
        return {}
    with _locked() as path:
        rows = _read(path)
        row = rows.get(endpoint.rstrip("/"), {})
        if row.get("refresh_token") and row.get("expires_at", 0) < time.time() + 60:
            try:
                if (
                    urlsplit(row["token_endpoint"]).netloc != urlsplit(endpoint).netloc
                    or urlsplit(row["token_endpoint"]).scheme != urlsplit(endpoint).scheme
                ):
                    raise ValueError("invalid authorization endpoint")
                with httpx.Client(timeout=15, follow_redirects=False) as client:
                    response = client.post(
                        row["token_endpoint"],
                        data={
                            "grant_type": "refresh_token",
                            "refresh_token": row["refresh_token"],
                            "client_id": row["client_id"],
                            "resource": endpoint.rstrip("/"),
                        },
                    )
                    response.raise_for_status()
                    refreshed = response.json()
                row.update(refreshed, expires_at=time.time() + refreshed["expires_in"])
                rows[endpoint.rstrip("/")] = row
                _write(path, rows)
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                raise ValueError("GeoNeMo authorization expired; run geonemo login") from exc
        return row
