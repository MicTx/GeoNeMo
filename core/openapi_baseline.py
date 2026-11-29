# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded retrieval of an OpenAPI baseline from a local Git repository."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

MAX_OPENAPI_BYTES = 16 * 1024 * 1024
# The contract's path: in contracts/ since phase 2 of the restructure, in services/ before it,
# and at the root of the standalone Services repository.
BASELINE_PATHS = (b"contracts/openapi/v1.json", b"services/openapi/v1.json", b"openapi/v1.json")


def read_baseline(
    *,
    repository_root: Path,
    ref: str,
    repo_factory: Callable[[str], Any] | None = None,
) -> bytes:
    """Read and minimally validate one historical repository OpenAPI snapshot."""

    if not ref or len(ref) != 40 or any(character not in "0123456789abcdef" for character in ref):
        raise ValueError("base Git ref must be a lowercase 40-character SHA")
    if repo_factory is None:
        from dulwich.repo import Repo

        repo_factory = Repo
    repository = repo_factory(str(repository_root))
    try:
        commit = repository[ref.encode("ascii")]
        tree = repository[commit.tree]
        content = repository[_lookup(repository, tree)].data
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("base OpenAPI file is unavailable from the local Git checkout") from exc
    finally:
        close = getattr(repository, "close", None)
        if close is not None:
            close()
    if not isinstance(content, bytes) or len(content) > MAX_OPENAPI_BYTES:
        raise RuntimeError("base OpenAPI file exceeds the download limit")
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("paths"), dict):
        raise RuntimeError("base OpenAPI file is not an OpenAPI document")
    return content


def _lookup(repository: Any, tree: Any) -> bytes:
    for path in BASELINE_PATHS:
        try:
            return tree.lookup_path(repository.__getitem__, path)[1]
        except KeyError:
            continue
    raise KeyError(BASELINE_PATHS[0])
