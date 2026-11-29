# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from geonemo.core.openapi_baseline import MAX_OPENAPI_BYTES, read_baseline


class _Repository:
    def __init__(self, content: object) -> None:
        self.content = content
        self.closed = False

    def __getitem__(self, key):
        if key == b"a" * 40:
            return SimpleNamespace(tree=b"tree")
        if key == b"tree":
            return SimpleNamespace(lookup_path=lambda _get, _path: (0o100644, b"blob"))
        if key == b"blob":
            return SimpleNamespace(data=self.content)
        raise KeyError(key)

    def close(self) -> None:
        self.closed = True


class _MissingRepository(_Repository):
    def __getitem__(self, key):
        raise KeyError(key)


def test_read_baseline_uses_local_repository_and_closes_it() -> None:
    repository = _Repository(b'{"openapi":"3.1.0","paths":{}}')

    content = read_baseline(
        repository_root=Path("/checkout"),
        ref="a" * 40,
        repo_factory=lambda path: repository if path == "/checkout" else None,
    )

    assert content.endswith(b"}")
    assert repository.closed is True


def test_read_baseline_rejects_refs_missing_files_invalid_json_and_oversize() -> None:
    with pytest.raises(ValueError, match="40-character SHA"):
        read_baseline(repository_root=Path("."), ref="main", repo_factory=_Repository)

    with pytest.raises(RuntimeError, match="unavailable"):
        read_baseline(
            repository_root=Path("."),
            ref="a" * 40,
            repo_factory=lambda _path: _MissingRepository(b"{}"),
        )

    invalid = _Repository(b"[]")
    with pytest.raises(RuntimeError, match="OpenAPI document"):
        read_baseline(
            repository_root=Path("."), ref="a" * 40, repo_factory=lambda _path: invalid
        )

    oversized = _Repository(b"{" + b" " * MAX_OPENAPI_BYTES)
    with pytest.raises(RuntimeError, match="download limit"):
        read_baseline(
            repository_root=Path("."), ref="a" * 40, repo_factory=lambda _path: oversized
        )


def test_read_baseline_falls_back_to_the_contract_paths_before_phase_2() -> None:
    looked_up = []

    class _OldTree:
        def lookup_path(self, _get, path):
            looked_up.append(path)
            if path != b"services/openapi/v1.json":
                raise KeyError(path)
            return 0o100644, b"blob"

    class _OldRepository(_Repository):
        def __getitem__(self, key):
            return _OldTree() if key == b"tree" else super().__getitem__(key)

    content = read_baseline(
        repository_root=Path("."),
        ref="a" * 40,
        repo_factory=lambda _path: _OldRepository(b'{"openapi":"3.1.0","paths":{}}'),
    )

    assert content.startswith(b"{")
    assert looked_up == [b"contracts/openapi/v1.json", b"services/openapi/v1.json"]
