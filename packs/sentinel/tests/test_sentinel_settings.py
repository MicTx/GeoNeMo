# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from pydantic import ValidationError

from geonemo.packs.sentinel.settings import SentinelSettings


def test_sentinel_settings_parse_roots_and_enforce_concurrency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    monkeypatch.setenv("GEONEMO_SENTINEL_ROOTS", f"{first}:{second}")
    settings = SentinelSettings()
    assert settings.roots == [first, second]
    with pytest.raises(ValidationError):
        SentinelSettings(roots=[first], concurrency=5)


def test_destination_must_be_strictly_below_allowlisted_root(tmp_path: Path) -> None:
    root = tmp_path / "sentinel"
    root.mkdir()
    settings = SentinelSettings(roots=[root])

    destination = settings.resolve_destination(root / "sample-region", create=True)
    assert destination.is_dir()
    with pytest.raises(ValueError, match="beneath"):
        settings.resolve_destination(root)
    with pytest.raises(ValueError, match="beneath"):
        settings.resolve_destination(tmp_path / "elsewhere")


def test_destination_rejects_symlink_path(tmp_path: Path) -> None:
    root = tmp_path / "sentinel"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)

    settings = SentinelSettings(roots=[root])
    with pytest.raises(ValueError, match="symlink"):
        settings.resolve_destination(root / "link" / "collection")


def test_credentials_are_required_only_for_provider_operations(tmp_path: Path) -> None:
    settings = SentinelSettings(roots=[tmp_path])
    with pytest.raises(ValueError, match="ACCESS_KEY"):
        settings.require_provider_credentials()

    settings = SentinelSettings(
        roots=[tmp_path],
        s3_access_key="access",
        s3_secret_key="secret",
        s3_session_token="token",
    )
    assert settings.require_provider_credentials() == ("access", "secret", "token")


def test_services_api_endpoint_uses_public_host_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GEONEMO_SERVICES_API_ENDPOINT", "http://127.0.0.1:8765/")
    settings = SentinelSettings(roots=[tmp_path])

    assert settings.services_api_endpoint == "http://127.0.0.1:8765"
    with pytest.raises(ValidationError, match="credential-free"):
        SentinelSettings(
            roots=[tmp_path],
            services_api_endpoint="http://user:password@127.0.0.1:8765",
        )


def test_media_root_defaults_to_storage_and_resolves_destination_ancestor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "sentinel" / "sample-region"
    destination.mkdir(parents=True)
    monkeypatch.setenv("GEONEMO_SENTINEL_MEDIA_ROOT", str(tmp_path))
    settings = SentinelSettings(roots=[tmp_path])

    assert settings.media_root == tmp_path
    assert settings.resolve_media_root(destination) == tmp_path.resolve()
    nested = destination / "source"
    nested.mkdir()
    with pytest.raises(ValueError, match="within"):
        settings.resolve_media_root(destination, media_root=nested)


def test_media_root_rejects_symlink(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    real_root.mkdir()
    destination = real_root / "collection"
    destination.mkdir()
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic link"):
        SentinelSettings(roots=[tmp_path]).resolve_media_root(
            destination,
            media_root=linked_root,
        )
