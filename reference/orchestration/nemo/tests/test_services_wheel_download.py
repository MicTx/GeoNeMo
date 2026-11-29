# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline artifact admission: preserve reviewed bytes and keep CI tokens on-host."""

import hashlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from ci.download_services_wheel import download

NAME = "geonemo_services_client-0.3.0-py3-none-any.whl"
REVISION = "a" * 40
HOST = "gitlab.example.test"


def lock(data):
    return {
        "services_client_package": (
            f"projects/435729/packages/generic/geonemo-services-client/{REVISION}/{NAME}"
        ),
        "services_client_revision": REVISION,
        "services_client_sha256": hashlib.sha256(data).hexdigest(),
    }


def test_download_keeps_exact_reviewed_bytes_and_token_in_header(tmp_path):
    data = b"reviewed wheel bytes"
    requests = []

    def open_request(request, *, timeout):
        requests.append(request)
        assert timeout == 60
        return BytesIO(data)

    wheel = tmp_path / NAME
    download(
        lock(data),
        wheel,
        token="private-job-token",
        server_host=HOST,
        opener=SimpleNamespace(open=open_request),
    )
    assert wheel.read_bytes() == data
    assert requests[0].get_header("Job-token") == "private-job-token"
    assert "private-job-token" not in requests[0].full_url


@pytest.mark.parametrize("change", ["other-host", "other-revision", "query"])
def test_unsafe_package_endpoint_fails_before_using_token(tmp_path, change):
    value = lock(b"bytes")
    host = HOST
    if change == "other-host":
        host = "other.example/x?"
    elif change == "other-revision":
        value["services_client_revision"] = "b" * 40
    else:
        value["services_client_package"] += "?redirect=other.example"
    with pytest.raises(ValueError, match="source-addressed"):
        download(
            value,
            tmp_path / NAME,
            token="private",
            server_host=host,
            opener=SimpleNamespace(open=lambda *args, **kwargs: pytest.fail("network called")),
        )


def test_mismatched_download_preserves_existing_artifact(tmp_path):
    wheel = tmp_path / NAME
    wheel.write_bytes(b"previous valid bytes")
    with pytest.raises(ValueError, match="digest"):
        download(
            lock(b"reviewed"),
            wheel,
            token="private",
            server_host=HOST,
            opener=SimpleNamespace(open=lambda *args, **kwargs: BytesIO(b"unexpected HTML")),
        )
    assert wheel.read_bytes() == b"previous valid bytes"
    assert not wheel.with_suffix(".download").exists()


def locked_source(tmp_path, revision=REVISION):
    source = tmp_path / "services" / "client"
    source.mkdir(parents=True)
    (source.parent / "REVISION").write_text(revision)
    (source / "pyproject.toml").write_text('[project]\nversion="0.3.0"\n')
    return source


def review_environment():
    return {
        "CI_PIPELINE_SOURCE": "merge_request_event",
        "CI_MERGE_REQUEST_IID": "21",
        "CI_DEFAULT_BRANCH": "main",
    }


def protected_main_environment():
    return {
        "CI_PIPELINE_SOURCE": "push",
        "CI_COMMIT_BRANCH": "main",
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": "true",
    }


def source_lock(data):
    return lock(data) | {
        "services_client_version": "0.3.0",
        "services_client_source_date_epoch": 1789948800,
    }


@pytest.mark.parametrize("environment", [review_environment(), protected_main_environment()])
def test_locked_source_build_checks_reproducible_bytes_before_replacing_wheel(
    tmp_path, environment
):
    from ci.download_services_wheel import build_locked_source

    wheel = tmp_path / NAME
    source = locked_source(tmp_path)

    def build(command, *, check, env):
        assert check and env["SOURCE_DATE_EPOCH"] == "1789948800"
        assert "--no-isolation" in command
        assert command[-1] == str(source)
        (Path(command[command.index("--outdir") + 1]) / NAME).write_bytes(b"reviewed")

    build_locked_source(
        source_lock(b"reviewed"), wheel, source, environment=environment, runner=build
    )
    assert wheel.read_bytes() == b"reviewed"
    with pytest.raises(ValueError, match="digest"):
        build_locked_source(
            source_lock(b"different"),
            wheel,
            source,
            environment=environment,
            runner=build,
        )
    assert wheel.read_bytes() == b"reviewed"


@pytest.mark.parametrize(
    "environment",
    [
        {},
        review_environment() | {"CI_PIPELINE_SOURCE": "push"},
        review_environment() | {"CI_PIPELINE_SOURCE": "web"},
        review_environment() | {"CI_MERGE_REQUEST_IID": ""},
        review_environment() | {"CI_MERGE_REQUEST_IID": "invalid"},
        review_environment() | {"CI_COMMIT_BRANCH": "main", "CI_COMMIT_REF_PROTECTED": "true"},
        review_environment() | {"CI_COMMIT_TAG": "v0.3.0"},
        protected_main_environment() | {"CI_COMMIT_REF_PROTECTED": "false"},
        protected_main_environment() | {"CI_COMMIT_BRANCH": "feature"},
        protected_main_environment() | {"CI_DEFAULT_BRANCH": ""},
        protected_main_environment() | {"CI_MERGE_REQUEST_IID": "21"},
        protected_main_environment() | {"CI_COMMIT_TAG": "v0.3.0", "CI_COMMIT_BRANCH": ""},
        protected_main_environment() | {"CI_COMMIT_TAG": "v0.3.0"},
    ],
)
def test_ineligible_ci_cannot_build_locked_source_wheel(tmp_path, environment):
    from ci.download_services_wheel import build_locked_source

    with pytest.raises(ValueError, match="MR or protected default-branch CI"):
        build_locked_source(
            source_lock(b"reviewed"),
            tmp_path / NAME,
            locked_source(tmp_path),
            environment=environment,
            runner=lambda *a, **k: pytest.fail("ineligible CI rebuilt the client"),
        )


@pytest.mark.parametrize("environment", [review_environment(), protected_main_environment()])
@pytest.mark.parametrize("mismatch", ["revision", "version", "epoch", "wheel-name"])
def test_locked_source_mismatch_is_rejected_before_build(tmp_path, environment, mismatch):
    from ci.download_services_wheel import build_locked_source

    source = locked_source(tmp_path)
    value = source_lock(b"reviewed")
    name = NAME
    message = "immutable client lock"
    if mismatch == "revision":
        (source.parent / "REVISION").write_text("b" * 40)
    elif mismatch == "version":
        (source / "pyproject.toml").write_text('[project]\nversion="0.2.9"\n')
    elif mismatch == "epoch":
        value["services_client_source_date_epoch"] = 0
        message = "locked reproducible epoch"
    else:
        name = "geonemo_services_client-0.2.9-py3-none-any.whl"
    with pytest.raises(ValueError, match=message):
        build_locked_source(
            value,
            tmp_path / name,
            source,
            environment=environment,
            runner=lambda *a, **k: pytest.fail("mismatched source was built"),
        )


def test_checksum_address_download_survives_merge_source_sha_change(tmp_path):
    data = b"reviewed wheel bytes"
    value = lock(data)
    value["services_client_package"] = value["services_client_package"].replace(
        REVISION, "sha256-" + value["services_client_sha256"]
    )
    value["services_client_revision"] = "b" * 40
    wheel = tmp_path / NAME
    download(
        value,
        wheel,
        token="private",
        server_host=HOST,
        opener=SimpleNamespace(open=lambda *a, **k: BytesIO(data)),
    )
    assert wheel.read_bytes() == data


def test_wrong_checksum_address_is_rejected_before_using_token(tmp_path):
    value = lock(b"reviewed")
    value["services_client_package"] = value["services_client_package"].replace(
        REVISION, "sha256-" + "b" * 64
    )
    with pytest.raises(ValueError, match="checksum-addressed"):
        download(
            value,
            tmp_path / NAME,
            token="private",
            server_host=HOST,
            opener=SimpleNamespace(open=lambda *a, **k: pytest.fail("network called")),
        )


def test_download_requires_the_pipeline_gitlab_host(tmp_path):
    with pytest.raises(ValueError, match="source-addressed"):
        download(
            lock(b"bytes"),
            tmp_path / NAME,
            token="private",
            server_host="",
            opener=SimpleNamespace(open=lambda *args, **kwargs: pytest.fail("network called")),
        )


def test_the_locked_client_names_no_gitlab_host():
    import tomllib
    from pathlib import Path

    value = tomllib.loads(
        (Path(__file__).parents[1] / "nvidia-platform.lock.toml").read_text(encoding="utf-8")
    )
    assert "services_client_url" not in value
    assert value["services_client_package"].startswith("projects/")
