# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import docker
import pytest

spec = importlib.util.spec_from_file_location(
    "prepare_vessel_images",
    Path(__file__).resolve().parents[3] / "packs/maritime/scripts/prepare-vessel-images.py",
)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
IMAGE = "registry.test/approved/s1@sha256:" + "a" * 64


def client_fixture(monkeypatch, *, cached=False, events=(), verified=True):
    monkeypatch.setenv("GEONEMO_VESSEL_S1_WORKER_IMAGE", IMAGE)
    calls = []
    stream_closed = []
    downloaded = cached

    def inspect(image):
        calls.append(("registry", image))
        return {"Descriptor": {"digest": IMAGE.rsplit("@", 1)[1]}}

    def get(image):
        calls.append(("local", image))
        if not downloaded:
            raise docker.errors.ImageNotFound("not cached")
        return SimpleNamespace(attrs={"RepoDigests": [IMAGE] if verified else []})

    def pull(repository, **kwargs):
        nonlocal downloaded
        calls.append(("pull", repository, kwargs))
        try:
            yield from events
            downloaded = True
        finally:
            stream_closed.append(True)

    client = SimpleNamespace(
        api=SimpleNamespace(inspect_distribution=inspect, pull=pull),
        images=SimpleNamespace(get=get),
        close=lambda: calls.append(("closed",)),
    )
    return client, calls, stream_closed


@pytest.mark.parametrize("cached", [False, True])
def test_preparation_verifies_registry_and_local_exact_digest(monkeypatch, capsys, cached):
    client, calls, closed = client_fixture(monkeypatch, cached=cached)
    result = prepare.prepare(client, ["S1"], 30)
    assert result["status"] == "ready"
    assert result["images"] == [{"sensor": "S1", "digest": "sha256:" + "a" * 64, "cached": cached}]
    assert calls[0] == ("registry", IMAGE)
    assert calls[-1] == ("local", IMAGE)
    pulls = [call for call in calls if call[0] == "pull"]
    assert len(pulls) == int(not cached)
    if pulls:
        assert pulls[0] == (
            "pull",
            "registry.test/approved/s1",
            {
                "tag": "sha256:" + "a" * 64,
                "stream": True,
                "decode": True,
            },
        )
        assert closed == [True]
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert events[-1]["operation"] == "ready"


def test_all_pins_checked_before_any_registry_or_pull_operation(monkeypatch):
    client, calls, _ = client_fixture(monkeypatch)
    monkeypatch.setenv("GEONEMO_VESSEL_S2_WORKER_IMAGE", "registry.test/s2:latest")
    with pytest.raises(prepare.PreparationError, match="not_pinned"):
        prepare.prepare(client, ["S1", "S2"], 30)
    assert calls == []


def test_pull_stream_error_is_redacted_and_closed(monkeypatch, capsys):
    client, _, closed = client_fixture(monkeypatch, events=[{"error": "secret registry payload"}])
    with pytest.raises(prepare.PreparationError, match="worker_image_pull_failed"):
        prepare.prepare(client, ["S1"], 30)
    assert closed == [True]
    assert "secret" not in capsys.readouterr().err


def test_wrong_local_digest_cannot_pass(monkeypatch):
    client, _, _ = client_fixture(monkeypatch, verified=False)
    with pytest.raises(prepare.PreparationError, match="local_digest_unverified"):
        prepare.prepare(client, ["S1"], 30)


def test_wrong_registry_digest_cannot_be_hidden_by_cache(monkeypatch):
    client, calls, _ = client_fixture(monkeypatch, cached=True)
    client.api.inspect_distribution = lambda _: {"Descriptor": {"digest": "sha256:" + "b" * 64}}
    with pytest.raises(prepare.PreparationError, match="registry_digest_unverified"):
        prepare.prepare(client, ["S1"], 30)
    assert calls == []


def test_wall_deadline_interrupts_silent_pull_and_closes_stream(monkeypatch):
    def silent():
        time.sleep(10)
        yield {}

    client, _, closed = client_fixture(monkeypatch, events=silent())
    previous = signal.getsignal(signal.SIGALRM)
    started = time.monotonic()
    with pytest.raises(prepare.PreparationError, match="preparation_timeout"):
        prepare.prepare(client, ["S1"], 1)
    assert time.monotonic() - started < 5
    assert signal.getsignal(signal.SIGALRM) == previous
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert closed == [True]


def test_cli_failure_emits_safe_receipt_and_closes_client(monkeypatch, capsys):
    client, calls, _ = client_fixture(monkeypatch)

    def inaccessible(_):
        raise docker.errors.APIError("private registry credential")

    client.api.inspect_distribution = inaccessible
    monkeypatch.setattr(prepare.docker, "from_env", lambda **kwargs: client)
    monkeypatch.setattr("sys.argv", ["prepare", "--sensor", "S1"])
    with pytest.raises(SystemExit) as error:
        prepare.main()
    assert error.value.code == 1
    output = capsys.readouterr()
    assert json.loads(output.out) == {"status": "failed", "code": "worker_image_transport_failed"}
    assert "credential" not in output.out + output.err
    assert calls[-1] == ("closed",)
