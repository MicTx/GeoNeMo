# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location(
    "geonemo_resource_snapshot",
    ROOT / "deploy/images/nemo-platform/resource_snapshot.py",
)
assert SPEC and SPEC.loader
resource_snapshot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(resource_snapshot)


@pytest.mark.parametrize("endpoint,path", [
    ("http://exporter:9400", "/metrics"),
    ("http://exporter:9400/", "/metrics"),
    ("http://exporter:9400/proxy/metrics?stack=prod", "/proxy/metrics?stack=prod"),
])
def test_dcgm_reads_metrics_instead_of_exporter_landing_page(monkeypatch, endpoint, path):
    def fetch(url, *, timeout):
        assert timeout == 1
        if url == "http://exporter:9400" + path:
            return io.BytesIO(b'DCGM_FI_DEV_GPU_UTIL{gpu="2",UUID="GPU-two"} 34\n'
                              b'DCGM_FI_DEV_FB_USED{gpu="2",UUID="GPU-two"} 128\n'
                              b'DCGM_FI_DEV_GPU_TEMP{gpu="2",UUID="GPU-two"} 49\n')
        return io.BytesIO(b"<html>DCGM Exporter: visit /metrics</html>")

    monkeypatch.setattr(resource_snapshot.urllib.request, "urlopen", fetch)
    values = resource_snapshot._dcgm_snapshot(endpoint)
    assert values["GPU-two"] == {
        "DCGM_FI_DEV_GPU_UTIL": 34, "DCGM_FI_DEV_FB_USED": 128, "DCGM_FI_DEV_GPU_TEMP": 49,
    }
    assert values["GPU-two"] is values["2"]


class _Container:
    def __init__(self, name: str, labels: dict[str, str], *, gpu: str | None = None) -> None:
        self.id = f"id-{name}"
        self.name = name
        self.attrs = {
            "Config": {"Labels": labels, "Env": ["API_KEY=must-not-leak"]},
            "HostConfig": {
                "DeviceRequests": ([{"Capabilities": [["gpu"]], "DeviceIDs": [gpu]}] if gpu else [])
            },
        }

    def stats(self, *, stream: bool, one_shot: bool):
        assert stream is False
        assert one_shot is True
        return {
            "read": "2026-09-22T12:00:00Z",
            "cpu_stats": {"cpu_usage": {"total_usage": 20}, "system_cpu_usage": 100},
            "precpu_stats": {"cpu_usage": {"total_usage": 10}, "system_cpu_usage": 80},
            "memory_stats": {"usage": 1_024, "stats": {"rss": 768}},
            "networks": {"eth0": {"rx_bytes": 10, "tx_bytes": 20}},
        }


def test_platform_snapshot_is_atomic_bounded_and_contains_no_environment(tmp_path: Path) -> None:
    managed = _Container(
        "observer-deployment",
        {"geonemo.resource_scope": "stack-a", "nmp.nvidia.com/deployment_id": "dep-1"},
        gpu="0",
    )
    unrelated = _Container("other", {"geonemo.resource_scope": "stack-b"})
    output = tmp_path / "snapshot.json"

    document = resource_snapshot.write_atomic_snapshot(
        [managed, unrelated],
        resource_scope="stack-a",
        output=output,
    )

    assert json.loads(output.read_text()) == document
    assert [item["name"] for item in document["containers"]] == ["observer-deployment"]
    assert document["containers"][0]["gpu_ids"] == ["0"]
    assert "must-not-leak" not in output.read_text()
    assert not list(tmp_path.glob("*.tmp"))


def test_snapshot_replacements_keep_the_private_reader_group(tmp_path):
    if os.geteuid() != 0:
        pytest.skip("requires root to verify the Platform's reader-group ownership")
    reader_gid = 10001
    output = tmp_path / "snapshot.json"
    for _ in range(2):
        resource_snapshot.write_atomic_snapshot(
            [], resource_scope="test", output=output, reader_gid=reader_gid
        )
        assert output.stat().st_gid == reader_gid
        assert output.stat().st_mode & 0o777 == 0o640


def test_short_run_observations_are_retained_after_container_disappears(tmp_path):
    from datetime import UTC, datetime

    container = _Container(
        "shortened-dep-name",
        {
            "nemo.nvidia.com/resource-scope": "production",
            "nemo.nvidia.com/deployment-name": "report-generator-deployment",
            "nemo.nvidia.com/deployment-workspace": "default",
            "nemo.nvidia.com/container-role": "server",
        },
        gpu="0",
    )
    original = container.stats

    def stats(**kwargs):
        row = original(**kwargs)
        row["read"] = datetime.now(UTC).isoformat()
        row["precpu_stats"] = {}
        return row

    container.stats = stats
    output = tmp_path / "snapshot.json"
    for _ in range(40):
        document = resource_snapshot.write_atomic_snapshot(
            [container],
            resource_scope="production",
            output=output,
            dcgm={"0": {"DCGM_FI_DEV_GPU_UTIL": 31}},
        )
    row = document["containers"][0]
    assert len(row["observations"]) == 32
    assert row["stats"]["precpu_stats"] == row["stats"]["cpu_stats"]
    assert row["observations"][0]["dcgm"]["0"]["DCGM_FI_DEV_GPU_UTIL"] == 31
    assert "nemo.nvidia.com/deployment-name" in row["labels"]
    document = resource_snapshot.write_atomic_snapshot(
        [], resource_scope="production", output=output
    )
    assert len(document["containers"]) == 1
    assert not document["containers"][0]["live"]
    directory = tmp_path / "dcgm-jobs"
    resource_snapshot._write_dcgm_job_mapping(document, directory)
    assert not list(directory.iterdir())


def test_other_scopes_and_arbitrary_nmp_labels_are_excluded(tmp_path):
    containers = [
        _Container(
            "foreign",
            {"nemo.nvidia.com/resource-scope": "other", "nemo.nvidia.com/deployment-name": "same"},
        ),
        _Container("job", {"nmp.nvidia.com/job_id": "unrelated"}),
    ]
    assert not resource_snapshot.write_atomic_snapshot(
        containers, resource_scope="production", output=tmp_path / "snapshot.json"
    )["containers"]
