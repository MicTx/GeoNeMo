# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""New CPU-only Milvus fixture; Docker CLI transport, no host data binds or ports."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path


class ShardsNotReady(RuntimeError):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--operation", required=True)
    args = parser.parse_args()
    assert re.fullmatch(r"[a-z][a-z0-9-]{8,70}", args.operation)
    assert args.image.startswith("sha256:") and re.fullmatch(r"sha256:[a-f0-9]{64}", args.image)
    assert not args.output.exists()
    ids = []
    events = []
    volume = args.operation + "-data"

    def run(*argv, data=None, timeout=60):
        r = subprocess.run(
            ["docker", *argv],
            input=data,
            capture_output=True,
            timeout=timeout,
            check=True,
        )
        assert len(r.stdout) <= 1024 * 1024 and len(r.stderr) <= 1024 * 1024
        return r.stdout

    def inspect(ident):
        info = json.loads(run("inspect", ident))[0]
        assert info["Id"] in ids and info["Image"] == args.image
        assert info["Config"]["Labels"]["com.geonemo.etcd-backport-fixture"] == args.operation
        assert info["HostConfig"]["Runtime"] == "runc"
        assert not info["HostConfig"].get("DeviceRequests") and not info["HostConfig"].get(
            "Devices"
        )
        assert info["HostConfig"]["RestartPolicy"]["Name"] == "no"
        mounts = [m for m in info["Mounts"] if m["Destination"] == "/var/lib/milvus"]
        assert len(mounts) == 1 and mounts[0]["Name"] == volume and mounts[0]["RW"]
        return info

    def request(ident, route, body, timeout=15):
        raw = run(
            "exec",
            "-i",
            ident,
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            str(timeout),
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            "http://127.0.0.1:19530/v2/vectordb/" + route,
            data=json.dumps(body).encode(),
            timeout=timeout + 5,
        )
        result = json.loads(raw)
        if result["code"] == 503 and (
            "no available shard leaders" in result.get("message", "")
            or "channel not available" in result.get("message", "")
        ):
            raise ShardsNotReady(result["message"])
        assert result["code"] == 0, result
        return result.get("data")

    def ready(ident):
        deadline = time.monotonic() + 180
        while True:
            info = inspect(ident)
            assert info["State"]["Running"], {"state": info["State"], "id": ident}
            try:
                request(ident, "collections/list", {}, timeout=2)
                return
            except (
                AssertionError,
                ShardsNotReady,
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
            ):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    def check(ident):
        request(ident, "collections/load", {"collectionName": "startup_fixture"})
        rows = request(
            ident,
            "entities/query",
            {
                "collectionName": "startup_fixture",
                "filter": "id >= 0",
                "outputFields": ["id", "vector"],
                "consistencyLevel": "Strong",
                "limit": 10,
            },
        )
        assert sorted(rows, key=lambda x: x["id"]) == vectors
        for row in vectors:
            hits = request(
                ident,
                "entities/search",
                {
                    "collectionName": "startup_fixture",
                    "data": [row["vector"]],
                    "annsField": "vector",
                    "limit": 1,
                    "consistencyLevel": "Strong",
                    "searchParams": {"metricType": "L2"},
                },
            )
            assert (
                len(hits) == 1 and hits[0]["id"] == row["id"] and abs(hits[0]["distance"]) <= 1e-7
            ), hits
        desc = request(ident, "collections/describe", {"collectionName": "startup_fixture"})
        return {
            "all_original_ids_and_fp32_verified": True,
            "self_queries": len(vectors),
            "description_sha256": hashlib.sha256(
                json.dumps(desc, sort_keys=True).encode()
            ).hexdigest(),
        }

    def check_ready(ident):
        deadline = time.monotonic() + 60
        while True:
            try:
                return check(ident)
            except ShardsNotReady:
                assert inspect(ident)["State"]["Running"]
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    def create(n):
        assert all(not inspect(i)["State"]["Running"] for i in ids)
        ident = (
            run(
                "create",
                "--name",
                args.operation + "-" + str(n),
                "--pull=never",
                "--runtime=runc",
                "--network=bridge",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit=2048",
                "--memory=4g",
                "--cpus=4",
                "--restart=no",
                "--env",
                "NVIDIA_VISIBLE_DEVICES=void",
                "--env",
                "ETCD_USE_EMBED=true",
                "--env",
                "ETCD_DATA_DIR=/var/lib/milvus/etcd",
                "--env",
                "ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml",
                "--env",
                "COMMON_STORAGETYPE=local",
                "--env",
                "DEPLOY_MODE=STANDALONE",
                "--label",
                "com.geonemo.etcd-backport-fixture=" + args.operation,
                "--mount",
                "type=volume,src=" + volume + ",dst=/var/lib/milvus",
                args.image,
                "milvus",
                "run",
                "standalone",
            )
            .decode()
            .strip()
        )
        ids.append(ident)
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "embedEtcd.yaml"
            config.write_text(
                "listen-client-urls: http://127.0.0.1:2379\n"
                "advertise-client-urls: http://127.0.0.1:2379\n"
                "quota-backend-bytes: 268435456\n"
            )
            user = Path(tmp) / "user.yaml"
            user.write_text("common:\n  session:\n    retryTimes: 30\nlog:\n  level: info\n")
            run("cp", str(config), ident + ":/milvus/configs/embedEtcd.yaml")
            run("cp", str(user), ident + ":/milvus/configs/user.yaml")
        inspect(ident)
        return ident

    vectors = [
        {"id": 0, "vector": [1.0, 0.0, 0.0, 0.0]},
        {"id": 1, "vector": [0.0, 1.0, 0.0, 0.0]},
        {"id": 2, "vector": [0.0, 0.0, 1.0, 0.0]},
    ]
    existing = subprocess.run(
        ["docker", "volume", "inspect", volume],
        capture_output=True,
        timeout=15,
    )
    assert existing.returncode != 0 and b"no such volume" in existing.stderr.lower()
    run(
        "volume", "create", "--label", "com.geonemo.etcd-backport-fixture=" + args.operation, volume
    )

    def volume_guard():
        metadata = json.loads(run("volume", "inspect", volume))[0]
        assert metadata["Name"] == volume
        assert metadata["Labels"]["com.geonemo.etcd-backport-fixture"] == args.operation

    volume_guard()
    try:
        ident = create(0)
        run("start", ident)
        ready(ident)
        request(
            ident,
            "collections/create",
            {
                "collectionName": "startup_fixture",
                "schema": {
                    "autoId": False,
                    "enableDynamicField": False,
                    "fields": [
                        {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                        {
                            "fieldName": "vector",
                            "dataType": "FloatVector",
                            "elementTypeParams": {"dim": "4"},
                        },
                    ],
                },
                "indexParams": [
                    {
                        "fieldName": "vector",
                        "indexName": "vector",
                        "metricType": "L2",
                        "params": {"index_type": "FLAT"},
                    }
                ],
            },
            timeout=60,
        )
        request(ident, "entities/insert", {"collectionName": "startup_fixture", "data": vectors})
        request(ident, "collections/flush", {"collectionName": "startup_fixture"}, timeout=60)
        events.append({"cycle": 0, "container_id": ident, **check_ready(ident)})
        for cycle in range(1, 6):
            inspect(ident)
            run("stop", "--time", "30", ident, timeout=45)
            assert not inspect(ident)["State"]["Running"]
            if cycle in (2, 4):
                ident = create(cycle)
            run("start", ident)
            ready(ident)
            events.append({"cycle": cycle, "container_id": ident, **check_ready(ident)})
        receipt = {
            "status": "passed",
            "image_id": args.image,
            "operation": args.operation,
            "gpu_devices": 0,
            "admissions": 0,
            "common_session_retry_times": 30,
            "new_start_plus_five_persisted_starts": True,
            "fresh_container_recreations": 2,
            "events": events,
            "owned_container_ids": ids,
            "owned_volume": volume,
        }
        args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    finally:
        volume_guard()
        for ident in ids:
            info = inspect(ident)
            if info["State"]["Running"]:
                run("stop", "--time", "30", ident, timeout=45)
                assert not inspect(ident)["State"]["Running"]
        # Retain only our stopped fixtures/data for review; no image/volume removal.


if __name__ == "__main__":
    main()
