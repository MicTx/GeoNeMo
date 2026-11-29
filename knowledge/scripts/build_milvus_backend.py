# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned daemon backport without changing the qualified native bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import posixpath
import re
import shutil
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

BASE_IMAGE = (
    "milvusdb/milvus@sha256:b9a5b6383c841d4b835ec348893f0d576df90066d7383b49939a50582ffa4aee"
)
BASE_ID = "sha256:66935b6dc69aa563074dd8d0790d4cde576fd3aacfc3374359f11dd5dc2505f5"
SOURCE = "95ec6785266f284d4bfe9c0d7a56f5390243a6b1"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
LICENSE_DIR = "/usr/share/doc/geonemo-milvus-source"
NATIVE_ROOTS = ["/milvus/lib", "/milvus/configs", "/usr/local/cuda/lib64"]
MAX_ARCHIVE = 95_000_000
MAX_ELF = 512 * 1024**2
ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "deploy/images/milvus-etcd-startup"
OUTPUT = ROOT / "artifacts/ci-milvus-backend"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def bounded_file(path, maximum):
    path = Path(path)
    before = path.lstat()
    require(
        stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and 0 < before.st_size <= maximum,
        "artifact is not bounded regular data",
    )
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        body = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    require(
        len(body) <= maximum and all(getattr(before, k) == getattr(after, k) for k in fields),
        "artifact changed while reading",
    )
    return body


def verified_license(path):
    body = bounded_file(path, 65536)
    require(hashlib.sha256(body).hexdigest() == LICENSE_SHA256, "upstream license differs")
    return body


def ci_context(mode, env=None):
    env = os.environ if env is None else env
    require(env.get("CI") == "true", "an actual CI job is required")
    require(re.fullmatch(r"[0-9a-f]{40}", env.get("CI_COMMIT_SHA", "")), "CI commit absent")
    require(
        all(re.fullmatch(r"[1-9][0-9]*", env.get(k, "")) for k in ("CI_JOB_ID", "CI_PIPELINE_ID")),
        "CI job identity absent",
    )
    expected = "milvus_backend_candidate" if mode == "candidate" else "publish_milvus_backend"
    require(env.get("CI_JOB_NAME") in {expected, "server:" + expected}, "wrong CI job")
    if mode == "publish":
        require(
            env.get("CI_COMMIT_BRANCH") == env.get("CI_DEFAULT_BRANCH") == "main"
            and env.get("CI_COMMIT_REF_PROTECTED") == "true"
            and not env.get("CI_MERGE_REQUEST_IID")
            and env.get("CI_PIPELINE_SOURCE") != "merge_request_event",
            "protected main required",
        )
        require(
            bool(env.get("GEONEMO_RELEASE_REGISTRY"))
            and env.get("CI_REGISTRY_IMAGE") == env.get("GEONEMO_RELEASE_REGISTRY"),
            "registry destination differs",
        )
    return {
        "commit": env["CI_COMMIT_SHA"],
        "job": env["CI_JOB_ID"],
        "pipeline": env["CI_PIPELINE_ID"],
        "job_name": expected,
        "protected": env.get("CI_COMMIT_REF_PROTECTED") == "true",
    }


def validate_downloads(value):
    require(
        set(value) == {"downloads"}
        and isinstance(value["downloads"], list)
        and 1 <= len(value["downloads"]) <= 16,
        "download manifest differs",
    )
    names = set()
    for item in value["downloads"]:
        require(set(item) == {"filename", "url", "sha256", "bytes"}, "download fields differ")
        name = item["filename"]
        require(
            re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", name)
            and name not in {".", ".."}
            and name not in names,
            "download name differs",
        )
        names.add(name)
        require(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]), "download digest absent")
        require(
            type(item["bytes"]) is int and 0 < item["bytes"] <= 128 * 1024**2,
            "download size exceeds bound",
        )
        parsed = urllib.parse.urlsplit(item["url"])
        require(
            parsed.scheme == "https"
            and parsed.hostname
            in {"codeload.github.com", "github.com", "go.dev", "developer.download.nvidia.com"}
            and not parsed.username
            and not parsed.password
            and not parsed.fragment,
            "download source is not an approved public host",
        )
    return value["downloads"]


def download(item, output):
    print("Downloading pinned input: " + item["filename"], flush=True)
    with urllib.request.urlopen(item["url"], timeout=60) as response, output.open("xb") as stream:
        remaining = item["bytes"]
        digest = hashlib.sha256()
        deadline = time.monotonic() + 180
        while remaining:
            require(time.monotonic() < deadline, "download deadline exceeded")
            body = response.read(min(1024**2, remaining))
            require(bool(body), "download truncated")
            stream.write(body)
            digest.update(body)
            remaining -= len(body)
        require(
            not response.read(1) and digest.hexdigest() == item["sha256"],
            "download bytes differ from pinned source",
        )


def extract(archive, destination):
    """Extract regular entries first; permit only validated internal relative links."""
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    names, links, total = set(), [], 0
    with tarfile.open(archive) as stream:
        for index, entry in enumerate(stream):
            name = PurePosixPath(entry.name)
            require(
                index < 30000
                and not name.is_absolute()
                and ".." not in name.parts
                and entry.name not in names
                and entry.name not in {"", "."},
                "archive entry escapes or repeats",
            )
            names.add(entry.name)
            total += entry.size
            require(
                0 <= entry.size <= MAX_ELF and total <= 2 * 1024**3,
                "archive expansion exceeds bound",
            )
            target = destination / name
            if entry.isdir():
                target.mkdir(mode=0o755, parents=True, exist_ok=True)
            elif entry.isfile():
                target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                source = stream.extractfile(entry)
                require(source is not None, "regular archive entry has no data")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024**2)
                require(target.stat().st_size == entry.size, "archive entry truncated")
                target.chmod(entry.mode & 0o755)
            elif entry.issym():
                resolved = posixpath.normpath(posixpath.join(str(name.parent), entry.linkname))
                require(
                    not PurePosixPath(entry.linkname).is_absolute()
                    and resolved != ".."
                    and not resolved.startswith("../"),
                    "archive link escapes root",
                )
                links.append((target, entry.linkname))
            else:
                raise ValueError("archive devices and hard links are forbidden")
    # No write ever traverses an archive-provided symlink.
    for target, link in links:
        target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        target.symlink_to(link)
    for target, _ in links:
        require(
            target.resolve().is_relative_to(destination.resolve()) and target.exists(),
            "archive link is dangling or cyclic",
        )


def compress_binary(binary, output):
    require(0 < binary.stat().st_size <= MAX_ELF, "Go binary exceeds bound")
    with binary.open("rb") as source:
        header = source.read(20)
        require(
            header[:6] == b"\x7fELF\x02\x01" and header[18:20] == b"\x3e\x00",
            "Go binary must be a Linux amd64 ELF",
        )
        source.seek(0)
        with lzma.open(output, "xb", preset=6) as compressed:
            shutil.copyfileobj(source, compressed)
    require(output.stat().st_size < MAX_ARCHIVE, "compressed Go binary exceeds CI artifact limit")
    return {
        "elf_sha256": sha(binary),
        "elf_bytes": binary.stat().st_size,
        "archive_sha256": sha(output),
        "archive_bytes": output.stat().st_size,
    }


def unpack_binary(source, output, identity):
    require(
        source.stat().st_size == identity["archive_bytes"] < MAX_ARCHIVE
        and sha(source) == identity["archive_sha256"],
        "compressed artifact differs",
    )
    digest, size = hashlib.sha256(), 0
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=256 * 1024**2)
    with source.open("rb") as stream, output.open("xb") as target:
        while not decoder.eof:
            compressed = stream.read(1024**2) if decoder.needs_input else b""
            require(bool(compressed) or not decoder.needs_input, "compressed artifact truncated")
            body = decoder.decompress(compressed, max_length=1024**2)
            size += len(body)
            require(size <= MAX_ELF, "decompressed Go artifact exceeds bound")
            digest.update(body)
            target.write(body)
        require(not decoder.unused_data and not stream.read(1), "trailing compressed data")
    require(
        size == identity["elf_bytes"] and digest.hexdigest() == identity["elf_sha256"],
        "decompressed Go artifact differs",
    )
    output.chmod(0o755)


class Docker:
    """Own only newly named CI containers and tags; never mount a host directory."""

    def __init__(self, context):
        self.context = context
        self.operation = "gn-milvus-" + context["job"] + "-" + os.urandom(6).hex()
        self.containers = []
        self.images = []

    @staticmethod
    def run(args, *, timeout=120, maximum=16 * 1024**2, data=None):
        result = subprocess.run(["docker", *args], input=data, capture_output=True, timeout=timeout)
        failed = (
            result.returncode != 0 or len(result.stdout) > maximum or len(result.stderr) > maximum
        )
        # Only public recipe/build output is safe to retain. Never log inspect,
        # exec, registry commands, arguments or environment values.
        if failed and (args[0] == "build" or args[:2] == ["start", "--attach"]):
            OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=True)
            save(
                OUTPUT / ("docker-failure-" + os.urandom(6).hex() + ".json"),
                {
                    "operation": args[0],
                    "returncode": result.returncode,
                    "stdout_tail": result.stdout[-65536:].decode("utf-8", errors="replace"),
                    "stderr_tail": result.stderr[-65536:].decode("utf-8", errors="replace"),
                },
            )
        require(
            result.returncode == 0
            and len(result.stdout) <= maximum
            and len(result.stderr) <= maximum,
            "Docker operation failed; inspect CI job",
        )
        return result.stdout

    def inspect(self, identity):
        return json.loads(self.run(["inspect", identity]))[0]

    def create(self, image, command, *, builder=False):
        name = self.operation + "-" + str(len(self.containers))
        identity = (
            self.run(
                [
                    "create",
                    "--name",
                    name,
                    "--pull=never",
                    "--runtime=runc",
                    "--network=bridge" if builder else "--network=none",
                    "--restart=no",
                    "--memory=32g" if builder else "--memory=1g",
                    "--cpus=16" if builder else "--cpus=2",
                    "--pids-limit=4096" if builder else "--pids-limit=64",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--env",
                    "NVIDIA_VISIBLE_DEVICES=void",
                    "--label",
                    "com.geonemo.ci.milvus-backend=" + self.operation,
                    "--entrypoint",
                    "/bin/bash",
                    image,
                    *command,
                ]
            )
            .decode()
            .strip()
        )
        self.containers.append(identity)
        info = self.inspect(identity)
        require(
            info["HostConfig"]["Runtime"] == "runc"
            and not info["HostConfig"].get("DeviceRequests")
            and not info["HostConfig"].get("Devices")
            and not info["HostConfig"].get("Binds"),
            "CPU-only CI container differs",
        )
        return identity

    def image(self, name, context, dockerfile):
        tag = "geonemo-milvus-ci:" + self.operation + "-" + name
        self.run(
            [
                "build",
                "--label",
                "com.geonemo.ci.milvus-backend=" + self.operation,
                "--tag",
                tag,
                "--file",
                str(dockerfile),
                str(context),
            ],
            timeout=1200,
        )
        self.images.append(tag)
        return self.inspect(tag)["Id"]

    def native_manifest(self, image):
        identity = self.create(
            image,
            [
                "-c",
                "set -euo pipefail; export LC_ALL=C; find -L "
                + " ".join(NATIVE_ROOTS)
                + " -type f -print0 | sort -z | xargs -0 sha256sum",
            ],
        )
        body = self.run(["start", "--attach", identity], timeout=240, maximum=2 * 1024**2)
        require(
            self.inspect(identity)["State"]["ExitCode"] == 0 and body.count(b"\n") > 10,
            "native library/configuration inventory unavailable",
        )
        return body

    def require_license_path_absent(self, image):
        identity = self.create(
            image, ["-c", "test ! -e " + LICENSE_DIR + " && test ! -L " + LICENSE_DIR]
        )
        self.run(["start", "--attach", identity])
        require(self.inspect(identity)["State"]["ExitCode"] == 0, "base license path exists")

    def license(self, image):
        identity = self.create(
            image,
            [
                "-c",
                "test -f "
                + LICENSE_DIR
                + "/LICENSE && test ! -L "
                + LICENSE_DIR
                + "/LICENSE && cat "
                + LICENSE_DIR
                + "/LICENSE",
            ],
        )
        body = self.run(["start", "--attach", identity], maximum=65536)
        require(self.inspect(identity)["State"]["ExitCode"] == 0, "image license unavailable")
        require(hashlib.sha256(body).hexdigest() == LICENSE_SHA256, "image license differs")
        return body

    def cleanup(self):
        for identity in reversed(self.containers):
            info = self.inspect(identity)
            require(
                info["Config"]["Labels"].get("com.geonemo.ci.milvus-backend") == self.operation,
                "refuse cleanup of an unrelated CI container",
            )
            if info["State"]["Running"]:
                self.run(["stop", "--time", "30", identity], timeout=45)
            require(not self.inspect(identity)["State"]["Running"], "CI container did not stop")
            self.run(["rm", "--volumes", identity])
        for image in reversed(self.images):
            info = self.inspect(image)
            require(
                info["Config"]["Labels"].get("com.geonemo.ci.milvus-backend") == self.operation,
                "refuse cleanup of an unrelated CI image",
            )
            self.run(["image", "rm", image])


def recipe_pins():
    names = [
        "Dockerfile.builder",
        "Dockerfile.final",
        "build-go.sh",
        "downloads-manifest.json",
        "recipe-inputs.json",
        "geonemo-etcd-startup-backport.patch",
        "geonemo-etcd-startup-tests.patch",
        "qualify-cpu-fixture.py",
    ]
    pins = {name: sha(RECIPE / name) for name in names}
    value = json.loads(bounded_file(RECIPE / "recipe-inputs.json", 65536))
    require(
        value["base_image"] == BASE_IMAGE
        and value["source_commit"] == SOURCE
        and value["native_libraries_rebuilt"] is False,
        "qualified native recipe differs",
    )
    for name in [
        "Dockerfile.builder",
        "Dockerfile.final",
        "build-go.sh",
        "geonemo-etcd-startup-backport.patch",
        "geonemo-etcd-startup-tests.patch",
        "qualify-cpu-fixture.py",
        "downloads-manifest.json",
    ]:
        require(value["inputs"][name] == pins[name], "recipe checksum differs")
    final = (RECIPE / "Dockerfile.final").read_text()
    require(
        final.strip().splitlines()
        == [
            "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
            "All rights reserved.",
            "# SPDX-License-Identifier: Apache-2.0",
            "",
            "FROM " + BASE_IMAGE,
            "COPY --chmod=0755 milvus /milvus/bin/milvus",
            "COPY provenance.json /milvus/geonemo-etcd-startup-backport.json",
            "COPY LICENSE " + LICENSE_DIR + "/LICENSE",
        ],
        "final image must only replace the Go binary and add provenance and license",
    )
    return pins


def prepare_work(directory):
    downloads = directory / "downloads"
    downloads.mkdir()
    headers = directory / "headers"
    headers.mkdir()
    values = validate_downloads(json.loads(bounded_file(RECIPE / "downloads-manifest.json", 65536)))
    for index, item in enumerate(values):
        path = downloads / item["filename"]
        download(item, path)
        extracted = directory / ("extract-" + str(index))
        extract(path, extracted)
        if item["filename"] == "source.tar.gz":
            extracted.rename(directory / "source")
        elif item["filename"].startswith("go1."):
            (extracted / "go").rename(downloads / "go")
        elif item["filename"] == "cuda_cudart.tar.xz":
            children = list(extracted.iterdir())
            require(len(children) == 1, "CUDA archive root differs")
            children[0].rename(directory / "cuda")
        elif item["filename"] == "cuda_nvcc.tar.xz":
            children = list(extracted.iterdir())
            require(len(children) == 1, "CUDA compiler header root differs")
            shutil.copytree(children[0] / "include", directory / "cuda/include", dirs_exist_ok=True)
        else:
            for path in extracted.iterdir():
                path.rename(headers / path.name)
    for name in ["output", "pkgconfig", "cache", "gomod"]:
        (directory / name).mkdir()
    shutil.copyfile(RECIPE / "build-go.sh", directory / "build-go.sh")
    (directory / "build-go.sh").chmod(0o755)
    shutil.copyfile(RECIPE / "geonemo-etcd-startup-backport.patch", directory / "backport.patch")
    shutil.copyfile(RECIPE / "geonemo-etcd-startup-tests.patch", directory / "backport-tests.patch")


def image_contract(docker, candidate, base):
    actual, original = docker.inspect(candidate), docker.inspect(base)
    layers, parent_layers = actual["RootFS"]["Layers"], original["RootFS"]["Layers"]
    require(
        layers[: len(parent_layers)] == parent_layers and len(layers) == len(parent_layers) + 3,
        "final image is not pristine native base plus three file layers",
    )
    before, after = original["Config"].copy(), actual["Config"].copy()
    before.pop("Labels", None)
    after.pop("Labels", None)
    require(before == after, "final runtime configuration differs from original base")
    native = docker.native_manifest(candidate)
    require(
        native == docker.native_manifest(base), "qualified native libraries/configuration changed"
    )
    docker.license(candidate)
    return native


def fixture(docker, image, output):
    args = [
        "python3",
        str(RECIPE / "qualify-cpu-fixture.py"),
        "--image",
        image,
        "--output",
        str(output),
        "--operation",
        docker.operation + "-fixture",
    ]
    try:
        result = subprocess.run(args, timeout=1200, check=False)
        require(result.returncode == 0, "CPU persisted startup qualification failed")
    finally:
        cleanup = cleanup_fixture(docker, image, docker.operation + "-fixture")
        save(output.with_name(output.stem + "-cleanup.json"), cleanup)
    proof = json.loads(bounded_file(output, 1024**2))
    require(
        proof["status"] == "passed"
        and proof["image_id"] == image
        and proof["gpu_devices"] == proof["admissions"] == 0
        and proof["new_start_plus_five_persisted_starts"] is True,
        "CPU fixture acceptance differs",
    )
    return proof


def artifact_proof(context, pins):
    checks = json.loads(bounded_file(OUTPUT / "checksums.json", 1024**2))
    require(
        set(checks)
        == {
            "milvus.xz",
            "LICENSE",
            "provenance.json",
            "native-files.sha256",
            "cpu-fixture.json",
            "cpu-fixture-cleanup.json",
            "etcd-tests.jsonl",
            "session-tests.jsonl",
        },
        "artifact file inventory differs",
    )
    for name, expected in checks.items():
        bounded_file(OUTPUT / name, MAX_ARCHIVE if name == "milvus.xz" else 2 * 1024**2)
        require(sha(OUTPUT / name) == expected, "artifact digest differs")
    verified_license(OUTPUT / "LICENSE")
    proof = json.loads(bounded_file(OUTPUT / "provenance.json", 1024**2))
    require(
        proof["ci"]["commit"] == context["commit"]
        and proof["ci"]["pipeline"] == context["pipeline"]
        and proof["ci"]["job_name"] == "milvus_backend_candidate"
        and proof["ci"]["protected"] is True
        and proof["recipe"] == pins
        and proof["native_bundle"] == BASE_IMAGE
        and proof["base_image_id"] == BASE_ID,
        "candidate source/job/recipe/native provenance differs",
    )
    cpu = json.loads(bounded_file(OUTPUT / "cpu-fixture.json", 1024**2))
    require(
        cpu["status"] == "passed" and cpu["image_id"] == proof["candidate_image_id"],
        "candidate CPU proof differs",
    )
    require(validate_go_tests(OUTPUT) == proof["go_tests"], "Go test evidence differs")
    require(
        proof["embedded_provenance"]
        == {
            k: proof[k]
            for k in ["ci", "recipe", "native_bundle", "base_image_id", "binary", "go_tests"]
        },
        "embedded provenance differs",
    )
    cleanup = json.loads(bounded_file(OUTPUT / "cpu-fixture-cleanup.json", 1024**2))
    require(
        cleanup["status"] == "passed" and cleanup["image_id"] == proof["candidate_image_id"],
        "candidate owned fixture cleanup absent",
    )
    return proof


def build_final(docker, directory, binary, provenance, license_bytes):
    context = directory / "final"
    context.mkdir()
    shutil.copyfile(binary, context / "milvus")
    shutil.copyfile(provenance, context / "provenance.json")
    (context / "LICENSE").write_bytes(license_bytes)
    return docker.image("runtime", context, RECIPE / "Dockerfile.final")


def validate_go_tests(directory):
    expectations = {
        "etcd-tests.jsonl": {
            "TestBackportReadyAllowsImmediateLocalLinearizableIO",
            "TestBackportMissingQuorumTimeoutReleasesListenersAndWAL",
            "TestBackportStartEtcdFailurePropagates",
            "TestBackportSingletonProcess",
            "TestBackportSingletonFailureAndDelayedReadiness",
            "TestBackportTransientEtcdClassification",
        },
        "session-tests.jsonl": {
            "TestBackportSessionRetriesTransientCreationReadAndAllocation",
            "TestBackportSessionTransientRetryAttemptsBounded",
            "TestBackportSessionNonTransientErrorNotRetried",
            "TestBackportSessionCancelledBeforeAttempt",
            "TestBackportSessionInitTerminalFailureRemainsFatal",
        },
    }
    result = {}
    for name, expected in expectations.items():
        rows = [
            json.loads(line) for line in bounded_file(directory / name, 2 * 1024**2).splitlines()
        ]
        require(
            not any(r.get("Action") in {"fail", "skip"} for r in rows),
            "actual Go tests failed or skipped",
        )
        passed = {r["Test"] for r in rows if r.get("Action") == "pass" and r.get("Test")}
        require(
            expected <= passed
            and any(r.get("Action") == "pass" and not r.get("Test") for r in rows),
            "required actual Go startup tests did not run",
        )
        result[name] = {"sha256": sha(directory / name), "passed_tests": len(passed)}
    return result


def cleanup_fixture(docker, image, operation):
    label = "com.geonemo.etcd-backport-fixture=" + operation
    identities = (
        docker.run(["ps", "--all", "--quiet", "--no-trunc", "--filter", "label=" + label])
        .decode()
        .split()
    )
    volume = operation + "-data"
    removed = []
    for identity in identities:
        info = docker.inspect(identity)
        require(
            info["Image"] == image
            and info["Config"]["Labels"].get("com.geonemo.etcd-backport-fixture") == operation
            and info["Name"].lstrip("/") in {operation + "-" + str(n) for n in (0, 2, 4)}
            and info["HostConfig"]["Runtime"] == "runc"
            and not info["HostConfig"].get("DeviceRequests")
            and not info["HostConfig"].get("Devices")
            and info["HostConfig"]["RestartPolicy"]["Name"] == "no"
            and [(m["Type"], m.get("Name"), m["Destination"], m["RW"]) for m in info["Mounts"]]
            == [("volume", volume, "/var/lib/milvus", True)],
            "refuse cleanup of a different fixture identity",
        )
        if info["State"]["Running"]:
            docker.run(["stop", "--time", "30", identity], timeout=45)
        require(not docker.inspect(identity)["State"]["Running"], "fixture did not stop")
        docker.run(["rm", identity])
        removed.append(identity)
    owned = docker.run(["volume", "ls", "--quiet", "--filter", "label=" + label]).decode().split()
    require(set(owned) <= {volume}, "unexpected owned fixture volume")
    for name in owned:
        info = json.loads(docker.run(["volume", "inspect", name]))[0]
        require(
            info["Name"] == volume
            and info["Labels"].get("com.geonemo.etcd-backport-fixture") == operation,
            "fixture volume ownership differs",
        )
        require(
            not docker.run(["ps", "--all", "--quiet", "--filter", "volume=" + volume]).strip(),
            "fixture volume has another container user",
        )
        docker.run(["volume", "rm", name])
    return {
        "status": "passed",
        "image_id": image,
        "removed_owned_containers": removed,
        "removed_owned_volumes": owned,
        "shared_images_removed": False,
    }


def require_current_main(context):
    tip = (
        subprocess.check_output(
            ["git", "ls-remote", "--exit-code", "origin", "refs/heads/main"],
            cwd=ROOT,
            timeout=30,
        )
        .decode()
        .split()
    )
    require(tip == [context["commit"], "refs/heads/main"], "protected main advanced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["candidate", "publish"])
    args = parser.parse_args()
    context = ci_context(args.mode)

    def cancelled(signum, frame):
        raise InterruptedError("CI job cancelled")

    signal.signal(signal.SIGTERM, cancelled)
    require(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
        == context["commit"],
        "checked-out source differs from actual CI commit",
    )
    if args.mode == "publish":
        require_current_main(context)
    pins = recipe_pins()
    docker = Docker(context)
    docker.run(["pull", BASE_IMAGE], timeout=600)
    require(docker.inspect(BASE_IMAGE)["Id"] == BASE_ID, "base image ID differs")
    try:
        docker.require_license_path_absent(BASE_IMAGE)
        with tempfile.TemporaryDirectory(prefix="milvus-backend-") as temporary:
            directory = Path(temporary)
            if args.mode == "candidate":
                require(not OUTPUT.exists(), "candidate output already exists")
                OUTPUT.mkdir(mode=0o700, parents=True)
                work = directory / "work"
                work.mkdir()
                prepare_work(work)
                license_bytes = verified_license(work / "source" / ("milvus-" + SOURCE) / "LICENSE")
                (OUTPUT / "LICENSE").write_bytes(license_bytes)
                builder = docker.image("builder", RECIPE, RECIPE / "Dockerfile.builder")
                command = "cd /work/source/milvus-" + SOURCE + "; "
                command += (
                    "git apply --check /work/backport.patch; git apply /work/backport.patch; "
                )
                command += (
                    "git apply --check /work/backport-tests.patch; "
                    "git apply /work/backport-tests.patch; "
                )
                command += "exec /work/build-go.sh"
                identity = docker.create(builder, ["-euo", "pipefail", "-c", command], builder=True)
                docker.run(["cp", str(work) + "/.", identity + ":/work"], timeout=600)
                docker.run(["start", "--attach", identity], timeout=2700)
                require(docker.inspect(identity)["State"]["ExitCode"] == 0, "Go compile failed")
                for name in ["etcd-tests.jsonl", "session-tests.jsonl"]:
                    docker.run(["cp", identity + ":/work/output/" + name, str(OUTPUT / name)])
                go_tests = validate_go_tests(OUTPUT)
                binary = directory / "milvus"
                docker.run(["cp", identity + ":/work/output/milvus", str(binary)], timeout=120)
                binary.chmod(0o755)
                binary_proof = compress_binary(binary, OUTPUT / "milvus.xz")
                provenance = {
                    "ci": context,
                    "recipe": pins,
                    "native_bundle": BASE_IMAGE,
                    "base_image_id": BASE_ID,
                    "binary": binary_proof,
                    "go_tests": go_tests,
                }
                # The image embeds construction provenance; post-build evidence stays external.
                embedded = directory / "provenance.json"
                save(embedded, provenance)
                image = build_final(docker, directory, binary, embedded, license_bytes)
                native = image_contract(docker, image, BASE_IMAGE)
                (OUTPUT / "native-files.sha256").write_bytes(native)
                fixture(docker, image, OUTPUT / "cpu-fixture.json")
                save(
                    OUTPUT / "provenance.json",
                    {**provenance, "candidate_image_id": image, "embedded_provenance": provenance},
                )
                save(
                    OUTPUT / "checksums.json",
                    {
                        name: sha(OUTPUT / name)
                        for name in [
                            "milvus.xz",
                            "LICENSE",
                            "provenance.json",
                            "native-files.sha256",
                            "cpu-fixture.json",
                            "cpu-fixture-cleanup.json",
                            "etcd-tests.jsonl",
                            "session-tests.jsonl",
                        ]
                    },
                )
                require(
                    sum(p.stat().st_size for p in OUTPUT.iterdir()) < MAX_ARCHIVE,
                    "aggregate backend artifact exceeds CI size bound",
                )
            else:
                proof = artifact_proof(context, pins)
                binary = directory / "milvus"
                unpack_binary(OUTPUT / "milvus.xz", binary, proof["binary"])
                embedded = directory / "provenance.json"
                save(embedded, proof["embedded_provenance"])
                license_bytes = verified_license(OUTPUT / "LICENSE")
                image = build_final(docker, directory, binary, embedded, license_bytes)
                native = image_contract(docker, image, BASE_IMAGE)
                require(
                    native == (OUTPUT / "native-files.sha256").read_bytes(),
                    "published native library inventory differs from candidate",
                )
                fixture(docker, image, directory / "published-cpu-fixture.json")
                reference = os.environ["CI_REGISTRY_IMAGE"] + "/milvus-backend:" + context["commit"]
                docker.run(["tag", image, reference])
                require_current_main(context)
                docker.run(["push", reference], timeout=600)
                digests = docker.inspect(reference)["RepoDigests"]
                immutable = next(
                    d for d in digests if d.startswith(reference.rsplit(":", 1)[0] + "@sha256:")
                )
                save(
                    OUTPUT / "published.json",
                    {
                        "status": "published",
                        "ci": context,
                        "image_id": image,
                        "image_reference": immutable,
                        "native_bundle": BASE_IMAGE,
                        "source_candidate_job": proof["ci"]["job"],
                        "binary": proof["binary"],
                        "recipe": pins,
                        "cpu_fixture": json.loads(
                            (directory / "published-cpu-fixture.json").read_bytes()
                        ),
                        "native_manifest_sha256": sha(OUTPUT / "native-files.sha256"),
                        "native_manifest_roots": NATIVE_ROOTS,
                        "native_paths": native.count(b"\n"),
                        "native_files_unchanged": True,
                        "go_tests": proof["go_tests"],
                    },
                )
    finally:
        docker.cleanup()


if __name__ == "__main__":
    main()
