# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline CI artifact integrity and extraction boundaries; no Docker or network."""

import importlib.util
import io
import json
import lzma
import tarfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "backend_build",
    Path(__file__).resolve().parents[2] / "knowledge/scripts/build_milvus_backend.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def environment(mode="candidate"):
    return {
        "CI": "true",
        "CI_JOB_ID": "123",
        "CI_PIPELINE_ID": "456",
        "CI_COMMIT_SHA": "a" * 40,
        "CI_JOB_NAME": "server:"
        + ("milvus_backend_candidate" if mode == "candidate" else "publish_milvus_backend"),
        "CI_COMMIT_BRANCH": "main",
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": "true",
        "CI_MERGE_REQUEST_IID": "",
        "CI_PIPELINE_SOURCE": "push",
        "CI_REGISTRY_IMAGE": "registry.example.test/geonemo/release",
        "GEONEMO_RELEASE_REGISTRY": "registry.example.test/geonemo/release",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"CI": "false"},
        {"CI_JOB_ID": "x"},
        {"CI_COMMIT_SHA": "latest"},
        {"CI_MERGE_REQUEST_IID": "34"},
        {"CI_COMMIT_REF_PROTECTED": "false"},
        {"CI_PIPELINE_SOURCE": "merge_request_event"},
        {"CI_COMMIT_BRANCH": "feature"},
        {"CI_REGISTRY_IMAGE": "attacker.invalid/project"},
        {"GEONEMO_RELEASE_REGISTRY": ""},
    ],
)
def test_publication_rejects_unreviewed_ci_context(change):
    with pytest.raises(ValueError):
        m.ci_context("publish", environment("publish") | change)


def test_review_candidate_keeps_actual_source_identity():
    env = environment() | {"CI_MERGE_REQUEST_IID": "34", "CI_COMMIT_REF_PROTECTED": "false"}
    assert m.ci_context("candidate", env)["commit"] == env["CI_COMMIT_SHA"]
    assert m.ci_context("publish", environment("publish"))["protected"] is True


def archive(path, entries):
    with tarfile.open(path, "w:gz") as output:
        for name, body, link in entries:
            item = tarfile.TarInfo(name)
            if link is None:
                item.size = len(body)
                output.addfile(item, io.BytesIO(body))
            else:
                item.type = tarfile.SYMTYPE
                item.linkname = link
                output.addfile(item)


@pytest.mark.parametrize(
    "entry",
    [
        ("../outside", b"bad", None),
        ("/outside", b"bad", None),
        ("root/link", b"", "../../outside"),
        ("root/link", b"", "/outside"),
    ],
)
def test_archive_cannot_write_or_link_outside_fresh_root(tmp_path, entry):
    path = tmp_path / "source.tgz"
    archive(path, [entry])
    with pytest.raises(ValueError):
        m.extract(path, tmp_path / "output")
    assert not (tmp_path / "outside").exists()


def test_internal_library_soname_links_are_retained_without_traversing_them(tmp_path):
    path = tmp_path / "source.tgz"
    archive(
        path,
        [
            ("root/lib/real.so", b"library", None),
            ("root/lib/major.so", b"", "real.so"),
            ("root/lib/link.so", b"", "major.so"),
        ],
    )
    out = tmp_path / "output"
    m.extract(path, out)
    assert (out / "root/lib/link.so").read_bytes() == b"library"


def test_archive_symlink_followed_by_file_cannot_redirect_write(tmp_path):
    path = tmp_path / "source.tgz"
    archive(path, [("root/link", b"", "safe"), ("root/link/content", b"bad", None)])
    with pytest.raises((ValueError, FileExistsError)):
        m.extract(path, tmp_path / "output")


def test_exact_binary_roundtrip_and_corruption_refused(tmp_path):
    header = bytearray(20)
    header[:6] = b"\x7fELF\x02\x01"
    header[18:20] = b"\x3e\x00"
    binary, compressed, restored = (tmp_path / n for n in ["milvus", "milvus.xz", "restored"])
    binary.write_bytes(bytes(header) + b"Go binary" * 100)
    identity = m.compress_binary(binary, compressed)
    m.unpack_binary(compressed, restored, identity)
    assert restored.read_bytes() == binary.read_bytes()
    compressed.write_bytes(compressed.read_bytes() + b"corruption")
    with pytest.raises(ValueError):
        m.unpack_binary(compressed, tmp_path / "bad", identity)


def test_decompression_bomb_bound_and_symlinked_metadata_rejected(tmp_path, monkeypatch):
    source = tmp_path / "large.xz"
    source.write_bytes(lzma.compress(b"x" * 1024))
    monkeypatch.setattr(m, "MAX_ELF", 64)
    identity = {
        "archive_bytes": source.stat().st_size,
        "archive_sha256": m.sha(source),
        "elf_bytes": 1024,
        "elf_sha256": "a" * 64,
    }
    with pytest.raises(ValueError):
        m.unpack_binary(source, tmp_path / "bad", identity)
    original = tmp_path / "metadata.json"
    original.write_text(json.dumps({"a": 1}))
    link = tmp_path / "link.json"
    link.symlink_to(original)
    with pytest.raises(ValueError):
        m.bounded_file(link, 1024)


def go_log(path, session=False):
    patch = (m.RECIPE / "geonemo-etcd-startup-tests.patch").read_text()
    names = [
        line.split("(")[0].split()[-1]
        for line in patch.splitlines()
        if line.startswith("+func TestBackport")
    ]
    rows = [
        {"Action": "pass", "Test": name}
        for name in names
        if name.startswith("TestBackportSession") == session
    ]
    rows.append({"Action": "pass", "Package": "actual/package"})
    path.write_text("\n".join(json.dumps(row) for row in rows))


def test_candidate_then_publisher_uses_exact_artifact_without_push_in_review(tmp_path, monkeypatch):
    import sys

    output = tmp_path / "artifacts"
    monkeypatch.setattr(m, "OUTPUT", output)
    env = environment()
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    def git(args, **kwargs):
        return ("a" * 40 + (" refs/heads/main\n" if "ls-remote" in args else "\n")).encode()

    monkeypatch.setattr(m.subprocess, "check_output", git)

    license_bytes = b"verified upstream license"
    monkeypatch.setattr(m, "LICENSE_SHA256", m.hashlib.sha256(license_bytes).hexdigest())

    def prepare_work(directory):
        source = directory / "source" / ("milvus-" + m.SOURCE)
        source.mkdir(parents=True)
        (source / "LICENSE").write_bytes(license_bytes)

    monkeypatch.setattr(m, "prepare_work", prepare_work)
    calls = []
    header = bytearray(20)
    header[:6] = b"\x7fELF\x02\x01"
    header[18:20] = b"\x3e\x00"
    raw = bytes(header) + b"compiled binary" * 100
    image, builder = "sha256:" + "1" * 64, "sha256:" + "2" * 64

    class Docker:
        def __init__(self, context):
            self.operation = "own-operation"

        def run(self, args, **kwargs):
            calls.append(args)
            if args[0] == "cp" and args[1].startswith("builder:"):
                path = Path(args[2])
                if path.name.endswith("tests.jsonl"):
                    go_log(path, session=path.name.startswith("session"))
                else:
                    path.write_bytes(raw)
            return b""

        def inspect(self, identity):
            return {
                "Id": m.BASE_ID if identity == m.BASE_IMAGE else image,
                "State": {"ExitCode": 0},
                "Config": {"Env": []},
                "RootFS": {
                    "Layers": (
                        ["base"] if identity == m.BASE_IMAGE else ["base", "go", "proof", "license"]
                    )
                },
                "RepoDigests": [
                    "registry.example.test/geonemo/release/milvus-backend@sha256:"
                    + "3" * 64
                ],
            }

        def image(self, name, *args):
            if name == "runtime":
                assert (args[0] / "LICENSE").read_bytes() == license_bytes
            return builder if name == "builder" else image

        def create(self, *args, **kwargs):
            return "builder"

        def native_manifest(self, image):
            return b"native bytes identical"

        def require_license_path_absent(self, image):
            assert image == m.BASE_IMAGE

        def license(self, image):
            return license_bytes

        def cleanup(self):
            calls.append(["owned-cleanup"])

    monkeypatch.setattr(m, "Docker", Docker)

    def fixture(docker, selected, path):
        value = {"status": "passed", "image_id": selected}
        m.save(path, value)
        m.save(path.with_name(path.stem + "-cleanup.json"), value)
        return value

    monkeypatch.setattr(m, "fixture", fixture)
    monkeypatch.setattr(sys, "argv", ["build", "candidate"])
    m.main()
    assert not any(c[0] in {"push", "tag"} for c in calls)
    assert output.joinpath("milvus.xz").exists()
    assert calls[-1] == ["owned-cleanup"]
    checks_path = output / "checksums.json"
    checks = json.loads(checks_path.read_text())
    (output / "LICENSE").write_bytes(b"altered license")
    checks["LICENSE"] = m.sha(output / "LICENSE")
    checks_path.write_text(json.dumps(checks))
    with pytest.raises(ValueError, match="upstream license differs"):
        m.artifact_proof(m.ci_context("candidate", env), m.recipe_pins())
    (output / "LICENSE").write_bytes(license_bytes)
    checks["LICENSE"] = m.sha(output / "LICENSE")
    checks_path.write_text(json.dumps(checks))
    calls.clear()
    monkeypatch.setenv("CI_JOB_ID", "124")
    monkeypatch.setenv("CI_JOB_NAME", "server:publish_milvus_backend")
    monkeypatch.setattr(sys, "argv", ["build", "publish"])
    m.main()
    assert any(c[0] == "push" for c in calls)
    published = json.loads((output / "published.json").read_text())
    assert published["source_candidate_job"] == "123"
    assert published["binary"]["elf_sha256"] == m.hashlib.sha256(raw).hexdigest()
    assert published["image_reference"].endswith("@sha256:" + "3" * 64)
    assert published["ci"]["job"] == "124"
    assert calls[-1] == ["owned-cleanup"]


def test_publication_rejects_stale_main_without_any_docker(monkeypatch):
    monkeypatch.setattr(
        m.subprocess, "check_output", lambda *a, **k: ("b" * 40 + " refs/heads/main\n").encode()
    )
    with pytest.raises(ValueError, match="main advanced"):
        m.require_current_main({"commit": "a" * 40})


def test_go_qualification_does_not_accept_a_skipped_required_case(tmp_path):
    for name, session in [("etcd-tests.jsonl", False), ("session-tests.jsonl", True)]:
        go_log(tmp_path / name, session=session)
    assert len(m.validate_go_tests(tmp_path)) == 2
    path = tmp_path / "session-tests.jsonl"
    path.write_text(path.read_text().replace('"Action": "pass"', '"Action": "skip"', 1))
    with pytest.raises(ValueError, match="failed or skipped"):
        m.validate_go_tests(tmp_path)


@pytest.mark.parametrize("change", [None, "image", "mount", "foreign-volume-user"])
def test_fixture_cleanup_is_scoped_and_checks_stopped_state(tmp_path, change):
    from types import SimpleNamespace

    operation, image = "own-operation-fixture", "sha256:" + "a" * 64
    volume = operation + "-data"
    info = {
        "Image": image,
        "Name": "/" + operation + "-0",
        "Config": {"Labels": {"com.geonemo.etcd-backport-fixture": operation}},
        "HostConfig": {"Runtime": "runc", "RestartPolicy": {"Name": "no"}},
        "Mounts": [
            {"Type": "volume", "Name": volume, "Destination": "/var/lib/milvus", "RW": True}
        ],
        "State": {"Running": True},
    }
    if change == "image":
        info["Image"] = "another-image"
    if change == "mount":
        info["Mounts"][0]["Name"] = "unrelated-data"
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if args[0] == "ps":
            if args[-1].startswith("label="):
                return b"own-id\n"
            return b"foreign-id\n" if change == "foreign-volume-user" else b""
        if args[0] == "stop":
            info["State"]["Running"] = False
        if args[:2] == ["volume", "ls"]:
            return (volume + "\n").encode()
        if args[:2] == ["volume", "inspect"]:
            return json.dumps(
                [{"Name": volume, "Labels": {"com.geonemo.etcd-backport-fixture": operation}}]
            ).encode()
        return b""

    docker = SimpleNamespace(run=run, inspect=lambda _: info)
    if change is None:
        result = m.cleanup_fixture(docker, image, operation)
        assert result["removed_owned_containers"] == ["own-id"]
        assert result["removed_owned_volumes"] == [volume]
        assert calls.index(["stop", "--time", "30", "own-id"]) < calls.index(["rm", "own-id"])
    else:
        with pytest.raises(ValueError):
            m.cleanup_fixture(docker, image, operation)
        assert ["volume", "rm", volume] not in calls
        if change != "foreign-volume-user":
            assert ["rm", "own-id"] not in calls
    assert not any(args[:2] == ["image", "rm"] for args in calls)


def test_native_inventory_command_uses_the_exact_declared_qualified_roots(monkeypatch):
    docker = m.Docker({"job": "123"})
    captured = []
    monkeypatch.setattr(docker, "create", lambda image, args: captured.extend(args) or "owned")
    monkeypatch.setattr(docker, "run", lambda *a, **k: b"a  /native\n" * 11)
    monkeypatch.setattr(docker, "inspect", lambda _: {"State": {"ExitCode": 0}})
    docker.native_manifest("qualified-image")
    command = captured[1]
    assert m.NATIVE_ROOTS == ["/milvus/lib", "/milvus/configs", "/usr/local/cuda/lib64"]
    assert "find -L " + " ".join(m.NATIVE_ROOTS) + " -type f" in command
    assert "/usr/local/cuda " not in command


def test_failed_public_build_keeps_bounded_diagnostics_without_arguments(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(m, "OUTPUT", tmp_path / "artifacts")
    monkeypatch.setattr(
        m.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout=b"x" * 100_000, stderr=b"compiler failed"
        ),
    )
    with pytest.raises(ValueError):
        m.Docker.run(["build", "private-argument-is-not-recorded"])
    proof = json.loads(next(m.OUTPUT.glob("docker-failure-*.json")).read_text())
    assert len(proof["stdout_tail"]) == 65536
    assert proof["stderr_tail"] == "compiler failed"
    assert "private-argument" not in json.dumps(proof)
    with pytest.raises(ValueError):
        m.Docker.run(["inspect", "unrelated"])
    assert len(list(m.OUTPUT.glob("docker-failure-*.json"))) == 1


@pytest.mark.parametrize("kind", ["missing", "symlink", "hardlink"])
def test_license_rejects_missing_or_linked_artifacts(tmp_path, monkeypatch, kind):
    body = b"license"
    monkeypatch.setattr(m, "LICENSE_SHA256", m.hashlib.sha256(body).hexdigest())
    source = tmp_path / "source"
    source.write_bytes(body)
    target = tmp_path / "LICENSE"
    if kind == "symlink":
        target.symlink_to(source)
    elif kind == "hardlink":
        target.hardlink_to(source)
    with pytest.raises((ValueError, FileNotFoundError)):
        m.verified_license(target)


def test_image_license_must_match_upstream(monkeypatch):
    docker = m.Docker({"job": "123"})
    monkeypatch.setattr(docker, "create", lambda *args: "owned")
    monkeypatch.setattr(docker, "inspect", lambda _: {"State": {"ExitCode": 0}})
    monkeypatch.setattr(docker, "run", lambda *args, **kwargs: b"altered")
    with pytest.raises(ValueError, match="image license differs"):
        docker.license("image")


def test_base_license_path_must_be_absent(monkeypatch):
    docker = m.Docker({"job": "123"})
    captured = []
    monkeypatch.setattr(docker, "create", lambda image, args: captured.extend(args) or "owned")
    monkeypatch.setattr(docker, "run", lambda *args, **kwargs: b"")
    monkeypatch.setattr(docker, "inspect", lambda _: {"State": {"ExitCode": 1}})
    with pytest.raises(ValueError, match="base license path exists"):
        docker.require_license_path_absent("base")
    assert "test ! -e " + m.LICENSE_DIR in captured[1]
    assert "test ! -L " + m.LICENSE_DIR in captured[1]
