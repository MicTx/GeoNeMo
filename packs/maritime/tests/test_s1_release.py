# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from geonemo.packs.sentinel.state import canonical_json_sha256

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def production_host(monkeypatch, tmp_path_factory):
    # s1_release reads the production host and the acceptance GPU when it loads.
    monkeypatch.setenv("GEONEMO_PRODUCTION_HOST", "production.example.test")
    devices = tmp_path_factory.mktemp("site") / "gpu-devices.json"
    devices.write_text(json.dumps({"4": "GPU-00000000-0000-0000-0000-000000000004"}))
    monkeypatch.setenv("GEONEMO_PRODUCTION_GPU_DEVICES", str(devices))


def script(name):
    sys.path.insert(0, str(ROOT / "packs/maritime/scripts"))
    try:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "packs/maritime/scripts" / (name + ".py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def receipt(module):
    return {
        "host": module.HOST,
        "gpu_index": 4,
        "gpu_uuid": module.GPU_UUID,
        "approved_by": "operator",
        "approval_reference": "host-local-reviewed-reservation",
        "other_allocators_excluded": True,
        "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    }


def container(module, *, ids=None, count=0, project="another-project", privileged=False):
    return {
        "Id": "container-1",
        "Name": "/example",
        "HostConfig": {
            "DeviceRequests": [{"DeviceIDs": ids, "Count": count}],
            "Privileged": privileged,
        },
        "Config": {"Labels": {"com.docker.compose.project": project}, "Env": []},
    }


def images(module):
    result = {
        "schema_version": module.SCHEMA,
        "main_sha": "a" * 40,
        "images": {
            name: f"registry.example/geonemo/{name}@sha256:" + "b" * 64 for name in module.IMAGE_ENV
        },
    }
    for name, repository in (("phoenix", "docker.io/arizephoenix/phoenix"),):
        result["images"][name] = repository + "@sha256:" + "b" * 64
    return result


@pytest.mark.parametrize(
    "field,value",
    [
        ("gpu_index", 0),
        ("gpu_uuid", "GPU-wrong"),
        ("host", "other.example.test"),
        ("other_allocators_excluded", False),
        ("approval_reference", ""),
        ("expires_at", "2020-01-01T00:00:00Z"),
    ],
)
def test_gpu_reservation_fails_closed(field, value):
    module = script("s1_release")
    valid = receipt(module)
    module.validate_reservation(valid, host=module.HOST)
    valid[field] = value
    with pytest.raises(ValueError):
        module.validate_reservation(valid, host=module.HOST)


@pytest.mark.parametrize(
    "ids,count,privileged",
    [
        (None, -1, False),
        (["4"], 0, False),
        (["0", "4"], 0, False),
        (None, 0, False),
        (["6"], 0, True),
    ],
)
def test_gpu_guard_rejects_broad_and_foreign_access(ids, count, privileged):
    module = script("s1_release")
    with pytest.raises(ValueError):
        module.validate_gpu_isolation(
            [container(module, ids=ids, count=count, privileged=privileged)],
            project=module.PROJECT_PREFIX + "123",
        )


def test_gpu_guard_admits_disjoint_pools_and_exact_owned_device():
    module = script("s1_release")
    project = module.PROJECT_PREFIX + "123"
    other = container(module, ids=["0", "1", "2", "3", "5", "6", "7"])
    owned = container(module, ids=["4"], project=project)
    assert module.validate_gpu_isolation([other, owned], project=project) == ["container-1"]
    telemetry = container(module, count=-1)
    telemetry["Config"]["Env"] = ["NVIDIA_DRIVER_CAPABILITIES=utility"]
    assert module.validate_gpu_isolation([telemetry], project=project) == []


def test_gpu_guard_rejects_all_gpu_ci_even_for_its_own_job():
    module = script("s1_release")
    item = container(module, count=-1)
    item["Config"]["Labels"] = {
        "com.gitlab.gitlab-runner.job.id": "123",
        "com.gitlab.gitlab-runner.project.id": "435729",
    }
    with pytest.raises(ValueError, match="unbounded GPU"):
        module.validate_gpu_isolation(
            [item], project=module.PROJECT_PREFIX + "123", own_job_id="123"
        )


@pytest.mark.parametrize("ci_project", ["435729", "629224"])
def test_operator_reservation_pins_existing_visibility_but_rejects_new_gpu_access(ci_project):
    module = script("s1_release")
    item = container(module, count=-1)
    item["Id"] = "c" * 64
    lease = {
        **receipt(module),
        "mode": "operator-reservation",
        "operator_reserved": True,
        "other_allocators_excluded": False,
        "baseline_containers": {item["Id"]: module.container_access_identity(item)},
        "baseline_processes_mib": {"123": 522},
        "ci_reserved_device_ids": ["6", "7"],
    }
    module.validate_reservation(lease, host=module.HOST)
    project = module.PROJECT_PREFIX + "123"
    assert module.validate_gpu_isolation([item], project=project, reservation=lease) == []
    changed = copy.deepcopy(item)
    changed["Config"]["Env"] = ["NVIDIA_VISIBLE_DEVICES=all"]
    with pytest.raises(ValueError, match="configuration changed"):
        module.validate_gpu_isolation([changed], project=project, reservation=lease)
    unknown = {**item, "Id": "d" * 64}
    with pytest.raises(ValueError, match="unbounded"):
        module.validate_gpu_isolation([unknown], project=project, reservation=lease)
    unknown["Config"] = {"Labels": {"com.gitlab.gitlab-runner.project.id": ci_project}, "Env": []}
    unknown["HostConfig"] = {
        "Privileged": True,
        "DeviceRequests": [{"Count": 0, "DeviceIDs": ["7"]}],
    }
    assert module.validate_gpu_isolation([unknown], project=project, reservation=lease) == []
    unknown["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] = ["4"]
    with pytest.raises(ValueError):
        module.validate_gpu_isolation([unknown], project=project, reservation=lease)


def test_staged_safe_tree_detects_extra_files_changes_and_symlinks(tmp_path):
    module = script("s1_release")
    content = b"actual retained file"
    (tmp_path / "manifest.safe").write_bytes(content)
    entries = [
        {
            "path": "manifest.safe",
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    ]
    manifest = SimpleNamespace(
        files=[
            SimpleNamespace(
                safe_relative_path="manifest.safe",
                byte_size=len(content),
                sha256=entries[0]["sha256"],
            )
        ],
        total_files=1,
        tree_sha256=canonical_json_sha256(entries),
    )
    module.verify_tree(tmp_path, manifest)
    (tmp_path / "unexpected").write_text("extra")
    with pytest.raises(ValueError, match="changed"):
        module.verify_tree(tmp_path, manifest)
    (tmp_path / "unexpected").unlink()
    (tmp_path / "manifest.safe").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        module.verify_tree(tmp_path, manifest)
    (tmp_path / "manifest.safe").unlink()
    (tmp_path / "manifest.safe").symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="symbolic links"):
        module.verify_tree(tmp_path, manifest)


def test_stack_environment_is_isolated_real_and_digest_pinned(tmp_path):
    module = script("s1_release")
    project = module.PROJECT_PREFIX + "123"
    staged = [{"manifest": {"collection": "source"}}, {"manifest": {"collection": "source"}}]
    env = module.stack_environment(
        project, images(module), staged, tmp_path / "auth.json", docker_gid=123
    )
    assert env["GEONEMO_VESSEL_DETECTION_DEVELOPMENT_MODE"] == "0"
    assert env["GEONEMO_ENVIRONMENT_IDENTITY"] == "isolated-development"
    assert env["GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE"] == project + "-agents"
    assert env["GEONEMO_DOCKER_GID"] == "123"
    assert json.loads(env["GEONEMO_MEDIA_PRODUCT_ROOTS"]) == {"source": "/media"}
    assert all(
        value.startswith(project + "-") for key, value in env.items() if key.endswith("_VOLUME")
    )
    with pytest.raises(ValueError, match="isolated"):
        module.stack_environment("geonemo-services-production", images(module), staged, None)
    mutable = images(module)
    mutable["images"]["vessel-worker-s1"] = "registry.example/geonemo/s1:latest"
    with pytest.raises(ValueError, match="digest"):
        module.stack_environment(project, mutable, staged, None)


def passed_evidence(module):
    return {
        **images(module),
        "status": "passed",
        "canaries": {
            sensor: {"collection": "source", "record_id": sensor}
            for sensor in ("sentinel-1", "sentinel-2")
        },
        "checks": {
            key: {"status": "passed"}
            for key in (
                "offline",
                "gpu_isolation",
                "bundle",
                "s1_canary",
                "s2_canary",
                "local_report",
                "artifacts",
                "lifecycle",
                "reference",
                "resources",
            )
        },
    }


@pytest.mark.parametrize(
    "fault", ["commit", "worker", "missing_check", "failed_check", "image_tag"]
)
def test_production_promotion_rejects_incomplete_or_changed_acceptance(monkeypatch, fault):
    module = script("s1_release")
    evidence = passed_evidence(module)
    worker = evidence["images"]["vessel-worker-s1"]
    monkeypatch.setattr(
        module, "resolve_image", lambda ref: ref.split(":", 1)[0] + "@sha256:" + "b" * 64
    )
    assert (
        module.validate_promotion(evidence, main_sha="a" * 40, worker=worker)["status"] == "passed"
    )
    if fault == "commit":
        evidence["main_sha"] = "c" * 40
    elif fault == "worker":
        evidence["images"]["vessel-worker-s1"] = worker.replace("b" * 64, "c" * 64)
    elif fault == "missing_check":
        del evidence["checks"]["reference"]
    elif fault == "failed_check":
        evidence["checks"]["reference"]["status"] = "failed"
    else:
        monkeypatch.setattr(
            module, "resolve_image", lambda ref: ref.split(":", 1)[0] + "@sha256:" + "c" * 64
        )
    with pytest.raises(ValueError):
        module.validate_promotion(evidence, main_sha="a" * 40, worker=worker)


def test_final_release_evidence_requires_reference_resources_and_all_other_checks():
    release, acceptance = script("s1_release"), script("s1_acceptance")
    checks = passed_evidence(release)["checks"]
    checks["s1_canary"]["source"] = {"collection": "source", "record_id": "sentinel-1"}
    checks["s2_canary"]["source"] = {"collection": "source", "record_id": "sentinel-2"}
    workflow = {"main_sha": "a" * 40, "run_id": "run-1", "checks": copy.deepcopy(checks)}
    evidence = acceptance.finalize(images(release), workflow, {})
    assert evidence["status"] == "passed"
    del workflow["checks"]["reference"]
    with pytest.raises(ValueError, match="incomplete"):
        acceptance.finalize(images(release), workflow, {})


def test_all_result_pages_require_complete_stable_unique_results():
    module = script("s1_acceptance")
    first = {"run_id": "run-1", "total": 2, "next_cursor": "next", "detections": [{"id": "one"}]}
    second = {**first, "next_cursor": None, "detections": [{"id": "two"}]}
    calls = []

    def get_result(run_id, **kwargs):
        calls.append(kwargs["cursor"])
        return SimpleNamespace(
            model_dump=lambda **kw: first if kwargs["cursor"] is None else second
        )

    client = SimpleNamespace(vessel_detection=SimpleNamespace(get_result=get_result))
    assert module.exact_pages(client, "run-1") == [first, second]
    assert calls == [None, "next"]
    second["detections"] = [{"id": "one"}]
    with pytest.raises(ValueError, match="duplicate"):
        module.exact_pages(client, "run-1")


def test_release_ci_is_automatic_on_protected_tags_and_never_publishes_credentials():
    import yaml

    # The S1 jobs are this pack's, in its ci/server.yml; deployment is the server's.
    ci = yaml.safe_load((ROOT / "ci/server/.gitlab-ci.yml").read_text())
    ci |= yaml.safe_load((ROOT / "packs/maritime/ci/server.yml").read_text())
    assert ci["deploy_services"]["rules"][-1] == {
        "if": '$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH && $CI_COMMIT_REF_PROTECTED == "true"',
    }
    for name in ("s1_release_image_set", "s1_model_artifact", "s1_worker_publish", "s1_acceptance"):
        rules = ci[name]["rules"]
        assert len(rules) == 1
        assert 'CI_COMMIT_REF_PROTECTED == "true"' in rules[0]["if"]
        assert "s1-worker-v" in rules[0]["if"]
        assert rules[0].get("when", "on_success") == "on_success"
    assert "GEONEMO_S1_RELEASE_PROMOTION" not in "\n".join(ci["s1_release_image_set"]["script"])
    assert ci["s1_acceptance"]["resource_group"] == ci["s1_worker_publish"]["resource_group"]
    assert "python_unit" in ci["s1_acceptance"]["needs"]
    paths = ci["s1_acceptance"]["artifacts"]["paths"]
    assert all("stack.env" not in path and "registry" not in path for path in paths)
    assert "--gpus all" not in "\n".join(ci["s1_worker_publish"]["script"])


@pytest.mark.parametrize("changed", [None, "program", "postgres", "nemo-platform", "phoenix"])
def test_automatic_rollback_requires_identical_program_and_stateful_images(monkeypatch, changed):
    module = script("s1_release")
    prior = images(module)
    prior["rollback_settings_default"] = True
    candidate = copy.deepcopy(prior)
    candidate["main_sha"] = "c" * 40
    candidate["images"]["services"] = "registry.example/geonemo/services@sha256:" + "c" * 64
    if changed not in (None, "program"):
        candidate["images"][changed] = prior["images"][changed].replace("b" * 64, "c" * 64)
    calls = []

    def capture(registry, main_sha, worker):
        assert registry == "registry.example/geonemo"
        assert main_sha == candidate["main_sha"]
        assert worker == candidate["images"]["vessel-worker-s1"]
        return candidate

    def fingerprint(image):
        calls.append(image)
        return (
            "d" * 64 if image == prior["images"]["services"] or changed != "program" else "e" * 64
        )

    monkeypatch.setattr(module, "capture_images", capture)
    monkeypatch.setattr(module, "rollback_program_fingerprint", fingerprint)
    result = module.rollback_compatibility(
        prior,
        registry="registry.example/geonemo",
        main_sha=candidate["main_sha"],
        worker=candidate["images"]["vessel-worker-s1"],
    )
    assert result["compatible"] == (changed is None)
    assert result["status"] == ("compatible" if changed is None else "incompatible")
    if changed not in (None, "program"):
        assert result["reason"] == "stateful_images_changed"
        assert result["changed_images"] == [changed]
        assert calls == []
    else:
        assert calls == [prior["images"]["services"], candidate["images"]["services"]]


@pytest.mark.parametrize("fault", ["missing_image", "mutable_image", "schema", "commit"])
def test_automatic_rollback_rejects_incomplete_prior_snapshot(monkeypatch, fault):
    module = script("s1_release")
    prior = images(module)
    if fault == "missing_image":
        del prior["images"]["services"]
    elif fault == "mutable_image":
        prior["images"]["postgres"] = "registry.example/postgres:main"
    elif fault == "schema":
        prior["schema_version"] = "unsupported"
    else:
        prior["main_sha"] = "invalid"
    monkeypatch.setattr(
        module, "capture_images", lambda *args: pytest.fail("no image pull expected")
    )
    with pytest.raises(ValueError, match="complete immutable prior snapshot"):
        module.rollback_compatibility(
            prior, registry="registry.example", main_sha="a" * 40, worker=None
        )


@pytest.mark.parametrize(
    "changed",
    [
        "source",
        "data",
        "new_file",
        "dependency",
        "config",
        "extension",
        "skills",
        "lock",
        "missing_package",
        "missing_config",
        "missing_extension",
        "missing_skills",
        "missing_lock",
        "missing_dependency",
        "missing_project",
        "symlink",
    ],
)
# Images from before the server split install geonemo_services; images after it install the
# geonemo namespace, the geonemo_services alias and one project file per part (phase 5).
@pytest.mark.parametrize("layout", ["services", "split"])
def test_rollback_fingerprint_covers_installed_source_data_dependencies_and_configs(
    tmp_path, monkeypatch, changed, layout
):
    module = script("s1_release")
    packages = {}
    names = ("geonemo_services", "geonemo_services_client")
    if layout == "split":
        names += ("geonemo",)
    for name in names:
        root = tmp_path / name
        root.mkdir()
        if name != "geonemo":
            (root / "__init__.py").write_text("# installed package\n")
        (root / "migrations.sql").write_text("CREATE TABLE example(id integer);\n")
        packages[name] = root
    if layout == "split":
        (packages["geonemo"] / "core").mkdir()
        (packages["geonemo"] / "core" / "__init__.py").write_text("# the server's core\n")
    app = tmp_path / "app"
    config = app / "configs"
    config.mkdir(parents=True)
    (config / "services.yaml").write_text("embedding_dimension: 1024\n")
    extension = app / "extensions"
    extension.mkdir()
    (extension / "manifest.yaml").write_text("schema_version: v1\n")
    skills = app / "skills"
    skills.mkdir()
    (skills / "renderer.py").write_text("RENDERER_VERSION = 1\n")
    (app / "uv.lock").write_text("version = 1\n")
    (app / "pyproject.toml").write_text("[tool.uv.workspace]\nmembers = []\n")
    members = ["contracts/client", "core/mcp"]
    if layout == "split":
        members += [
            "packs/sentinel",
            "packs/maritime",
            "packs/clay",
            "packs/nemotron",
            "reference/application/monitoring",
            "reference/orchestration/agent-service",
        ]
    else:
        members.append("services")
    for member in members:
        (app / member).mkdir(parents=True)
        (app / member / "pyproject.toml").write_text(f"[project]\nname = '{member}'\n")
    dependency = SimpleNamespace(metadata={"Name": "psycopg"}, version="3.2.1")

    def find_spec(name):
        if name == "geonemo.core":
            if layout != "split":
                raise ModuleNotFoundError(name)
            return SimpleNamespace(submodule_search_locations=[str(packages["geonemo"] / "core")])
        return SimpleNamespace(submodule_search_locations=[str(packages[name])])

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [dependency])

    def run(*args, **kwargs):
        assert args[:3] == ("docker", "run", "--rm")
        assert args[args.index("--network") + 1] == "none"
        assert "--read-only" in args
        assert "--volume" not in args and "--mount" not in args and "-e" not in args
        assert args[args.index("--entrypoint") + 1] == "python"
        source = args[-1]
        for path in ("/app/configs", "/app/extensions", "/app/skills", "/app"):
            source = source.replace(repr(path), repr(str(tmp_path / path.removeprefix("/"))))
        with redirect_stdout(io.StringIO()) as output:
            exec(source, {})
        return output.getvalue().strip()

    monkeypatch.setattr(module, "run", run)
    image = "registry.example/services@sha256:" + "b" * 64
    before = module.rollback_program_fingerprint(image)
    assert before == module.rollback_program_fingerprint(image)
    if changed == "source" and layout == "split":
        (packages["geonemo"] / "core" / "__init__.py").write_text("# changed migration helper\n")
    elif changed == "source":
        (packages["geonemo_services"] / "__init__.py").write_text("# changed migration helper\n")
    elif changed == "data":
        (packages["geonemo_services"] / "migrations.sql").write_text(
            "ALTER TABLE example ADD name text;"
        )
    elif changed == "new_file":
        (packages["geonemo_services_client"] / "new_module.py").write_text("VERSION = 2\n")
    elif changed == "dependency":
        dependency.version = "3.2.2"
    elif changed == "config":
        (config / "services.yaml").write_text("embedding_dimension: 2048\n")
    elif changed == "extension":
        (extension / "manifest.yaml").write_text("schema_version: v2\n")
    elif changed == "skills":
        (skills / "renderer.py").write_text("RENDERER_VERSION = 2\n")
    elif changed == "lock":
        (app / "uv.lock").write_text("version = 2\n")
    elif changed == "missing_package":
        (packages["geonemo_services"] / "__init__.py").unlink()
    elif changed == "missing_config":
        (config / "services.yaml").unlink()
    elif changed == "missing_extension":
        (extension / "manifest.yaml").unlink()
    elif changed == "missing_skills":
        (skills / "renderer.py").unlink()
    elif changed == "missing_lock":
        (app / "uv.lock").unlink()
    elif changed == "missing_dependency":
        dependency.metadata = {}
    elif changed == "missing_project":
        (app / members[-1] / "pyproject.toml").unlink()
    else:
        (packages["geonemo_services"] / "linked.py").symlink_to(config / "services.yaml")
    if changed.startswith("missing_") or changed == "symlink":
        with pytest.raises(ValueError):
            module.rollback_program_fingerprint(image)
        return
    assert before != module.rollback_program_fingerprint(image)


@pytest.mark.parametrize("fingerprint", ["", "invalid", "a" * 63, "a" * 64 + "\nextra"])
def test_rollback_rejects_invalid_program_fingerprint(monkeypatch, fingerprint):
    module = script("s1_release")
    monkeypatch.setattr(module, "run", lambda *args, **kwargs: fingerprint)
    with pytest.raises(ValueError, match="fingerprint is invalid"):
        module.rollback_program_fingerprint("registry.example/services@sha256:" + "b" * 64)


def test_rollback_compatibility_cli_writes_private_receipt(tmp_path, monkeypatch):
    module = script("s1_release")
    snapshot = tmp_path / "prior.json"
    snapshot.write_text(json.dumps(images(module)))
    output = tmp_path / "compatibility.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "s1_release.py",
            "rollback-compatibility",
            "--snapshot",
            str(snapshot),
            "--registry",
            "registry.example/geonemo",
            "--main-sha",
            "a" * 40,
            "--output",
            str(output),
        ],
    )

    def compatibility(prior, **kwargs):
        assert prior == images(module)
        assert kwargs == {
            "registry": "registry.example/geonemo",
            "main_sha": "a" * 40,
            "worker": None,
        }
        return {"schema_version": module.SCHEMA, "status": "incompatible", "compatible": False}

    monkeypatch.setattr(module, "rollback_compatibility", compatibility)
    module.main()
    assert json.loads(output.read_text())["status"] == "incompatible"
    assert output.stat().st_mode & 0o777 == 0o600


def default_rollback_environment(module):
    return {
        **module.ROLLBACK_ENV_DEFAULTS,
        **{
            f"GEONEMO_{domain.upper()}_DATABASE_URL": f"postgresql://runtime:private-secret@postgres:5432/geonemo_{domain}"
            for domain in ("gkb", "catalog", "telemetry", "agents", "tools")
        },
    }


def test_rollback_default_settings_match_current_compose_defaults():
    import yaml

    module = script("s1_release")
    # The environment every server process shares.
    environment = yaml.safe_load((ROOT / "deploy/templates.yml").read_text())["services"]["server"][
        "environment"
    ]
    for name, default in module.ROLLBACK_ENV_DEFAULTS.items():
        assert environment[name] in (default, f"${{{name}:-{default}}}")
    for domain in ("gkb", "catalog", "telemetry", "agents", "tools"):
        url = environment[f"GEONEMO_{domain.upper()}_DATABASE_URL"]
        assert f"@postgres:5432/${{GEONEMO_{domain.upper()}_POSTGRES_DB:-geonemo_{domain}}}" in url
    assert module.rollback_settings_default(default_rollback_environment(module))


@pytest.mark.parametrize(
    "name,value",
    [
        ("GEONEMO_SERVICES_CONFIG", "/custom/config.yaml"),
        ("GEONEMO_EXTENSION_REGISTRY_ROOT", "/custom/extensions"),
        ("GEONEMO_GKB_ROOT", "/custom/gkb"),
        ("GEONEMO_STATE_ROOT", "/custom/state"),
        ("GEONEMO_EMBEDDING_MODELS_FILE", "/custom/embedding-models.yaml"),
        ("GEONEMO_AGENT_MONITORING_RETENTION_DAYS", "90"),
        ("GEONEMO_GKB_DATABASE_URL", "postgresql://user:secret@other:5432/geonemo_gkb"),
        ("GEONEMO_CATALOG_DATABASE_URL", "postgresql://user:secret@postgres:5432/custom"),
        (
            "GEONEMO_TELEMETRY_DATABASE_URL",
            "postgresql://user:secret@postgres:5433/geonemo_telemetry",
        ),
        ("GEONEMO_AGENTS_DATABASE_URL", "postgresql://user:secret@postgres:invalid/geonemo_agents"),
        (
            "GEONEMO_TOOLS_DATABASE_URL",
            "postgresql://user:secret@postgres:5432/geonemo_tools?options=x",
        ),
        ("GEONEMO_TOOLS_DATABASE_URL", ""),
    ],
)
def test_prior_settings_override_disarms_rollback_even_if_new_override_was_removed(name, value):
    module = script("s1_release")
    environment = default_rollback_environment(module)
    environment[name] = value
    assert module.rollback_settings_default(environment) is False


@pytest.mark.parametrize("flag", [None, False, "true", 1])
def test_old_or_nondefault_prior_settings_disarm_rollback_without_pulling(monkeypatch, flag):
    module = script("s1_release")
    prior = images(module)
    if flag is not None:
        prior["rollback_settings_default"] = flag
    monkeypatch.setattr(module, "capture_images", lambda *a: pytest.fail("no image pull expected"))
    result = module.rollback_compatibility(
        prior, registry="registry.example", main_sha="a" * 40, worker=None
    )
    assert result["status"] == "incompatible"
    assert result["reason"] == "previous_settings_not_default"


@pytest.mark.parametrize("overridden", [False, True])
def test_rollback_capture_only_emits_default_settings_boolean(monkeypatch, overridden):
    module = script("s1_release")
    environment = default_rollback_environment(module)
    environment.update(
        GEONEMO_SERVICES_GIT_SHA="a" * 40,
        GEONEMO_VESSEL_S2_WORKER_IMAGE=images(module)["images"]["vessel-worker-s2"],
    )
    if overridden:
        environment["GEONEMO_EMBEDDING_MODELS_FILE"] = "/custom/embedding-models.yaml"

    def run(*args, **kwargs):
        if args[:2] == ("docker", "info"):
            return module.HOST
        if args[:2] == ("docker", "ps"):
            return args[-1].rsplit("=", 1)[-1]
        assert args[:2] == ("docker", "inspect")
        service = args[2]
        env = environment if service == "services-api" else {}
        if service == "nemo-platform":
            env = {"GEONEMO_NEMO_JOBS_VOLUME": "production-owned-jobs"}
        return json.dumps(
            [{"Config": {"Image": service, "Env": [f"{k}={v}" for k, v in env.items()]}}]
        )

    monkeypatch.setattr(module, "run", run)
    monkeypatch.setattr(
        module,
        "resolve_image",
        lambda ref, **kw: images(module)["images"][module.SERVICE_IMAGES[ref]],
    )
    snapshot = module.capture_rollback()
    assert snapshot["rollback_settings_default"] == (not overridden)
    assert "private-secret" not in json.dumps(snapshot)
    assert "DATABASE_URL" not in json.dumps(snapshot)


def test_rollback_clears_s1_and_restores_prior_worker_without_disclosing_credentials(tmp_path):
    module = script("s1_release")
    prior = images(module)
    environment = tmp_path / "promotion.env"
    environment.write_text(
        "GEONEMO_VESSEL_DETECTION_S1_ENABLED=1\nGEONEMO_VESSEL_S1_WORKER_IMAGE=registry/new@sha256:"
        + "c" * 64
        + "\nDATABASE_PASSWORD=private-value\n"
    )
    environment.chmod(0o600)
    output = tmp_path / "rollback.env"
    module.prepare_rollback(prior, environment, output)
    values = dict(line.split("=", 1) for line in output.read_text().splitlines() if "=" in line)
    assert values["GEONEMO_VESSEL_DETECTION_S1_ENABLED"] == "0"
    assert values["GEONEMO_VESSEL_S1_WORKER_IMAGE"] == ""
    assert values["GEONEMO_VESSEL_S2_WORKER_IMAGE"] == prior["images"]["vessel-worker-s2"]
    assert values["DATABASE_PASSWORD"] == "private-value"
    assert output.stat().st_mode & 0o077 == 0
    overlay = module.image_overlay(prior["images"])
    assert all(
        value["image"].endswith("@sha256:" + "b" * 64) for value in overlay["services"].values()
    )
    assert "private-value" not in json.dumps(overlay)


def test_rollback_worker_stop_is_scoped_to_the_production_job_volume(monkeypatch):
    module = script("s1_release")
    job = "geonemo-vsl-s1-" + "a" * 32 + "-1"

    def worker(id, volume):
        return {
            "Id": id,
            "Config": {"Labels": {"nmp.nvidia.com/job_id": job}},
            "Mounts": [{"Name": volume}],
        }

    records = [
        worker("production-worker", "production-jobs"),
        worker("staging-worker", "staging-jobs"),
    ]
    calls = []

    def run(*args):
        calls.append(args)
        if args[1] == "info":
            return module.HOST
        if args[1] == "ps":
            return "production-worker staging-worker"
        if args[1] == "inspect":
            return json.dumps(records)
        return ""

    monkeypatch.setattr(module, "run", run)
    result = module.stop_rollback_workers(
        {"schema_version": module.SCHEMA, "jobs_volume": "production-jobs"}
    )
    assert result["stopped_s1_workers"] == ["production-worker"]
    assert ("docker", "stop", "staging-worker") not in calls


def test_promotion_rejects_a_different_production_canary(monkeypatch):
    module = script("s1_release")
    evidence = passed_evidence(module)
    monkeypatch.setattr(
        module, "resolve_image", lambda ref: ref.split(":", 1)[0] + "@sha256:" + "b" * 64
    )
    with pytest.raises(ValueError, match="canary identifiers"):
        module.validate_promotion(
            evidence,
            main_sha=evidence["main_sha"],
            worker=evidence["images"]["vessel-worker-s1"],
            canaries={"sentinel-1": {"collection": "source", "record_id": "another-scene"}},
        )


@pytest.mark.parametrize("fault", ["identity", "missing_file", "cursor_cycle"])
def test_preserved_source_pages_reject_changed_or_incomplete_manifests(fault):
    module = script("s1_release")
    meta = {"collection": "source", "record_id": "scene", "tree_sha256": "a" * 64}
    files = [{"id": "one"}, {"id": "two"}]

    def model_dump(**kwargs):
        return meta if kwargs.get("exclude") else {**meta, "files": files}

    manifest = SimpleNamespace(collection="source", record_id="scene", model_dump=model_dump)
    first = {**meta, "files": files[:1], "next_cursor": "next"}
    second = {**meta, "files": files[1:], "next_cursor": None}
    client = SimpleNamespace(
        media=SimpleNamespace(
            product_manifest_page=lambda *a, **kw: SimpleNamespace(
                model_dump=lambda **k: first if kw["cursor"] is None else second
            )
        )
    )
    assert module.preserved_manifest_pages(client, manifest) == [first, second]
    if fault == "identity":
        second["tree_sha256"] = "b" * 64
    elif fault == "missing_file":
        second["files"] = []
    else:
        second["next_cursor"] = "next"
    with pytest.raises(ValueError):
        module.preserved_manifest_pages(client, manifest)


@pytest.mark.parametrize("state", ["failed", "running"])
def test_source_fault_restores_original_readonly_bytes_before_return(tmp_path, state):
    module = script("s1_acceptance")
    path = tmp_path / "scene.SAFE" / "calibration.xml"
    path.parent.mkdir()
    original = b"<calibration/>"
    path.write_bytes(original)
    path.chmod(0o444)
    stage = {
        "media_root": str(tmp_path),
        "manifest": {
            "canonical_safe_name": path.parent.name,
            "files": [
                {
                    "role": "calibration",
                    "polarization": "VV",
                    "safe_relative_path": path.name,
                    **module.file_identity(path),
                }
            ],
        },
    }

    def start(*args, **kwargs):
        assert path.read_bytes() == original + b"\n"
        return SimpleNamespace(id="changed-run")

    status = SimpleNamespace(
        status=SimpleNamespace(value=state),
        error=SimpleNamespace(code="SOURCE_CHANGED"),
        model_dump=lambda **kwargs: {"status": state},
    )
    client = SimpleNamespace(
        vessel_detection=SimpleNamespace(start_sentinel1=start, get_status=lambda run_id: status)
    )
    if state == "failed":
        assert module.source_change_check(client, stage, None, "key")["status"] == "passed"
    else:
        with pytest.raises(ValueError, match="escaped pre-dispatch"):
            module.source_change_check(client, stage, None, "key")
    assert path.read_bytes() == original
    assert path.stat().st_mode & 0o777 == 0o444


def test_renderer_fault_preserves_results_and_recovers_same_cache(tmp_path, monkeypatch):
    module = script("s1_acceptance")
    workflow = tmp_path / "workflow.json"
    workflow.write_text(json.dumps({"run_id": "run", "checks": {"lifecycle": {}}}))
    pages = [{"detections": []}]
    (tmp_path / "result-pages.json").write_text(json.dumps(pages))
    (tmp_path / "hosted-report.json").write_text(json.dumps({"manifest_sha256": "hash"}))
    args = SimpleNamespace(
        workflow=workflow,
        api="isolated-api",
        project="isolated",
        phase="renderer-fault",
        output=tmp_path / "fault.json",
    )

    def unavailable(run_id):
        raise module.ServicesClientError("missing renderer", status_code=503)

    vessels = SimpleNamespace(
        render_report=unavailable,
        get_status=lambda run_id: SimpleNamespace(status=SimpleNamespace(value="succeeded")),
    )

    class Client:
        vessel_detection = vessels

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(module, "AcceptanceClient", lambda *a, **kw: Client())
    monkeypatch.setattr(module, "validate_target", lambda *a: None)
    monkeypatch.setattr(module, "exact_pages", lambda *a: pages)
    module.renderer_fault_check(args)
    assert json.loads(args.output.read_text())["detector_result_unchanged"]
    args.phase = "renderer-recovered"
    vessels.render_report = lambda run_id: SimpleNamespace(cached=True, manifest_sha256="hash")
    module.renderer_fault_check(args)
    assert json.loads(workflow.read_text())["checks"]["lifecycle"]["renderer_recovery_cached"]


@pytest.mark.parametrize("memory", [522, 523])
def test_utility_observes_host_cuda_processes_and_rejects_baseline_growth(
    tmp_path, monkeypatch, memory
):
    module = script("s1_release")
    approved = receipt(module)
    approved.update(
        mode="operator-reservation",
        operator_reserved=True,
        baseline_containers={},
        baseline_processes_mib={"123": 522},
    )
    path = tmp_path / "reservation.json"
    module.write_json(path, approved)
    queries = []

    def run(*args, **kwargs):
        if args[:2] == ("docker", "info"):
            return module.HOST
        if args[:2] == ("docker", "ps"):
            return ""
        assert args[:2] == ("docker", "run")
        assert args[args.index("--pid") + 1] == "host"
        assert args[args.index("--network") + 1] == "none"
        assert "NVIDIA_DRIVER_CAPABILITIES=utility" in args
        queries.append(args)
        if "compute-apps" in args[-2]:
            return f"{module.GPU_UUID}, 123, {memory} MiB"
        return f"4, {module.GPU_UUID}"

    monkeypatch.setattr(module, "run", run)
    image = "registry.example/utility@sha256:" + "a" * 64
    if memory == 522:
        result = module.gpu_guard(path, module.PROJECT_PREFIX + "test", image)
        assert result["baseline_cuda_contexts_mib"] == {"123": 522}
    else:
        with pytest.raises(ValueError, match="competing CUDA use"):
            module.gpu_guard(path, module.PROJECT_PREFIX + "test", image)
    assert len(queries) == 2


# Stand-ins for the deployment's values: the registry this project releases to, and where
# the accepted release keeps the S1 worker.
RELEASE_REGISTRY = "registry.example.test/geonemo/release"
ACCEPTED_SOURCE = (
    "registry.example.test/legacy/services/vessel-worker-s1@"
    "sha256:794d1628daa87ce087194139e0d5cb0c1ebd67ba49f7404f6a0a0d767c647752"
)
PROMOTION_ENV = {
    "GEONEMO_S1_CHECKPOINT_LICENSE_APPROVED": "1",
    "GEONEMO_S1_LICENSE_APPROVAL_REFERENCE": "reviewed-licence-record",
    "GEONEMO_RELEASE_REGISTRY": RELEASE_REGISTRY,
    "GEONEMO_S1_ACCEPTED_WORKER_SOURCE": ACCEPTED_SOURCE,
}


def promotion_registry(module, monkeypatch, *, digests=None):
    """Fake registry: a reference reports its manifest digest; create copies it."""
    accepted = ACCEPTED_SOURCE.split("@", 1)[1]
    registry = {ACCEPTED_SOURCE: accepted, **(digests or {})}
    calls = []

    def run(*args, timeout=120):
        calls.append(args)
        assert args[:3] == ("docker", "buildx", "imagetools")
        if args[3] == "inspect":
            digest = registry.get(args[4])
            if digest is None:
                raise module.subprocess.CalledProcessError(1, args)
            return f"Name:      {args[4]}\nMediaType: application/json\nDigest:    {digest}\n"
        assert args[3] == "create"
        destination, source = args[args.index("--tag") + 1], args[-1]
        copied = registry[source] if "--prefer-index=false" in args else "sha256:" + "f" * 64
        registry.setdefault(destination, copied)
        registry.setdefault(destination.rsplit(":", 1)[0] + "@" + copied, copied)
        return ""

    monkeypatch.setattr(module, "run", run)
    return accepted, calls


def test_s1_worker_promotion_copies_the_accepted_digest_into_the_monorepo(monkeypatch):
    module = script("s1_release")
    accepted, calls = promotion_registry(module, monkeypatch)

    result = module.promote_worker(RELEASE_REGISTRY, PROMOTION_ENV)

    worker = f"{RELEASE_REGISTRY}/vessel-worker-s1@{accepted}"
    assert result["status"] == "passed"
    assert result["worker_image"] == worker
    assert module.DIGEST_IMAGE.fullmatch(worker)
    assert result["source_image"] == ACCEPTED_SOURCE
    assert result["accepted_release"]["release_project"] == "legacy/services"
    assert result["promoted_tag"].endswith("/vessel-worker-s1:s1-worker-v0.1.6")
    assert result["accepted_release"]["release_pipeline"] == 71128628
    assert accepted == "sha256:794d1628daa87ce087194139e0d5cb0c1ebd67ba49f7404f6a0a0d767c647752"
    create = next(call for call in calls if call[3] == "create")
    assert "--prefer-index=false" in create
    assert not any(part in {"build", "pull", "push"} for call in calls for part in call[:2])


@pytest.mark.parametrize(
    "environment",
    [
        {k: v for k, v in PROMOTION_ENV.items() if "LICENSE" not in k},
        {**PROMOTION_ENV, "GEONEMO_S1_CHECKPOINT_LICENSE_APPROVED": "0"},
        {**PROMOTION_ENV, "GEONEMO_S1_LICENSE_APPROVAL_REFERENCE": " "},
    ],
)
def test_s1_worker_promotion_requires_checkpoint_licence_approval(monkeypatch, environment):
    module = script("s1_release")
    _, calls = promotion_registry(module, monkeypatch)
    with pytest.raises(ValueError, match="licence"):
        module.promote_worker(RELEASE_REGISTRY, environment)
    assert calls == []


@pytest.mark.parametrize(
    "registry",
    [
        "registry.example.test/legacy/services",
        "registry.example/geonemo/geonemo",
        "",
    ],
)
def test_s1_worker_promotion_only_targets_the_release_registry(monkeypatch, registry):
    module = script("s1_release")
    _, calls = promotion_registry(module, monkeypatch)
    with pytest.raises(ValueError, match="release registry"):
        module.promote_worker(registry, PROMOTION_ENV)
    unset = {k: v for k, v in PROMOTION_ENV.items() if k != "GEONEMO_RELEASE_REGISTRY"}
    with pytest.raises(ValueError, match="release registry"):
        module.promote_worker(RELEASE_REGISTRY, unset)
    assert calls == []


@pytest.mark.parametrize(
    "source",
    [
        "",
        "registry.example.test/legacy/services/vessel-worker-s1@sha256:" + "e" * 64,
        "registry.example.test/legacy/services/other-image@" + ACCEPTED_SOURCE.split("@")[1],
        RELEASE_REGISTRY + "/vessel-worker-s1@" + ACCEPTED_SOURCE.split("@")[1],
    ],
)
def test_s1_worker_promotion_requires_the_accepted_image_as_its_source(monkeypatch, source):
    module = script("s1_release")
    _, calls = promotion_registry(module, monkeypatch)
    environment = {**PROMOTION_ENV, "GEONEMO_S1_ACCEPTED_WORKER_SOURCE": source}
    with pytest.raises(ValueError, match="accepted immutable image"):
        module.promote_worker(RELEASE_REGISTRY, environment)
    assert calls == []


def test_s1_worker_promotion_rejects_a_changed_source_or_rewritten_manifest(monkeypatch):
    module = script("s1_release")
    source = ACCEPTED_SOURCE
    promotion_registry(module, monkeypatch, digests={source: "sha256:" + "e" * 64})
    with pytest.raises(ValueError, match="source registry"):
        module.promote_worker(RELEASE_REGISTRY, PROMOTION_ENV)

    accepted, _ = promotion_registry(module, monkeypatch)
    destination = f"{RELEASE_REGISTRY}/vessel-worker-s1:s1-worker-v0.1.6"
    promotion_registry(module, monkeypatch, digests={destination: "sha256:" + "d" * 64})
    with pytest.raises(ValueError, match="differs from the accepted release"):
        module.promote_worker(RELEASE_REGISTRY, PROMOTION_ENV)


def test_s1_worker_promotion_cli_writes_private_evidence(monkeypatch, tmp_path):
    module = script("s1_release")
    accepted, _ = promotion_registry(module, monkeypatch)
    for key, value in PROMOTION_ENV.items():
        monkeypatch.setenv(key, value)
    output = tmp_path / "s1-promotion" / "worker.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "s1_release.py",
            "promote-worker",
            "--registry",
            RELEASE_REGISTRY,
            "--output",
            str(output),
        ],
    )
    module.main()
    evidence = json.loads(output.read_text())
    assert evidence["worker_image"].endswith("/vessel-worker-s1@" + accepted)
    assert output.stat().st_mode & 0o077 == 0


def test_s1_worker_promotion_ci_is_manual_on_protected_main_and_never_deploys():
    import yaml

    ci = yaml.safe_load((ROOT / "ci/server/.gitlab-ci.yml").read_text())
    ci |= yaml.safe_load((ROOT / "packs/maritime/ci/server.yml").read_text())
    job = ci["s1_worker_promote"]
    assert job["rules"] == [
        {
            "if": '$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH && $CI_COMMIT_REF_PROTECTED == "true"',
            "when": "manual",
            "allow_failure": True,
        }
    ]
    assert job["tags"] == ["docker"] and job["interruptible"] is False
    script_text = "\n".join(job["script"])
    assert "promote-worker" in script_text and '--registry "$CI_REGISTRY_IMAGE"' in script_text
    assert not any(word in script_text for word in ("deploy", "docker build", "docker push"))
    assert "s1_worker_promote" not in str(ci["deploy_services"].get("needs", []))


def test_acceptance_configure_takes_the_gpu_uuid_the_runner_guard_checked(tmp_path):
    # configure runs in the admin container, which has no GPU device file.
    module = script("s1_release")
    with pytest.raises(ValueError, match="GPU UUID"):
        module.configure_stack(tmp_path / "stack", "p", {}, [], None, gpu_uuid="")
    runner = (ROOT / "packs/maritime/scripts/run-s1-acceptance.sh").read_text()
    assert '["reservation"]["gpu_uuid"]' in runner
    assert '--gpu-uuid "$gpu_uuid"' in runner
