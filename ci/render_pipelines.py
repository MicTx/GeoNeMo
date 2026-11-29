# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt the original component workflows to one GitLab 17.7 monorepo DAG.

Generated includes retain source job contracts. Resolve extends before adding component
working directories so overridden before/after scripts cannot escape the adapter.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import posixpath
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# The SPDX header ci/marking/add_headers.py requires; generated files carry it too.
SPDX_HEADER = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES."
    " All rights reserved.\n"
    "# SPDX-License-Identifier: Apache-2.0\n\n"
)
# The components and their job prefixes (decision L20, renamed in phase 5): the server and
# its parts, the skills, and the native NeMo agents.
COMPONENTS = ("server", "skills", "nemo")
COMPONENT_DIRS = {
    "server": ".",
    "skills": "skills",
    "nemo": "reference/orchestration/nemo",
}
# Where each component's CI file lives, when not in its folder. The server's jobs run from
# the repository root, whose own .gitlab-ci.yml is the root pipeline (phase 5).
COMPONENT_CONFIGS = {"server": "ci/server/.gitlab-ci.yml"}
# Components that are optional parts (design section 2.7): the NeMo agents are in
# reference/orchestration/. Without the component's CI file its pipeline is not rendered,
# like a part's ci/server.yml, and delivery_ready does not name its jobs (it names them
# optional anyway). The root .gitlab-ci.yml includes its rendered file only when it exists.
OPTIONAL_COMPONENTS = ("nemo",)
DELIVERY = {
    "server": {
        "build_deploy_images",
        "publish_milvus_backend",
        "deploy_services",
        "retrieval_maintenance",
        "cleanup_deployed_images",
        "publish_source_client",
        "publish_client",
        "publish_tools",
        "publish_pipeline_image",
        "s1_worker_publish",
        "s1_worker_promote",
        "s1_acceptance",
    },
    "skills": set(),
    "nemo": {"publish_agent_releases", "publish_agent_releases_after_maintenance"},
}
PREPARATION = {
    "server": {"s1_release_image_set", "s1_model_artifact"},
    "skills": set(),
    "nemo": set(),
}
DIAGNOSTIC = {"server": {"ci_summary"}, "skills": {"skill_agent_signal"}, "nemo": set()}
# The root pipeline's own jobs that delivery_ready needs: the migration contract and the
# dependency approval check in .gitlab-ci.yml, the toolkit's standalone check in
# ci/standalone.yml (design section 2.7) and the documentation build in ci/docs.yml, which
# the root .gitlab-ci.yml includes.
ROOT_JOBS = ("migration_contract", "dependency_approval", "toolkit_standalone", "docs_build")
# Optional parts' own CI files (design section 8). They are not adapted: the root pipeline
# includes each one when it exists, and delivery_ready needs its jobs when they are present.
# Their jobs extend the templates in PART_TEMPLATES.
PART_TEMPLATES = "skills/ci/part-skills.yml"
PART_PIPELINES = (
    "packs/maritime/.gitlab-ci.yml",
    "reference/orchestration/templates/.gitlab-ci.yml",
)
# Optional parts' jobs in a component's pipeline (design R10 and section 2.7). Each file is
# written like the component's own CI file, whose templates its jobs may extend, and adds
# only jobs. The renderer adapts them with the component's jobs, under its prefix, when the
# file exists. A component job that needs one of them names it optional, and a dependency
# on one is dropped while its part is missing.
PART_CONFIGS = {
    "server": (
        "reference/application/console/ci/server.yml",
        "packs/clay/ci/server.yml",
        "packs/maritime/ci/server.yml",
        "packs/sentinel/ci/server.yml",
    ),
}
# What only the component's own CI file sets.
COMPONENT_KEYS = {"default", "include", "stages", "variables", "workflow"}


def merge(left, right):
    result = copy.deepcopy(left)
    for key, value in right.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(result.get(key), dict) and isinstance(value, dict)
            else copy.deepcopy(value)
        )
    return result


def resolve(config, name, seen=()):
    if name in seen:
        raise ValueError("cyclic job inheritance")
    job = config[name]
    result = {}
    parents = job.get("extends", [])
    for parent in [parents] if isinstance(parents, str) else parents:
        result = merge(result, resolve(config, parent, (*seen, name)))
    return merge(result, {key: value for key, value in job.items() if key != "extends"})


def job_name(component, name):
    return f"{component}:{name}"


def rewrite(value):
    if isinstance(value, str):
        return value.replace("${CI_PROJECT_DIR}", "${GEONEMO_COMPONENT_DIR}").replace(
            "$CI_PROJECT_DIR", "$GEONEMO_COMPONENT_DIR"
        )
    if isinstance(value, list):
        return [rewrite(item) for item in value]
    if isinstance(value, dict):
        return {key: rewrite(item) for key, item in value.items()}
    return value


def paths(value, component):
    if isinstance(value, list):
        return [paths(item, component) for item in value]
    if isinstance(value, str):
        if value.startswith(("/", "$")):
            return value
        # A component may reference a moved sibling folder with ../; keep paths project-relative.
        resolved = posixpath.normpath(f"{COMPONENT_DIRS[component]}/{value}")
        return resolved + "/" if value.endswith("/") else resolved
    raise ValueError(f"unsupported artifact/cache path: {value!r}")


def adapt_rules(job, workflow):
    eligibility = " || ".join(f"({rule['if']})" for rule in workflow["rules"] if "if" in rule)
    rules = job.get("rules", [{"when": "on_success"}])
    output = []
    conditional = [rule for rule in workflow["rules"] if rule.get("variables")]
    for original in rules:
        if original.get("when") == "never":
            output.append(original)
            continue
        condition = f"({eligibility})"
        if original.get("if"):
            condition += f" && ({original['if']})"
        for branch in conditional:
            output.append(
                {
                    **original,
                    "if": f"{condition} && ({branch['if']})",
                    "variables": {**branch["variables"], **original.get("variables", {})},
                }
            )
        output.append({**original, "if": condition})
    return output


def add_need(job, name, *, optional=False, artifacts=False):
    job.setdefault("needs", []).append(
        {"job": name, "artifacts": artifacts, **({"optional": True} if optional else {})}
    )


def component_source(component):
    """A component's own CI file, relative to the repository root."""
    return COMPONENT_CONFIGS.get(component, f"{COMPONENT_DIRS[component]}/.gitlab-ci.yml")


def present_components():
    """The components to render: every required one, and each optional one that is here."""
    return [
        component
        for component in COMPONENTS
        if component not in OPTIONAL_COMPONENTS or (ROOT / component_source(component)).is_file()
    ]


def component_config(component):
    """A component's CI source with its present parts' jobs, and the files it came from."""
    sources = [component_source(component)]
    config = yaml.safe_load((ROOT / sources[0]).read_text())
    for relative in PART_CONFIGS.get(component, ()):
        path = ROOT / relative
        if not path.is_file():
            continue
        sources.append(relative)
        for name, value in yaml.safe_load(path.read_text()).items():
            if name in COMPONENT_KEYS or name in config:
                raise ValueError(f"{relative} cannot define {name}")
            config[name] = value
    return config, sources


def component_pipeline(component):
    directory = COMPONENT_DIRS[component]
    config, sources = component_config(component)
    jobs = {}
    for name, value in config.items():
        if (
            name.startswith(".")
            or name in {"default", "variables", "workflow"}
            or not isinstance(value, dict)
        ):
            continue
        job = merge(config.get("default", {}), resolve(config, name))
        if "script" not in job:
            continue
        job = rewrite(job)
        variables = merge(rewrite(config.get("variables", {})), job.get("variables", {}))
        home = "$CI_PROJECT_DIR" if directory == "." else f"$CI_PROJECT_DIR/{directory}"
        variables["GEONEMO_COMPONENT_DIR"] = home
        job["variables"] = variables
        job["stage"] = {"test": "validate"}.get(job.get("stage", "test"), job.get("stage", "test"))
        before = [f'cd "{home}"']
        if name not in DELIVERY[component] and name not in DIAGNOSTIC[component]:
            before += [
                'export XDG_CONFIG_HOME="$GEONEMO_COMPONENT_DIR/.cache/test-config/$CI_JOB_ID"'
            ]
        job["before_script"] = before + job.get("before_script", [])
        if "after_script" in job:
            job["after_script"] = [f'cd "{home}"', *job["after_script"]]
        for key in ("needs", "dependencies"):
            if key in job:
                job[key] = [
                    {**item, "job": job_name(component, item["job"])}
                    if isinstance(item, dict)
                    else job_name(component, item)
                    for item in job[key]
                ]
        artifacts = job.get("artifacts", {})
        for key in ("paths", "exclude"):
            if key in artifacts:
                artifacts[key] = paths(artifacts[key], component)
        for report, value in artifacts.get("reports", {}).items():
            artifacts["reports"][report] = paths(value, component)
        caches = job.get("cache", [])
        for cache in caches if isinstance(caches, list) else [caches]:
            if "paths" in cache:
                cache["paths"] = paths(cache["paths"], component)
            if isinstance(cache.get("key"), dict) and "files" in cache["key"]:
                cache["key"]["files"] = paths(cache["key"]["files"], component)
        job["rules"] = adapt_rules(job, config["workflow"])
        if name in DELIVERY[component]:
            add_need(job, "delivery_ready")
        if (component, name) == ("nemo", "publish_agent_releases"):
            # GitLab 17 validates base needs even when rules:needs overrides
            # them. Use two flat jobs with the same publisher and serialization.
            maintenance = copy.deepcopy(job)
            add_need(maintenance, "server:retrieval_maintenance")
            maintenance["rules"] = [
                {
                    **copy.deepcopy(rule),
                    "if": f"({rule['if']}) && $CI_MERGE_REQUEST_IID == null "
                    '&& $GEONEMO_RUN_RETRIEVAL_MAINTENANCE == "1"',
                    "when": "manual",
                    "allow_failure": False,
                }
                for rule in job["rules"]
                if rule.get("when") != "never"
            ] + [{"when": "never"}]
            jobs["nemo:publish_agent_releases_after_maintenance"] = maintenance
            add_need(job, "server:deploy_services")
            job["rules"].insert(
                0, {"if": '$GEONEMO_RUN_RETRIEVAL_MAINTENANCE == "1"', "when": "never"}
            )
        if (component, name) == ("server", "container_smoke"):
            # Agent jobs are absent on Services-only tag workflows. In MR/main
            # pipelines this dependency exists and its failure still blocks smoke.
            add_need(job, "nemo:python_contract", artifacts=True, optional=True)
        if (component, name) == ("server", "openapi_contract"):
            job["script"] = [
                'python "$CI_PROJECT_DIR/ci/check_openapi.py" '
                "--generated artifacts/openapi.json --baseline artifacts/openapi-base.json"
                if "fetch_openapi_baseline.py" in command
                else command
                for command in job["script"]
            ]
        if component == "server" and name in {"deploy_services", "retrieval_maintenance"}:
            job["variables"]["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"] = (
                '["$GEONEMO_LEGACY_AGENT_IMAGE_PREFIX",'
                '"$CI_REGISTRY_IMAGE/agents"]'
            )
        if (component, name) == ("skills", "skills_install"):
            # Exercise the same repository-root discovery used by the public
            # install URL, while counting canonical component packages only.
            job["script"] = [
                command.replace("add . --list", 'add "$CI_PROJECT_DIR" --list').replace(
                    'add "$GEONEMO_COMPONENT_DIR"', 'add "$CI_PROJECT_DIR"'
                )
                for command in job["script"]
            ]
        jobs[job_name(component, name)] = job
    every_part = len(sources) == 1 + len(PART_CONFIGS.get(component, ()))
    check_references(component, jobs, complete=every_part)
    content = "".join(
        f"# {'Generated by ci/render_pipelines.py from' if index == 0 else 'and from'} "
        f"{source} ({hashlib.sha256((ROOT / source).read_bytes()).hexdigest()}).\n"
        for index, source in enumerate(sources)
    )
    return jobs, SPDX_HEADER + content + yaml.safe_dump(jobs, sort_keys=False, width=110)


def check_references(component, jobs, *, complete):
    """Keep a component's references to its own jobs valid when an optional part is missing.

    A required need of a missing job is an error. A dependency (which GitLab cannot mark
    optional) of a missing job is dropped while a part is missing, and an error otherwise.
    """
    for name, job in jobs.items():
        for need in job.get("needs", []):
            target, optional = (
                (need, False) if isinstance(need, str) else (need["job"], need.get("optional"))
            )
            if target.startswith(f"{component}:") and target not in jobs and not optional:
                raise ValueError(f"{name} needs {target}, which is not defined")
        if "dependencies" in job:
            missing = [target for target in job["dependencies"] if target not in jobs]
            if missing and complete:
                raise ValueError(f"{name} depends on {missing}, which are not defined")
            job["dependencies"] = [target for target in job["dependencies"] if target in jobs]


def part_jobs():
    """The jobs of the optional parts present, with their templates resolved."""
    templates = yaml.safe_load((ROOT / PART_TEMPLATES).read_text())
    jobs = {}
    for relative in PART_PIPELINES:
        path = ROOT / relative
        if not path.is_file():
            continue
        config = {**templates, **yaml.safe_load(path.read_text())}
        for name, value in config.items():
            if not name.startswith(".") and isinstance(value, dict) and name not in templates:
                jobs[name] = resolve(config, name)
    return jobs


def render():
    files = {}
    required = [{"job": name, "artifacts": False} for name in ROOT_JOBS]
    for component in present_components():
        jobs, content = component_pipeline(component)
        files[f"{component}.yml"] = content
        excluded = DELIVERY[component] | DIAGNOSTIC[component] | PREPARATION[component]
        for name in jobs:
            original = name.split(":", 1)[1]
            if original not in excluded:
                # Optional means absent on the component's unsupported tag workflows,
                # never permission to ignore a failed job that is present.
                required.append(
                    {
                        "job": name,
                        "artifacts": False,
                        **({"optional": True} if component != "server" else {}),
                    }
                )
    for name in part_jobs():
        # Optional: a part that is not present has no jobs.
        required.append({"job": name, "artifacts": False, "optional": True})
    files["gate.yml"] = SPDX_HEADER + yaml.safe_dump(
        {
            "delivery_ready": {
                "stage": "build",
                "image": "alpine:3.20",
                "tags": ["docker"],
                "needs": required,
                "script": ["true"],
            }
        },
        sort_keys=False,
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    directory = ROOT / "ci/pipelines"
    directory.mkdir(exist_ok=True)
    files = render()
    for name, content in files.items():
        path = directory / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"Regenerate {path.relative_to(ROOT)} with ci/render_pipelines.py")
        else:
            path.write_text(content)
    # A missing optional component's earlier rendering is stale.
    for component in OPTIONAL_COMPONENTS:
        path = directory / f"{component}.yml"
        if path.name in files or not path.exists():
            continue
        if args.check:
            raise SystemExit(f"Remove {path.relative_to(ROOT)} with ci/render_pipelines.py")
        path.unlink()


if __name__ == "__main__":
    main()
