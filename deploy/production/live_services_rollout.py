#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local staged Services rollout; never replaces existing agent infrastructure."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from retrieval_production import activation_changes as retrieval_activation_changes
from retrieval_production import observer_changes as retrieval_observer_changes
from retrieval_production import (
    protected_rollout,
    shared_cutover_approved,
    worker_requirement_changes,
)

PROJECT = "geonemo-services-production"
ROUTES_VOLUME = PROJECT + "-live-routes"
ROUTER = "services-live"
ROLES = (
    "services-api",
    "services-mcp",
    "console",
    "agent-controller",
    "agent-monitor",
    "health-monitor",
)
BACKGROUND = ("gkb-worker", "gkb-maintenance", "telemetry-retention", "retrieval-worker")
# The agent service's and monitoring's own API processes (phase 7, #94). Within a
# generation, services-api forwards their paths to them and the health monitor probes
# them. They join a generation when the Compose file defines them; introducing them is a
# reviewed one-way cutover.
API_SPLIT_ROLES = ("agent-service-api", "monitoring-api")
API_SPLIT_ENV = "GEONEMO_API_SERVICE_ENDPOINTS"
# services-api settings its sibling API processes need not have: its forwarding, and
# toolkit-only settings they never read. The Clay credential stays with the toolkit.
API_SPLIT_UNSHARED_ENV = {
    API_SPLIT_ENV,
    "GEONEMO_RETRIEVAL_CONFIG_FILE",
    "GEONEMO_CLAY_ENABLED",
    "GEONEMO_CLAY_GATEWAY_API_KEY",
    "GEONEMO_PUBLIC_MCP_ENDPOINT",
}
# The agent service's processes keep the agents database login that services-api, which no
# longer loads the agent service part, does not get (#95, decision P217).
API_SPLIT_OWN_ENV = {"agent-service-api": {"GEONEMO_AGENTS_DATABASE_URL"}}
# The access records' own login (P217): the processes read the access records through
# ACCESS_URL_ENV, and the API processes without the agent part lose AGENTS_URL_ENV.
ACCESS_URL_ENV = "GEONEMO_ACCESS_DATABASE_URL"
AGENTS_URL_ENV = "GEONEMO_AGENTS_DATABASE_URL"
ACCESS_LOGIN_USER_ENV = "GEONEMO_ACCESS_POSTGRES_RUNTIME_USER"
ACCESS_LOGIN_PASSWORD_ENV = "GEONEMO_ACCESS_POSTGRES_RUNTIME_PASSWORD"
WITHOUT_AGENTS_LOGIN = ("services-api", "monitoring-api")
HEARTBEAT_SERVICES = {"gkb-worker": "gkb-projection-worker"}
LABEL = "com.geonemo.rollout"
# A serving generation may differ only in application images, code identity and
# private routing. Credential/scope/infra changes require their own reviewed cutover.
VARIABLE_ENV = {
    "GEONEMO_SERVICES_GIT_SHA",
    "GEONEMO_SERVICES_API_ENDPOINT",
    "GEONEMO_SERVICES_API_URL",
    "GEONEMO_MCP_ENDPOINT",
    "GEONEMO_VESSEL_S2_WORKER_IMAGE",
    # Each generation's services-api forwards to its own sibling API processes.
    API_SPLIT_ENV,
}
# New application settings may introduce an image-packaged default without a
# host cutover. Only the first introduction of this exact value is compatible;
# changing an existing setting or selecting an operator file stays guarded.
INITIAL_APPLICATION_ENV = {
    "GEONEMO_RETRIEVAL_WORKER_REQUIRED": "0",
    "GEONEMO_EMBEDDING_MODELS_FILE": "/app/configs/embedding-models.yaml",
    "GEONEMO_AGENT_OPERATION_WAIT_SECONDS": "3600",
    # Introducing an empty operator list grants no new control permission.
    "GEONEMO_GPU_OPERATOR_USER_IDS": "[]",
    "GEONEMO_GPU_ALL_AUTHENTICATED_OPERATORS": "0",
    # Collection layers ship disabled; enabling them stays a reviewed change.
    "GEONEMO_COLLECTION_LAYERS_ENABLED": "0",
    "GEONEMO_COLLECTION_ASSETS_ROOT": "/var/lib/geonemo/collection-assets",
}
# New service-owned storage may be introduced once without a host cutover: an
# exact Docker-managed named volume at an exact target and access mode per role.
# The image owns the target directory, so Docker initializes an empty volume with
# the runtime user's ownership. Changing or removing existing storage, binding host
# paths or selecting another volume name stays guarded.
INITIAL_APPLICATION_STORAGE = {
    "/var/lib/geonemo/collection-assets": {
        "source": "collection_assets",
        "name": "geonemo-services-collection-assets",
        "read_only": {"services-api": False, "retrieval-worker": True},
    },
}

# Docker image defaults may be omitted from Compose without changing their
# meaning. All other removed application settings require an infrastructure
# cutover, including settings no longer recognized by the current application.
IMAGE_APPLICATION_DEFAULTS = {
    "GEONEMO_SERVICES_CONFIG": "/app/configs/services.yaml",
    "GEONEMO_STATE_ROOT": "/var/lib/geonemo/state",
    "GEONEMO_GKB_ROOT": "/var/lib/geonemo/gkb",
    "GEONEMO_EXTENSION_REGISTRY_ROOT": "/app/extensions",
    "GEONEMO_MCP_SKILLS_ROOT": "/app/skills",
    # The image's parts list (#98, P135); Compose never sets it.
    "GEONEMO_PARTS_FILE": "/app/parts.yaml",
}


def initial_storage(role, mount, volumes):
    """Whether ``mount`` is the first introduction of reviewed service-owned storage."""
    spec = INITIAL_APPLICATION_STORAGE.get(mount.get("target"))
    if not spec or role not in spec["read_only"]:
        return False
    volume = volumes.get(mount.get("source"), {})
    return (
        mount.get("type") == "volume"
        and mount.get("source") == spec["source"]
        and bool(mount.get("read_only", False)) is spec["read_only"][role]
        and volume.get("name") == spec["name"]
        and not volume.get("external")
        and not volume.get("driver_opts")
        and volume.get("driver", "local") == "local"
    )


def environment_comparison(old, proposed):
    comparison = dict(proposed)
    for key in old:
        if key.startswith("GEONEMO_"):
            comparison.setdefault(key, IMAGE_APPLICATION_DEFAULTS.get(key, ""))
    return comparison


def generation_roles(base):
    roles = (
        *ROLES,
        *(role for role in API_SPLIT_ROLES if role in base["services"]),
        *(role for role in BACKGROUND[:-1] if role in base["services"]),
    )
    worker = base["services"].get("retrieval-worker")
    if worker and worker.get("environment", {}).get("GEONEMO_RETRIEVAL_CONFIG_FILE"):
        return (*roles, "retrieval-worker")
    return roles


PRODUCTION_HOST_ENV = "GEONEMO_PRODUCTION_HOST"


def production_host(environ=None):
    """The one Docker host production administration may run on, from the environment."""
    host = (os.environ if environ is None else environ).get(PRODUCTION_HOST_ENV, "")
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", host):
        raise RolloutError(PRODUCTION_HOST_ENV + " must name the production Docker host")
    return host


class RolloutError(RuntimeError):
    pass


class Docker:
    def run(self, *args, input=None):
        result = subprocess.run(
            ["docker", *args], input=input, capture_output=True, text=True, check=False
        )
        if result.returncode:
            # Docker diagnostics may quote command arguments/environment; retain
            # only the operation and exit code in shared CI output.
            raise RolloutError(f"Docker {args[0]} failed (exit {result.returncode})")
        return result.stdout.strip()

    def inspect(self, identifier):
        return json.loads(self.run("inspect", identifier))[0]

    def containers(self):
        ids = self.run("ps", "-aq", "--filter", f"label=com.docker.compose.project={PROJECT}")
        return [self.inspect(identifier) for identifier in ids.split()]

    def processes(self, identifier):
        return self.run("top", identifier, "-eo", "pid,args")

    def compose(self, config, *args, input=None):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as stream:
            json.dump(config, stream)
            stream.flush()
            return self.run("compose", "-p", PROJECT, "-f", stream.name, *args, input=input)

    def volume(self, image, program, *, input=None):
        return self.run(
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--user",
            "0:0",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--entrypoint",
            "python",
            "-v",
            f"{ROUTES_VOLUME}:/routes",
            image,
            "-c",
            program,
            input=input,
        )


SCHEMA_PROGRAM = """
# GEONEMO_SCHEMA_BASELINE: fingerprint legacy migration programs, without importing them.
import ast, hashlib, importlib.util, json
from pathlib import Path
def folders(package):
    # A package's folders, found without running its code. Old images have no geonemo.knowledge.
    try:
        spec = importlib.util.find_spec(package)
    except ModuleNotFoundError:
        return []
    return [Path(p) for p in (spec.submodule_search_locations or [])] if spec else []
# Keys keep their paths under geonemo_services. The server split (phase 5) moved each file
# into the package named here, so images from before and after it compare by the same keys.
targets = {
    'gkb/catalog.py': ('geonemo.knowledge', 'gkb/catalog.py',
                       {'ensure_schema', 'ensure_embedding_index', '_ensure_browse_schema'}),
    'spatial_catalog/postgres.py': ('geonemo.knowledge', 'spatial_catalog/postgres.py',
                                    {'ensure_schema'}),
    'telemetry/store.py': ('geonemo.reference.application.monitoring', 'store.py',
                           {'ensure_schema'}),
    'telemetry/agent_monitoring.py': ('geonemo.reference.application.monitoring',
                                      'agent_monitoring.py', {'ensure_schema'}),
    'tools/vessel_detection/schema.py': ('geonemo.packs.maritime', 'vessel_detection/schema.py',
                                         {'apply_vessel_detection_schema'}),
    'events/store.py': ('geonemo.reference.orchestration.agent_service', 'events/store.py',
                        {'apply_event_schema'}),
}
legacy = folders('geonemo_services')
inventory = {}
for relative, (package, moved, names) in targets.items():
    candidates = [f / moved for f in folders(package)] + [f / relative for f in legacy]
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        raise ValueError('schema program missing')
    if path.is_symlink() or path.stat().st_size > 2 * 1024**2:
        raise ValueError('invalid schema program')
    module = ast.parse(path.read_text())
    selected = [node for node in ast.walk(module)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    # Include module constants used by the migration functions.
    selected += [node for node in module.body if isinstance(node, (ast.Assign, ast.AnnAssign))]
    if not selected:
        raise ValueError('schema program missing')
    encoded = '|'.join(ast.dump(node, include_attributes=False) for node in selected).encode()
    inventory[relative] = hashlib.sha256(encoded).hexdigest()
print(json.dumps(inventory, sort_keys=True))
"""

# The reviewed application transition can serve the installed GKB v2 schema.
# These are source fingerprints, not image tags: unrelated deployments may have
# the same programs. Only this reviewed direction is compatible. The v3 backfill
# stays outside the online rollout, preserving the old application's rollback.
GKB_V2_APPLICATION_TRANSITION = (
    "8ddf6b2493ed63ec8cc85065284b17b6e2bd6beac0bafc9a1e4c2ea373114fc7",
    "165c44c8a823421eef225d0c799f3175e3766350e2e2258ca154bd0a33fb7539",
)
# Shared retrieval retires chunk projection writes. Existing chunk/vector rows
# and extensions remain untouched; lexical/search/relationship tables retain
# their installed contract. Only this reviewed forward source transition is
# admitted, without running legacy DDL or an offline backfill during rollout.
GKB_SHARED_RETRIEVAL_TRANSITION = (
    "165c44c8a823421eef225d0c799f3175e3766350e2e2258ca154bd0a33fb7539",
    "2d1715909bfd63556407e9d805a87659ce5aa313f0fb1695d0bffd2615187d01",
)
# Spatial metadata no longer writes or reports legacy vector status. The installed
# column and its historical values remain untouched, including on rollback.
SPATIAL_SHARED_RETRIEVAL_TRANSITION = (
    "5382e5e4754352a46254d068ef4c1c517bd65f1df736b0b071db7e68b00949b9",
    "c18a666ea3447a2d30753c4ee457279fee7a790394767ed778c7a99e0cb1be39",
)
# Phase 5 (#88) moved the spatial catalog into knowledge/: ensure_schema now imports the
# catalog event helper by its absolute geonemo.core name. Its DDL is unchanged, so the moved
# program counts as the one the shared retrieval transition admits ("after" above), in
# either direction.
SPATIAL_SERVER_SPLIT = (
    "c18a666ea3447a2d30753c4ee457279fee7a790394767ed778c7a99e0cb1be39",
    "1053f8b96d09ab9ad217eed0ba3aac9fb1a2c2b82463d7234d43a43d4fb982b0",
)
SCHEMA_PATHS = {
    "gkb/catalog.py",
    "spatial_catalog/postgres.py",
    "telemetry/store.py",
    "telemetry/agent_monitoring.py",
    "tools/vessel_detection/schema.py",
    "events/store.py",
}
GKB_BASELINE_PROGRAM = """
# Read through the serving application's private runtime configuration. Never
# expose credentials, import a migrator or apply DDL during compatibility checks.
import json
from geonemo_services.config import get_settings
from geonemo_services.gkb.catalog import PostgresArtifactCatalog
catalog = PostgresArtifactCatalog(get_settings().resolve_gkb_database_url())
with catalog._connect(connect_timeout=3) as connection:
    connection.execute('SET TRANSACTION READ ONLY')
    connection.execute("SET LOCAL statement_timeout = '3s'")
    row = connection.execute(
        'SELECT COALESCE(max(version), 0) FROM gkb_schema_migrations'
    ).fetchone()
print(json.dumps({'version': int(row[0])}))
"""


def role_container(role, containers, receipt=None):
    name = (receipt or {}).get("names", {}).get(role, role)
    return next(c for c in containers if service_name(c) == name)


def verify_schema_programs(base, containers, docker, receipt=None):
    legacy = role_container("services-api", containers, receipt)
    candidate = base["services"]["services-api"]["image"]
    old = legacy["Image"]
    fingerprints = []
    for image in (old, candidate):
        value = docker.run(
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--entrypoint",
            "python",
            image,
            "-c",
            SCHEMA_PROGRAM,
        )
        fingerprints.append(json.loads(value))
    before, after = (
        {
            path: SPATIAL_SERVER_SPLIT[0]
            if (path, value) == ("spatial_catalog/postgres.py", SPATIAL_SERVER_SPLIT[1])
            else value
            for path, value in fingerprint.items()
        }
        for fingerprint in fingerprints
    )
    if before and before == after:
        return
    changed = {path for path in set(before) | set(after) if before.get(path) != after.get(path)}
    shared_transitions = {
        "gkb/catalog.py": GKB_SHARED_RETRIEVAL_TRANSITION,
        "spatial_catalog/postgres.py": SPATIAL_SHARED_RETRIEVAL_TRANSITION,
    }
    if (
        set(before) == set(after) == SCHEMA_PATHS
        and changed
        and changed <= shared_transitions.keys()
        and all((before[path], after[path]) == shared_transitions[path] for path in changed)
    ):
        baseline = json.loads(
            docker.run("exec", legacy["Id"], "python", "-c", GKB_BASELINE_PROGRAM)
        )
        if baseline in ({"version": 2}, {"version": 3}):
            return
        raise RolloutError("shared retrieval transition requires installed GKB schema 2 or 3")
    if (
        set(before) == set(after) == SCHEMA_PATHS
        and changed == {"gkb/catalog.py"}
        and (before["gkb/catalog.py"], after["gkb/catalog.py"]) == GKB_V2_APPLICATION_TRANSITION
    ):
        baseline = json.loads(
            docker.run("exec", legacy["Id"], "python", "-c", GKB_BASELINE_PROGRAM)
        )
        if baseline == {"version": 2}:
            return
        raise RolloutError(
            "reviewed GKB application transition requires installed schema version 2"
        )
    raise RolloutError("legacy migration programs changed; declare a compatible schema cutover")


def service_name(container):
    return container["Config"]["Labels"].get("com.docker.compose.service", "")


def environment(container):
    return dict(item.split("=", 1) for item in container["Config"]["Env"] if "=" in item)


MCP_SCOPE_PROGRAM = """
import json, os, sys, tempfile
from pathlib import Path
scope = json.loads(Path(os.environ['GEONEMO_MCP_SCOPE_FILE']).read_text())
scope['services_endpoint'] = os.environ['GEONEMO_SERVICES_API_ENDPOINT']
with tempfile.NamedTemporaryFile(mode='w', prefix='geonemo-live-scope-', suffix='.json',
                                 delete=False) as output:
    json.dump(scope, output)
    os.environ['GEONEMO_MCP_SCOPE_FILE'] = output.name
os.execvp(sys.argv[1], sys.argv[1:])
"""


def generation_config(base, sha):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RolloutError("rollout requires a full main commit")
    model = copy.deepcopy(base)
    model["name"] = PROJECT
    model["services"] = {}
    names = {}
    for role in generation_roles(base):
        name = f"live-{role}-{sha[:16]}"
        names[role] = name
        service = copy.deepcopy(base["services"][role])
        for key in ("build", "container_name", "depends_on", "profiles", "ports"):
            service.pop(key, None)
        service["restart"] = "unless-stopped"
        service["init"] = True
        service["logging"] = {
            "driver": "json-file",
            "options": {"max-size": "10m", "max-file": "3"},
        }
        service.setdefault("labels", {}).update({LABEL: sha, LABEL + ".role": role})
        if role == "agent-controller":
            service["labels"][LABEL + ".handoff"] = "1"
        env = service.setdefault("environment", {})
        if "GEONEMO_SERVICES_API_ENDPOINT" in env:
            env["GEONEMO_SERVICES_API_ENDPOINT"] = f"http://{ROUTER}:8000"
        if "GEONEMO_MCP_ENDPOINT" in env:
            env["GEONEMO_MCP_ENDPOINT"] = f"http://{ROUTER}:8200"
        if role == "services-mcp":
            env["GEONEMO_SERVICES_API_ENDPOINT"] = f"http://live-services-api-{sha[:16]}:8000"
            if env.get("GEONEMO_MCP_SCOPE_FILE"):
                service["entrypoint"] = ["python", "-c", MCP_SCOPE_PROGRAM]
        if role == "console":
            env["GEONEMO_SERVICES_API_URL"] = f"http://live-services-api-{sha[:16]}:8000"
        if API_SPLIT_ENV in env:
            env[API_SPLIT_ENV] = json.dumps(
                {
                    "agent-service": f"http://live-agent-service-api-{sha[:16]}:8000",
                    "monitoring": f"http://live-monitoring-api-{sha[:16]}:8000",
                },
                sort_keys=True,
            )
        # Preserve only this generation's service alias. Copies of explicit
        # network aliases would otherwise route traffic to mixed generations.
        networks = service.get("networks", {})
        if isinstance(networks, dict):
            for settings in networks.values():
                if settings:
                    settings.pop("aliases", None)
        model["services"][name] = service
    return model, names


def nginx_config(names):
    blocks = []
    for role, port in (("services-api", 8000), ("services-mcp", 8200), ("console", 3100)):
        target = names[role]
        if not re.fullmatch(r"[a-z0-9-]+", target):
            raise RolloutError("invalid internal route")
        blocks.append(f"""
    server {{
        listen {port};
        location / {{
            set $upstream http://{target}:{port};
            proxy_pass $upstream$request_uri;
            proxy_http_version 1.1;
            proxy_set_header Host $http_host;
            proxy_set_header Connection "";
            proxy_set_header X-Forwarded-Proto $http_x_forwarded_proto;
            proxy_set_header X-Forwarded-Host $http_x_forwarded_host;
            proxy_set_header X-Forwarded-For $http_x_forwarded_for;
            proxy_buffer_size 16k;
            proxy_buffers 8 16k;
            proxy_busy_buffers_size 32k;
            proxy_buffering off;
            proxy_request_buffering off;
            proxy_next_upstream off;
            proxy_read_timeout 3600s;
            proxy_send_timeout 3600s;
            client_max_body_size 100m;
        }}
    }}""")
    return (
        "pid /tmp/nginx.pid; error_log /dev/null crit;\n"
        "events { worker_connections 4096; }\nhttp {\n"
        "resolver 127.0.0.11 valid=5s ipv6=off; access_log off;\n"
        "client_body_temp_path /tmp/client-body; proxy_temp_path /tmp/proxy;\n"
        "fastcgi_temp_path /tmp/fastcgi; uwsgi_temp_path /tmp/uwsgi;\n"
        "scgi_temp_path /tmp/scgi; server_tokens off;\n" + "\n".join(blocks) + "\n}\n"
    )


WRITE_FILE = """
import json, os, sys, tempfile
from pathlib import Path
body = json.load(sys.stdin)
root = Path('/routes')
root.mkdir(exist_ok=True)
for name, text in body.items():
    if name not in {'nginx.conf', 'active.json'}:
        raise ValueError('invalid route file')
    fd, path = tempfile.mkstemp(dir=root)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    if name == 'nginx.conf':
        os.chmod(path, 0o644)
    os.replace(path, root / name)
fd = os.open(root, os.O_RDONLY)
os.fsync(fd)
os.close(fd)
"""
READ_FILE = """
from pathlib import Path
p = Path('/routes/active.json')
print(p.read_text() if p.exists() else '{}')
"""


def collection_layer_activation_changes(role, old, proposed, *, roles):
    """Admit only the approved one-way enablement of collection layers."""
    key = "GEONEMO_COLLECTION_LAYERS_ENABLED"
    if (
        role in roles
        and old.get(key) == "0"
        and proposed.get(key) == "1"
        and protected_rollout()
        and os.environ.get("GEONEMO_COLLECTION_LAYERS_ACTIVATION_APPROVED") == "1"
    ):
        return {key}
    return set()


S1_WORKER_KEY = "GEONEMO_VESSEL_S1_WORKER_IMAGE"


def api_split_cutover_approved():
    """The reviewed, protected cutover that first starts the separate API processes."""
    return protected_rollout() and os.environ.get("GEONEMO_API_SPLIT_CUTOVER_APPROVED") == "1"


def agent_service_split_cutover_approved():
    """The reviewed, protected cutover to the access records' own login (#95)."""
    return (
        protected_rollout()
        and os.environ.get("GEONEMO_AGENT_SERVICE_SPLIT_CUTOVER_APPROVED") == "1"
    )


def agent_service_split_changes(role, old, proposed):
    """Admit only the one-way move to the access records' own login (#95, P217).

    Each process gains the access records' URL, and the toolkit's and monitoring's API
    processes, which no longer load the agent service part, lose the agents database URL.
    Nothing else changes, and once moved, a process cannot move back without another
    infrastructure cutover.
    """
    if not agent_service_split_cutover_approved():
        return set()
    changes = set()
    if ACCESS_URL_ENV not in old and proposed.get(ACCESS_URL_ENV):
        changes.add(ACCESS_URL_ENV)
    if role in WITHOUT_AGENTS_LOGIN and AGENTS_URL_ENV in old and AGENTS_URL_ENV not in proposed:
        changes.add(AGENTS_URL_ENV)
    return changes


def provisioning_changes(role, old, proposed):
    """PostgreSQL's settings that only provisioning reads, which the rollout applies itself.

    The serving PostgreSQL container keeps the settings it was created with, and its image
    reads them only on a first installation. The rollout creates the access records' login
    from them (``provision_access_login``), so their first introduction needs no
    infrastructure cutover.
    """
    if role != "postgres":
        return set()
    return {
        key
        for key in (ACCESS_LOGIN_USER_ENV, ACCESS_LOGIN_PASSWORD_ENV)
        if key not in old and proposed.get(key)
    }


_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
_UNRESERVED = re.compile(r"^[A-Za-z0-9_.~-]+$")


def provision_access_login(base, docker):
    """Create the access records' login if it is missing (decision P217).

    Core's access migration then grants it the access records and nothing else. The
    password is sent on standard input, never as an argument. An existing login is left
    as it is, like every other database login; rotating a password stays a host-local
    administration step.
    """
    postgres = base["services"].get("postgres", {}).get("environment", {})
    login = postgres.get(ACCESS_LOGIN_USER_ENV) or "geonemo_access_runtime"
    password = postgres.get(ACCESS_LOGIN_PASSWORD_ENV)
    if not password:
        return False
    admin = postgres.get("POSTGRES_USER") or "geonemo_admin"
    if not _IDENTIFIER.fullmatch(login) or not _IDENTIFIER.fullmatch(admin):
        raise RolloutError("the access records login needs a plain PostgreSQL identifier")
    if not _UNRESERVED.fullmatch(password):
        raise RolloutError("the access records login password must be URI-unreserved")
    program = "\n".join(
        (
            f"\\set login_name '{login}'",
            f"\\set login_password '{password}'",
            "SELECT format('CREATE ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
            "NOREPLICATION PASSWORD %L', :'login_name', :'login_password')",
            "WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'login_name')",
            "\\gexec",
            "",
        )
    )
    docker.compose(
        base,
        "exec",
        "-T",
        "postgres",
        "psql",
        "--username",
        admin,
        "--dbname",
        "postgres",
        "--set",
        "ON_ERROR_STOP=1",
        "--quiet",
        input=program,
    )
    return True


def validate_api_split(base, roles):
    """services-api forwards only to sibling API processes that this generation runs."""
    api = base["services"]["services-api"]
    command = api.get("command") or []
    toolkit = "--role" in command and command[command.index("--role") + 1 :][:1] == ["toolkit"]
    present = [role for role in API_SPLIT_ROLES if role in roles]
    if toolkit != bool(api.get("environment", {}).get(API_SPLIT_ENV)) or (
        toolkit and present != list(API_SPLIT_ROLES)
    ):
        raise RolloutError(
            "the toolkit API role, its forwarding endpoints and both separate API "
            "processes are introduced together"
        )
    if not toolkit and present:
        raise RolloutError("separate API processes require services-api in the toolkit role")
    if not toolkit and any(
        API_SPLIT_ENV in base["services"][role].get("environment", {}) for role in roles
    ):
        raise RolloutError("API service endpoints require the separate API processes")


def validate_api_split_introduction(base, role):
    """Admit a first separate API process only as services-api's reviewed sibling."""
    if not api_split_cutover_approved():
        raise RolloutError(f"introducing {role} requires the reviewed API split cutover")
    validate_api_split_mirror(base, role)


def validate_api_split_mirror(base, role):
    """A separate API process runs services-api's image, settings, storage and limits."""
    service, api = base["services"][role], base["services"]["services-api"]
    expected = [
        "geonemo-services",
        "api",
        "--role",
        role.removesuffix("-api"),
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    environment = service.get("environment", {})
    api_environment = api.get("environment", {})

    own = API_SPLIT_OWN_ENV.get(role, set())

    def shared(values):
        return {k: v for k, v in values.items() if k not in API_SPLIT_UNSHARED_ENV | own}

    api_volumes = {(v.get("source"), v.get("target")) for v in api.get("volumes", [])}
    if (
        service.get("command") != expected
        or service.get("image") != api.get("image")
        # Every shared setting is services-api's, and no setting is the process's own.
        or shared(environment) != shared(api_environment)
        or set(environment) - set(api_environment) - own
        # Its own settings are the ones the part's other processes get.
        or any(
            key in environment
            and "agent-controller" in base["services"]
            and environment[key]
            != base["services"]["agent-controller"].get("environment", {}).get(key)
            for key in own
        )
        or not {(v.get("source"), v.get("target")) for v in service.get("volumes", [])}
        <= api_volumes
        or not set(service.get("networks", {})) <= set(api.get("networks", {}))
        or any(
            service.get(key) != api.get(key)
            for key in (
                "privileged",
                "network_mode",
                "pid",
                "ipc",
                "devices",
                "volumes_from",
                "cap_add",
                "group_add",
                "user",
                "entrypoint",
                "security_opt",
                "cap_drop",
                "read_only",
                # Resource limits, so a process cannot run with less or more than
                # services-api does.
                "mem_limit",
                "memswap_limit",
                "mem_reservation",
                "cpus",
                "cpu_shares",
                "cpu_quota",
                "cpu_period",
                "cpuset",
                "pids_limit",
                "ulimits",
                "shm_size",
                "oom_score_adj",
                "oom_kill_disable",
            )
        )
        or (service.get("deploy") or {}).get("resources")
        != (api.get("deploy") or {}).get("resources")
    ):
        raise RolloutError(f"{role} must mirror services-api's reviewed configuration")


def validate_serving_config(
    base,
    containers,
    receipt=None,
    *,
    clay_activation=False,
    clay_platform_recovery=False,
    gpu_activation=False,
):
    if base.get("name") != PROJECT:
        raise RolloutError("live rollout is restricted to the production Compose project")
    infrastructure = {"postgres", "phoenix", "nemo-platform"}
    roles = generation_roles(base)
    required_worker = (
        base["services"]["services-api"]
        .get("environment", {})
        .get("GEONEMO_RETRIEVAL_WORKER_REQUIRED")
        == "1"
    )
    if required_worker and "retrieval-worker" not in roles:
        raise RolloutError("configured retrieval requires its worker and private configuration")
    validate_api_split(base, roles)
    for role in (*sorted(infrastructure), *roles):
        desired = (receipt or {}).get("names", {}).get(role, role)
        legacy = [c for c in containers if service_name(c) == desired]
        existing = legacy or [
            c for c in containers if c["Config"]["Labels"].get(LABEL + ".role") == role
        ]
        if role in API_SPLIT_ROLES and not existing:
            validate_api_split_introduction(base, role)
            continue
        if role in API_SPLIT_ROLES:
            # Once introduced, a process needs no approval, but it still mirrors services-api,
            # so a later change cannot give it another role, image or configuration.
            validate_api_split_mirror(base, role)
        if role == "retrieval-worker" and not existing:
            from retrieval_production import CONFIG_PATH

            worker = base["services"][role]
            api = base["services"]["services-api"]
            if (
                not shared_cutover_approved()
                or worker.get("environment", {}).get("GEONEMO_RETRIEVAL_CONFIG_FILE") != CONFIG_PATH
                or worker.get("environment", {}) != api.get("environment", {})
                or worker.get("volumes", []) != api.get("volumes", [])
                or worker.get("image") != api.get("image")
                or worker.get("command") != ["geonemo-services", "retrieval", "worker"]
                or any(
                    worker.get(key) != api.get(key)
                    for key in (
                        "privileged",
                        "network_mode",
                        "pid",
                        "ipc",
                        "devices",
                        "volumes_from",
                        "cap_add",
                        "group_add",
                        "user",
                        "entrypoint",
                        "security_opt",
                        "cap_drop",
                        "read_only",
                    )
                )
                or not set(worker.get("networks", {})) <= set(api.get("networks", {}))
            ):
                raise RolloutError(
                    "initial retrieval worker requires reviewed shared configuration"
                )
            continue
        allow_platform_recovery = False
        if clay_platform_recovery and role == "nemo-platform" and len(existing) == 1:
            previous_reserved = json.loads(
                environment(existing[0]).get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]")
            )
            desired_reserved = json.loads(
                base["services"][role]
                .get("environment", {})
                .get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]")
            )
            allow_platform_recovery = (
                previous_reserved == desired_reserved
                and len(desired_reserved) == 1
                and re.fullmatch(
                    r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", desired_reserved[0]
                )
                is not None
            )
        if not existing or (
            role in infrastructure | {"services-api"}
            and (
                len(existing) != 1
                or (not existing[0]["State"]["Running"] and not allow_platform_recovery)
            )
        ):
            raise RolloutError(f"live rollout requires an existing serving {role}")
        current_container = existing[0]
        old = environment(current_container)
        proposed = base["services"][role].get("environment", {})
        if (
            role in {"services-api", "services-mcp"}
            and old.get("GEONEMO_CLAY_ENABLED") == "1"
            and proposed.get("GEONEMO_CLAY_ENABLED") != "1"
        ):
            raise RolloutError("enabled Clay cannot be removed by a routine rollout")
        clay_changes = set()
        if gpu_activation and role in {*roles, "nemo-platform"}:
            from production_gpu_controls import activation_changes

            try:
                clay_changes |= activation_changes(role, old, proposed)
            except ValueError as exc:
                raise RolloutError(str(exc)) from None
        if clay_activation and role == "nemo-platform":
            reservation = json.loads(proposed.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]"))
            if len(reservation) != 1 or not re.fullmatch(
                r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", reservation[0]
            ):
                raise RolloutError("Clay activation requires one reviewed physical GPU reservation")
            previous_reservation = json.loads(old.get("GEONEMO_NEMO_GPU_RESERVED_UUIDS", "[]"))
            if previous_reservation and previous_reservation != reservation:
                raise RolloutError("Clay activation cannot move an existing GPU reservation")
            clay_changes |= {"GEONEMO_NEMO_GPU_RESERVED_UUIDS"}
        if clay_activation and role in {"services-api", "services-mcp"}:
            if proposed.get("GEONEMO_CLAY_ENABLED") != "1" or not proposed.get(
                "GEONEMO_CLAY_GATEWAY_API_KEY"
            ):
                raise RolloutError("Clay activation requires enabled hosting and its private key")
            if old.get("GEONEMO_CLAY_ENABLED", "0") not in {"0", "1"}:
                raise RolloutError("invalid previous Clay configuration")
            if old.get("GEONEMO_CLAY_GATEWAY_API_KEY") and old.get(
                "GEONEMO_CLAY_GATEWAY_API_KEY"
            ) != proposed.get("GEONEMO_CLAY_GATEWAY_API_KEY"):
                raise RolloutError("Clay activation cannot rotate an existing gateway credential")
            clay_changes |= {"GEONEMO_CLAY_ENABLED", "GEONEMO_CLAY_GATEWAY_API_KEY"}
        registry_changes = (
            collection_layer_activation_changes(role, old, proposed, roles=roles)
            | agent_service_split_changes(role, old, proposed)
            | provisioning_changes(role, old, proposed)
        )
        retrieval_changes = (
            retrieval_activation_changes(role, old, proposed, roles=roles)
            | retrieval_observer_changes(role, old, proposed)
            | worker_requirement_changes(role, old, proposed, roles=roles)
        )
        comparison = environment_comparison(old, proposed)
        changed = [
            key
            for key, value in comparison.items()
            if key not in VARIABLE_ENV | clay_changes | registry_changes | retrieval_changes
            and str(value or "") != old.get(key, "")
            and not (role in roles and key not in old and value == INITIAL_APPLICATION_ENV.get(key))
        ]
        if changed:
            raise RolloutError(
                f"{role} configuration changed ({', '.join(sorted(changed))}); "
                "use a separate infrastructure cutover"
            )
        mounts = {
            m["Destination"]: m
            for m in current_container.get("Mounts", [])
            if m.get("Type", "bind") in {"bind", "volume"}
        }
        proposed_mounts = base["services"][role].get("volumes", [])
        introduced = {
            mount["target"]
            for mount in proposed_mounts
            if role in roles
            and mount["target"] not in mounts
            and initial_storage(role, mount, base.get("volumes", {}))
        }
        if set(mounts) != {m["target"] for m in proposed_mounts} - introduced:
            raise RolloutError(f"{role} storage changed; use a separate infrastructure cutover")
        for mount in proposed_mounts:
            if mount["target"] in introduced:
                continue
            current = mounts.get(mount["target"])
            if mount["type"] == "bind":
                unchanged = current and current.get("Source") == mount["source"]
            else:
                volume = base.get("volumes", {}).get(mount["source"], {})
                unchanged = current and current.get("Name") == volume.get("name")
            if not unchanged or current.get("RW") != (not mount.get("read_only", False)):
                raise RolloutError(f"{role} storage changed; use a separate infrastructure cutover")
    if not base["services"]["services-api"]["environment"].get("GEONEMO_GKB_WRITER_SET_ID"):
        raise RolloutError("live generations require an explicit shared GKB writer set")
    writer_set = base["services"]["services-api"]["environment"]["GEONEMO_GKB_WRITER_SET_ID"]
    for role in ("gkb-worker", "gkb-maintenance"):
        if (
            role in roles
            and base["services"][role].get("environment", {}).get("GEONEMO_GKB_WRITER_SET_ID")
            != writer_set
        ):
            raise RolloutError("background GKB owners must share the canonical writer set")


def persist_ingress_template(base, image, docker):
    ingress = base["services"]["web-ingress"]
    mount = next(
        v
        for v in ingress.get("volumes", [])
        if v["target"] == "/run/nginx.conf.template" and v["type"] == "bind"
    )
    source = Path(mount["source"])
    template = (Path(__file__).with_name("nginx.production.conf.template")).read_text()
    for name, port in (("services-api", 8000), ("services-mcp", 8200), ("console", 3100)):
        template = template.replace(f"http://{name}:{port}", f"http://{ROUTER}:{port}")
    program = """
import os, pathlib, sys, tempfile
root = pathlib.Path('/ingress')
content = sys.stdin.buffer.read(65537)
if not content or len(content) > 65536:
    raise SystemExit(1)
fd, name = tempfile.mkstemp(dir=root)
with os.fdopen(fd, 'wb') as stream:
    stream.write(content)
    stream.flush()
    os.fsync(stream.fileno())
os.replace(name, root / 'nginx.production.conf.template')
fd = os.open(root, os.O_RDONLY)
os.fsync(fd)
os.close(fd)
"""
    docker.run(
        "run",
        "--rm",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--user",
        ingress["user"],
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--entrypoint",
        "python",
        "--mount",
        f"type=bind,src={source.parent},dst=/ingress",
        image,
        "-c",
        program,
        input=template,
    )


def wait_ready(docker, identifier, url, *, attempts=90, sleep=time.sleep):
    program = f"import urllib.request; urllib.request.urlopen({url!r}, timeout=3).read()"
    for _ in range(attempts):
        try:
            docker.run("exec", identifier, "python", "-c", program)
            return
        except RolloutError:
            sleep(2)
    raise RolloutError("candidate did not become ready; serving release retained")


def candidate_observers_running(docker, candidates, names):
    """Check fresh observer processes instead of trusting a prior generation's heartbeat."""
    running = True
    for role in (
        "health-monitor",
        "agent-monitor",
        *(role for role in BACKGROUND if role in names),
    ):
        current = docker.inspect(candidates[names[role]]["Id"])
        if current.get("RestartCount") != 0 or current["State"].get("Restarting"):
            raise RolloutError(f"candidate {role} restarted; serving release retained")
        running = running and current["State"]["Running"]
    return running


def stop_background(docker, identifiers, *, sleep=time.sleep):
    """Wait for cooperative exit; never kill a writer still holding work."""
    for identifier in identifiers:
        if docker.inspect(identifier)["State"]["Running"]:
            docker.run("update", "--restart=no", identifier)
            docker.run("kill", "--signal", "INT", identifier)
    for _ in range(90):
        if all(not docker.inspect(identifier)["State"]["Running"] for identifier in identifiers):
            return
        sleep(2)
    raise RolloutError("background owners did not exit; replacement loops were not started")


def restore_background(receipt, docker, *, sleep=time.sleep):
    owners = receipt.get("background_owners", [])
    if "background_owners" not in receipt:
        return
    rows = {service_name(c): c for c in docker.containers()}
    candidates = [
        rows[name]["Id"]
        for role, name in receipt["names"].items()
        if role in BACKGROUND and name in rows
    ]
    stop_background(docker, candidates, sleep=sleep)
    for owner in owners:
        docker.run("update", "--restart=" + owner["restart"], owner["id"])
        if not docker.inspect(owner["id"])["State"]["Running"]:
            docker.run("start", owner["id"])


BACKGROUND_HEARTBEAT_PROBE = """
import json, sys, urllib.parse, urllib.request
payload = json.load(sys.stdin)
for process in payload['processes']:
    query = urllib.parse.urlencode({'service_id': process['service'],
        'event_type': 'service-heartbeat', 'from': payload['since'], 'limit': 100})
    request = urllib.request.Request('http://127.0.0.1:8000/v1/telemetry/events?' + query,
        headers={'Authorization': 'Bearer ' + payload['token']})
    body = json.load(urllib.request.urlopen(request, timeout=10))
    if not any(event.get('outcome') == 'ready' and
        event.get('attributes', {}).get('process_instance') == process['instance']
        for event in body.get('items', [])):
        raise SystemExit(1)
"""


def switch_ingress(docker, identifier):
    # Only writable /tmp is changed. The TLS template/key mounts stay untouched.
    # A master reload lets old nginx workers finish their existing connections.
    script = (
        "sed 's@http://services-api:8000@http://services-live:8000@g;"
        "s@http://services-mcp:8200@http://services-live:8200@g;"
        "s@http://console:3100@http://services-live:3100@g' "
        "/tmp/nginx.conf > /tmp/nginx.live.conf && "
        "nginx -t -c /tmp/nginx.live.conf && "
        "cp /tmp/nginx.conf /tmp/nginx.previous.conf && "
        "cp /tmp/nginx.live.conf /tmp/nginx.conf && "
        "(nginx -c /tmp/nginx.conf -s reload || "
        "(cp /tmp/nginx.previous.conf /tmp/nginx.conf; exit 1))"
    )
    docker.run("exec", identifier, "sh", "-c", script)


def rollout(base, sha, docker, **kwargs):
    transaction = {}
    try:
        return _rollout(base, sha, docker, transaction=transaction, **kwargs)
    except Exception:
        if transaction.get("journal"):
            journal = transaction["journal"]
            if journal["phase"] == "preparing":
                restore_background(journal, docker, sleep=kwargs.get("sleep", time.sleep))
                restored = restored_receipt(journal, docker)
                docker.volume(
                    transaction["image"],
                    WRITE_FILE,
                    input=json.dumps({"active.json": json.dumps(restored)}),
                )
            else:
                rollback(journal, transaction["image"], docker)
        raise


def _rollout(
    base,
    sha,
    docker,
    *,
    transaction,
    sleep=time.sleep,
    check_tokens=None,
    execution_config=None,
    clay_activation=False,
    gpu_activation=False,
):
    containers = docker.containers()
    image = base["services"]["services-api"]["image"]
    # Reading an existing owner volume is safe before mutation. A missing volume
    # is the bootstrap baseline; never create it through an implicit bind.
    try:
        metadata = json.loads(docker.run("volume", "inspect", ROUTES_VOLUME))[0]
    except RolloutError:
        previous = {}
    else:
        if (metadata.get("Labels") or {}).get("com.docker.compose.project") != PROJECT:
            raise RolloutError("live routes volume belongs to another owner")
        previous = json.loads(docker.volume(image, READ_FILE))
    validate_serving_config(
        base, containers, previous, clay_activation=clay_activation, gpu_activation=gpu_activation
    )
    verify_schema_programs(base, containers, docker, previous)
    generations = {c["Config"]["Labels"].get(LABEL) for c in containers} - {None, sha}
    if len(generations) >= 16:
        raise RolloutError("too many retained generations; inspect retirement before deployment")
    image = base["services"]["services-api"]["image"]
    docker.run(
        "volume", "create", "--label", f"com.docker.compose.project={PROJECT}", ROUTES_VOLUME
    )
    volume = json.loads(docker.run("volume", "inspect", ROUTES_VOLUME))[0]
    if (volume.get("Labels") or {}).get("com.docker.compose.project") != PROJECT:
        raise RolloutError("live routes volume belongs to another owner")
    previous = json.loads(docker.volume(image, READ_FILE))
    model, names = generation_config(base, sha)
    for container in containers:
        if service_name(container) in names.values():
            if container["Config"]["Labels"].get(LABEL) != sha:
                raise RolloutError("candidate name is already owned by another release")
    # The running Platform's private admission policy owns detector images.
    # A Services release changes API code without changing that policy or the
    # worker image used by existing/warm Jobs. Worker promotion is separate.
    platform = next(c for c in containers if service_name(c) == "nemo-platform")
    for service in model["services"].values():
        env = service.get("environment", {})
        for key in ("GEONEMO_VESSEL_S2_WORKER_IMAGE",):
            if key in env:
                env[key] = environment(platform).get(key, "")
        # The S1 worker likewise follows the Platform admission policy; only the
        # reviewed controller cutover changes it.
        if env.get(S1_WORKER_KEY) and environment(platform).get(S1_WORKER_KEY):
            env[S1_WORKER_KEY] = environment(platform)[S1_WORKER_KEY]
    if execution_config is not None:
        execution_config.write_text(json.dumps(model))
        execution_config.chmod(0o600)
    router = next((c for c in containers if service_name(c) == ROUTER), None)
    ingress = next((c for c in containers if service_name(c) == "web-ingress"), None)
    if ingress is None or not ingress["State"]["Running"]:
        raise RolloutError("live rollout requires the existing TLS ingress")
    # The access records' login exists before the migration grants it (#95, P217).
    provision_access_login(base, docker)
    # Verify compatibility before launching or touching serving containers.
    docker.compose(
        base,
        "--profile",
        "administration",
        "run",
        "--rm",
        "--no-deps",
        "database-admin",
        "geonemo-services",
        "database",
        "migrate",
        "--online",
    )
    api_environment = base["services"]["services-api"].get("environment", {})
    if api_environment.get("GEONEMO_COLLECTION_LAYERS_ENABLED") == "1":
        # Idempotent registry DDL with the catalog migration role, before any new
        # generation is created. Runtime composition performs no DDL.
        output = docker.compose(
            base,
            "--profile",
            "administration",
            "run",
            "--rm",
            "--no-deps",
            "database-admin",
            "geonemo-services",
            "database",
            "migrate-layers",
        )
        # The CLI emits one indented JSON document, like issue-deployment-check.
        try:
            applied = json.loads(output).get("applied")
        except (TypeError, ValueError, AttributeError):
            applied = None
        if applied != ["collection-layers"]:
            raise RolloutError("collection layer migration did not complete")
    if router is None:
        docker.volume(
            image,
            WRITE_FILE,
            input=json.dumps(
                {
                    "nginx.conf": nginx_config(
                        {role: role for role in ("services-api", "services-mcp", "console")}
                    )
                }
            ),
        )
        router_model = copy.deepcopy(base)
        router_model["services"] = {
            ROUTER: {
                "image": base["services"]["web-ingress"]["image"],
                "user": base["services"]["web-ingress"]["user"],
                "entrypoint": ["nginx", "-c", "/routes/nginx.conf", "-g", "daemon off;"],
                "restart": "unless-stopped",
                "logging": {"driver": "json-file", "options": {"max-size": "10m", "max-file": "3"}},
                "read_only": True,
                "cap_drop": ["ALL"],
                "security_opt": ["no-new-privileges:true"],
                "tmpfs": ["/tmp:rw,noexec,nosuid,size=32m"],
                "volumes": [
                    {
                        "type": "volume",
                        "source": "live_routes",
                        "target": "/routes",
                        "read_only": True,
                    }
                ],
                "ports": [
                    f"127.0.0.1:{host}:{port}"
                    for host, port in ((18000, 8000), (18200, 8200), (13000, 3100))
                ],
                "networks": {"backend": None, "agent_runtime": None},
            }
        }
        router_model.setdefault("volumes", {})["live_routes"] = {"name": ROUTES_VOLUME}
        docker.compose(router_model, "up", "-d", "--no-deps", ROUTER)
        router = next(c for c in docker.containers() if service_name(c) == ROUTER)
    if not router["State"]["Running"]:
        raise RolloutError("stable Services router is unavailable")
    tokens = json.loads(
        docker.compose(
            base,
            "--profile",
            "administration",
            "run",
            "--rm",
            "--no-deps",
            "database-admin",
            "geonemo-services",
            "access",
            "issue-deployment-check",
            "--publication",
        )
    )
    if check_tokens is not None:
        check_tokens.write_text(json.dumps(tokens))
        check_tokens.chmod(0o600)
    if previous.get("status") == "serving" and previous.get("main_sha") == sha:
        running = {service_name(c) for c in docker.containers() if c["State"]["Running"]}
        if not {names[r] for r in ("services-api", "services-mcp", "console")} <= running:
            raise RolloutError("serving generation is incomplete; inspect before retrying")
        # Acceptance may be retried after the former generation has retired.
        # Its rollback target is the currently serving generation, not that
        # retired predecessor. Do not restart or reload an active generation.
        return {**previous, "previous_names": names, "previous_main_sha": sha, "retry": True}
    old_routes = previous.get("names", {role: role for role in ROLES})
    old_routes = dict(old_routes)
    background = [role for role in BACKGROUND if role in names]
    for role in background:
        if role not in old_routes and any(service_name(c) == role for c in containers):
            old_routes[role] = role
    transaction["image"] = image
    transaction["journal"] = {
        "status": "preparing",
        "phase": "preparing",
        "main_sha": sha,
        "names": names,
        "previous_names": old_routes,
        "previous_main_sha": previous.get("main_sha"),
        "legacy_cutover_at": previous.get("legacy_cutover_at"),
    }
    docker.volume(
        image, WRITE_FILE, input=json.dumps({"active.json": json.dumps(transaction["journal"])})
    )
    staged = [
        name
        for role, name in names.items()
        if role != "agent-controller" and role not in BACKGROUND
    ]
    if background:
        # Prepare exact candidate containers before the old writer set exits.
        # generation_config removes dependency edges. Compose create has no
        # --no-deps option; only these exact candidate owners are prepared.
        docker.compose(model, "create", "--no-build", *(names[r] for r in background))
    docker.compose(model, "up", "-d", "--no-deps", *staged)
    current = {service_name(c): c for c in docker.containers()}
    wait_ready(
        docker,
        current[names["services-api"]]["Id"],
        "http://127.0.0.1:8000/v1/health/live",
        sleep=sleep,
    )
    for role in API_SPLIT_ROLES:
        if role in names:
            wait_ready(
                docker,
                current[names[role]]["Id"],
                "http://127.0.0.1:8000/v1/health/live",
                sleep=sleep,
            )
    wait_ready(
        docker, current[names["services-mcp"]]["Id"], "http://127.0.0.1:8200/readyz", sleep=sleep
    )
    # Console has Node/wget rather than Python.
    for attempt in range(90):
        try:
            docker.run(
                "exec",
                current[names["console"]]["Id"],
                "wget",
                "-q",
                "-O",
                "/dev/null",
                "http://127.0.0.1:3100/api/config",
            )
            break
        except RolloutError:
            if attempt == 89:
                raise RolloutError(
                    "candidate Console unavailable; serving release retained"
                ) from None
            sleep(2)
    if background:
        owners = []
        for row in containers:
            role = row["Config"]["Labels"].get(LABEL + ".role", service_name(row))
            if role in background and row["State"]["Running"]:
                policy = row.get("HostConfig", {}).get("RestartPolicy", {})
                restart = policy.get("Name") or "no"
                if restart == "on-failure" and policy.get("MaximumRetryCount"):
                    restart += ":" + str(policy["MaximumRetryCount"])
                owners.append({"id": row["Id"], "role": role, "restart": restart})
        transaction["journal"]["background_owners"] = owners
        docker.volume(
            image, WRITE_FILE, input=json.dumps({"active.json": json.dumps(transaction["journal"])})
        )
        stop_background(docker, [row["id"] for row in owners], sleep=sleep)
        from datetime import UTC, datetime

        since = datetime.now(UTC).isoformat()
        docker.compose(model, "up", "-d", "--no-deps", *(names[r] for r in background))
        current = {service_name(c): c for c in docker.containers()}
        processes = [
            {
                "service": HEARTBEAT_SERVICES.get(role, role),
                "instance": current[names[role]]["Config"].get("Hostname")
                or current[names[role]]["Id"][:12],
            }
            for role in background
        ]
        for _ in range(90):
            if candidate_observers_running(docker, current, names):
                try:
                    docker.run(
                        "exec",
                        "-i",
                        current[names["services-api"]]["Id"],
                        "python",
                        "-c",
                        BACKGROUND_HEARTBEAT_PROBE,
                        input=json.dumps(
                            {
                                "token": tokens["api"]["token"],
                                "since": since,
                                "processes": processes,
                            }
                        ),
                    )
                    break
                except RolloutError:
                    pass
            sleep(2)
        else:
            raise RolloutError("candidate background heartbeat missing; serving release retained")
    # Probe authenticated readiness through the candidate directly, before
    # public routing changes. Pass the short-lived token only over stdin.
    probe = """
import json, sys, urllib.request
payload = json.load(sys.stdin)
request = urllib.request.Request('http://127.0.0.1:8000/v1/health/ready',
    headers={'Authorization': 'Bearer ' + payload['token']})
body = json.load(urllib.request.urlopen(request, timeout=10))
if body.get('ready') is not True:
    raise SystemExit(1)
"""
    ready = False
    for _ in range(90):
        if not candidate_observers_running(docker, current, names):
            sleep(2)
            continue
        try:
            docker.run(
                "exec",
                "-i",
                current[names["services-api"]]["Id"],
                "python",
                "-c",
                probe,
                input=json.dumps({"token": tokens["api"]["token"]}),
            )
            ready = True
            break
        except RolloutError:
            sleep(2)
    if not ready:
        raise RolloutError("candidate readiness failed; serving release retained")
    # Start only a standby before committing routing. The old coordinator owns
    # runtime preparation and recovery until its cooperative handoff.
    docker.compose(model, "up", "-d", "--no-deps", names["agent-controller"])
    transaction["journal"]["phase"] = "switch_pending"
    docker.volume(
        image, WRITE_FILE, input=json.dumps({"active.json": json.dumps(transaction["journal"])})
    )
    docker.volume(image, WRITE_FILE, input=json.dumps({"nginx.conf": nginx_config(names)}))
    try:
        docker.run("exec", router["Id"], "nginx", "-t", "-c", "/routes/nginx.conf")
        docker.run("exec", router["Id"], "nginx", "-c", "/routes/nginx.conf", "-s", "reload")
        switch_ingress(docker, ingress["Id"])
        persist_ingress_template(base, image, docker)
    except RolloutError:
        docker.volume(image, WRITE_FILE, input=json.dumps({"nginx.conf": nginx_config(old_routes)}))
        docker.run("exec", router["Id"], "nginx", "-c", "/routes/nginx.conf", "-s", "reload")
        raise
    # Modern coordinators hand off while their execution owners retain streams.
    # An unmodified legacy coordinator is retained: do not send it an unsupported
    # signal or let a replacement mark its unowned running turns interrupted.
    retained_legacy = []
    pending_handoffs = []

    def drain(identifier):
        try:
            # The canonical controller inherited unless-stopped before live
            # generations existed. Prevent it from restarting and competing for
            # coordinator ownership after its last execution worker finishes.
            docker.run("update", "--restart=no", identifier)
            docker.run("kill", "--signal", "USR1", identifier)
        except RolloutError:
            # A draining process can finish between inventory and signaling.
            # Keep serving; a standby still cannot recover a live owner.
            pending_handoffs.append(identifier)

    for container in containers:
        labels = container["Config"]["Labels"]
        if (
            labels.get(LABEL + ".role") == "agent-controller"
            and labels.get(LABEL) != sha
            and container["State"]["Running"]
        ):
            if labels.get(LABEL + ".handoff") == "1":
                drain(container["Id"])
            else:
                retained_legacy.append(container["Id"])
        elif service_name(container) == "agent-controller" and container["State"]["Running"]:
            if labels.get(LABEL + ".handoff") == "1":
                drain(container["Id"])
            else:
                retained_legacy.append(container["Id"])
    receipt = {
        "status": "serving",
        "phase": "awaiting_acceptance",
        "legacy_cutover_at": previous.get("legacy_cutover_at"),
        "main_sha": sha,
        "names": names,
        "retained_legacy_controllers": retained_legacy,
        "pending_handoffs": pending_handoffs,
        "retirement": "pending",
        "stateful_replacements": 0,
        "previous_names": old_routes,
        "previous_main_sha": previous.get("main_sha"),
        "background_owners": transaction["journal"].get("background_owners", []),
    }
    transaction["journal"] = receipt
    docker.volume(image, WRITE_FILE, input=json.dumps({"active.json": json.dumps(receipt)}))
    return receipt


def rollback(receipt, image, docker):
    restore_background(receipt, docker)
    names = receipt["previous_names"]
    router = next(c for c in docker.containers() if service_name(c) == ROUTER)
    docker.volume(image, WRITE_FILE, input=json.dumps({"nginx.conf": nginx_config(names)}))
    docker.run("exec", router["Id"], "nginx", "-t", "-c", "/routes/nginx.conf")
    docker.run("exec", router["Id"], "nginx", "-c", "/routes/nginx.conf", "-s", "reload")
    restored = restored_receipt(receipt, docker)
    docker.volume(image, WRITE_FILE, input=json.dumps({"active.json": json.dumps(restored)}))
    return restored


def restored_receipt(receipt, docker):
    containers = {service_name(c): c for c in docker.containers()}
    names = dict(receipt["previous_names"])
    controller = receipt["names"].get("agent-controller")
    if controller in containers and containers[controller]["State"]["Running"]:
        names["agent-controller"] = controller
    return {
        **receipt,
        "names": names,
        "main_sha": receipt.get("previous_main_sha"),
        "previous_names": names,
        "previous_main_sha": receipt.get("previous_main_sha"),
        "status": "restored",
        "phase": "accepted",
    }


def retire(receipt, docker):
    """Retire old generations only after proxies drain; never force a process exit."""
    containers = docker.containers()
    for container in containers:
        if service_name(container) in {ROUTER, "web-ingress"}:
            processes = docker.processes(container["Id"])
            if "worker process is shutting down" in processes:
                return {**receipt, "retirement": "pending_connections"}
    kept = set(receipt["names"].values())
    kept.update(
        receipt.get("previous_names", {}).get(r, "")
        # A kept services-api forwards to its own generation's API processes.
        for r in ("services-api", *API_SPLIT_ROLES, "services-mcp", "console", *BACKGROUND)
    )
    pending = []
    retired = []
    for container in containers:
        labels = container["Config"]["Labels"]
        legacy_endpoint = service_name(container) in {"services-api", "services-mcp", "console"}
        legacy_controller = service_name(container) == "agent-controller"
        legacy_monitor = service_name(container) in {"agent-monitor", "health-monitor"}
        legacy_worker = service_name(container) == "retrieval-worker"
        bootstrap_helper = labels.get("com.geonemo.rollout.administration") == "bootstrap"
        if service_name(container) in kept:
            continue
        if legacy_worker and not labels.get(LABEL):
            # A manually started former worker may drain after acceptance, but
            # its existing container and every state volume remain retained.
            if container["State"]["Running"]:
                pending.append(container["Id"])
                docker.run("update", "--restart=no", container["Id"])
                docker.run("kill", "--signal", "TERM", container["Id"])
            continue
        if not labels.get(LABEL):
            if legacy_monitor or (legacy_endpoint and receipt.get("legacy_bindings") == 0):
                pass
            elif (legacy_controller or bootstrap_helper) and not container["State"]["Running"]:
                pass
            else:
                continue
        if container["State"]["Running"]:
            pending.append(container["Id"])
            if labels.get(LABEL + ".role") == "agent-controller":
                if labels.get(LABEL + ".handoff") == "1":
                    docker.run("update", "--restart=no", container["Id"])
                    docker.run("kill", "--signal", "USR1", container["Id"])
            else:
                docker.run("update", "--restart=no", container["Id"])
                docker.run("kill", "--signal", "INT" if legacy_monitor else "TERM", container["Id"])
        else:
            docker.run("rm", container["Id"])
            retired.append(container["Id"])
    return {
        **receipt,
        "retirement": "pending_processes" if pending else "complete",
        "pending_retirement": pending,
        "retired": retired,
    }


def install_reconciler(base, docker):
    from image_retention import repository
    from post_deploy_images import history_path_for_registry

    for name, key, value in (
        (ROUTES_VOLUME, "com.docker.compose.project", PROJECT),
        ("geonemo-services-image-history", "geonemo.owner", PROJECT),
    ):
        docker.run("volume", "create", "--label", f"{key}={value}", name)
        detail = json.loads(docker.run("volume", "inspect", name))[0]
        if (detail.get("Labels") or {}).get(key) != value:
            raise RolloutError("administration volume belongs to another owner")
    storage = docker.run("info", "--format", "{{.DockerRootDir}}")
    if not Path(storage).is_absolute() or storage == "/" or any(c in storage for c in ",\n\r"):
        raise RolloutError("invalid Docker storage root")
    model = copy.deepcopy(base)
    model["services"] = {
        "services-live-reconciler": {
            "image": base["services"]["services-api"]["image"],
            "entrypoint": ["python", "/app/scripts/rollout_reconciler.py"],
            "environment": {
                "GEONEMO_IMAGE_HISTORY_FILE": str(
                    history_path_for_registry(
                        repository(base["services"]["services-api"]["image"]).rsplit("/", 1)[0]
                    )
                ),
                # The reconciler checks the daemon it administers against this name.
                PRODUCTION_HOST_ENV: production_host(),
            },
            "user": "0:0",
            "uts": "host",
            "network_mode": "none",
            "restart": "unless-stopped",
            "read_only": True,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "labels": {"com.geonemo.rollout.administration": "retirement"},
            "logging": {"driver": "json-file", "options": {"max-size": "10m", "max-file": "3"}},
            "volumes": [
                {
                    "type": "bind",
                    "source": "/var/run/docker.sock",
                    "target": "/var/run/docker.sock",
                    "read_only": True,
                },
                {"type": "bind", "source": storage, "target": "/docker-storage", "read_only": True},
                {"type": "volume", "source": "live_routes", "target": "/routes"},
                {"type": "volume", "source": "image_history", "target": "/history"},
            ],
        }
    }
    model.setdefault("volumes", {}).update(
        {
            "live_routes": {"name": ROUTES_VOLUME},
            "image_history": {"name": "geonemo-services-image-history"},
        }
    )
    docker.compose(model, "up", "-d", "--no-deps", "services-live-reconciler")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execution-config", type=Path)
    parser.add_argument("--check-tokens", type=Path)
    parser.add_argument("--clay-activation", action="store_true")
    parser.add_argument("--gpu-activation", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--retire", action="store_true")
    parser.add_argument("--accept", action="store_true")
    parser.add_argument("--install-reconciler", action="store_true")
    args = parser.parse_args()
    if not (
        os.environ.get("CI_COMMIT_BRANCH") == os.environ.get("CI_DEFAULT_BRANCH") == "main"
        and os.environ.get("CI_COMMIT_REF_PROTECTED") == "true"
    ):
        raise RolloutError("live deployment requires protected main CI")
    docker = Docker()
    if docker.run("info", "--format", "{{.Name}}") != production_host():
        raise RolloutError("live deployment is restricted to the production host")
    base = json.loads(args.config.read_text())
    if os.environ.get("GEONEMO_DEPLOYMENT_LOCKED") != "1":
        raise RolloutError("live administration requires the deployment supervisor lease")
    if args.install_reconciler:
        install_reconciler(base, docker)
        receipt = {"status": "reconciler_installed"}
    elif args.accept:
        receipt = json.loads(docker.volume(base["services"]["services-api"]["image"], READ_FILE))
        if receipt.get("main_sha") != args.sha or receipt.get("status") != "serving":
            raise RolloutError("acceptance receipt belongs to another serving generation")
        receipt["phase"] = "accepted"
        docker.volume(
            base["services"]["services-api"]["image"],
            WRITE_FILE,
            input=json.dumps({"active.json": json.dumps(receipt)}),
        )
    elif args.retire:
        receipt = retire(json.loads(args.output.read_text()), docker)
    elif args.rollback:
        receipt = rollback(
            json.loads(args.output.read_text()), base["services"]["services-api"]["image"], docker
        )
    else:
        receipt = rollout(
            base,
            args.sha,
            docker,
            check_tokens=args.check_tokens,
            execution_config=args.execution_config,
            clay_activation=args.clay_activation,
            gpu_activation=args.gpu_activation,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
