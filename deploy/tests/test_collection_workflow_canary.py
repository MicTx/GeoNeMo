# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The acceptance environment must refuse production state and endpoint bindings."""

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "deploy/development/verify-collection-workflow-development.py"
)
SPEC = importlib.util.spec_from_file_location("canary_isolation", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def isolated_config():
    return {
        "name": "geonemo-87-canary",
        "volumes": {"gkb_data": {"name": "geonemo-87-canary-gkb"}},
        "networks": {"backend": {"name": "geonemo-87-canary-backend"}},
        "services": {
            "services-api": {
                "environment": {
                    "GEONEMO_SERVER_IDENTITY": "geonemo-87-canary",
                    **{
                        f"GEONEMO_{domain}_DATABASE_URL": "postgresql://user:private@postgres/db"
                        for domain in ("GKB", "CATALOG", "AGENTS", "TELEMETRY", "TOOLS")
                    },
                    "GEONEMO_SERVICES_API_ENDPOINT": "http://services-api:8000",
                    "GEONEMO_GKB_ROOT": "/var/lib/geonemo/gkb",
                },
                "volumes": [
                    {"type": "volume", "source": "gkb_data", "target": "/var/lib/geonemo/gkb"},
                    {
                        "type": "bind",
                        "source": "/storage",
                        "target": "/storage",
                        "read_only": True,
                    },
                ],
                "ports": [{"host_ip": "127.0.0.1", "published": "18700", "target": 8000}],
            }
        },
    }


def test_isolated_canary_configuration():
    MODULE.verify(isolated_config())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("GEONEMO_GKB_DATABASE_URL", "postgresql://user:private@production/db"),
        ("GEONEMO_CATALOG_DATABASE_URL", "postgresql://user:private@127.0.0.1/db"),
        ("GEONEMO_GKB_MIGRATION_DATABASE_URL", "postgresql://user:private@production/db"),
        ("GEONEMO_AGENT_PLATFORM_ENDPOINT", "http://production:8000"),
        ("GEONEMO_SERVICES_API_ENDPOINT", "http://production:8000"),
        ("GEONEMO_GKB_ROOT", "/storage/production/gkb"),
    ],
)
def test_external_bindings_fail_without_disclosing_values(key, value):
    config = isolated_config()
    config["services"]["services-api"]["environment"][key] = value
    with pytest.raises(ValueError) as error:
        MODULE.verify(config)
    assert value not in str(error.value)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("escape", ["bind_root", "external_volume", "shared_name", "write_source"])
def test_state_and_source_isolation(escape):
    config = deepcopy(isolated_config())
    if escape == "bind_root":
        config["services"]["services-api"]["volumes"][0].update(
            type="bind", source="/storage/production/gkb"
        )
    elif escape == "external_volume":
        config["volumes"]["gkb_data"]["external"] = True
    elif escape == "shared_name":
        config["volumes"]["gkb_data"]["name"] = "production-gkb"
    else:
        config["services"]["services-api"]["volumes"][1]["read_only"] = False
    with pytest.raises(ValueError):
        MODULE.verify(config)
