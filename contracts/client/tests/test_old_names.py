# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The old import name keeps working for one release (decision P3)."""

import importlib

import geonemo.client as client


def test_old_class_names_import_from_the_package_and_its_submodules():
    from geonemo_services_client import FakeGeoNemoServicesClient as root_fake
    from geonemo_services_client import GeoNemoServicesClient as root_client
    from geonemo_services_client.client import GeoNemoServicesClient
    from geonemo_services_client.fakes import FakeGeoNemoServicesClient

    # The old names are the compatibility classes, which rebuild every area (P36).
    assert GeoNemoServicesClient is root_client
    assert issubclass(root_client, client.GeoNeMoClient) and root_client is not client.GeoNeMoClient
    assert FakeGeoNemoServicesClient is root_fake
    assert issubclass(root_fake, client.FakeGeoNeMoClient)
    from geonemo_services_client.client import ServicesClient
    from geonemo_services_client.fakes import FakeServicesClient

    assert ServicesClient is root_client and FakeServicesClient is root_fake


def test_old_submodule_names_are_the_new_modules():
    # Submodules that lost names to optional areas are copies that add them back (P36);
    # every other name in them is the new module's object.
    for name in ("client", "fakes", "gkb", "catalog", "transport"):
        old = importlib.import_module(f"geonemo_services_client.{name}")
        new = importlib.import_module(f"geonemo.client.{name}")
        if name in {"client", "fakes", "gkb"}:
            assert old is not new
            shared = set(vars(new)) - {"__name__", "__spec__", "__loader__", "__dict__"}
            replaced = {"ServicesClient", "GeoNemoServicesClient"} | {
                "FakeServicesClient",
                "FakeGeoNemoServicesClient",
            }
            for attr in shared - replaced:
                if not attr.startswith("__"):
                    assert getattr(old, attr) is getattr(new, attr), attr
        else:
            assert old is new
