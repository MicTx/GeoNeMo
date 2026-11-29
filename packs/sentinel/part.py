# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Sentinel pack's part: collector commands, SAFE products and S1 annotations.

It serves complete SAFE products' manifests and adds their provenance headers to catalog
media responses. With an L1B ortho service configured, it also serves orthorectified
surface reflectance of Sentinel-2 L1B records, computed on request.

Core loads this module from the parts list (``geonemo_services.parts``).
"""

from __future__ import annotations


def _register_cli(cli) -> None:
    from .commands import app

    cli.app.add_typer(app, name="sentinel")


def _sentinel2_chips():
    from .chips import Sentinel2Chips

    return Sentinel2Chips()


def _safe_products(runtime):
    from .products import SafeProductResolver

    return SafeProductResolver(runtime)


def _product_manifest_router():
    from .api import router

    return router


def _l1b_ortho_router():
    from .l1b_ortho import router

    return router


def _l1b_settings():
    from .l1b_settings import SentinelL1bSettings

    return SentinelL1bSettings


def _l1b_ortho_capability(runtime):
    from geonemo.client.discovery import ServiceCapability

    settings = runtime.settings
    return ServiceCapability(
        name="l1b_ortho",
        available=bool(
            getattr(settings, "media_gateway_enabled", False)
            and getattr(settings, "l1b_ortho_endpoint", None)
        ),
        routes=(
            "/v1/media/records/{collection}/{record_id}/l1b-ortho/grid",
            "/v1/media/records/{collection}/{record_id}/l1b-ortho",
            "/v1/media/records/{collection}/{record_id}/l1b-ortho/preview",
        ),
        description="Orthorectified surface reflectance of Sentinel-2 L1B granules, "
        "computed on request and never stored.",
    )


def _product_headers(selected):
    from .product_manifest import product_headers

    return product_headers(selected)


def _read_annotation(annotation_path, *, raster_width, raster_height):
    from .annotation import parse_s1_annotation_gcps

    return parse_s1_annotation_gcps(
        annotation_path, raster_width=raster_width, raster_height=raster_height
    )


def register(registry) -> None:
    registry.add_cli(_register_cli)
    registry.add_product_resolver(_safe_products)
    registry.add_input_type("sentinel2", _sentinel2_chips)
    registry.add_annotation_reader(_read_annotation)
    # Before the toolkit's media routes, which core mounts after the routers below 60.
    registry.add_router(59, _product_manifest_router)
    # On-demand L1B ortho products, computed by the private ortho service; never stored.
    registry.add_settings(_l1b_settings)
    registry.add_router(59, _l1b_ortho_router)
    registry.add_capability(45, _l1b_ortho_capability)
    registry.add_media_headers(
        ("X-GeoNemo-SAFE-Inventory-SHA256", "X-GeoNemo-SAFE-Relative-Path"), _product_headers
    )
