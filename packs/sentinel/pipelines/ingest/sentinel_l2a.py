# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Sentinel-2 L2A reads and nodata-aware Clay spectral batch preparation."""

from contextlib import ExitStack
from pathlib import Path

from cugeo.pipeline.clay_embed import latlon_encoding, time_encoding
from cugeo.pipeline.geo import raster_transform, window_locations
from cugeo.pipeline.safe import SafeProduct, SafeProductError, sensing_timestamp

CLAY_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
TEN_BANDS = ("B04", "B03", "B02", "B08")
TWENTY_BANDS = ("B05", "B06", "B07", "B8A", "B11", "B12")


class _RasterSpectralView:
    """Native band readers with a common grid and independently exposed radiometry."""

    def __init__(self, product, bands, resolution, stack):
        from cugeo.pipeline.clay_reference import band_radiometry

        self.readers = [stack.enter_context(product.open_band(band, resolution_metres=resolution)) for band in bands]
        first = self.readers[0]
        self.height, self.width, self.crs = first.height, first.width, first.crs
        self.transform = raster_transform(first)
        self.offsets, self.nodata, quantifications = [], [], set()
        for reader in self.readers:
            if (reader.height, reader.width, str(reader.crs)) != (
                self.height,
                self.width,
                str(self.crs),
            ) or not raster_transform(reader).almost_equals(self.transform, precision=1e-8):
                raise SafeProductError("Native SAFE spectral bands are not co-registered")
            offset, quantification = band_radiometry(reader)
            self.offsets.append(offset)
            self.nodata.append(reader.nodata)
            quantifications.add(quantification)
        if len(quantifications) != 1:
            raise SafeProductError("Native SAFE spectral bands have different quantification values")
        self.quantification = quantifications.pop()

    def read(self, indexes):
        import cupy as cp

        output = cp.empty((len(indexes), self.height, self.width), dtype="uint16")
        for destination, index in enumerate(indexes):
            self.readers[index - 1].read(1, out=output[destination], backend="nvjpeg2k", overview_policy="base")
        return output


def _open_spectral_views(actor, metadata_path, stack):
    from cugeo.raster import open as open_raster

    from cugeo.pipeline.sentinel_pipeline import resolve_raster_backend

    resolve_raster_backend(actor.raster_backend)
    catalog = stack.enter_context(open_raster(metadata_path))
    ten = _RasterSpectralView(catalog, TEN_BANDS, 10, stack)
    twenty = _RasterSpectralView(catalog, TWENTY_BANDS, 20, stack)
    return ten, twenty


def read_l2a(actor, metadata_path: Path):
    from cugeo.pipeline import sentinel_pipeline as pipeline
    from cugeo.pipeline.clay_reference import cog_values, load_manifest, reference_grids, sample_groups

    pipeline.resolve_raster_backend(actor.raster_backend)
    product = SafeProduct.from_dir(metadata_path)
    reference_path = getattr(actor, "reference_manifest", None)
    reference_records = load_manifest(reference_path, metadata_path) if reference_path else None
    import cupy as cp

    encoder = actor.encoder
    with ExitStack() as stack:
        stack.enter_context(cp.cuda.Stream(non_blocking=True))
        ten, twenty = _open_spectral_views(actor, metadata_path, stack)
        height, width = ten.height, ten.width
        if (
            str(ten.crs) != str(twenty.crs)
            or (height, width) != (2 * twenty.height, 2 * twenty.width)
            or not twenty.transform.almost_equals(ten.transform * ten.transform.scale(2, 2), precision=1e-8)
        ):
            raise SafeProductError("L2A 10 m and 20 m grids are not co-registered")
        encoder.load()
        a = ten.read(indexes=(1, 2, 3, 4))
        b = twenty.read(indexes=(1, 2, 3, 4, 5, 6))
        a = cog_values(a, ten.offsets, ten.quantification, nodata=ten.nodata)
        b = cog_values(b, twenty.offsets, twenty.quantification, nodata=twenty.nodata)
        transform = ten.transform
        sensing_time = product.sensing_time
        timestamp = sensing_timestamp(sensing_time)
        encoded_time = time_encoding(timestamp.replace(minute=0, second=0, microsecond=0).isoformat())
        origins = (
            reference_records
            if reference_records is not None
            else pipeline.chip_origins(height, width, actor.chip_size, actor.chip_stride)
        )
        bbox = getattr(actor, "chip_bbox", None)
        if bbox is not None and reference_records is None and origins:
            # Keep the chips whose center lies inside the WGS84 box.
            west, south, east, north = bbox
            _, _, lons, lats = window_locations(transform, str(ten.crs), origins, actor.chip_size)
            origins = [
                origin
                for origin, lon, lat in zip(origins, lons[:, -1], lats[:, -1], strict=True)
                if west <= lon <= east and south <= lat <= north
            ]
        metrics = dict(
            embeddings=0,
            cuvs_rows=0,
            embedding_nbytes=0,
        )
        batches = 0
        try:
            for start in range(0, len(origins), actor.clay_batch_size):
                selected = origins[start : start + actor.clay_batch_size]
                with ExitStack() as pending:
                    if reference_records is not None:
                        targets = reference_grids(selected, ten.crs)
                        positions = [tuple(reversed(~transform * (target.c, target.f))) for target in targets]
                        centers = [
                            ((r["bbox"]["xmin"] + r["bbox"]["xmax"]) / 2, (r["bbox"]["ymin"] + r["bbox"]["ymax"]) / 2)
                            for r in selected
                        ]
                    else:
                        positions = selected
                        targets = [transform * transform.translation(col, row) for row, col in positions]
                        _, _, lons, lats = window_locations(transform, str(ten.crs), positions, actor.chip_size)
                        centers = list(zip(lons[:, -1], lats[:, -1], strict=True))
                    chips = [
                        sample_groups(a, b, transform, twenty.transform, target, actor.chip_size, pending=pending)
                        for target in targets
                    ]
                    # Missing any spectral channel makes a model-input pixel invalid.
                    fractions = cp.stack([cp.any(chip == 0, axis=-1).mean() for chip in chips]).get()
                    admitted = [i for i, fraction in enumerate(fractions) if fraction <= actor.max_nodata_fraction]
                    if actor.chip_limit is not None:
                        admitted = admitted[: actor.chip_limit - metrics["embeddings"]]
                    if not admitted:
                        continue
                    chips = [chips[i] for i in admitted]
                    model_centers = [(*positions[i], float(centers[i][1]), float(centers[i][0])) for i in admitted]
                    batch = actor._embed_batch(
                        chips,
                        [encoded_time] * len(chips),
                        [latlon_encoding(lat, lon) for _, _, lat, lon in model_centers],
                        [10.0] * len(chips),
                        model_centers,
                        metadata_path=metadata_path,
                        sensing_time=sensing_time,
                        page_start=metrics["embeddings"],
                        **(
                            {"reference_records": [selected[i] for i in admitted]}
                            if reference_records is not None
                            else {}
                        ),
                    )
                    for key in metrics:
                        metrics[key] += batch[key]
                    batches += 1
                if actor.chip_limit is not None and metrics["embeddings"] >= actor.chip_limit:
                    break
        finally:
            del a, b
    result = dict(
        path=str(metadata_path),
        metadata_path=str(metadata_path),
        dataset="sentinel-2-l2a/10m",
        raster_backend=actor.raster_backend,
        view="10m",
        height=height,
        width=width,
        count=10,
        dtype="uint16",
        device_id=cp.cuda.Device().id,
        nbytes=(4 * height * width + 6 * twenty.height * twenty.width) * 2,
        chips=metrics["embeddings"],
        chip_size=actor.chip_size,
        clay_batch_size=actor.clay_batch_size,
        embedding_batches=batches,
        embeddings=metrics["embeddings"],
        embedding_nbytes=metrics["embedding_nbytes"],
        cuvs_rows=metrics["cuvs_rows"],
    )
    return result
