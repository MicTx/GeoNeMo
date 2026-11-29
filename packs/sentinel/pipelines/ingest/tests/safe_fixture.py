# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact SAFE inputs with native lossless JPEG2000 fixture writes."""

from pathlib import Path

import numpy as np
import pytest

BANDS = (
    ("B01", 60),
    ("B02", 10),
    ("B03", 10),
    ("B04", 10),
    ("B05", 20),
    ("B06", 20),
    ("B07", 20),
    ("B08", 10),
    ("B8A", 20),
    ("B09", 60),
    ("B10", 60),
    ("B11", 20),
    ("B12", 20),
)


def make_safe(folder: Path, *, level="L2A", baseline="05.12", generation="2026-09-12T18:00:00Z", pixels=False):
    short = level.removeprefix("L")
    root = folder / "product.SAFE"
    granule = root / "GRANULE" / "G"
    images = granule / "IMG_DATA"
    images.mkdir(parents=True)
    references = []
    for index, (band, resolution) in enumerate(BANDS):
        directory = images if level == "L1C" else images / f"R{resolution}m"
        directory.mkdir(exist_ok=True)
        suffix = "" if level == "L1C" else f"_{resolution}m"
        path = directory / f"T19TCG_20260912T153711_{band}{suffix}.jp2"
        references.append(f"<IMAGE_FILE>{path.relative_to(root).with_suffix('')}</IMAGE_FILE>")
        if pixels:
            write_jp2(path, np.full((120 // resolution, 120 // resolution), 1500 + index * 100, "uint16"), resolution)
        else:
            path.touch()
    tci_dir = images if level == "L1C" else images / "R10m"
    tci_suffix = "" if level == "L1C" else "_10m"
    tci = tci_dir / f"T19TCG_20260912T153711_TCI{tci_suffix}.jp2"
    references.append(f"<IMAGE_FILE>{tci.relative_to(root).with_suffix('')}</IMAGE_FILE>")
    if pixels:
        write_jp2(tci, tci_pixels(), 10)
    else:
        tci.touch()
    prefix = "RADIO" if level == "L1C" else "BOA"
    offset_list = "Radiometric_Offset_List" if level == "L1C" else "BOA_ADD_OFFSET_VALUES_LIST"
    quantification = (
        "<QUANTIFICATION_VALUE>10000</QUANTIFICATION_VALUE>"
        if level == "L1C"
        else "<QUANTIFICATION_VALUES_LIST><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
        "</QUANTIFICATION_VALUES_LIST>"
    )
    offsets = "".join(
        f'<{prefix}_ADD_OFFSET band_id="{index}">{-1000 - index}</{prefix}_ADD_OFFSET>' for index in range(len(BANDS))
    )
    spectral = "".join(
        f'<Spectral_Information bandId="{index}" physicalBand="{band}"><RESOLUTION>{resolution}</RESOLUTION>'
        "</Spectral_Information>"
        for index, (band, resolution) in enumerate(BANDS)
    )
    (root / f"MTD_MSI{level}.xml").write_text(f"""<Level-{short}_User_Product>
      <General_Info><Product_Info>
        <PRODUCT_URI>S2A_MSI{level}_20260912T153711_N{baseline.replace(".", "")}_T19TCG.SAFE</PRODUCT_URI>
        <PRODUCT_TYPE>S2MSI{short}</PRODUCT_TYPE><PROCESSING_LEVEL>Level-{short}</PROCESSING_LEVEL>
        <PROCESSING_BASELINE>{baseline}</PROCESSING_BASELINE><PRODUCT_FORMAT>SAFE_COMPACT</PRODUCT_FORMAT>
        <SPACECRAFT_NAME>Sentinel-2A</SPACECRAFT_NAME><GENERATION_TIME>{generation}</GENERATION_TIME>
        <Product_Organisation><Granule_List><Granule granuleIdentifier="G" imageFormat="JPEG2000">
          {"".join(references)}
        </Granule></Granule_List></Product_Organisation>
      </Product_Info><Product_Image_Characteristics>
        {quantification}<{offset_list}>{offsets}</{offset_list}>
        <Special_Values><SPECIAL_VALUE_TEXT>NODATA</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX>
        </Special_Values><Spectral_Information_List>{spectral}</Spectral_Information_List>
      </Product_Image_Characteristics></General_Info>
    </Level-{short}_User_Product>""")
    grids = "".join(
        f'<Size resolution="{resolution}"><NROWS>{120 // resolution}</NROWS><NCOLS>{120 // resolution}</NCOLS></Size>'
        f'<Geoposition resolution="{resolution}"><ULX>300000</ULX><ULY>4700040</ULY>'
        f"<XDIM>{resolution}</XDIM><YDIM>-{resolution}</YDIM></Geoposition>"
        for resolution in (10, 20, 60)
    )
    (granule / "MTD_TL.xml").write_text(f"""<Level-{short}_Tile_ID>
      <TILE_ID>S2A_T19TCG_G</TILE_ID><SENSING_TIME>2026-09-12T15:41:43.139454Z</SENSING_TIME>
      <Geometric_Info><Tile_Geocoding><HORIZONTAL_CS_CODE>EPSG:32619</HORIZONTAL_CS_CODE>{grids}
      </Tile_Geocoding></Geometric_Info><CLOUDY_PIXEL_PERCENTAGE>4.5</CLOUDY_PIXEL_PERCENTAGE>
    </Level-{short}_Tile_ID>""")
    return root


def tci_pixels():
    rows, cols = np.indices((12, 12))
    pixels = np.stack((rows + 1, cols + 1, rows + cols + 1), axis=-1).astype("uint8")
    pixels[:4, 4:8] = 0
    return pixels


def write_jp2(path, pixels, resolution):
    from cugeo import raster

    require_native_raster()
    height, width = pixels.shape[:2]
    count = 1 if pixels.ndim == 2 else pixels.shape[2]
    profile = raster.RasterWriteProfile(
        driver="nvJPEG2000", width=width, height=height, count=count, dtype=str(pixels.dtype),
        crs=raster.CRS.from_epsg(32619),
        transform=raster.Affine(resolution, 0, 300000, 0, -resolution, 4700040),
        pixel_interpretation="area", colorinterp=("gray",) if count == 1 else ("red", "green", "blue"),
    )
    try:
        with raster.open(path, "w", profile=profile) as writer:
            bands = np.moveaxis(pixels, -1, 0) if pixels.ndim == 3 else pixels[None, ...]
            writer.write(bands.copy(order="C"))
    except raster.UnsupportedError as exc:
        if exc.code != 2:
            raise
        pytest.skip("native JPEG2000 fixture writer unavailable (UnsupportedError code 2)")


def require_native_raster():
    from cugeo.raster import diagnostics

    try:
        return diagnostics.capabilities()
    except ImportError as exc:
        pytest.skip(f"native cugeo-raster unavailable: {exc}")


def require_native_proj():
    from cugeo.proj import Transformer

    try:
        with Transformer.from_crs("EPSG:32619", "EPSG:4326", always_xy=True):
            pass
    except ImportError as exc:
        pytest.skip(f"native cugeo-proj unavailable: {exc}")


def require_gpu_raster(*, jpeg2000=False):
    cp = pytest.importorskip("cupy", reason="CuPy/CUDA required for native raster integration")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("CUDA device required for native raster integration")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA driver unavailable for native raster integration")
    capabilities = require_native_raster()
    if not capabilities.get("cuda"):
        pytest.skip("native cugeo-raster requires the CUDA build feature")
    if jpeg2000:
        from tempfile import TemporaryDirectory

        from cugeo import raster

        with TemporaryDirectory() as folder, cp.cuda.Stream(non_blocking=True) as stream:
            path = Path(folder) / "probe.jp2"
            write_jp2(path, np.ones((16, 16), dtype=np.uint16), 10)
            try:
                with raster.open(path) as reader:
                    output = cp.empty((1, 16, 16), dtype=cp.uint16)
                    reader.read(out=output, backend="nvjpeg2k", stream=stream)
            except raster.UnsupportedError as exc:
                if exc.code != 2:
                    raise
                pytest.skip("native JPEG2000 decode unavailable (UnsupportedError code 2)")
    return cp
