# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small complete dual-polarization SAFE with realistic manifest links."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.maritime.vessel_detection.models import WorkerAsset, WorkerManifest


def s1_product(tmp_path: Path, *, georef="annotation", corrected=False):
    root = tmp_path / "S1C_IW_GRDH_1SDV_TEST_COG.SAFE"
    root.mkdir()
    selected = {}
    objects, metadata, units, assets = [], [], [], []
    width, height = 8, 6
    for pol in ("vv", "vh"):
        header = (
            f"<adsHeader><missionId>S1C</missionId><mode>IW</mode><swath>IW</swath>"
            f"<polarisation>{pol.upper()}</polarisation><startTime>2026-08-06T00:00:00</startTime>"
            "<stopTime>2026-08-06T00:00:30</stopTime></adsHeader>"
        )
        annotation = (
            header
            + f"""<imageAnnotation><imageInformation>
        <numberOfSamples>{width}</numberOfSamples><numberOfLines>{height}</numberOfLines>
        <pixelValue>Detected</pixelValue><thermalNoiseCorrectionPerformed>
        {str(corrected).lower()}</thermalNoiseCorrectionPerformed></imageInformation></imageAnnotation>
        <geolocationGrid><geolocationGridPointList count="4">"""
        )
        for row, col in ((0, 0), (0, 7), (5, 0), (5, 7)):
            annotation += (
                f"<geolocationGridPoint><line>{row}</line><pixel>{col}</pixel>"
                f"<latitude>{40 - row * 0.01}</latitude><longitude>{50 + col * 0.01}</longitude>"
                "</geolocationGridPoint>"
            )
        annotation += "</geolocationGridPointList></geolocationGrid>"
        calibration = (
            header
            + "<calibrationVectorList>"
            + "".join(
                f"<calibrationVector><line>{row}</line><pixel>0 7</pixel>"
                "<sigmaNought>4 4</sigmaNought></calibrationVector>"
                for row in (0, 5)
            )
            + "</calibrationVectorList>"
        )
        noise = (
            header
            + "<noiseRangeVectorList>"
            + "".join(
                f"<noiseRangeVector><line>{row}</line><pixel>0 7</pixel>"
                "<noiseRangeLut>4 4</noiseRangeLut></noiseRangeVector>"
                for row in (0, 5)
            )
            + "</noiseRangeVectorList>"
        )
        noise += """<noiseAzimuthVectorList><noiseAzimuthVector>
        <firstAzimuthLine>0</firstAzimuthLine><lastAzimuthLine>5</lastAzimuthLine>
        <firstRangeSample>0</firstRangeSample><lastRangeSample>7</lastRangeSample>
        <line>0 5</line><noiseAzimuthLut>2 2</noiseAzimuthLut>
        </noiseAzimuthVector></noiseAzimuthVectorList>"""
        for role, text in (
            ("measurement", None),
            ("annotation", annotation),
            ("calibration", calibration),
            ("noise", noise),
        ):
            folder = (
                "measurement"
                if role == "measurement"
                else ("annotation" if role == "annotation" else "annotation/calibration")
            )
            prefix = "" if role in {"annotation", "measurement"} else role + "-"
            suffix = ".tiff" if role == "measurement" else ".xml"
            relative = f"{folder}/{prefix}s1c-iw-grd-{pol}-example{suffix}"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if text is None:
                profile = dict(driver="GTiff", width=width, height=height, count=1, dtype="uint16")
                if georef == "affine":
                    profile.update(
                        crs="EPSG:4326", transform=from_origin(49.995, 40.005, 0.01, 0.01)
                    )
                with rasterio.open(path, "w", **profile) as raster:
                    values = np.full((height, width), 8, dtype="uint16")
                    values[0, 0] = 0
                    raster.write(values, 1)
                    if georef == "embedded":
                        from rasterio.control import GroundControlPoint

                        raster.gcps = (
                            [
                                GroundControlPoint(
                                    row=row + 0.5,
                                    col=col + 0.5,
                                    x=50 + col * 0.01,
                                    y=40 - row * 0.01,
                                )
                                for row, col in ((0, 0), (0, 7), (5, 0), (5, 7))
                            ],
                            rasterio.crs.CRS.from_epsg(4326),
                        )
            else:
                path.write_text("<product>" + text + "</product>")
            ident = f"{role}-{pol}"
            objects.append(
                f'<dataObject ID="{ident}"><byteStream>'
                f'<fileLocation href="./{relative}" /></byteStream></dataObject>'
            )
            if role != "measurement":
                metadata.append(
                    f'<metadataObject ID="meta-{ident}">'
                    f'<dataObjectPointer dataObjectID="{ident}" /></metadataObject>'
                )
            selected[f"{role}_{pol}"] = path
            assets.append(
                WorkerAsset(
                    id=ident,
                    path=path,
                    relative_path=relative,
                    semantic_role=role,
                    polarization=pol.upper(),
                    media_type="image/tiff" if text is None else "application/xml",
                    byte_size=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        units.append(
            f'<contentUnit dmdID="meta-annotation-{pol} meta-calibration-{pol} meta-noise-{pol}">'
            f'<dataObjectPointer dataObjectID="measurement-{pol}" /></contentUnit>'
        )
    manifest = root / "manifest.safe"
    manifest.write_text(
        "<xfdu><informationPackageMap>"
        + "".join(units)
        + "</informationPackageMap><metadataSection>"
        + "".join(metadata)
        + "</metadataSection><dataObjectSection>"
        + "".join(objects)
        + "</dataObjectSection></xfdu>"
    )
    selected["manifest"] = manifest
    assets.append(
        WorkerAsset(
            id="manifest",
            path=manifest,
            relative_path="manifest.safe",
            semantic_role="manifest",
            media_type="application/xml",
            byte_size=manifest.stat().st_size,
            sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        )
    )
    return selected, WorkerManifest(
        sensor=VesselSensor.SENTINEL_1,
        source=CollectionRecordRef(collection="sentinel-sample", record_id="s1-canary"),
        canonical_product_name=root.name,
        product_type="Sentinel-1 IW GRDH",
        inventory_sha256="a" * 64,
        tree_sha256="b" * 64,
        assets=tuple(assets),
    )
