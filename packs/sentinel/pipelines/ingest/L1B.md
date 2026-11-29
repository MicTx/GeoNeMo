<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sentinel-2 L1B surface-reflectance ingestion

The `pipeline` command accepts standalone L1B granules, their original metadata
XML, completed `_L1B_GR_*.tar` archives, and directories of those inputs when
`--l1b-manifest` is supplied. Archive extraction is temporary and isolated;
source archives are never changed. Datastrip archives are not image products.

L1B chips are **128 × 128 pixels on a common 10 m ground grid**, containing
B02, B03, B04, B05, B06, B07, B08, B8A, B11 and B12 in that order. Sensor
pixels are not treated as registered ground pixels. Each band's source quality
mask and physical calibration precede native orthorectification and atmospheric
correction. Only corrected, co-registered surface planes enter Clay. Physical
reflectance is multiplied by 10000, with the same positive floor and nodata
convention as the existing L2A Clay preparation. Fully contained chips pass the
all-band nodata filter; partial edge chips are dropped. `--limit` applies per
product after that filter. Validity is reduced on the device for the complete
chip lattice and downloaded once per granule. Accepted chips retain row-major
order and fill bounded Clay batches, including when the chip stride overlaps.
Chip coordinates are transformed together once per granule. Before processing
a worker's assigned file list, startup validates all product plans, checks the
source revision and native identities, verifies shared resources once, and
registers LUTs. Staged inputs and auxiliary files must remain unchanged during
that workload. Image and quality checksums are supplied provenance established
by download/staging; ingestion does not reread their bytes solely to hash them.

## Build the source-only cugeo runtime

The worker builds from the latest cuGeo `main` and records the resolved revision.
Its physical model and warp are experimental source-only interfaces, outside
the installed cugeo ABI. Keep an unmodified checkout of this revision available
at the same path to every worker. Follow its native build recipe,
`cugeo-raster/experiments/native_ortho/README.md` ("Reproduce the native builds") in that checkout,
for a CUDA cugeo-proj build, native ERFA 2.0.1, the session library, inverse and
helper libraries, and physical-model/terrain libraries. Retain build receipts.
Use the nvJPEG2000 SDK declared by that cuGeo checkout.


Run L1B in a dedicated Python 3.12 worker environment with the pipeline, Clay,
CuPy and cuVS dependencies. Expose the matching cugeo-proj library and its
runtime dependencies as described by the native recipe. The L1B loader imports
the selected cuGeo Raster Python source and selects the explicitly supplied native
libraries. It refuses a worker that has already imported another cugeo-raster
checkout. Explicit native providers use local symbol visibility to avoid PROJ
symbol collisions with independently bundled reference libraries. Keep
GDAL/Condor/reference preparation in a separate environment.
Run GPU work under cugeo's shared `cugeo-geometry/tools/gpu_run` admission wrapper.

## Prepare the resources

Use cugeo's surface-reflectance preparation instructions,
`cugeo-raster/experiments/surface_reflectance_pipeline/README.md` at that revision,
to create one `input.json` per Clay band. All ten inputs must describe the same
granule and **the same destination extent at 10 m**, large enough for 128-pixel
chips. The destination extent is the processing domain, not the chip size;
provide surrounding coverage when terrain/neighborhood correction needs a halo.
The upstream demonstration preparer uses its external processing-group corpus;
for another corpus, assemble equivalent band input descriptions from that
corpus's original metadata and explicitly selected resources.

Inputs require matching datastrip metadata, spacecraft GIPP calibration, HGT
DEM cells with the required halo, a geoid TIFF, matching L1C metadata for the
correction geometry/irradiance, and original Sen2Cor LUTs for the spacecraft
(`lib_S2A`, `lib_S2B`, or `lib_S2C`, with the matching `10` and `20_60` tables).
Copies of a similarly named LUT for another spacecraft are not interchangeable.
Band input paths and resource hashes follow upstream `prepare.py`'s schema.
Only granule, source-image and quality-image paths are rebound when extracting
an archive; they must originally point inside the configured granule root.

The current adapter accepts explicit fixed visibility and flat or terrain
correction, with ortho-first or source-first ordering. It does not choose
atmospheric profile, aerosol, ozone or water vapour from ECMWF/CAMS, retrieve
DDV visibility, or classify clouds/shadows/snow. Record the chosen Sen2Cor
atmospheric preset and visibility in the input descriptions. This workflow does
not establish equivalence to operational ESA L2A processing.

## Run

Create a host-private JSON index (paths below are examples). Index paths are
relative to the index file; band input paths retain upstream absolute paths.
Each `products` key is the original granule directory name, without `.tar`.

```json
{
  "version": 1,
  "cugeo_checkout": "/work/cugeo",
  "libraries": {
    "session": "/work/build/warp/libcugeo_raster.so",
    "inverse": "/work/build/warp/libnative_ortho_inverse.so",
    "helper": "/work/build/warp/libnative_ortho_helpers.so",
    "physical_model": "/work/build/physical/libcugeo_local_physical.so",
    "physical_terrain": "/work/build/physical/libcugeo_physical_terrain.so",
    "projection": "/work/build/proj/libcugeo_proj.so",
    "nvjpeg2k": "/work/sdk/nvidia/nvjpeg2k/lib/libnvjpeg2k.so.0"
  },
  "correction": "terrain",
  "ordering": "source-first",
  "products": {
    "S2B_OPER_MSI_L1B_GR_...": [
      "B02/input.json", "B03/input.json", "B04/input.json", "B05/input.json",
      "B06/input.json", "B07/input.json", "B08/input.json", "B8A/input.json",
      "B11/input.json", "B12/input.json"
    ]
  }
}
```

Use the actual library paths from the two build `run.env` files. Keep this
index, auxiliary paths, source resources and local output stores private.

```bash
cugeo-pipeline pipeline /data/raw \
  --l1b-manifest /work/l1b.json --size 128 --run-mode inprocess \
  --db-uri /work/l1b-vectors --table sentinel2_l1b --limit 16
```

The Ray path takes the same manifest, with resources visible to each worker.
Decode, correction, chipping and embedding execute in the existing fused actor;
Ray carries paths instead of images. Corrected full destination band planes
remain on the device while bounded Clay batches are embedded. This is not a
fully streamed raw-image processor; upstream source decoding/geometry also
retain full-source allocations.

Product vector writes commit together; an embedding failure publishes none of
that product's batches. Payloads identify the original granule/archive, sensing
time, grid, processing recipe and input digest. cuVS checks the separate L1B
surface recipe, native-library hashes, correction ordering and chip size before
appending. Use a separate table from existing L2A embeddings. Acquisition input
hashes are provenance, not a reason to reject another acquisition with the same
processing recipe.

## Validation boundary

Offline tests check manifest validation, discovery, band order, reflectance
scaling, nodata filtering, 128-pixel batches, per-product limits, provenance and
rollback. They use a fake device provider and do not qualify the native physical
model or atmospheric accuracy. A real-product run additionally needs the native
builds, matching resources, Clay checkpoint and GPU admission. Preserve its
receipts and compare against the upstream GDAL/Condor references before claiming
geometric/radiometric qualification.

The worker opens one `GranuleSession` for all ten bands, retaining the shared
physical model and detector atlas while keeping band-specific grids. It requests
only bilinear Float32 surface reflectance with diagnostics and encoding disabled.
A bounded `PreparedSen2CorTables` owner and explicit CUDA stream span one worker
file list; all granules reuse verified LUT registrations and prepared tables.
The owner closes on success or failure before its stream is released. Direct
single-product reads scope these resources to that product. Fixed visibility
and the configured correction ordering remain explicit.

The source-only `InputResources` owner retains verified shared identities and
reuses them in per-band physical receipts. Resource sets discovered by the
physical model are identified once on first use. Per-operation configuration,
dimension and CUDA safety checks remain active. A new file list creates a new
startup resource set; direct single-product reads validate at entry.
