# Historical benchmark inputs

These three vessel-processing source files are copied byte-for-byte from the original
Services repository, which this repository replaced.
They retain benchmark baselines without importing repository history. The `.py.txt`
suffix keeps historical code outside ordinary source linting and test discovery.

- `2fe4aa5/`: commit `2fe4aa53c00c3d3e8269dc5cba51f3c6e185b98d`,
  `src/geonemo_services/tools/vessel_detection/{runtime_s2_seam,runtime_postprocess,runtime_preprocessing}.py`.

`packs/maritime/scripts/benchmark_baselines.py` verifies each bundled file's SHA-256 before use.
The vessel benchmark needs neither Git nor a network connection to load its baseline.
The PostgreSQL metadata benchmark seeds its schema-v2 fixture through the current
canonical metadata schema, leaving navigation backfill for its migration stage.
It executes no archived storage implementation and requires its explicitly isolated
local database.

For another baseline, extract an original Services source archive and pass
`--baseline-dir /absolute/path/to/extracted-services-root`. The directory must
contain `src/geonemo_services/`. For the vessel benchmark, also use `--baseline-ref`
to label the revision being compared. An explicit archive is trusted local code;
use a reviewed source, since benchmark modules execute it locally.
