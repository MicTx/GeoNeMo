# Geospatial notes: an authored semantic retrieval reference

This is a small, synthetic reference set for **retrieving GKB documents by meaning**.
It contains 32 distinct fictional operational notes, eight development queries and
16 held-out queries. Each query has an authored relevant source, an exact supporting
quote, an explanation and two deliberately similar but non-answering distractors.
The notes state the local rule for a fictional exercise; they are not authoritative
sensor guidance or measurements of a real geographic event.

These are AI-agent-authored reference labels, independently reviewed by another AI
agent. They are not human-expert labels or independently collected scientific
groundtruth. No imagery, embedding generation, retrieval-model evaluation or
quality-result-based tuning was used to construct or revise these labels.
Passing it establishes a small semantic GKB retrieval example. It does not
establish scientific imagery relevance, calibrated SAR support, retrieval over all
geospatial concepts, or accuracy on an independent user workload.

## Files and labels

- `documents/` contains the 32 human-readable Markdown sources. Import **only** these
  documents as canonical GKB content in an authorized qualification namespace.
- `documents.jsonl` indexes `id`, `title` and the relative `markdown_file` for each
  source. The eventual import receipt must bind those fixture IDs to real published
  GKB source IDs; never assume that fixture IDs are runtime catalog IDs.
- `development.jsonl` contains eight queries with their labels. Use these for any
  preprocessing, model, search-parameter or workflow development.
- `heldout.jsonl` contains 16 different queries and labels. Use it only after the
  dataset version, model/recipe, query strategy, search settings and proposed gate
  are frozen. Do not ingest queries, labels, evidence, filenames or split metadata
  as source content.
- `manifest.json` records exact file hashes, dataset digest, split counts and the
  declared acceptance policy. The release process freezes this manifest after
  independent label review and before the first held-out model evaluation.

Every query row has `id`, `query`, `relevant_document_ids`,
`hard_negative_document_ids`, and `evidence`. An evidence item contains
`document_id`, an exact `quote` from that Markdown document, and a `reason` explaining
the entailment. The relevant document directly answers the specified question and
all its qualifiers. Other documents receive zero relevance for that query, even
when they share a location, sensor, topic or some contextual facts. The designated
hard negatives highlight likely confusion; they are not the entire negative set.

The development queries target notes 01–08; held-out queries target notes 09–24.
Notes 25–32 add paired distractors. All queries search the **same shared corpus**.
This is a query holdout, not a document-corpus holdout or a claim that a model never
encountered similar knowledge in training. Domain vocabulary is intentionally
shared; the held-out queries are not paraphrases of the development questions.

## Freeze, evaluate and report

1. Independently review the source facts, every positive evidence span and each
   distractor. Correct ambiguity before freezing the first published version.
2. Verify every file against `file_sha256`. `dataset_sha256` is SHA-256 of the UTF-8
   JSON encoding of that map with sorted keys, separators `,` and `:`, no spaces and
   no trailing newline. The manifest and this README are outside that digest; the
  manifest separately records the gate and split policy. `release_sha256` binds the
  complete manifest using the same canonical JSON encoding, omitting only the
  `release_sha256` field itself. It therefore also binds the version, gate, review
  provenance and policy; content identity and release identity are separate receipts.
3. Declare the complete model, recipe, source revisions, query roles, index settings,
   filters, source aggregation and proposed gate before evaluating held-out queries.
   Choose settings using development queries only. Record all held-out runs,
   including failed runs; do not repeatedly select settings against their results.
4. Use the ordinary authenticated GKB/retrieval SDK workflow and shared backend.
   A local exact-index unit test is useful for contract checks, but is not accelerated
   Milvus/AiSAQ qualification. The same source IDs must appear in import receipts,
   qrels and API result provenance.
5. Report held-out source Recall@5 and MRR@10 with the exact dataset digest, all 16
   per-query results, failure counts, backend identity and deployed versions. Keep
   development results separate. A failed or missing query is a failure, never a
   silently discarded sample.

Each query has one relevant source. Recall@5 is one if that source appears among the
first five unique returned sources and zero otherwise; report its mean over all 16
held-out queries. MRR@10 is the mean reciprocal rank of that source within the first
ten unique sources, or zero when absent. Multiple chunks from one source must not
fill multiple source ranks. The provisional authored-reference gate is Recall@5
at least 0.90, which with 16 queries requires at least 15 successes (0.9375).
MRR@10 is diagnostic, with no additional pass threshold. This small gate is a
reference example, not a statistically validated product acceptance guarantee.

The set is too small to build a standalone AiSAQ index in the qualified layout that
requires at least 1,024 inserted vectors. Do not repeat these documents, copy vectors,
invent padding rows or choose tiny chunks just to reach that minimum. Accelerator
acceptance requires an authorized, real aggregate corpus with enough distinct work,
and must state what additional material was indexed and the scope searched. Record
an unavailable aggregate fixture honestly; do not report a skipped build as passing.

After initial publication, changes to source content, queries, labels or the gate
require a new version and fresh digest. If held-out results expose an ambiguity,
retain the original report and explain a versioned correction; do not relabel the
same run into a pass. Never claim that creation or offline verification of this
fixture is itself a model-quality or deployed-backend test.

## Distractor review guide

The following descriptions explain why the specified hard negatives do not resolve
the complete query. The evidence in each query row explains the positive answer.

| Query | Hard negatives | Why they are different tasks |
| --- | --- | --- |
| dev-01 | 25, 27 | Routine low-wind water mapping and a gauge warning do not supply the river-inundation corroboration rule. |
| dev-02 | 26, 21 | Active heat observations and ignition chronology do not specify the vegetation burn-change measurement. |
| dev-03 | 27, 22 | River-station warnings and steep-terrain radar visibility do not decide the recurring building-shadow flood tally. |
| dev-04 | 28, 16 | Chlorophyll detection and optical depth applicability do not choose the local suspended-sediment comparison. |
| dev-05 | 29, 18 | Lake phase classes and generic cloud confidence do not state the mountain-pass snow-specific check. |
| dev-06 | 30, 09 | Irrigation alerts and reflectance calibration do not establish crop-stage comparability for persistent conversion. |
| dev-07 | 31, 20 | Hull counting and geographic box serialization do not align ship reports with image time. |
| dev-08 | 32, 10 | Vertical reference alignment and horizontal pixel origins do not provide the single-release unit-label repair. |
| test-01 | 06, 04 | Crop-stage matching and water-quality indicators do not give the Orchard scale-and-offset preparation. |
| test-02 | 08, 11 | Height units and physical-distance buffers do not identify the Atlas corner-versus-centre grid convention. |
| test-03 | 20, 12 | Axis ordering and wrapped boxes do not specify a projected coordinate system for metre-distance construction. |
| test-04 | 20, 11 | Axis ordering and metric buffers do not provide the two-box rule for a wrapped interval. |
| test-05 | 18, 17 | Cloud uncertainty and continuous resampling do not decide whether an observed zero is a valid source sample. |
| test-06 | 05, 24 | Snow classification and single-scene water-area bounds do not specify per-pixel multi-scene support counts. |
| test-07 | 17, 13 | Reflectance means and source validity do not give the categorical nearest-source resampling rule. |
| test-08 | 04, 28 | Sediment and bloom indicators do not establish when the depth method must withhold a result. |
| test-09 | 15, 13 | Category resampling and valid-zero treatment do not specify continuous area-weighted overview aggregation. |
| test-10 | 14, 13 | Composite support counts and source numerical validity do not define the three-state cloud-confidence policy. |
| test-11 | 17, 01 | Optical aggregation and flood corroboration do not specify logarithmic-to-power radar averaging. |
| test-12 | 12, 11 | Wrapped extents and distance buffers do not define the Map API's four-field serialization. |
| test-13 | 02, 26 | Vegetation impact and active heat observations do not resolve what a delayed Juniper image establishes about ignition time. |
| test-14 | 03, 01 | Building shadows and river inundation do not supply the Ridge terrain-visibility landslide review. |
| test-15 | 32, 04 | Elevation datums and sediment observations do not establish equal tidal stages for waterline comparison. |
| test-16 | 14, 18 | Composite pixel support and cloud confidence do not define the valid lower-bound claim for partially observed reservoir area. |
