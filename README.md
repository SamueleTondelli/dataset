# Italian pretraining data

An exploratory project for preparing Italian next-token prediction (NTP)
pretraining data from open datasets hosted on Hugging Face, starting with
FineWeb2. Work will explore cleaning, filtering, deduplication, and potentially
synthetic data generation.

## Setup

Requires uv and Python 3.12 or newer.

```bash
uv sync --locked
```

The project pins Python 3.12 for a consistent local environment. Add dependencies
with `uv add` as experiments need them and run scripts with `uv run`.

## Layout

- `scripts/`: focused scripts for individual experiments and processing steps.
- `pipelines/`: repeatable dataset builds with explicit parameters and run manifests.
- `artifacts/`: artifacts directory (ignored by Git).
- `.flywheel/`: local research graph and history (managed by Flywheel, ignored by Git).

Start with small samples and record dataset revisions, configurations, seeds,
licenses, and quality metrics. Preserve source data and keep synthetic examples
identifiable. Extract shared code only when experiments need it.
Use Parquet for dataset inputs, intermediate datasets, and outputs. Run manifests,
configuration, and statistics can remain JSON.

Git and Flywheel are initialized locally. Inspect research state with:

```bash
flywheel repo:status --repo .
```

## FineWeb2 raw baseline

```bash
uv run --locked python pipelines/fineweb2.py \
  --target-chars 1000000000 \
  --output artifacts/fineweb2/raw-baseline-1b
```

Streams the Italian `ita_Latn` training split from `HuggingFaceFW/fineweb-2` through
a DataTrove local executor. Defaults (all configurable with CLI flags):

- Language score at least `0.98`; missing or invalid scores are rejected.
- Length between `500` and `50000` characters, inclusive.
- Non-alphanumeric ratio at most `0.30`: Unicode letters/digits count as
  alphanumeric; whitespace and punctuation count as non-alphanumeric.
- Block all hosts in `artifacts/bad_domains/*.txt`, including subdomains.
  This includes both the excluded and quarantine lists. Missing URLs are rejected.

Text is preserved unchanged. The budget counts Unicode code points in accepted
text, excluding metadata and serialization. Whole documents are kept until the
target is reached, with an overshoot of less than the maximum document length.
One task processes sorted shard names in original row order, without shuffling;
this creates a reproducible prefix, not a representative random sample.

For a fresh build spread over different files, sample eligible shards and
interleave 1,000-document batches after seeded row-group shuffling:

```bash
uv run --locked python pipelines/fineweb2.py \
  --revision af9c13333eb981300149d5ca60a8e9d659b276b9 \
  --target-chars 1000000000 --sampling-seed 20261027 --sample-shards 8 \
  --exclude-shard-prefix 000_ \
  --bad-domains-dir artifacts/fineweb2/raw-baseline-1b/inputs/bad_domains \
  --output artifacts/fineweb2/raw-baseline-1b-replication
```

This excludes the first source-file group used for discovery. The manifest saves
the selected files and seed; output rows additionally retain `source_shard` and
`source_row`. Rows within each row group retain their original order. This is a
seeded multi-file sample, not a uniform sample of the entire FineWeb2 corpus.

Each output directory must be new. It contains Zstandard-compressed Parquet under `data/`,
DataTrove statistics and logs, a `summary.json`, and a `manifest.json` recording
the resolved HF commit, filters, counts, environment, and checksums. `inputs/`
preserves the shard list, domain lists, pipeline script, project file, and lockfile.
Original IDs and source metadata are retained as top-level Parquet columns,
using the source Arrow schema so nullable fields retain their types. DataTrove's
Parquet reader collects these columns back into document metadata when reading.

To reproduce a run, use its recorded `source.revision` with `--revision`, the same
parameters, code, lockfile, and saved domain lists (`--bad-domains-dir`). For a
small smoke run, override `--target-chars 10000 --max-input-docs 1000` and choose
a separate output directory. Exhausting the input before the target is recorded
explicitly as `input_exhausted`. Interrupted runs are marked failed; restart in
a new directory. No automatic resume is implemented for the global budget.

The source dataset card is at
[Hugging Face](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2).
Domain lists and generated data stay local under the ignored `artifacts/` directory.

Run focused offline checks with:

```bash
uv run --locked python -m unittest discover -s tests -v
```

## Embedding exploration

```bash
uv run --group embeddings python experiments/seo/embed_cluster.py \
  --baseline-samples 1000 --seo-samples 1000 \
  --output artifacts/seo-embeddings/e5-small-2k
```

Uniformly samples rows across the baseline files and the loss-ranked SEO pool.
The default model is `intfloat/multilingual-e5-small`, with its revision pinned
in the run manifest. Texts are split into 384-token chunks, embedded with the
model's `query: ` prefix, then combined into normalized, token-weighted document
embeddings. Packing markers are removed from the embedding input; raw texts and
source row locations are preserved.

The script saves `samples.parquet`, `embeddings.parquet`, `points.parquet`
(embeddings, UMAP coordinates, cluster membership), `clusters.parquet`, and
`cluster_examples.parquet` when clusters are found. `umap.png` colors the same
joint projection by source pool and by cluster. HDBSCAN runs on normalized
embeddings, independently of source labels and the 2D projection. Cluster `-1`
means unassigned. Cluster source proportions describe this sampled mixture;
baseline and SEO-candidate membership are not ground-truth quality labels.

To change clustering or plotting without repeating inference:

```bash
uv run --group embeddings python experiments/seo/embed_cluster.py \
  --reuse-embeddings artifacts/seo-embeddings/e5-small-2k/embeddings.parquet \
  --min-cluster-size 30 --output artifacts/seo-embeddings/e5-small-2k-v2
```

Add `--pool baseline` to fit the layout and clusters using baseline samples alone,
or `--pool seo_candidate` to inspect only the candidate pool.

The fitted UMAP is saved as `umap.pkl`. To overlay a different pool using
`transform`, without including it in the fit:

```bash
uv run --group embeddings python experiments/seo/project_umap.py \
  --reference-run artifacts/seo-embeddings/e5-small-baseline-10k \
  --query-run artifacts/seo-embeddings/e5-small-2k \
  --output artifacts/seo-embeddings/baseline-10k-seo-overlay
```

For older runs without a saved reducer, this reconstructs the fit using only the
reference embeddings and original parameters, and records whether the resulting
coordinates exactly match the saved layout. Query samples are used only by
`transform`; reference coordinates are checked to remain unchanged afterward.

Use `--device cpu` or `--device cuda` to override automatic device selection.
Dependencies are in the optional `embeddings` group; model and tool caches live
under `artifacts/.cache/`. Output directories must be new. No documents are removed.

```bash
uv run --group embeddings python -m unittest experiments.seo.test_embed_cluster -v
```

To compare clustering after linear dimension reduction:

```bash
uv run --group embeddings python experiments/seo/pca_cluster.py \
  --reference-run artifacts/seo-embeddings/e5-small-baseline-10k \
  --output artifacts/seo-embeddings/baseline-10k-pca
```

This first plots PCA cumulative explained variance, then selects the minimum
component counts retaining 25%, 50%, 70%, 80%, 90%, and 95% of variance. It runs
HDBSCAN in each retained PCA space with unchanged clustering settings, without
whitening or renormalizing the projections. The comparison uses the existing
2D UMAP only as a common display; it is not an input to these clustering runs.
Each component setting saves assignments, cluster counts and representative
texts. The full PCA transform and projected vectors are saved for reuse.

For the 50,000-document baseline comparison, generate embeddings and the display
layout without clustering the original vectors, then run the same PCA sweep:

```bash
uv run --group embeddings python experiments/seo/embed_cluster.py \
  --pool baseline --baseline-samples 50000 --device cuda --skip-clustering \
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 \
  --output artifacts/seo-embeddings/e5-small-baseline-50k
uv run --group embeddings python experiments/seo/pca_cluster.py \
  --reference-run artifacts/seo-embeddings/e5-small-baseline-50k \
  --output artifacts/seo-embeddings/baseline-50k-pca
```

Both commands use seed 42 by default. This is a new uniform sample from the
existing baseline; the earlier 10,000-document run is preserved.

To compare finer HDBSCAN selection with 10D UMAP preprocessing:

```bash
uv run --group embeddings python experiments/seo/refine_clusters.py \
  --sample-size 10000 --include-pca \
  --output artifacts/seo-embeddings/cluster-refinement-pilot
uv run --group embeddings python experiments/seo/refine_clusters.py \
  --sample-size 50000 --include-pca --subsample-fraction 0.8 \
  --output artifacts/seo-embeddings/cluster-refinement-50k
```

The comparison fits only baseline embeddings. It tests seeds 42 and 43, reports
cluster overlap and agreement among ten original-space cosine neighbors, and
optionally repeats the fit on a seeded 80% subsample. Each run exports cluster
statistics and centroid, boundary, and random documents for review. PCA groups
are discovery anchors, not quality labels. Cluster stability and coverage do
not establish quality or justify dropping every document in a topic cluster.

To independently refit both PCA and leaf HDBSCAN on the same 80% subset:

```bash
uv run --group embeddings python experiments/seo/resample_pca.py \
  --output artifacts/seo-embeddings/pca67-resample-80
```

The completed investigation, provisional cluster catalog and candidate review
queue are under `artifacts/seo-embeddings/cluster-investigation/`.

For replication on the second baseline, prepare two uniform samples from
disjoint source-file partitions, excluding IDs and normalized text found in the
original baseline:

```bash
uv run --group embeddings python experiments/seo/replicate_clusters.py prepare \
  --output artifacts/seo-embeddings/replication-samples
uv run --group embeddings python experiments/seo/embed_cluster.py \
  --samples-file artifacts/seo-embeddings/replication-samples/sample_inputs.parquet \
  --pool baseline --embeddings-only --device cuda \
  --checkpoint-dir artifacts/seo-embeddings/replication-embedding-checkpoints \
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 \
  --output artifacts/seo-embeddings/replication-embeddings
uv run --group embeddings python experiments/seo/replicate_clusters.py analyze \
  --embeddings artifacts/seo-embeddings/replication-embeddings/embeddings.parquet \
  --output artifacts/seo-embeddings/replication-analysis
```

Each subset contains 50,000 documents by default. PCA and UMAP are refitted
independently with discovery settings held fixed. Original-space centroid
similarity nominates analogous clusters for inspection; it does not establish
semantic equivalence or quality. Host overlap and crawl coverage are recorded.

Embedding checkpoints save completed 1,000-document blocks atomically. After an
interruption, rerun with the same samples, model settings and checkpoint directory,
using a new output directory. Completed blocks are checked and reused.
To begin clustering a completed subset while embedding the other one:

```bash
uv run --group embeddings python experiments/seo/replicate_clusters.py assemble \
  --subset A --output artifacts/seo-embeddings/replication-embeddings-A
uv run --group embeddings python experiments/seo/replicate_clusters.py analyze \
  --embeddings artifacts/seo-embeddings/replication-embeddings-A/embeddings.parquet \
  --output artifacts/seo-embeddings/replication-analysis-A
```

Repeat for subset B. `assemble` defaults to the checkpointed restart in
`replication-embeddings-v2`; override `--embedding-run` for another run.

To pool A and B into a single 100,000-document fit, reuse the completed embeddings:

```bash
uv run --group embeddings python experiments/seo/replicate_clusters.py analyze \
  --embeddings artifacts/seo-embeddings/replication-embeddings-v2/embeddings.parquet \
  --joint --output artifacts/seo-embeddings/joint-100k
uv run --group embeddings python experiments/seo/inspect_joint_clusters.py \
  --plot --output artifacts/seo-embeddings/joint-100k-inspection
```

The joint fit preserves the original A/B labels and uses the same absolute
minimum cluster sizes. Inspection compares exact document memberships with the
independent fits and exports source composition and review samples. Its separate
2D UMAP is for display; clustering still uses PCA67 and UMAP10.

The current reference for subsequent cluster work is the **188-cluster joint
UMAP10 seed-42 fit**, in
`artifacts/seo-embeddings/joint-100k/joint/umap10_seed42_leaf50_10`.
Reviewed descriptions are in
`artifacts/seo-embeddings/joint-100k-labels/cluster_labels.parquet`; browse
`catalog.md` or `review.html` in the same folder. The labels describe sampled
content and include topic, form, confidence and provisional quality observations.
They are not document-level training labels or automatic keep/drop decisions.
`labeled_assignments.parquet` joins these descriptions to all 100k IDs and keeps
the unassigned documents explicit. Review evidence and input hashes are retained.

`uv run --group embeddings python experiments/seo/label_clusters.py show --start 0 --end 10`
displays the archived review cards. The assistant-reviewed draft annotations are stored in
`cluster_labels_draft.parquet`; the script's `export` action rebuilds the catalog
and assignments and rejects changed source inputs. Cluster IDs are specific to
this frozen fit.

For three-class labeling, run the local domain/document review screens:

```bash
uv run --locked python experiments/seo/labeling_app.py serve
```

Open <http://127.0.0.1:8765/domains> for manual domain review or
<http://127.0.0.1:8765/documents> for individual review. The prepared workspace is
`artifacts/seo-labeling/joint-100k`; progress is saved locally. Step 1 contains
12 assistant-selected cluster assignments, treated as regular labels. Steps 2
and 3 remain for the user. Domain review shows three articles together; labeling
automatically advances to the next item. Labels and resumable progress are saved
in one `labels.parquet`. See [the labeling guide](experiments/seo/LABELING.md).

Train the first three-class embedding classifier with a small PyTorch FFN:

```bash
uv run --locked --group embeddings python experiments/seo/train_classifier.py train \
  --output artifacts/seo-classifier/ffn-v2
```

The sweep uses the saved 384-dimensional embeddings, domain-separated partitions,
and regular class labels; mixed/skipped items are excluded. Original evaluation
domains stay reserved for future manual review. See the
[classifier guide](experiments/seo/CLASSIFIER.md) for the grid, inference command
and evaluation limits.

For the controlled E5 / EmbeddingGemma 2 comparison on matched Italian documents,
see [the Gemma experiment guide](experiments/seo/GEMMA.md). It preserves document
text and reference chunk boundaries, refits PCA/UMAP for both encoders, and saves
resumable embeddings plus cluster comparisons.

For supervised fastText on complete text with the same Gemma labels and domain
partitions, see [the fastText experiment guide](experiments/seo/FASTTEXT.md).
It compares word/character n-grams and checks the archived residual-spam audits
separately from training and model selection.

For paired good-text/word-salad GRU language models using the frozen n-gram
SentencePiece tokenizer, see [the GRU experiment guide](experiments/seo/GRU.md).
It documents the GPU hyperparameter sweep, validation-only selection and saved
model inference.

For the small GPT-style replacement using the same paired-LM data and tokenizer,
see [the GPT experiment guide](experiments/seo/GPT.md). It documents explicit
initialization, the GPU sweep and saved-model inference.
