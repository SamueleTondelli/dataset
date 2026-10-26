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
