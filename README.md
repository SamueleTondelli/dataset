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
- `data/`: local source and processed datasets (ignored by Git).
- `outputs/`: generated results and artifacts (ignored by Git).
- `.flywheel/`: local research graph and history (managed by Flywheel, ignored by Git).

Start with small samples and record dataset revisions, configurations, seeds,
licenses, and quality metrics. Preserve source data and keep synthetic examples
identifiable. Extract shared code only when experiments need it.

Git and Flywheel are initialized locally. Inspect research state with:

```bash
flywheel repo:status --repo .
```
