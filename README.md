# Italian pretraining data

Italian next-token pretraining data from open Hugging Face datasets, starting
with FineWeb2.

Use Python 3.12+ and uv:

```bash
uv sync --locked --group embeddings --group gpt
```

Run the Italian quality-filtering pipeline after cloning:

```bash
uv run python -u -m pipelines.filter_fineweb2 --device cuda --output artifacts/clean
```

Selected classifier/GPT checkpoints, tokenizer, policy and domain lists are
tracked in `models/quality_filter/`; their source text, labels, fixed splits and
provenance are in `datasets/quality_filter/` (no embeddings). Pinned upstream
Hugging Face models and the Italian FineWeb2 split download as needed. Use
`--max-input-docs 64` for a smoke run and `--device cpu` without a GPU.

Repeatable builds live in `pipelines/`; modeling and labeling tools are in
`experiments/seo/`. Generated outputs and caches stay local in `artifacts/`.
Research methods, decisions and findings belong in the local Flywheel repository
(`.flywheel/`). See each script's `--help` for usage.
