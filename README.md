# Italian pretraining data

Italian next-token pretraining data from open Hugging Face datasets, starting
with FineWeb2.

Use Python 3.12+ and uv:

```bash
uv sync --locked --group embeddings --group gpt
```

Repeatable builds live in `pipelines/`; current modeling and labeling tools are
in `experiments/seo/`. Datasets, selected weights and run metadata stay local in
`artifacts/`. Research methods, decisions and findings belong in the local
Flywheel repository (`.flywheel/`). See each script's `--help` for usage.
