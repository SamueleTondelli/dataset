# Project guidance

Build an Italian next-token prediction pretraining dataset from open datasets on
Hugging Face, starting with FineWeb2. Explore cleaning and optional synthetic data.

- Keep the architecture simple: small Python scripts, reusable functions when needed.
- Use `uv` for dependencies and execution; add dependencies only when needed.
- Start with small samples before running expensive or large-scale work.
- Record source revisions, configurations, seeds, and useful quality/count metrics.
- Preserve raw inputs; keep generated data and credentials out of Git.
- Use Parquet for dataset inputs, intermediate datasets, and outputs; keep run metadata in JSON.
- Track dataset licenses and provenance; label synthetic data and its generation settings.
- Use the local Flywheel repo for meaningful research decisions and findings; avoid nodes for routine exploratory runs.
- Keep research nodes focused on methods and results; omit routine implementation and migration details.
- Validate changed behavior with focused checks; document commands and assumptions.
