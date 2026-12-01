# Project guidance

Build an Italian next-token prediction pretraining dataset from open datasets on
Hugging Face, starting with FineWeb2. Explore cleaning and optional synthetic data.

- Keep the architecture simple: small Python scripts, reusable functions when needed.
- Keep the repository clean. Keep tests to the minimum necessary and put all test code in `tests/`; do not scatter test scripts elsewhere.
- Keep `artifacts/` clean: retain essential raw inputs, current datasets, selected weights, canonical annotations, and provenance; remove obsolete runs, duplicate checkpoints, temporary outputs, and unused caches.
- Preserve running jobs and all files they may still need when cleaning up.
- Use `uv` for dependencies and execution; add dependencies only when needed.
- Start with small samples before running expensive or large-scale work.
- Record source revisions, configurations, seeds, and useful quality/count metrics.
- Preserve raw inputs; keep generated data and credentials out of Git.
- Use Parquet for dataset inputs, intermediate datasets, and outputs; keep run metadata in JSON.
- Track dataset licenses and provenance; label synthetic data and its generation settings.
- Use the local Flywheel repo to retain research methods, decisions, and findings instead of creating one-off Markdown files.
- Keep the README short and stable; do not edit it for every change or add experiment-specific instructions.
- Update an existing relevant Flywheel node for incremental findings and policy refinements. Create a new node only for a distinct, substantial research question, method, or result; do not create nodes for routine experiments, implementation changes, or housekeeping.
- Keep Flywheel nodes focused on experiment methods, results, limitations, and future research directions. Omit user requests, conversation history, crashes, job lifecycle, routine implementation/migration details, and housekeeping.
- Validate changed behavior with focused checks; record useful commands and assumptions in run metadata or the relevant Flywheel node.
