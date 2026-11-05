# Within-document embedding coherence

Design recorded before embedding or inspecting class separation (2026-11-03).

Hypothesis: independently encoded chunks from salad documents have lower cosine
similarity, including adjacent chunks. Distant chunks distinguish local jumps
from gradual topic changes. This measures topic consistency, not logical truth.

Use all 54 documents from the frozen semantic-stability pilot (27 per class),
their preserved full texts, and the same pinned Gemma model, clustering prompt,
float32 inference and two pooling rules. No selection using the new scores.

Primary comparison: first three non-overlapping, exactly 128 Gemma-content-token
chunks, excluding documents shorter than 384 tokens. Mean adjacent and all-pair
cosine distances have the fixed direction larger = salad. Each document has
equal weight; no fitted classifier or rejection threshold. Report all eligible
documents, within-topic AUC and class-stratified document bootstrap intervals.

Sensitivity: 64/128/256-token chunks, single-sentence and three-sentence chunks;
full document versus first three chunks; standard versus content-only pooling.
Fixed-token chunks discard the incomplete tail and may split a sentence or word.
Sentence chunks preserve whole heuristic sentence/line units; groups of three
discard an incomplete final group. Sentence/line splitting is inherited from the
previous pilot. No truncation of full documents is needed. Include adjacent
(index gap one) and distant (gap at least two) pairs and their locality contrast.
All conditions are reported, including failures. Use the two known dating pages
as illustrations, not an independent test. Compare to inherited GPT and earlier
perturbation scores only on exactly the same eligible IDs; no fusion is fitted.

Save source hashes/revision, chunk texts and IDs, embeddings, pair distances,
per-document and panel metrics in Parquet, metadata in JSON, and example
similarity heatmaps. Canonical labels and filtering decisions are unchanged.

Exploratory follow-up added after the first analysis: full 128-token adjacent
distance AUC .852 versus first-three .705. Reuse existing embeddings to select
three evenly spaced chunk indices (first/middle/last), maintaining 384 evaluated
tokens and the same 47 eligible IDs. Also recompute full-document AUC on those
same IDs. This examines coverage without fitting thresholds or training a model;
the spread-chunk neighbor relation is in the selected sequence, not necessarily
consecutive in the original document. Report this separately from the primary.

Completed: 6,013 chunk embeddings; 24.2 seconds in the encoder loop on RTX3070,
float32, two pooling rules. Three focused tests and batch parity checks passed.
The primary adjacent/all-pair AUCs are .705/.691 (47 docs). Full 128-token results
are .852/.808 (52 docs), with content-only adjacent .830 and macro-cluster .818.
Full results on the same 47 IDs retain adjacent .822. Three spread chunks give
selected-neighbor .638 and all-pair .696: broad separation alone does not recover
the full adjacent signal. Three-sentence full adjacent AUC is .875, dropping to
.791 with content-only pooling. Results are exploratory, not validated filters.

Outputs: `artifacts/seo-filtering/gemma-chunk-coherence-v1`. Retained GPT and
perturbation features in the joined labeling table. No canonical label changes.

Reproduce with a fresh output directory for prepare:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -m unittest discover -s experiments/seo -p test_chunk_coherence.py -v
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/chunk_coherence.py prepare
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/chunk_coherence.py run --pilot
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/chunk_coherence.py run
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/chunk_coherence.py analyze
```
