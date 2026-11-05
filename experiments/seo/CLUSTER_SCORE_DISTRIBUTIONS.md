# GPT and chunk coherence across cluster qualities

Design fixed on 2026-11-04, before new cluster chunk inference.

Question: do distributions of paired GPT and within-document chunk scores help
nominate contaminated clusters, before selecting document-level rejection rules?
This is descriptive exploration, not fitting a cluster detector or extracting
new training labels.

Use all members of the 14 previously profiled retained Gemma clusters: seven
with individually reviewed salads and seven with coherent-only reviews. The
latter are comparison groups, not certified clean clusters. Add six previously
reviewed spam-like original E5 clusters (0, 1, 13, 47, 107, 120), and four
content-bearing comparisons from that same fit (67, 91, 94, 98). These earlier
clusters are positive/comparison controls selected from archived text reviews,
not using new scores. Their descriptive cluster annotations do not label every
member. Keep fit identity in every membership; IDs do not transfer across fits.

Reuse the frozen paired GPT model and existing scores where available. Score
additional unique documents once with exactly the same tokenizer, normalization,
128-token target segments, all tails and EOS. Mark training-pool documents and
domains, and report a sensitivity excluding training-pool domains. Earlier spam
clusters can overlap training, so they cannot establish unseen-family accuracy.

Use the frozen Gemma revision/prompt and full, whitespace-normalized source
texts, nonoverlapping exactly 128-content-token chunks, dropping incomplete
tails. Independently embed chunks in float32. Primary document statistic is
mean adjacent cosine distance, larger = more salad-like. Preserve content-only
pooling as a control, adjacent-distance q90 as secondary, chunk count and tail
coverage. Documents shorter than two chunks have no coherence score: keep them
in GPT-only results and report missing coverage explicitly. No truncation cap.

Show common-scale per-cluster ECDFs, histograms and GPT/coherence scatterplots;
overlay archived individual writing reviews only where these exist. Summarize
medians, q90/q95, spread, length correlations, and domain-balanced means. Compare
GPT and coherence on identical eligible documents. Repeat summaries excluding
training-pool domains and requiring at least four chunks. Treat cluster-level
AUCs for median/q90 summaries as retrospective diagnostics only: few selected
clusters, topic/selection confounding and incomplete quality labels preclude a
validated contamination detector. No mixture component is assigned a quality.

Save source/config/code hashes, pinned revisions, seed42, frozen memberships,
full source texts, chunks, embeddings, per-document scores and cluster summaries
as Parquet; metadata/checks as JSON. Start with a small inference pilot, verify
batch invariance and agreement with the earlier 128-token pilot, then complete
the fixed cohort. Canonical labels, model weights and retention stay unchanged.

Post-hoc analysis added after the first result: chunk-distance IQR ranked all
seven mixed clusters above the seven coherent-reviewed comparisons. Check the
narrower four-to-seven-chunk document stratum before interpreting that result.
Report this separately from the prespecified >=four-chunk sensitivity, including
sample counts. Preserve original design/code snapshots. Histogram layout and
shared bin edges are corrected after visual inspection; numeric scores remain
unchanged.

Commands (existing dependencies; use a new output directory for a new design):

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -m unittest discover -s experiments/seo -p test_profile_cluster_coherence.py -v
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/profile_cluster_coherence.py prepare
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/profile_cluster_coherence.py run --pilot
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/profile_cluster_coherence.py run
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/profile_cluster_coherence.py analyze
```
