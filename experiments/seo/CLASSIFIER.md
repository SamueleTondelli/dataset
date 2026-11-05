# Embedding classifier

Small PyTorch FFN with three outputs, using saved document embeddings directly.
The original defaults use multilingual E5-small (384D); the Gemma experiment
uses the pinned EmbeddingGemma 2 vectors (768D). No extra dependencies are needed.

```bash
uv run --locked --group embeddings python experiments/seo/train_classifier.py train \
  --output artifacts/seo-classifier/ffn-v2
uv run --locked --group embeddings python experiments/seo/report_classifier.py \
  artifacts/seo-classifier/ffn-v2
```

Training snapshots `labels.parquet`, excludes labels outside the three classes,
and joins embeddings by document ID with a sample-ID cross-check. All selected
labels are regular labels. Domains remain together in fresh stratified
60/20/20 train/validation/test partitions; the saved labeling split is preserved
as provenance. All original evaluation domains remain reserved, including their
regularly labeled stage 1 cluster members, so the 80-document future review
queue remains separate from fitting and model selection.

The grid has 48 FFNs: `[128]` / `[256,128]` hidden units, learning rate
0.001 / 0.003, dropout 0 / 0.3, weight decay 0.0001 / 0.01, and loss weighting
none / square-root inverse class frequency / inverse class frequency. Three
linear softmax references use the same weight choices. AdamW, ReLU, batch size
256, maximum 100 epochs and patience 15 are fixed. Validation macro F1 selects
the checkpoint; validation log loss breaks ties. The selected configuration is
repeated with two extra seeds, without selecting a model using test results.

The default uses CUDA. For a small smoke run, add
`--trials 4 --epochs 3 --patience 2 --repeat-seeds` and use a new output path.
For CPU execution, add `--device cpu`. Output directories must be new.

Predict on another compatible embedding dataset:

```bash
uv run --locked --group embeddings python experiments/seo/train_classifier.py predict \
  --checkpoint artifacts/seo-classifier/ffn-v2/model.pt \
  --embeddings artifacts/seo-embeddings/replication-embeddings-v2/embeddings.parquet \
  --output artifacts/seo-classifier/new-predictions.parquet
```

The embedding file must contain `original_id`, `sample_id` and the fixed-size
`embedding` column. Its adjacent `manifest.json` must identify the same pinned
model, prefix and pooling. Train/predict do not change annotations or filter data.

Read the run's `report.md`, confusion plot and results by label origin. Whole
cluster/domain assignments and jointly discovered clusters limit how much this
benchmark says about new spam families. The small individually reviewed test
subset is a diagnostic, not a precise estimate. Probabilities are uncalibrated.

Focused checks:

```bash
PYTHONPATH=experiments/seo uv run --locked --group embeddings python -m unittest experiments/seo/test_train_classifier.py
```

Provenance: the input corpus is FineWeb2 `ita_Latn/train`, revision
`af9c13333eb981300149d5ca60a8e9d659b276b9`, derived from Common Crawl.
The [FineWeb2 dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
lists ODC-By 1.0 and Common Crawl terms. The
[pinned embedding model card](https://huggingface.co/intfloat/multilingual-e5-small/blob/614241f622f53c4eeff9890bdc4f31cfecc418b3/README.md)
lists MIT. The classifier checkpoint contains only the classification head.

## Filter and recluster the 100k working pool

Apply the selected seed-42 model by maximum **raw logit**, keeping only good text:

```bash
uv run --locked --group embeddings python experiments/seo/filter_classifier.py filter \
  --output artifacts/seo-filtering/ffn-v2-100k
uv run --locked --group embeddings python experiments/seo/replicate_clusters.py analyze \
  --embeddings artifacts/seo-filtering/ffn-v2-100k/retained/embeddings.parquet \
  --joint --output artifacts/seo-embeddings/filtered-ffn-v2
uv run --locked --group embeddings python experiments/seo/filter_classifier.py compare \
  --filtered artifacts/seo-filtering/ffn-v2-100k \
  --clustering artifacts/seo-embeddings/filtered-ffn-v2 \
  --plot --output artifacts/seo-embeddings/filtered-ffn-v2-comparison
```

All output directories must be new. The filter writes two disjoint partitions
with original text/vectors unchanged, plus decisions for every document. There
is no confidence threshold or manual-label override. Annotations are not changed.
For a small inference check use `--limit 512`; for a clustering smoke run add
`--limit 250` to `replicate_clusters.py analyze` (per original A/B subset).

Clustering refits the frozen PCA67 and UMAP10 settings, with two UMAP seeds.
Comparison matches exact retained IDs back to the old fit, records family
removal and seed stability, and optionally fits a new retained-only 2D display.
Catalog descriptions come from old cluster overlaps, not new quality labels.

## Gemma retraining after the loan review

The exhaustive user review of Gemma pilot cluster 5 lists 33 good document IDs;
the other 63 members are word salad. Import these as individual regular labels
in the existing label store, preserving all other decisions and reserved domains:

```bash
uv run --locked --group embeddings python experiments/seo/update_loan_labels.py \
  --cluster artifacts/seo-embeddings/gemma2-10k/report/loan_word_salad_cluster_5.parquet \
  --good-ids artifacts/seo-embeddings/gemma2-10k/report/loan_good_samples.txt \
  --output artifacts/seo-labeling/loan-review-gemma2-v1
uv run --locked --group embeddings python experiments/seo/embed_gemma.py \
  --output artifacts/seo-embeddings/gemma2-100k --batch-size 32
uv run --locked --group embeddings python experiments/seo/train_classifier.py train \
  --embeddings artifacts/seo-embeddings/gemma2-100k/embeddings.parquet \
  --split-reference artifacts/seo-classifier/ffn-v2/labeled_embeddings.parquet \
  --output artifacts/seo-classifier/ffn-gemma2-v1
uv run --locked --group embeddings python experiments/seo/report_classifier.py \
  artifacts/seo-classifier/ffn-gemma2-v1
uv run --locked --group embeddings python experiments/seo/filter_classifier.py filter \
  --embeddings artifacts/seo-embeddings/gemma2-100k/embeddings.parquet \
  --checkpoint artifacts/seo-classifier/ffn-gemma2-v1/model.pt \
  --output artifacts/seo-filtering/ffn-gemma2-v1-100k
uv run --locked --group embeddings python experiments/seo/cluster_embeddings.py \
  --embeddings artifacts/seo-filtering/ffn-gemma2-v1-100k/retained/embeddings.parquet \
  --output artifacts/seo-embeddings/gemma2-filtered-100k-clusters --plot
```

The label import snapshots the before/after store and reviewed evidence; output
directories for the import, training and filtering must be new. Embedding and
clustering resume from verified/configuration-matched checkpoints. Reducing only
the embedding batch size preserves verified completed blocks in a new checkpoint
directory and records the earlier execution parameters; model/text settings must
match. Batch 32 is the default for the 8GB RTX 3070. For an
embedding smoke check, use a different output directory and `--limit 96`.

Full-pool embedding reuses the verified 10k Gemma pilot rows and embeds the
remaining 90k original documents, including E5-rejected documents. It preserves
the pilot's task prompt, pinned revisions, E5-tokenizer chunk boundaries and
complete-text aggregation; its model license is Apache-2.0. FineWeb2 provenance
and dataset license are inherited from the frozen source manifest.

The reference split keeps previously labeled domains in their prior classifier
partitions. New domains are assigned from the seed/domain SHA256 modulo five:
0 test, 1 validation, otherwise training. The original evaluation-domain holdout
is still excluded. The same 51-trial grid and diagnostic seeds are used.
Changing both the encoder and labels prevents attributing score changes solely
to the embedding model.

For a matched comparison, also restrict the original 10k Gemma pilot to the new
retention mask and run `cluster_embeddings.py` on that subset, with its adjacent
manifest. `report_gemma_filter.py` combines this fit, the full retained fit,
classifier/filter runs and loan-review audit. Neither fit supplies new manual
quality labels. The full working pool and the smaller matched pilot have
different local cluster IDs.

## Audit confidence inside retained clusters

`audit_cluster_scores.py` keeps archived text review separate from classifier
scores, freezes a domain-separated discovery/confirmation plan, compares four
confidence statistics and tests a label-free score mixture. The current study
covers every loan/finance document in full-pool UMAP10 seed-42 cluster 139 and
a seeded sample of cluster 148. These IDs bind to that frozen fit.

```bash
uv run --locked --group embeddings python experiments/seo/audit_cluster_scores.py prepare \
  --output artifacts/seo-filtering/gemma2-cluster-score-audit-v1
uv run --locked --group embeddings python experiments/seo/audit_cluster_scores.py show \
  --output artifacts/seo-filtering/gemma2-cluster-score-audit-v1 --start 0 --end 20
```

The reader hides scores, previous labels and phase. Save descriptive writing
annotations with `save_batch`, then freeze the review hash/status in the run
manifest before `analyze`. The frozen statistical protocol is recorded at
preparation. Coherent promotion is distinguished from content-bearing prose;
neither it nor an organized archive is automatically word salad. These audit
observations do not change `seo-labeling/joint-100k/labels.parquet`.

```bash
uv run --locked --group embeddings python experiments/seo/audit_cluster_scores.py analyze \
  --output artifacts/seo-filtering/gemma2-cluster-score-audit-v1
uv run --locked --group embeddings python experiments/seo/audit_cluster_scores.py export \
  --output artifacts/seo-filtering/gemma2-cluster-score-audit-v1
```

The export is an experimental score-only quarantine of the frozen loan group,
with source text and annotations joined for inspection. It does not apply a
new global filter. The current cutoff is good-minus-word logit margin <0.946;
its confirmation result is 13/13 word-salad flags and 0/44 coherent flags.
Inspect `findings.md` for small-sample limits, missed stitching, probability
saturation and failed transfers before using the cutoff elsewhere.

`transfer_cluster_scores.py prepare --root ...` froze a follow-up median/MAD
normalization and selected 40 new domains from cluster 148, excluding the
initial-audit and classifier-fitting domains. After a separate blinded writing
review, `evaluate --root ...` recorded its untouched fresh-test outcome. The
normalized rule flagged one word-salad page and nine coherent pages, including
four content-bearing pages; it is not suitable for automatic global rejection.

Focused score-gating checks:

```bash
PYTHONPATH=experiments/seo uv run --locked --group embeddings python -m unittest \
  experiments/seo/test_audit_cluster_scores.py
```

## Distributions fitted independently within clusters

`profile_cluster_logits.py` profiles the frozen retained Gemma UMAP10 seed-42
clusters using `logit_good_text - logit_word_salad`. Each cluster independently
selects one, two or three Gaussian components by BIC; there is no shared cutoff.
`analyze_cluster_distributions.py` compares raw and `log1p` margins, bootstrap
stability and separate descriptive writing audits. It produces an offline
all-cluster histogram gallery and plots with inspected writing types overlaid.

```bash
uv run --locked --group embeddings python experiments/seo/profile_cluster_logits.py profile \
  --output artifacts/seo-filtering/gemma2-cluster-distributions-v1
uv run --locked --group embeddings python experiments/seo/profile_cluster_logits.py prepare \
  --output artifacts/seo-filtering/gemma2-cluster-distributions-v1 \
  --clusters 4 22 56 84 103 140 198 200 204 228 245 252
uv run --locked --group embeddings python experiments/seo/profile_cluster_logits.py show \
  --output artifacts/seo-filtering/gemma2-cluster-distributions-v1 --start 0 --end 18
# Read the shuffled score-hidden samples, save descriptive writing_audit.parquet,
# and freeze review_audit_sha256 in the run manifest before joining scores.
uv run --locked --group embeddings python experiments/seo/analyze_cluster_distributions.py \
  --output artifacts/seo-filtering/gemma2-cluster-distributions-v1
uv run --locked --group embeddings python -m unittest discover \
  -s experiments/seo -p test_profile_cluster_logits.py
```

The run profiles 279 clusters and combines 108 new reviews with 220 prior ones.
Raw-margin component assignments separate the inspected loan/download spam,
but a stable component also captures coherent news and fails on mixed dating
scrapes. A log transform reveals additional useful low-score groups and also
creates false separations in coherent material. Inspect the run's `report.md`
for the full results and sampling limits. Components are exploratory candidates,
not classifier labels or new keep/drop decisions; canonical labels are unchanged.
Use a new output directory for a new run.
