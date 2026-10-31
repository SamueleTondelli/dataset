# Embedding classifier

Small PyTorch FFN with three outputs, using the existing multilingual E5-small
384-dimensional document embeddings directly. No extra dependencies are needed.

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
