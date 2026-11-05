# Supervised fastText classifier

Train from complete archived text with the exact label snapshot and registrable-domain
train/validation/test partitions of `ffn-gemma2-v1`. The three classes remain
`word_salad`, `legible_bad`, `good_text`. The original evaluation domains stay reserved.
No pretrained embeddings, URL fields, cluster IDs or other metadata enter the model.

```bash
uv run --locked --group fasttext python -m unittest \
  experiments/seo/test_train_fasttext.py experiments/seo/test_report_fasttext.py -v
uv run --locked --group fasttext python experiments/seo/train_fasttext.py train \
  --train-limit 200 --epochs 3 --trials 3 --repeat-seeds \
  --output artifacts/seo-classifier/fasttext-smoke
uv run --locked --group fasttext python experiments/seo/train_fasttext.py train \
  --output artifacts/seo-classifier/fasttext-v1
uv run --locked --group fasttext python experiments/seo/report_fasttext.py \
  artifacts/seo-classifier/fasttext-v1
```

Use new output directories. Where the default uv cache is read-only, prefix commands
with `UV_CACHE_DIR=/tmp/dataset-uv-cache`. Generated data/models stay under ignored
`artifacts/`; source inputs and annotations are preserved.

The eight configurations cross learning rates 0.3/1.0 with unigrams, bigrams,
trigrams, and bigrams plus within-word character n-grams of lengths 3–5. Fixed:
64 dimensions, 200,000 hash buckets, minCount=2, softmax, 25 epochs, no class
weighting, no pretrained vectors. Validation macro F1 selects the model; log loss
breaks ties. The selected configuration is repeated with seeds 43/44; their test
results never change selection.

Text is Unicode NFKC-normalized, lowercased and split into Unicode words and separate
punctuation, preserving order and accents. Controls/whitespace are collapsed, and
fastText label/EOS strings are neutralized. There is no truncation. Canonical data,
normalized training text and predictions are Parquet; fastText's required text
training file exists only temporarily. Run metadata, hashes, configurations,
dependency versions and data counts are JSON. The source is FineWeb2
`ita_Latn/train` at `af9c13333eb981300149d5ca60a8e9d659b276b9`, under ODC-By 1.0
and Common Crawl terms; fastText is MIT. No synthetic data is used.

The pinned fastText 0.9.3 matrix initialization uses fixed tenths of the allocation;
low thread counts can leave memory uninitialized. Use its default of 12 threads.
Fixed seeds/order do not make Hogwild updates deterministic; the repeated seeds
measure training variation. Raw logits are the trained softmax output matrix times
the supervised sentence vector. A focused check compares these with native
fastText predictions. This avoids the upstream NumPy-2 scalar-prediction bug and
preserves margins even when probabilities saturate.

`report_fasttext.py` evaluates the 328 archived writing observations retrospectively,
with a separate subset excluding all fitting/validation domains and exact normalized
fitting texts. They never enter training or selection. It reports word-salad argmax,
any-non-good argmax, raw-margin AUC, a cutoff frozen on canonical validation at <=1%
non-word flags, results by cluster, feature ablations, repeat seeds, and an
inference-only word-order shuffle. Audits are subjective, targeted/score-stratified,
and conditioned on Gemma retention, so they are not a corpus-purity estimate or a
fresh blind benchmark. Coherent promotion is distinguished from substantive text.

The first full run selected word trigrams at lr=1.0. Test macro F1 was 0.9277
(repeat seeds 0.9308/0.9289), versus Gemma's 0.9418. On unseen-domain audit pages,
it caught 17/42 word salads and flagged 5/236 coherent pages as word salad;
all 17 catches were loans. It missed all 21 non-loan word salads. Trigrams reduced
coherent false flags relative to unigrams (5 versus 20) but did not establish broad
structural transfer. Margin AUC was 0.836 versus Gemma's 0.846. The validation-only
margin cutoff did not transfer usefully (0/42 caught, 2/236 coherent flags).

Predict on another compatible raw-text Parquet file:

```bash
uv run --locked --group fasttext python experiments/seo/train_fasttext.py predict \
  --model artifacts/seo-classifier/fasttext-v1/model.bin \
  --samples artifacts/seo-embeddings/replication-samples/sample_inputs.parquet \
  --output artifacts/seo-classifier/fasttext-v1/full_predictions.parquet
```

Input columns: `original_id`, `sample_id`, `text`. Output includes all three raw
logits, probabilities and the maximum-logit class; an adjacent JSON records input,
model and output checksums. Prediction does not filter the corpus or change labels.

References: [supervised tutorial](https://fasttext.cc/docs/en/supervised-tutorial.html),
[fastText source](https://github.com/facebookresearch/fastText).
