# Small paired GPT-style language models

`train_gpt.py` replaces the paired GRUs with small decoder-only transformers
trained from scratch. It reuses the byte-identical 4,096-piece SentencePiece
tokenizer, tokenized Parquet corpora, document/domain partitions and audit-domain
exclusions. It trains independent good/salad LMs and retains H_good-H_salad
bits/token, including one EOS per document. No source text or labels change.

The custom PyTorch network uses pre-LayerNorm blocks, learned positions, causal
scaled-dot-product attention, a 4x GELU MLP, final LayerNorm and tied token/output
embeddings. Widths128/192/256, 1/2/4 blocks, and 128/256/512-token contexts keep
the search small (.74M–4.24M parameters per LM; exact counts in manifest).

Initialization is explicit: embeddings and ordinary linear weights N(0,.02),
all linear and LayerNorm biases zero, LayerNorm gains one. Each attention-output
and MLP-output projection uses N(0,.02/sqrt(2*number_of_blocks)) to account for
the two residual paths per block. The tied output matrix is the token embedding
parameter itself, initialized once. Sources: [GPT-2 residual initialization
implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py)
and [PyTorch2.9 causal SDPA](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html).
SDPA dropout is explicitly disabled during evaluation.

The base configuration has width192, two blocks, three heads, dropout.1,
AdamW peak LR.001, weight decay.1, batch32, context128. Fourteen settings compare
LR.0003/.001/.003, dropout0/.1/.2, weight decay.01/.1, batch16/32/64,
context128/256/512, shallower/deeper models and compact/larger width-depth pairs.
This is a bounded search around a reference, not a full factorial grid.

AdamW uses betas(.9,.95), eps1e-8, global gradient clip1 and FP16 dynamic loss
scaling. Weight decay applies to matrix weights, including tied embeddings,
but never to LayerNorm gains or biases. A token-based250k warmup is followed by
cosine decay to10% of peak LR at24M targets per LM. The horizon stays fixed across
successive-halving stages, so promotion resumes one continuous schedule.

All14 configurations start on gold_large_good at1M real target tokens/LM;
top6 continue to4M, top3 to12M, top2 to24M. The best validation architecture
also compares gold_balanced and augmented_balanced at12M/24M. That is29 paired
checkpoints across16 configurations. Corpus passes and minibatch overshoot are
recorded. Validation AP selects promotion/final model, tie AUC then lower budget.
Every stage's weights are retained so an earlier checkpoint can win. Seeds42/43
initialize the two independent LMs. Test/writing-audit labels never tune the model.

For direct comparison, document segmentation matches the GRU experiment: predict
every target once in nonoverlapping within-document segments, including tails
and EOS; first input is BOS or the real preceding token. Positions reset for
each segment. Right padding is loss-masked and cannot affect earlier causal
queries. This compares bounded local context, not an unbounded document model.

The inherited global validation thresholds are diagnostic comparison points.
Raw losses/scores are preserved for cluster-dependent analysis; no global or
cluster rejection policy is applied. The known targeted writing audit remains
descriptive, not independent threshold calibration.

Dependencies: `uv sync --group gpt`; current environment already has them.

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -m unittest discover -s experiments/seo -p test_train_gpt.py -v
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/train_gpt.py prepare
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/train_gpt.py smoke
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -u experiments/seo/run_gpt_sweep.py --output artifacts/seo-classifier/gpt-sentencepiece-v1
```

The wrapper runs tuning then freezes selection before test/audit evaluation.
`status.json` records running/completed/failed; `sweep.log` receives service
stdout/stderr. `search.json` freezes the search. `sweep.parquet`, `trials/`,
`classifier.json`, winning root-level `.pt` files, evaluation Parquets and
`summary.json` preserve the results. `manifest.json` contains source/tokenizer
hashes, initialization, parameter counts, optimizer settings and provenance.
Code/lock/config snapshots are archived under `inputs/`. Shared data, likelihood
accounting, metrics and checkpoint utilities live in `train_gru.py`; the GPT model,
optimizer and token schedule are passed explicitly, with GRU defaults preserved.

Rerun the wrapper to resume from completed stage checkpoints. Use a new output
directory if changing the model or search. No 100k-pool scoring is scheduled.
Score new Parquet documents (`sample_id`, `text`) after selection:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/train_gpt.py predict \
  --input artifacts/new-documents.parquet --predictions artifacts/new-gpt-scores.parquet
```

FineWeb2 ita_Latn revision af9c13333eb981300149d5ca60a8e9d659b276b9;
ODC-By1.0/Common Crawl terms. Original archived web text, no synthetic articles.
Most labels are propagated; domain separation does not prove generator-family
separation. Early pruning can miss slower learners; this single-seed search
does not establish globally optimal hyperparameters or training duration.

The first sweep finished in 9.16 minutes. Validation selected the augmented
pair with 1,701,120 parameters per LM: width192, two blocks, three heads,
context128, dropout.1, peak LR.001, weight decay.01, batch32 and 24M targets/LM.
Test AP .9163 (GRU .9110; selected n-gram .9470). The harder writing-audit AP
rose to .8098 (GRU .7488); the diagnostic threshold catches 26/47 salads and
flags 2/276 coherent pages. Local score scales and writing overlap remain.

Verify the finished run and reproduce its within-cluster analysis:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/profile_gru_clusters.py \
  --model artifacts/seo-classifier/gpt-sentencepiece-v1 \
  --output artifacts/seo-filtering/gpt-cluster-distributions-v1
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/report_gpt.py
```

The shared cluster profiler detects the model family from its manifest. It
scores the same 3,785 members and preserves the 328 writing observations; use
a new output directory when reproducing. Training results and verification are
under `artifacts/seo-classifier/gpt-sentencepiece-v1/report.md`; histograms,
ECDFs and cluster tables are under
`artifacts/seo-filtering/gpt-cluster-distributions-v1`.
