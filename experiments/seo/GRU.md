# Paired GRU language models

`train_gru.py` trains independent good-text and word-salad next-token GRUs,
reusing the exact frozen SentencePiece tokenizer and prepared Parquet corpora
from `ngram-sentencepiece-v1`. Score is mean H_good minus H_salad in bits per
token, including one EOS per document. Larger scores are more salad-like.

The original domain partitions, reserved domains, 288 excluded writing-audit
domains and approximate copy controls are inherited unchanged. The source
manifest, dataset hashes, tokenizer hash, source revision and licenses are
archived in the new manifest. No labels or corpus-retention decisions change.

Use `uv sync --group gru` for the dependencies. On this machine the existing
environment already supplies them. Preparation and focused checks:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/train_gru.py prepare
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -m unittest discover -s experiments/seo -p test_train_gru.py -v
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/train_gru.py smoke
```

The network uses a learned embedding, unidirectional GRU, hidden-to-embedding
projection and tied input/output embeddings. Dropout applies to input and
output activations and between GRU layers when there are two layers. The full
vocabulary softmax has no OOV asymmetry and needs no artificial vocabulary
sentences. See [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html).

All document targets, including EOS and short final segments, are retained.
Each nonoverlapping segment resets the hidden state and receives either BOS
or its actual preceding token. Training and inference use the same segmentation;
the model sees up to 128 or 256 inputs per segment, rather than an unbounded
document history. Padding is masked. Training samples shuffled segments without
replacement, repeating epochs as needed. No segment crosses a document boundary.

The predefined sweep starts with 12 settings on `gold_large_good`: learning
rates .001/.003/.01, batch sizes 16/32/64, context 128/256, dropout .1/.3,
weight decay 0/.01, hidden width 128/256/512, embedding width 128/256 and
one/two layers. These are one-factor contrasts around a common reference plus
a larger regularized model, not a full factorial search. AdamW, constant LR,
global gradient clip 1, FP16 autocast and loss scaling; seeds 42/43 for the
two independent LMs. No scheduler or warmup. GPU/cuDNN kernels may still
introduce platform-dependent numerical variation.

Successive halving uses cumulative **real target tokens per LM**: all 12 at
500k, top four at 2M, top two at 6M then 12M. The best architecture by validation
AP is also trained on `gold_balanced` and `augmented_balanced` at 6M/12M.
Final-minibatch overshoot is recorded. Every rung's model is archived, so an
earlier stopping point can win. Select validation AP, tie-break AUC then smaller
token budget. The complete non-audit validation set is used at every rung;
test and writing-audit labels are read for evaluation only after selection.
Freeze macro-F1 and <=1% validation good-FPR thresholds. This is a bounded
search, with no claim of global hyperparameter optimality or seed robustness.

Run the full sequence with:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -u experiments/seo/run_gru_sweep.py --output artifacts/seo-classifier/gru-sentencepiece-v1
```

The wrapper records `status.json`, runs tuning, then evaluates the frozen pair
on the domain-held-out test and archived writing audit. Its output can be
redirected to `sweep.log` and it can be launched as a detached user service.
`search.json` records the search; `sweep.parquet` records completed rungs;
`trials/` contains resumable optimizer states, rung weights, validation scores,
training token counts, timings, parameter counts and peak allocated GPU memory.
`classifier.json` freezes selection; root-level `.pt` files contain the winning
pair. `summary.json`, evaluation Parquets and audit Parquets contain results.

An interrupted tuning phase can be rerun with the same command. Completed rungs
are reused; an unfinished corpus resumes from its latest completed training
checkpoint (checkpoints are written at rung boundaries). Do not edit settings
in an existing run. Use a fresh output directory for a changed search. Full
100k-pool scoring is not part of this sweep.

Score new Parquet documents with `sample_id` and `text` columns:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/train_gru.py predict \
  --input artifacts/new-documents.parquet --predictions artifacts/new-gru-scores.parquet
```

Negative predictions mean `not_word_salad`, not a quality guarantee. Most fitting
and reference labels are propagated. Domain separation is not generator-family
separation, and the known targeted writing audit cannot establish corpus purity.

The first sweep completed in about 4.5 minutes on the RTX 3070. Validation
selected the augmented pair with embedding128/hidden256, one layer, LR .003,
batch32, context128, dropout .1, weight decay .01 and 12M targets per LM.
Test precision/recall: 95.4%/91.2% (104/114 salads, 5/2,203 good flags).
Test AP is .9110 versus .9470 for the selected n-gram; the archived harder audit
improves from 23 to 29/47 catches with coherent flags rising from zero to seven.
The result supports a recall tradeoff, not a clear replacement. See
`artifacts/seo-classifier/gru-sentencepiece-v1/report.md` for the full comparison.

Verify and regenerate the final report after a completed sweep:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/report_gru.py
```

Within-cluster analysis of the seven Gemma clusters with both coherent and
salad writing reviews, plus seven reviewed comparison clusters:

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/profile_gru_clusters.py
```

This scores all 3,785 members, preserves the 328 archived writing observations,
and saves per-cluster histograms, writing ECDFs, quantiles, rankings and score-only
mixture summaries under `artifacts/seo-filtering/gru-cluster-distributions-v1`.
It diagnoses local score scales and overlap; it does not fit writing-label
thresholds or apply a filter. Population scores mark GRU fitting exposure;
all writing-review domains remain excluded from fitting.
