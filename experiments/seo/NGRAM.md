# SentencePiece language-model classifier

`train_ngram.py` trains separate KenLM language models on good text and word
salad, sharing one SentencePiece tokenizer. The score is mean good-text loss
minus mean word-salad loss, in bits per token including EOS. Higher scores are
more salad-like. This is a binary experiment; `not_word_salad` does not imply
good content or absence of unwanted promotion.

Use `uv sync --group ngram`. Training also needs KenLM 0.3.0's `lmplz` and
`build_binary` programs, built from the source distribution pinned in `uv.lock`.
The Python package alone supplies querying, not those programs. With CMake,
a C++ compiler and Boost development libraries installed:

```bash
cmake -S /path/to/kenlm-0.3.0 -B artifacts/tools/kenlm-0.3.0/build \
  -DCMAKE_BUILD_TYPE=Release -DENABLE_INTERPOLATE=OFF -DBUILD_TESTING=OFF
cmake --build artifacts/tools/kenlm-0.3.0/build --target lmplz build_binary -j 4
```

The current checkout already has these tools under `artifacts/tools`.
Their exact binary hashes are recorded in the run manifest. Alternate binary
locations can be supplied with `--lmplz` and `--build-binary`.

```bash
uv run --group ngram python experiments/seo/train_ngram.py prepare \
  --output artifacts/seo-classifier/ngram-sentencepiece-v1
uv run --group ngram python experiments/seo/train_ngram.py train \
  --output artifacts/seo-classifier/ngram-sentencepiece-v1
uv run --group ngram python experiments/seo/train_ngram.py evaluate \
  --output artifacts/seo-classifier/ngram-sentencepiece-v1
uv run --group ngram python experiments/seo/train_ngram.py score \
  --output artifacts/seo-classifier/ngram-sentencepiece-v1
uv run --group ngram python experiments/seo/report_ngram.py shuffle \
  --output artifacts/seo-classifier/ngram-sentencepiece-v1
uv run --group ngram python experiments/seo/report_ngram.py report \
  --output artifacts/seo-classifier/ngram-sentencepiece-v1
```

Use a new output directory for another experiment. Preparation preserves the
existing Gemma classifier domain partitions and excludes all archived writing
audit domains from fitting and calibration. It checks held-out normalized exact
and approximate near copies before selecting training corpora. A shared 4,096
piece BPE tokenizer is trained only on the labeled training classes, with byte
fallback. Normalization is NFKC, lowercase and collapsed whitespace. Complete
documents are scored; URLs and metadata are not features.

Compare orders 3/5 across equal-byte labeled corpora, a larger good-text
reference, and training-only classifier-prediction augmentation. The last two
share their good reference, so their difference isolates adding predictions.
All existing annotations take precedence over predictions. Each LM has the
same explicit vocabulary prior: one single-token sentence per ordinary
SentencePiece ID. This prevents asymmetric unknown-token handling. KenLM uses
its documented discount fallback when count-based estimates are invalid;
these events are archived in each model log. Temporary line-oriented files are
deleted after fitting; persistent datasets and scores use Parquet.

Select a configuration by validation average precision. Fit diagnostic decision
thresholds on validation only. Archived writing observations and test labels
never select models or thresholds. The word-shuffling check is exploratory and
does not change the classifier. Most labels are propagated and domain separation
does not ensure independence of generator families; the writing audit is a
known, targeted sample conditioned on Gemma retention.

To score new documents with the selected saved pair, provide a Parquet file
with `sample_id` and `text` columns. Optional `doc_id`/`original_id` columns are
preserved. This needs the Python packages and saved models, not the build tools:

```bash
uv run --group ngram python experiments/seo/train_ngram.py predict \
  --output artifacts/seo-classifier/ngram-sentencepiece-v1 \
  --input artifacts/new-documents.parquet \
  --predictions artifacts/new-document-lm-scores.parquet
```

The result includes both LM losses, their difference, token count and a binary
prediction. Scores are not calibrated probabilities. The experiment's
`pool_scores.parquet` additionally preserves all compared model-pair scores
and unigram baselines for within-cluster analysis. No predictions are written
into the canonical label store or used to change the retained dataset.

The first run selected a labeled-only salad 3-gram with the larger good
reference: test precision 97.1%, recall 87.7% (100/114 salads; 3/2,203 good flags).
It catches 23/47 archived residual word salads with 0/276 coherent flags. The
separate augmented 3-gram catches 28/47 with two coherent promotional flags,
including four download salads. Neither resolves anime/dating stitching.
See the run's `report.md` for per-cluster results, vocabulary/order diagnostics,
source provenance and limitations.

Focused checks:

```bash
uv run --group ngram python -m unittest discover \
  -s experiments/seo -p test_train_ngram.py
```

Method references: [Moore–Lewis cross-entropy selection](https://aclanthology.org/P10-2041/),
[CCNet](https://aclanthology.org/2020.lrec-1.494.pdf),
[KenLM estimation](https://kheafield.com/code/kenlm/estimation/), and
[SentencePiece](https://github.com/google/sentencepiece).
