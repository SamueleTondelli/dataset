# Compare E5 and EmbeddingGemma 2

Use the current E5-FFN-retained pool, sample the same documents for both encoders,
and hold the text chunks and clustering settings fixed. This comparison uses
Google's EmbeddingGemma **2**, not the older `embeddinggemma-300m` release.

```bash
uv run --locked --group embeddings python experiments/seo/compare_gemma.py prepare \
  --run artifacts/seo-embeddings/gemma2-10k --size 10000
uv run --locked --group embeddings python experiments/seo/compare_gemma.py benchmark \
  --run artifacts/seo-embeddings/gemma2-10k --batch-size 32
uv run --locked --group embeddings python experiments/seo/compare_gemma.py embed \
  --run artifacts/seo-embeddings/gemma2-10k --batch-size 32
uv run --locked --group embeddings python experiments/seo/compare_gemma.py cluster \
  --run artifacts/seo-embeddings/gemma2-10k
uv run --locked --group embeddings python experiments/seo/compare_gemma.py report \
  --run artifacts/seo-embeddings/gemma2-10k
```

Prepare needs a new run directory. Embedding resumes verified 1,000-document
checkpoints using the same arguments. No additional dependencies are needed.
The first run downloads the official checkpoint into the ignored local HF cache.

Gemma uses its text-only 271M-parameter backbone and full 768D output, native
Transformers support, the released learned projection, mean pooling and L2
normalization. Inference uses bfloat16 on a compatible CUDA GPU, float32 elsewhere;
float16 is unsupported by this model. The clustering prompt is
`task: clustering | query: `. Its revision is pinned in the script and manifest.
See the [official model card](https://huggingface.co/google/embeddinggemma-2).

To control document aggregation, Gemma receives the exact same decoded chunks
as the existing E5 vectors: 384 tokens of the pinned E5 tokenizer. Both methods
normalize each chunk and take a reference-token-weighted document mean, followed
by L2 normalization. All text is included. Chunk and token counts are checked
against E5. This tests an encoder/prompt swap under the existing chunking recipe;
it does not test Gemma's longer-context advantage.

The source-stratified sample and seed are saved. Clustering fits PCA67 and UMAP10
separately for each encoder on identical IDs, with the previous HDBSCAN settings
and two UMAP seeds. Reported changes include cluster counts, neighbor overlap,
seed stability, cross-model membership matches, and archived review examples.
Each encoder has a separate 2D display. Colors and cluster IDs are local.

The current pool was selected by the E5 classifier, so conclusions are conditional
on that selection. New Gemma vectors cannot be used with the E5 FFN. No further
filtering or new classifier labeling is performed. The model card claims broad
multilingual coverage without listing Italian-specific training coverage; this
experiment measures behavior on Italian directly.

Focused checks:

```bash
uv run --locked --group embeddings python -m unittest experiments/seo/test_embed_cluster.py
PYTHONPATH=experiments/seo uv run --locked --group embeddings python -m unittest experiments/seo/test_compare_gemma.py
```
