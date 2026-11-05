# Semantic stability under text perturbation: proposed follow-up

Status: first pilot completed. Design below was recorded before execution.

The pilot used the two full dating examples plus54 sentence-aligned passages
(27 reviewed salads/27 coherent) across mixed clusters and coherent controls.
Five methods, removal10/25/50%, eight repeats, standard/content-only pooling;
6,720 altered inputs and56 originals. Float32 inference passed PAD/batch
invariance checks, and five focused tests passed.

At25%, contiguous-span movement gives AUC.779 (macro-cluster.804); sentence
movement gives.723 and sentence variant dispersion.760. Random word deletion,
MASK and PAD movement give about.62. The two motivating equal-length passages
have sentence-deletion similarity.9723 (salad) versus.9862 (coherent), consistent
with the hypothesis. Broader results are heterogeneous: sentence deletion is
promising on the seven reviewed dating pages but weak on downloads. This is
evidence for further study, not a validated filter.

Results and provenance: `artifacts/seo-filtering/gemma-semantic-stability-v1`.
`labeling_features.parquet` retains the original GPT score alongside all
perturbation features for the54 IDs; canonical labels were not changed.

Reproduce using the existing embedding dependencies and locally cached pinned
encoder/tokenizer (use a fresh output directory for a repeat):

```bash
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python -m unittest discover -s experiments/seo -p test_perturb_embeddings.py -v
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/perturb_embeddings.py prepare
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/perturb_embeddings.py run --limit-units 4
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/perturb_embeddings.py run
uv --cache-dir /tmp/dataset-uv-cache run --no-sync python experiments/seo/report_semantic_stability.py
```

Retain the paired GPT raw losses/difference for further filtering and labeling
as a complementary signal. The dating examples show a remaining failure mode:
grammatical fragments with unrelated semantics, also potentially outside dating.
No new global rejection threshold or label-store change is authorized by this note.

Hypothesis: coherent paragraphs may retain a similar embedding after partial
content removal, whereas semantically heterogeneous stitching may produce greater
variation across retained subsets. This tests redundancy/topic concentration as
well as coherence, and the direction of the effect remains empirical. Random
word removal can leave a salad's topic mixture almost unchanged; coherent
multi-topic material can also move substantially.

The project uses google/embeddinggemma-2 revision
f9972ac22e696a105c482202646979e33e4b5a1e with the clustering prompt
`task: clustering | query: `. Its locally cached tokenizer was checked:

- `pad_token = <pad>`, ID0.
- `mask_token = <mask>`, ID4.
- Tokenizing either literal `prima <pad> dopo` or `prima <mask> dopo` produces
  attention-mask ones at the inserted special token. Literal insertion does
  not hide that position automatically.

Perturbations to compare:

1. Delete whole words or contiguous spans and tokenize the resulting text.
2. Hide selected content-token IDs with PAD0 plus attention-mask0, and exclude
   the same positions from mean pooling. Retain original position IDs to study
   content removal with fixed token positions. Protect prompt/BOS/EOS. This is
   distinct from compact deletion, which changes positional distances.
3. Replace selected content IDs with MASK4, retaining attention-mask1. This is
   a visible-placeholder experiment, not removal. Token availability does not
   establish a documented denoising/stability guarantee for embedding inference.
4. Drop/resample whole sentences or sentence spans. This changes topic mixtures
   more directly while avoiding broken subword fragments in retained sentences.

Use repeated seeded variants and several removal fractions; compare cosine
distance from the original and pairwise distances among variants. Keep the
task prompt, model revision, retained-token budget and pooling rule fixed.
The existing production vectors average 384-E5-token chunk embeddings, which
can suppress variation. Start with individual paragraphs/frozen chunks and
report document aggregation separately. Include matched-length coherent lists,
multi-topic writing and other reviewed salad families; the two dating examples
are mechanism probes, not enough to validate a detector.

Sources: [released tokenizer configuration](https://huggingface.co/google/embeddinggemma-2/blob/main/tokenizer_config.json),
[model pooling documentation](https://huggingface.co/google/embeddinggemma-2/blob/75c274c824f336ceab700681334ea7f15c71edb5/embedding_gemma2_documentation.md).
Project implementation: `compare_gemma.py` and `embed_cluster.py`; masking must
affect both encoder attention and the mask-aware final mean pool.
