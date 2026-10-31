# Three-class labeling

The assistant labels clusters in step 1. The domain and document screens are
for your manual labeling in steps 2 and 3.

```bash
uv run --locked python experiments/seo/labeling_app.py serve
```

- Domains: <http://127.0.0.1:8765/domains>
- Documents: <http://127.0.0.1:8765/documents>

The domain screen shows three full archived articles side by side. Each article
scrolls independently; narrow screens stack them. Choose a class with a button
or keys 1/2/3. Saving opens the next domain or document automatically. Use Undo
last for a mistake. Options contains the rubric, top-domain count (default 5),
and document sample controls. “Show 3 other articles” offers more domain context.
Mixed/unsure and skipped items receive no class and leave the current queue.

## Labels and saving

All current labels and review progress live in one file:
`artifacts/seo-labeling/joint-100k/labels.parquet`.
It is updated atomically after each decision. Stop and restart the same command
to resume; completed items are excluded from the queue. No export step is needed.
The CLI `export` command simply saves this same file and prints its location.

The file has one row per document in the frozen 100k working pool. It includes
`doc_id`, `label`, `decision`, `source`, reviewer, note, timestamp and sampling
metadata. Join `doc_id` to the prepared `documents.parquet` for the full text.
Parquet metadata stores current domain/cluster/document decisions and the last
undo action, so they stay together with the labels. Existing annotation files
are imported on first launch and left unchanged; subsequent sessions use only
`labels.parquet` for annotation state.

Stage 1 assignments are regular labels, in the same column as later decisions.
There are no strength levels or conflict-based eligibility rules. Individual
document decisions override domain decisions, which override cluster decisions.
A mixed/unsure/skip decision explicitly leaves its scope unclassified. Undo
restores the previous decision. All cluster members receive their stage 1 label,
including members in the previously reserved evaluation sample.

The existing train/evaluation domain split remains as sampling metadata. It no
longer prevents cluster labels from being assigned. A classifier evaluation
should use individually checked documents, since the evaluation sample can now
contain cluster-assigned labels.

## Classes and initial labels

- `word_salad`: nonsense, mangled language, keyword soup or unrelated fragments.
- `legible_bad`: readable SEO/spam, unwanted promotion or low-value templated copy.
- `good_text`: useful coherent articles, discussion, reference and other substantive text.

Judge content quality rather than rejecting a topic by itself. The rubric is
editable in Options.

| Class | Stage 1 clusters | Documents |
|---|---|---:|
| Word salad | 0, 1, 35, 36, 47 | 503 |
| Legible but bad | 186, 187 | 285 |
| Good text | 6, 7, 12, 16, 17 | 984 |

These 1,772 starter labels came from representative, boundary and random example
review (83 distinct archived examples, reviewed through excerpts). They are
cluster assignments, not an estimate of cluster purity. Sports/weather dominate
the good starter labels; later manual reviews should broaden the examples.

Domain labels apply to the exact normalized hostname (`www.` variants combined)
across the working pool. The three articles can include additional pages from
the larger saved baseline. For a mixed site, use Mixed and label documents
individually. Top domains are selected per non-seeded cluster, deduplicated;
Options lets you increase N. The queue retains the original training-domain
selection. Document review starts from the existing deterministic 400-document
sample, stratified by clustered/unclustered and train/evaluation split. Extending
it preserves earlier samples. Inclusion probabilities and weights are saved.

Raw inputs remain unchanged. The server binds to `127.0.0.1`, renders archived
content as inert text, and makes no external requests. To use a different
prepared workspace, put `--workspace PATH` before `serve`.

Focused checks (temporary fixtures, no real manual labels):

```bash
RUN_LOCAL_HTTP_TESTS=1 PYTHONPATH=experiments/seo uv run --locked python -m unittest experiments/seo/test_labeling_app.py
```
