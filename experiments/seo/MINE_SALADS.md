# First cluster-guided salad mining round

Design fixed before scoring new clusters, 2026-11-04. User authorized finding
candidate clusters, extracting word-salad documents and adding them to the
classifier training dataset. This round does not retrain the classifier or
apply corpus filtering.

Use all 279 assigned clusters in the frozen retained Gemma seed42 fit. Sample
32 documents per cluster by seeded SHA256 order (all members if fewer). Compute
frozen paired GPT and full 128-token adjacent Gemma coherence scores. Nominate
the union of the top six previously unprofiled clusters by GPT q90 and top six
by coherence q90. Preserve complete rankings, coverage and length summaries;
these are review priorities, not calibrated contamination probabilities.

Score all members of nominated clusters, capped at a deterministic 600 members
for a cluster larger than600. Reuse existing document scores, record any cap.
Use within-cluster GPT/coherence ranks to nominate distinct-domain training
documents from both tails. Include middle/low-score controls to interpret local
scores. Review actual archived writing, distinguishing readable promotion,
functional lists and extraction debris from unrelated stitching/word salad.
Save all judgments, including negatives and uncertainty. Scores alone never
become canonical gold labels in this round.

Add individually confirmed salads only to training-eligible domains. Preserve
the original reserved evaluation split and the FFN reference train/validation/
test domain partition, including deterministic assignments of new domains.
Protect existing document/domain decisions and explicit user decisions; allow
an individual assistant decision to supersede an assistant-propagated cluster
label. Do not change good/legible_bad/uncertain review outcomes into canonical
labels automatically. Back up the label store, use its locking/atomic state
interface, save before/after hashes, per-row changes and training examples in
Parquet with reviewer/rationale/scores/model/source provenance. Labels added
after model-guided discovery are training data, not independent evaluation.

Local sources and frozen model revisions/licenses are inherited from
cluster-gpt-coherence-v1. No synthetic text or paid compute. Small inference
check first; resume from hashed shards. Record meaningful results locally in
Flywheel.
