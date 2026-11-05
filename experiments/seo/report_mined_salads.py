"""Report the first cluster-guided mining round without treating selection as a benchmark."""

from collections import Counter
import html
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/dataset-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pyarrow.parquet as pq

from mine_cluster_salads import OUTPUT, PREVIOUS, UNIVERSE, HINTS, REFERENCE, DOCUMENTS, GPT
from perturb_embeddings import digest, save, write


def main():
    p = OUTPUT
    ranking = pq.read_table(p / 'cluster_ranking.parquet').to_pylist()
    candidates = [r for r in ranking if r['candidate']]
    members = pq.read_table(p / 'candidate_members.parquet').to_pylist()
    documents = {r['review_id']: r for r in pq.read_table(p / 'review_documents.parquet').to_pylist()}
    selection = {r['sample_id']: r for r in pq.read_table(p / 'review_selection.parquet').to_pylist()}
    decisions = pq.read_table(p / 'review_decisions.parquet').to_pylist()
    reviewed = [documents[r['review_id']] | selection[documents[r['review_id']]['sample_id']] | r for r in decisions]
    imported = json.loads((p / 'label_import/manifest.json').read_text())
    added = pq.read_table(p / 'label_import/added_labels.parquet').to_pylist()
    added_ids = {r['sample_id'] for r in added}
    full_reviews = sum(r['review_scope'] == 'full_text' for r in reviewed)
    for r in reviewed:
        r['added_to_training'] = r['sample_id'] in added_ids
    write(p / 'reviewed_evidence.parquet', reviewed)
    colors = {'word_salad': '#ce4038', 'coherent': '#25865a', 'legible_bad': '#b57a25', 'uncertain': '#9068ac'}
    fig, axes = plt.subplots(len(candidates), 2, figsize=(13, 2.7 * len(candidates)), squeeze=False)
    for axes_row, c in zip(axes, candidates):
        rr = [r for r in members if r['cluster'] == c['cluster']]
        for ax, metric in zip(axes_row, ['gpt_score', 'chunk_distance']):
            vals = [r[metric] for r in rr if r[metric] is not None]
            ax.hist(vals, bins=25, color='#c7d0d7', edgecolor='white', density=True)
            for i, (writing, color) in enumerate(colors.items()):
                rev = [r for r in reviewed if r['cluster'] == c['cluster'] and r['writing'] == writing and r[metric] is not None]
                ax.plot([r[metric] for r in rev], [-.035-i*.035] * len(rev), '|', color=color,
                    transform=ax.get_xaxis_transform(), clip_on=False, markersize=9)
            ax.set_title(f"Cluster {c['cluster']} · {metric} · n={len(vals)}", fontsize=10)
            ax.tick_params(axis='x', pad=20)
            ax.grid(alpha=.15)
    fig.suptitle('Candidate-cluster distributions and individual writing reviews · local axes', y=.997)
    fig.legend(handles=[Line2D([0], [0], color=color, marker='|', ls='none', markersize=9,
                              label=writing.replace('_', ' ')) for writing, color in colors.items()],
               loc='upper center', bbox_to_anchor=(.5, .991), ncol=4)
    fig.subplots_adjust(hspace=.75, top=.976, bottom=.025)
    fig.savefig(p / 'candidate_distributions.png', dpi=130)
    plt.close(fig)
    lines = ['# First cluster-guided salad mining round', '',
        f"Added **{len(added)} individually reviewed word-salad documents** from {len(set(r['cluster'] for r in added))} retained Gemma clusters to the canonical classifier labeling dataset, all on training-eligible domains. Reviewer is recorded as assistant, with actual text evidence and the two model scores. No prediction-only labels were imported.", '',
        f"Screened 32 seeded documents in each of {len(ranking)} retained clusters ({sum(r['screen_documents'] for r in ranking):,} memberships). Nomination used the union of top-six previously unprofiled clusters by GPT q90 and top-six by adjacent-chunk-distance q90: {len(candidates)} clusters. Scored all {len(members):,} candidate members; none reached the prespecified 600-member cap. GPT and Gemma model weights/revisions stayed frozen; prior document scores were reused.", '',
        f'Within each nominated cluster, document review priorities came from its own GPT and chunk score tails, with distinct-domain selection and lower/middle controls. Numeric scores and nomination lane were omitted from the text display. Reviewed {len(reviewed)} documents, including {full_reviews} full texts; other judgments used beginning/middle/end excerpts. All salad additions received full-text review. Readable promotion, coherent and uncertain outcomes do not become salad labels.', '',
        '## Candidate clusters and reviewed outcomes', '',
        '| Cluster | Topic overlap hint | Total / scored | Nomination | Reviewed salad / coherent / legible bad / uncertain | Added |',
        '|---:|---|---:|---|---|---:|']
    for c in candidates:
        counts = Counter(r['writing'] for r in reviewed if r['cluster'] == c['cluster'])
        lines.append(f"| {c['cluster']} | {c['hint'] or 'No prior topic hint'} | {c['members']} / {sum(r['cluster']==c['cluster'] for r in members)} | {c['nomination']} | " +
            ' / '.join(str(counts[w]) for w in colors) + f" | {sum(r['cluster']==c['cluster'] for r in added)} |")
    lanes = Counter((r['review_lane'], r['writing']) for r in reviewed)
    fitting_docs = sum(r['gpt_fitting_document'] for r in reviewed if r['added_to_training'])
    fitting_domains = sum(r['gpt_fitting_domain'] for r in reviewed if r['added_to_training'])
    lines += ['', f"The GPT-tail review lane supplied {lanes['gpt_score', 'word_salad']} confirmed salads; the chunk-tail lane supplied {lanes['chunk_distance', 'word_salad']}. None of the24 sampled lower/middle controls was judged salad (22 coherent, two legible_bad). These are selection yields, not precision/recall estimates: sampling differs across lanes, domain deduplication is sequential, and many negative judgments used excerpts.", '',
        f"Of the48 additions, {fitting_docs} occur in the conservative GPT training-document pool and {fitting_domains} belong to its training-pool domains. Explicit exposure flags are retained in candidate_members.parquet and reviewed_evidence.parquet. These are still model-guided training additions, not an independent evaluation set."]
    lines += ['', '![Local distributions](candidate_distributions.png)', '',
        '## Boundary and provenance checks', '',
        f"{imported['training_domains']} training domains added; {imported['duplicate_exclusions']} exact-copy exclusions against held-out FFN examples or this batch. Original reserved evaluation domains and FFN validation/test domain partitions remain protected. Existing document/domain decisions and explicit user decisions were not overwritten. Every unrelated canonical label row was checked unchanged after the locked atomic import. Before/after label-store snapshots and row changes are in label_import/.", '',
        'The mining data are selected using model scores and assistant writing judgments. They are training additions, not an unbiased test set or corpus-purity estimate. Topic hints are overlap descriptions, not cluster labels. A candidate with no confirmed salads is retained as a negative/uncertain mining outcome; it is not declared clean. Unreviewed documents remain candidates rather than inferred gold labels. The classifier has not been retrained and the retained corpus has not been refiltered.', '',
        'Files: cluster_ranking.parquet (all279), candidate_members.parquet (local scores/ranks and eligibility), review_documents.parquet (source text), review_selection.parquet (selection lanes), review_decisions.parquet (judgments), reviewed_evidence.parquet (joined evidence), label_import/added_labels.parquet and classifier_training_additions.parquet. The canonical store is artifacts/seo-labeling/joint-100k/labels.parquet.', '',
        'Next FFN fitting must preserve the domain reference in artifacts/seo-classifier/ffn-gemma2-v1/labeled_embeddings.parquet. Do not interpret post-mining training accuracy as independent validation.', '',
        '## Commands used', '',
        'Run with `uv --cache-dir /tmp/dataset-uv-cache run --no-sync python`:', '',
        '```text\nexperiments/seo/mine_cluster_salads.py screen\nexperiments/seo/mine_cluster_salads.py expand\nexperiments/seo/mine_cluster_salads.py queue\nexperiments/seo/add_mined_salads.py\nexperiments/seo/report_mined_salads.py\n```', '',
        'Individual review decisions are preserved as evidence; re-running scoring does not recreate assistant judgments. The label-import command refuses to run twice on the same output directory. Five focused tests cover training boundaries, protected decisions, full-text review requirements and locked-store reload behavior.', '',
        'Source: FineWeb2 ita_Latn revision af9c13333eb981300149d5ca60a8e9d659b276b9, ODC-By1.0/Common Crawl terms; frozen EmbeddingGemma2 revision f9972ac22e696a105c482202646979e33e4b5a1e, Apache2.0. No synthetic articles. Original texts and all inference artifacts are preserved.', '']
    (p / 'report.md').write_text('\n'.join(lines))
    sections = []
    for r in reviewed:
        sections.append(f"<section><h2>Review {r['review_id']} · cluster {r['cluster']} · {r['writing']}</h2><p>{html.escape(r['rationale'])}</p><p>Added: {r['added_to_training']} · GPT {r['gpt_score']:.4f} · chunk {r['chunk_distance']} · {html.escape(r['url'])}</p><details><summary>Full archived text</summary><pre>{html.escape(r['text'])}</pre></details></section>")
    (p / 'review.html').write_text("<!doctype html><meta charset='utf-8'><title>Mined salad review</title><style>body{max-width:1100px;margin:30px auto;font:16px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}section{border-top:1px solid #ddd;padding:10px}</style><h1>Model-guided individual writing review</h1><p>Assistant judgments; selected training data, not an evaluation benchmark.</p>" + ''.join(sections))
    save(p / 'manifest.json', {'status': 'completed', 'seed': 20261104,
        'screen_clusters': len(ranking), 'candidate_clusters': [r['cluster'] for r in candidates],
        'candidate_members': len(members), 'reviewed_documents': len(reviewed),
        'review_counts': dict(Counter(r['writing'] for r in reviewed)), 'labels_added': len(added),
        'inputs': {str(f): digest(f) for f in [UNIVERSE, HINTS, REFERENCE, DOCUMENTS,
            GPT / 'training_documents.parquet', PREVIOUS / 'document_scores.parquet']},
        'provenance': json.loads((PREVIOUS / 'manifest.json').read_text())['provenance'],
        'outputs': {str(f.relative_to(p)): digest(f) for f in p.rglob('*') if f.is_file() and f != p / 'manifest.json'},
        'canonical_labels_after_sha256': imported['outputs']['labels_after.parquet']})
    print(p / 'report.md')


if __name__ == '__main__': main()
