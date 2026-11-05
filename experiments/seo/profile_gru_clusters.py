"""Describe frozen paired neural-LM scores in Gemma clusters; reviews stay diagnostic."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import torch

from train_gru import DEFAULT as MODEL, ROOT, GRULM, PAIRS, digest, load_pair, normalize, save, score_rows, write

PRIOR = ROOT / 'artifacts/seo-filtering/gemma2-cluster-distributions-v1'
DOCUMENTS = ROOT / 'artifacts/seo-labeling/joint-100k/documents.parquet'
OUTPUT = ROOT / 'artifacts/seo-filtering/gru-cluster-distributions-v1'
TITLES = {4: 'Gambling / lottery', 22: 'Football betting', 56: 'Dating / scrapes',
          84: 'Recipes', 103: 'Pregnancy / urology', 139: 'Loans', 140: 'Property',
          148: 'Anime / toys', 198: 'Malware / browsers', 200: 'Downloads',
          204: 'Windows / programming', 228: 'Trading', 245: 'Public-health news',
          252: 'Politics / commentary'}
COLORS = {'coherent': '#23845b', 'word_salad': '#d44736', 'mixed': '#9563b3'}


def quantiles(values, prefix=''):
    return {prefix + key: float(v) for key, v in zip(
        ['min', 'q05', 'q25', 'median', 'q75', 'q95', 'max'],
        np.quantile(values, [0, .05, .25, .5, .75, .95, 1]))}


def profile(model_dir, output, device):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    output.mkdir(parents=True)
    (output / 'inputs').mkdir()
    model_manifest = json.loads((model_dir / 'manifest.json').read_text())
    if model_manifest.get('model_family') == 'small_gpt':
        from train_gpt import GPTLM
        model_factory, model_name = GPTLM, 'GPT'
    else:
        model_factory, model_name = GRULM, 'GRU'
    fitting_prefix = model_name.lower()
    audit = pq.read_table(PRIOR / 'audited_scores.parquet').to_pylist()
    mixed = sorted(c for c in TITLES if {'coherent', 'word_salad'} <= {
        r['writing'] for r in audit if r['cluster'] == c})
    members = [r for r in pq.read_table(PRIOR / 'member_scores.parquet').to_pylist()
               if r['cluster'] in TITLES]
    lookup = {r['sample_id']: r for r in members}
    assert len(members) == len(lookup)
    documents = [r for r in pq.read_table(DOCUMENTS, columns=['sample_id', 'text', 'url']).to_pylist()
                 if r['sample_id'] in lookup]
    assert len(documents) == len(members)
    train = pq.read_table(model_dir / 'training_documents.parquet').to_pylist()
    fit_ids = {r['sample_id'] for r in train}
    fit_domains = {r['split_group'] for r in train}
    assert not fit_domains.intersection(r['domain'] for r in audit)
    assert not fit_ids.intersection(r['sample_id'] for r in audit)
    selected, models = load_pair(model_dir, device, model_factory)
    sp = spm.SentencePieceProcessor(model_file=str(model_dir / 'sentencepiece.model'))
    scored = []
    for offset in range(0, len(documents), 256):
        batch = documents[offset:offset + 256]
        meta = [lookup[r['sample_id']] | {'url': r['url'],
                fitting_prefix + '_fitting_document': r['sample_id'] in fit_ids,
                fitting_prefix + '_fitting_domain': lookup[r['sample_id']]['domain'] in fit_domains}
                for r in batch]
        scored += score_rows(meta, [sp.encode(normalize(r['text'])) for r in batch],
                             selected, models, device)
        print(f'Scored {len(scored)}/{len(documents)} cluster members', flush=True)
    assert all(np.isfinite(r['score']) for r in scored)
    write(output / 'member_scores.parquet', scored)
    scores = {r['sample_id']: r for r in scored}
    prior_scores = {r['sample_id']: r for r in pq.read_table(model_dir / 'residual_audit_scores.parquet').to_pylist()}
    reviewed = []
    for r in audit:
        s = scores[r['sample_id']]
        assert s['cluster'] == r['cluster']
        assert abs(s['score'] - prior_scores[r['sample_id']]['score']) < .001
        reviewed.append(s | {k: r[k] for k in ['writing', 'quality', 'note', 'audit_origin']})
    assert len(reviewed) == len({r['sample_id'] for r in reviewed}) == 328
    write(output / 'reviewed_scores.parquet', reviewed)
    clusters, distributions, mixture_audit = [], [], []
    for cluster in TITLES:
        group = [r for r in scored if r['cluster'] == cluster]
        vals = np.array([r['score'] for r in group])
        x = vals.reshape(-1, 1)
        # Fit without writing labels. High component is only a shape description.
        fits = [GaussianMixture(n_components=k, n_init=5, random_state=42,
                                reg_covar=1e-6).fit(x) for k in (1, 2, 3)]
        bics = [m.bic(x) for m in fits]
        mixture = fits[int(np.argmin(bics))]
        high = int(np.argmax(mixture.means_.ravel()))
        high_flags = mixture.predict(x) == high if mixture.n_components > 1 else np.zeros(len(x), dtype=bool)
        for r, flag in zip(group, high_flags):
            r['highest_mixture_component'] = bool(flag)
            # Empirical rank among all members, ties assigned their midrank.
            r['cluster_percentile'] = float((np.sum(vals < r['score']) + .5 * np.sum(vals == r['score'])) / len(vals))
        rev = [r for r in reviewed if r['cluster'] == cluster]
        # reviewed records are separate dictionaries; join derived population fields.
        current = {r['sample_id']: r for r in group}
        for r in rev:
            r.update(highest_mixture_component=current[r['sample_id']]['highest_mixture_component'],
                     cluster_percentile=current[r['sample_id']]['cluster_percentile'])
        good = [r['score'] for r in rev if r['writing'] == 'coherent']
        salad = [r['score'] for r in rev if r['writing'] == 'word_salad']
        for writing in ['coherent', 'word_salad', 'mixed']:
            rr = [r for r in rev if r['writing'] == writing]
            if rr:
                distributions.append({'cluster': cluster, 'title': TITLES[cluster], 'writing': writing,
                    'documents': len(rr), **quantiles([r['score'] for r in rr]),
                    'median_cluster_percentile': float(np.median([r['cluster_percentile'] for r in rr]))})
        mixture_audit.append({'cluster': cluster, 'components': mixture.n_components,
            'population_high_component': int(high_flags.sum()),
            **{f'{w}_high_component': sum(r['highest_mixture_component'] for r in rev if r['writing'] == w)
               for w in ['coherent', 'word_salad', 'mixed']}})
        row = {'cluster': cluster, 'title': TITLES[cluster], 'mixed_review_cluster': cluster in mixed,
            'members': len(group), 'fitting_documents': sum(r[fitting_prefix + '_fitting_document'] for r in group),
            'fitting_domain_documents': sum(r[fitting_prefix + '_fitting_domain'] for r in group),
            **quantiles(vals), 'reviewed_coherent': len(good), 'reviewed_salad': len(salad),
            'reviewed_mixed': sum(r['writing'] == 'mixed' for r in rev),
            'global_word_caught': sum(v > selected['threshold'] for v in salad),
            'global_coherent_flagged': sum(v > selected['threshold'] for v in good),
            'auc': float(roc_auc_score([0] * len(good) + [1] * len(salad), good + salad)) if good and salad else None,
            'complete_review_separation': bool(max(good) < min(salad)) if good and salad else None,
            'gap_coherent_max': max(good) if good and salad and max(good) < min(salad) else None,
            'gap_salad_min': min(salad) if good and salad and max(good) < min(salad) else None,
            'gmm_components': mixture.n_components, 'gmm_means': sorted(mixture.means_.ravel().tolist()),
            'gmm_bics': list(map(float, bics)), 'gmm_bic_gain': float(bics[0] - min(bics))}
        clusters.append(row)
    write(output / 'member_scores.parquet', scored)
    write(output / 'reviewed_scores.parquet', reviewed)
    write(output / 'cluster_profiles.parquet', clusters)
    write(output / 'writing_distributions.parquet', distributions)
    write(output / 'mixture_audit.parquet', mixture_audit)
    plot(output, scored, reviewed, mixed, selected['threshold'], model_name)
    make_report(output, clusters, distributions, mixture_audit, selected, model_name)
    review_html(output, reviewed, model_name)
    inputs = [PRIOR / 'member_scores.parquet', PRIOR / 'audited_scores.parquet', DOCUMENTS,
              model_dir / 'classifier.json', model_dir / 'sentencepiece.model',
              model_dir / 'training_documents.parquet', model_dir / 'residual_audit_scores.parquet',
              *[model_dir / f'{c}.pt' for c in PAIRS[selected['pair']]]]
    sources = [Path(__file__), Path(__file__).with_name('train_gru.py')]
    if model_name == 'GPT':
        sources.append(Path(__file__).with_name('train_gpt.py'))
    for path in sources:
        shutil.copyfile(path, output / 'inputs' / path.name)
    checks = {'status': 'passed', 'members': len(scored), 'reviewed': len(reviewed),
              'mixed_clusters': mixed, 'scored_all_selected_members': len(scored) == len(lookup),
              'audit_fit_domains_disjoint': True, 'all_audit_scores_match_archived_model_within_001': True,
              'fitting_member_count': sum(r[fitting_prefix + '_fitting_document'] for r in scored),
              'fitting_domain_member_count': sum(r[fitting_prefix + '_fitting_domain'] for r in scored)}
    save(output / 'validation.json', checks)
    save(output / 'manifest.json', {'status': 'completed', 'created_at': datetime.now(timezone.utc).isoformat(),
        'seed': 42, 'model': str(model_dir), 'model_family': model_name, 'selected': selected, 'mixed_clusters': mixed,
        'control_clusters': [c for c in TITLES if c not in mixed],
        'scope': 'All retained members of 7 clusters containing reviewed coherent/salad pages plus 7 reviewed comparison clusters. Gray population includes marked training-domain members; all writing-review domains excluded from LM fitting.',
        'method': 'Full original normalized documents, frozen paired LMs/tokenizer. Within-cluster raw-score quantiles, ECDFs, ROC AUC and population percentiles. Unsupervised GMM1/2/3 BIC, 5 starts, seed42; highest-mean component described without assigning quality. No thresholds fitted to writing labels, no filtering.',
        'limits': 'Known targeted/score-stratified writing reviews, small class counts and shared domains; descriptive ranges/gaps and AUC are not prospective accuracy. A mixture component is not a writing class.',
        'provenance': model_manifest['provenance'],
        'inputs': {str(p): digest(p) for p in inputs},
        'source_files': {str(p): digest(p) for p in sources},
        'outputs': {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}})
    print(json.dumps({'clusters': clusters, 'validation': checks}), flush=True)


def plot(output, members, audit, mixed, cut, model_name='GRU'):
    fig, axs = plt.subplots(4, 2, figsize=(14, 15))
    for ax, cluster in zip(axs.flat, mixed):
        vals = np.array([r['score'] for r in members if r['cluster'] == cluster])
        ax.hist(vals, bins=min(35, max(12, int(np.sqrt(len(vals))))), color='#cbd2d8',
                edgecolor='white', density=True)
        ax.axvline(cut, color='#34495e', ls='--', lw=1.4)
        for i, (writing, color) in enumerate(COLORS.items()):
            v = [r['score'] for r in audit if r['cluster'] == cluster and r['writing'] == writing]
            if v:
                ax.plot(v, np.full(len(v), -.065 - .055 * i), '|', color=color,
                        transform=ax.get_xaxis_transform(), clip_on=False, markersize=10, alpha=.8)
        ax.set(title=f'{cluster}: {TITLES[cluster]} · n={len(vals)}',
               xlabel=f'{model_name} H_good − H_salad (bits/token)', ylabel='All-member density')
        ax.tick_params(axis='x', pad=29)
        ax.grid(alpha=.15)
    axs.flat[-1].axis('off')
    handles = [Line2D([0], [0], color=c, marker='|', ls='none', markersize=10, label=w.replace('_', ' '))
               for w, c in COLORS.items()]
    handles.append(Line2D([0], [0], color='#34495e', ls='--', label=f'Global cutoff {cut:.3f}'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .963), ncol=4)
    fig.suptitle(f'{model_name} distributions in mixed Gemma clusters', fontsize=16, y=.994)
    fig.text(.5, .005, 'Gray: all cluster members. Colored ticks: archived writing reviews. Each panel has its own axes. Higher is more salad-like.', ha='center')
    fig.tight_layout(rect=(0, .02, 1, .94))
    fig.savefig(output / 'mixed_cluster_distributions.png', dpi=170)
    plt.close(fig)
    fig, axs = plt.subplots(4, 2, figsize=(14, 13))
    for ax, cluster in zip(axs.flat, mixed):
        for writing, color in COLORS.items():
            vals = np.sort([r['score'] for r in audit if r['cluster'] == cluster and r['writing'] == writing])
            if len(vals):
                ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where='post', color=color,
                        label=f'{writing.replace("_", " ")} n={len(vals)}', lw=1.7)
                ax.scatter(vals, np.arange(1, len(vals) + 1) / len(vals), color=color, s=14)
        ax.axvline(cut, color='#34495e', ls='--', alpha=.7)
        ax.set(title=f'{cluster}: {TITLES[cluster]}', xlabel=f'{model_name} score (bits/token)', ylabel='Reviewed ECDF', ylim=(0, 1.05))
        ax.legend(fontsize=8, loc='best')
        ax.grid(alpha=.15)
    axs.flat[-1].axis('off')
    fig.suptitle('Coherent versus salad within each cluster', fontsize=16)
    fig.text(.5, .006, 'Descriptive targeted reviews; small n. Dashed line: frozen global cutoff. Salads should lie to the right.', ha='center')
    fig.tight_layout(rect=(0, .025, 1, .97))
    fig.savefig(output / 'reviewed_score_ecdfs.png', dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 7))
    for i, cluster in enumerate(TITLES):
        vals = [r['score'] for r in members if r['cluster'] == cluster]
        q = np.quantile(vals, [.05, .25, .5, .75, .95])
        ax.plot([q[0], q[4]], [i, i], color='#b5bdc5', lw=2)
        ax.plot([q[1], q[3]], [i, i], color='#657c8e', lw=5)
        ax.scatter(q[2], i, c='#223d51', s=25, zorder=3)
        for j, (writing, color) in enumerate(COLORS.items()):
            v = [r['score'] for r in audit if r['cluster'] == cluster and r['writing'] == writing]
            ax.scatter(v, np.full(len(v), i + (j - 1) * .14), c=color, s=13, alpha=.65, zorder=4)
    ax.axvline(cut, color='#34495e', ls='--')
    ax.set_yticks(range(len(TITLES)), [f'{c}: {t}' for c, t in TITLES.items()])
    ax.invert_yaxis()
    ax.set(xlabel=f'{model_name} score, common scale (bits/token)', title='Cluster baselines and reviewed writing overlap')
    ax.grid(axis='x', alpha=.2)
    fig.legend(handles=handles, loc='lower center', ncol=4)
    fig.tight_layout(rect=(0, .045, 1, 1))
    fig.savefig(output / 'cluster_score_overview.png', dpi=180)
    plt.close(fig)


def make_report(output, profiles, distributions, mixture_audit, selected, model_name='GRU'):
    lookup = {(r['cluster'], r['writing']): r for r in distributions}
    lines = [f'# {model_name} score distributions within frozen Gemma clusters', '',
        'Compare local writing ranks and score overlap, rather than treating one global cutoff as a rejection policy.', '',
        f"Scored all {sum(r['members'] for r in profiles):,} members of 14 previously reviewed clusters, including seven containing both coherent and word-salad reviews. All 328 archived writing reviews are preserved; all their domains were excluded from LM fitting. Other population members can overlap fitting domains and are marked in the scores. No new labels, model tuning, fitted writing-label thresholds or filtering.", '',
        '![Common scale](cluster_score_overview.png)', '',
        '## Within-cluster writing distributions', '',
        'Ranges/medians below describe the reviewed pages, not all unknown labels in the cluster. AUC measures whether a random reviewed salad ranks above a reviewed coherent page; higher scores should mean more salad-like.', '',
        '| Cluster | All members | Reviewed coherent / salad | Coherent min / median / max | Salad min / median / max | AUC | Global caught; coherent flags |',
        '|---|---:|---:|---|---|---:|---|']
    for r in profiles:
        if not r['mixed_review_cluster']:
            continue
        c, s = lookup[r['cluster'], 'coherent'], lookup[r['cluster'], 'word_salad']
        fmt = lambda d: ' / '.join(f'{d[k]:.3f}' for k in ['min', 'median', 'max'])
        lines.append(f"| {r['cluster']}: {r['title']} | {r['members']} | {c['documents']} / {s['documents']} | {fmt(c)} | {fmt(s)} | {r['auc']:.3f} | {r['global_word_caught']}/{s['documents']}; {r['global_coherent_flagged']}/{c['documents']} |")
    lines += ['', '![Full distributions](mixed_cluster_distributions.png)', '',
        '![Writing ECDFs](reviewed_score_ecdfs.png)', '',
        '## Where a local scale helps', '',
        'Clusters below have non-overlapping reviewed coherent/salad ranges in the expected direction. The empty intervals between those observed classes are:', '',
        '| Cluster | Highest reviewed coherent score | Lowest reviewed salad score |', '|---|---:|---:|']
    for r in profiles:
        if r['complete_review_separation']:
            lines.append(f"| {r['cluster']}: {r['title']} | {r['gap_coherent_max']:.4f} | {r['gap_salad_min']:.4f} |")
    lines += ['', 'These are retrospective observed gaps, not calibrated or validated local decision thresholds. A negative paired score can still rank a salad above coherent pages from the same topic. Rows with overlapping class ranges cannot be completely separated by shifting a monotone cutoff. Small reviewed class counts limit how much can be concluded from a clean observed gap.', '',
        '## Score-only population shapes', '',
        'Independent 1/2/3 Gaussian fits use all cluster scores, choosing BIC with seed42 and five starts. The highest-mean component is described below only when more than one component is selected; a one-component fit abstains. Component count is a shape summary, not a count of writing classes. Reviews were joined after fitting.', '',
        '| Cluster | Selected components | Sorted component means | Members in highest component | Reviewed salad / coherent in highest component |',
        '|---|---:|---|---:|---|']
    for r, m in zip(profiles, mixture_audit):
        means = ', '.join(f'{x:.3f}' for x in r['gmm_means'])
        lines.append(f"| {r['cluster']}: {r['title']} | {r['gmm_components']} | {means} | {m['population_high_component']} | {m['word_salad_high_component']} / {m['coherent_high_component']} |")
    lines += ['', '## Use and limits', '',
        'A one-component population can still contain useful writing ranks without a clear density valley. Conversely, multiple Gaussian components may describe coherent topic/style populations. The table above joins independent writing observations to the score-only fit; it does not assign quality from component means alone.', '',
        'Use the score as a local ranking signal first: inspect cluster distributions and top-ranked pages, compare with coherent examples from that topic, and allow abstention where reviewed writing overlaps. Independent domain-held-out writing examples would be needed to choose and evaluate local rejection thresholds. The known targeted/score-stratified audit is useful for diagnosing score shifts and failure modes; it does not estimate cluster prevalence or future filter accuracy. A high-score component in a coherent-review comparison cluster cannot be called salad from its shape alone.', '',
        f"The original global threshold {selected['threshold']:.6f} is shown only as a reference. Model/tokenizer and retention decisions are unchanged. `member_scores.parquet` contains raw paired scores, both LM losses, empirical cluster percentiles, existing Gemma margins, URLs and fitting-exposure flags. `reviewed_scores.parquet`, `writing_distributions.parquet`, `cluster_profiles.parquet` and `mixture_audit.parquet` preserve the analysis. `review.html` shows the frozen writing notes next to both scores."]
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def review_html(output, rows, model_name='GRU'):
    sections = []
    for c in TITLES:
        pages = []
        for r in sorted([r for r in rows if r['cluster'] == c], key=lambda r: r['score'], reverse=True):
            pages.append(f"<tr><td>{html.escape(r['writing'])}</td><td>{r['score']:.4f}</td><td>{r['cluster_percentile']:.1%}</td><td>{r['good_word_margin']:.3f}</td><td>{html.escape(r['quality'])}</td><td><a href='{html.escape(r['url'], quote=True)}'>{html.escape(r['domain'])}</a></td><td>{html.escape(r['note'])}</td></tr>")
        sections.append(f"<h2>{c}: {TITLES[c]}</h2><table><thead><tr><th>Writing</th><th>{model_name}</th><th>Cluster rank</th><th>Gemma good−salad</th><th>Quality</th><th>Domain</th><th>Archived note</th></tr></thead><tbody>{''.join(pages)}</tbody></table>")
    header = f"<!doctype html><meta charset='utf-8'><title>{model_name} scores within Gemma clusters</title><style>body{{font:14px system-ui;margin:30px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}th{{background:#eee}}</style><h1>Archived writing reviews, ordered by {model_name} score within cluster</h1><p>Higher {model_name} = more salad-like; higher Gemma good−salad = more coherent-like. Known targeted reviews, not independent threshold calibration.</p>"
    (output / 'review.html').write_text(header + ''.join(sections))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=MODEL)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    a = p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=1):
        profile(a.model, a.output, a.device)
