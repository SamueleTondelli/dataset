"""Measure domain concentration in previously reviewed candidate clusters."""

import argparse
from collections import Counter
import hashlib
import ipaddress
import json
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq


def registrable_domain(host, rules):
    """PSL prevailing-rule algorithm; rules may include private suffixes."""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    labels = host.split('.')
    matches = [1]  # The implicit * rule.
    for i in range(len(labels)):
        suffix = '.'.join(labels[i:])
        if '!' + suffix in rules:
            size = len(labels) - i - 1
            break
        if suffix in rules:
            matches.append(len(labels) - i)
        if i > 0 and '*.' + suffix in rules:
            matches.append(len(labels) - i + 1)
    else:
        size = max(matches)
    return '.'.join(labels[-(size + 1):])


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('artifacts/seo-embeddings'))
    parser.add_argument('--psl', type=Path, default=Path('/usr/share/publicsuffix/public_suffix_list.dat'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/seo-embeddings/cluster-domain-audit'))
    args = parser.parse_args()
    psl_text = args.psl.read_text()
    icann = psl_text.split('// ===END ICANN DOMAINS===')[0]
    parse = lambda text: {line.strip() for line in text.splitlines() if line.strip() and not line.startswith('//')}
    rules, private_rules = parse(icann), parse(psl_text)
    # Check ordinary, multi-label, wildcard, exception and hosted-tenant cases.
    for host, expected in [('a.example.co.uk', 'example.co.uk'), ('a.b.ck', 'a.b.ck'),
                           ('www.ck', 'www.ck'), ('x.city.kawasaki.jp', 'city.kawasaki.jp')]:
        assert registrable_domain(host, rules) == expected
    assert registrable_domain('a.blogspot.com', rules) == 'blogspot.com'
    assert registrable_domain('a.blogspot.com', private_rules) == 'a.blogspot.com'
    groups = [
        ('discovery', 'pca67_leaf20_5', 18, 'brand/product keyword candidates'),
        ('discovery', 'pca67_leaf20_5', 24, 'pharma/enhancement spam candidates'),
        ('discovery', 'umap10_seed42_leaf50_10', 30, 'pharma candidates; broader UMAP group'),
        ('A', 'pca67_leaf20_5', 32, 'mixed commerce/search/brand candidates'),
        ('A', 'pca67_leaf20_5', 42, 'older 2016 pharma soup'),
        ('A', 'pca67_leaf20_5', 43, 'newer pharma keyword/rating spam'),
        ('A', 'pca67_leaf20_5', 44, 'bilingual pharma word salad'),
        ('B', 'pca67_leaf20_5', 37, 'bilingual pharma word salad'),
        ('B', 'pca67_leaf20_5', 38, 'prostate-query/spun medical candidates'),
        ('B', 'pca67_leaf20_5', 39, 'newer pharma keyword/rating spam'),
        ('A', 'umap10_seed42_leaf50_10', 7, 'newer pharma candidates; broader UMAP group'),
        ('A', 'umap10_seed42_leaf50_10', 8, 'older pharma candidates; broader UMAP group'),
        ('A', 'umap10_seed42_leaf50_10', 73, 'mixed fashion; includes coherent articles'),
        ('B', 'umap10_seed42_leaf50_10', 27, 'newer pharma; includes coherent app review'),
        ('B', 'umap10_seed42_leaf50_10', 26, 'mixed fashion nominee; not a pure spam family'),
    ]
    inputs = {str(args.psl): sha(args.psl)}
    samples = {}
    for subset in ('discovery', 'A', 'B'):
        path = args.root / ('e5-small-baseline-50k/samples.parquet' if subset == 'discovery'
                            else 'replication-samples/sample_inputs.parquet')
        columns = ['sample_id', 'url'] + ([] if subset == 'discovery' else ['subset'])
        rows = pq.read_table(path, columns=columns).to_pylist()
        samples[subset] = {r['sample_id']: r['url'] for r in rows if subset == 'discovery' or r['subset'] == subset}
        inputs[str(path)] = sha(path)
        assert len(samples[subset]) == 50_000
    summaries, distributions = [], []
    for subset, method, cluster, theme in groups:
        folder = args.root / ('cluster-refinement-50k' if subset == 'discovery' else f'replication-analysis-{subset}/{subset}')
        path = folder / method / 'assignments.parquet'
        assignments = pq.read_table(path).to_pylist()
        assert {r['sample_id'] for r in assignments} == samples[subset].keys()
        inputs[str(path)] = sha(path)
        buckets = {key: Counter() for key in ('host', 'registrable_icann', 'registrable_private')}
        sample_domains = Counter()
        for row in assignments:
            host = (urlsplit(samples[subset][row['sample_id']]).hostname or '').lower().rstrip('.').removeprefix('www.')
            host = host.encode('idna').decode('ascii')
            assert host
            domain = registrable_domain(host, rules)
            sample_domains[domain] += 1
            if row['cluster'] == cluster:
                buckets['host'][host] += 1
                buckets['registrable_icann'][domain] += 1
                buckets['registrable_private'][registrable_domain(host, private_rules)] += 1
        n = sum(buckets['host'].values())
        summary = dict(subset=subset, method=method, cluster=cluster, provisional_theme=theme, documents=n)
        for level, counts in buckets.items():
            ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            summary.update({f'{level}_unique': len(counts), f'{level}_top1_fraction': ranked[0][1] / n,
                            f'{level}_top5_fraction': sum(v for _, v in ranked[:5]) / n,
                            f'{level}_singleton_document_fraction': sum(v for v in counts.values() if v == 1) / n})
            for rank, (domain, count) in enumerate(ranked, 1):
                distributions.append(dict(subset=subset, method=method, cluster=cluster, level=level,
                                          domain=domain, rank=rank, cluster_documents=count, fraction=count/n,
                                          sample_documents=sample_domains[domain] if level == 'registrable_icann' else None))
        summaries.append(summary)
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(summaries), args.output / 'concentration.parquet', compression='zstd')
    pq.write_table(pa.Table.from_pylist(distributions), args.output / 'domain_counts.parquet', compression='zstd')
    shutil.copyfile(args.psl, args.output / 'public_suffix_list.dat')
    shutil.copyfile(__file__, args.output / 'audit_cluster_domains.py')
    manifest = {'input_checksums': inputs, 'outputs': {p.name: sha(p) for p in args.output.iterdir()},
                'domain_definition': 'ICANN eTLD+1; private-suffix tenant boundaries additionally reported',
                'limitations': ['Candidate themes are not gold spam labels.', 'Domain diversity is not campaign independence.',
                                'Documents elsewhere on a candidate domain are not presumed spam.']}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for r in summaries:
        top = [d for d in distributions if d['subset'] == r['subset'] and d['method'] == r['method'] and d['cluster'] == r['cluster'] and d['level'] == 'registrable_icann'][:5]
        print(json.dumps({**r, 'top_domains': [(d['domain'], d['cluster_documents'], d['sample_documents']) for d in top]}))


if __name__ == '__main__':
    main()
