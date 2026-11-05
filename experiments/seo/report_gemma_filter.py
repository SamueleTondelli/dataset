"""Compare Gemma filtering/reclustering with the old filter and reviewed pilot."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from compare_gemma import METHODS, now, save
from embed_cluster import file_hash
from refine_clusters import stability
from train_classifier import CLASSES, metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--classifier',type=Path,required=True)
    p.add_argument('--filtering',type=Path,required=True)
    p.add_argument('--clustering',type=Path,required=True)
    p.add_argument('--pilot-clustering',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    old=Path('artifacts/seo-filtering/ffn-v2-100k')
    pilot=Path('artifacts/seo-embeddings/gemma2-10k')
    review=Path('artifacts/seo-labeling/loan-review-gemma2-v1')
    classifier=json.loads((a.classifier/'manifest.json').read_text())
    filtering=json.loads((a.filtering/'manifest.json').read_text())
    clustering=json.loads((a.clustering/'manifest.json').read_text())
    pilot_fit=json.loads((a.pilot_clustering/'manifest.json').read_text())
    if any(x['status']!='completed' for x in [classifier,filtering,clustering,pilot_fit]): raise ValueError('Incomplete input')
    decisions=pq.read_table(a.filtering/'decisions.parquet').to_pylist()
    before=pq.read_table(old/'decisions.parquet').to_pylist()
    if [r['sample_id'] for r in decisions]!=[r['sample_id'] for r in before]: raise ValueError('Decision rows differ')
    by_id={r['doc_id']:r for r in decisions}; by_sample={r['sample_id']:r for r in decisions}
    differences=[{'sample_id':new['sample_id'],'doc_id':new['doc_id'],
                  'old_prediction':prev['prediction'],'prediction':new['prediction'],
                  'old_retained':prev['retained'],'retained':new['retained']}
                 for prev,new in zip(before,decisions)]
    pq.write_table(pa.Table.from_pylist(differences),a.output/'filter_changes.parquet',compression='zstd')
    transitions=Counter((r['old_prediction'],r['prediction']) for r in differences)
    predictions={r['doc_id']:r for r in pq.read_table(a.classifier/'predictions.parquet').to_pylist()}
    old_test=[r for r in pq.read_table(Path('artifacts/seo-classifier/ffn-v2/predictions.parquet')).to_pylist()
              if r['classifier_split']=='test']
    if any(predictions[r['doc_id']]['label']!=r['label'] or predictions[r['doc_id']]['classifier_split']!='test' for r in old_test):
        raise ValueError('Paired original test labels or domain partitions changed')
    y=np.array([CLASSES.index(r['label']) for r in old_test])
    paired_test={}
    for name,rows in [('e5_v2',old_test),('gemma2_v1',[predictions[r['doc_id']] for r in old_test])]:
        paired_test[name]=metrics(y,np.array([[r[f'p_{c}'] for c in CLASSES] for r in rows],dtype=np.float32))
    paired_rows=[{'doc_id':r['doc_id'],'label':r['label'],'e5_prediction':r['prediction'],
                  'gemma_prediction':predictions[r['doc_id']]['prediction']} for r in old_test]
    pq.write_table(pa.Table.from_pylist(paired_rows),a.output/'paired_original_test.parquet',compression='zstd')
    reviews=pq.read_table(review/'reviewed_labels.parquet').to_pylist()
    audit=[]
    for r in reviews:
        pred=predictions[r['doc_id']]; result=by_id[r['doc_id']]
        audit.append(r|{'classifier_split':pred['classifier_split'],'prediction':result['prediction'],
                        'retained':result['retained'],**{f'p_{name}':result[f'p_{name}'] for name in CLASSES}})
    pq.write_table(pa.Table.from_pylist(audit),a.output/'loan_review_audit.parquet',compression='zstd')
    diagnostics={}
    for split in ['train','validation','test','reserved_evaluation']:
        rows=[r for r in audit if r['classifier_split']==split]
        diagnostics[split]={'documents':len(rows),'labels':dict(Counter(r['label'] for r in rows)),
                            'correct':sum(r['label']==r['prediction'] for r in rows),
                            'word_salad_retained':sum(r['label']=='word_salad' and r['retained'] for r in rows),
                            'good_text_retained':sum(r['label']=='good_text' and r['retained'] for r in rows)}
    labels={r['cluster']:r for r in pq.read_table(Path('artifacts/seo-embeddings/gemma2-10k-labels/cluster_labels.parquet')).to_pylist()}
    reference=pq.read_table(pilot/'gemma2/clustering'/METHODS[1]/'assignments.parquet').to_pylist()
    reference_lookup={r['sample_id']:r['cluster'] for r in reference}
    retention=[]
    for cluster in sorted(set(reference_lookup.values())):
        rows=[by_sample[key] for key,c in reference_lookup.items() if c==cluster]
        counts=Counter(r['prediction'] for r in rows)
        retention.append({'reference_cluster':cluster,'description':labels.get(cluster,{}).get('label','Unassigned'),
                          'documents':len(rows),'retained':counts['good_text'],'word_salad':counts['word_salad'],
                          'legible_bad':counts['legible_bad'],'removed_fraction':1-counts['good_text']/len(rows)})
    pq.write_table(pa.Table.from_pylist(retention),a.output/'pilot_cluster_retention.parquet',compression='zstd')
    agreement=[]
    for method in METHODS:
        old_assign={r['sample_id']:r['cluster'] for r in pq.read_table(pilot/'gemma2/clustering'/method/'assignments.parquet').to_pylist()}
        new_assign=pq.read_table(a.pilot_clustering/method/'assignments.parquet').to_pylist()
        left=np.array([old_assign[r['sample_id']] for r in new_assign]);right=np.array([r['cluster'] for r in new_assign])
        metric,_=stability(left,right)
        agreement.append({'method':method,'original_clusters_on_retained':len(set(left)-{-1}),
                          'original_assigned_fraction_on_retained':float((left>=0).mean()),**metric})
    pq.write_table(pa.Table.from_pylist(agreement),a.output/'matched_pilot_partition_changes.parquet',compression='zstd')
    # Exact-member hints from the previously reviewed pilot, with coverage shown.
    # Do not silently assign its descriptions to unreviewed full-pool clusters.
    catalog=[]
    assignments=pq.read_table(a.clustering/METHODS[1]/'assignments.parquet').to_pylist()
    grouped={}
    for row in assignments:
        if row['cluster']>=0: grouped.setdefault(row['cluster'],[]).append(row['sample_id'])
    for row in pq.read_table(a.clustering/METHODS[1]/'clusters.parquet').to_pylist():
        hints=Counter(reference_lookup.get(key,-1) for key in grouped[row['cluster']])
        known=sum(n for c,n in hints.items() if c>=0)
        ranked=[(c,n) for c,n in hints.most_common() if c>=0]
        top,n=ranked[0] if ranked else (-1,0)
        catalog.append(row|{'known_pilot_documents':known,'known_pilot_fraction':known/row['documents'],
                            'dominant_pilot_cluster':top,'dominant_pilot_description':labels.get(top,{}).get('label'),
                            'dominant_pilot_overlap':n,
                            'note':'Exact-member topic hint from the 10k pilot only; this new group has not been fully reviewed.'})
    pq.write_table(pa.Table.from_pylist(catalog),a.output/'full_cluster_reference_hints.parquet',compression='zstd')
    # Archive a small seeded sample of changed filter decisions for direct reading.
    rng=np.random.default_rng(42); selected=[]
    for old_keep,new_keep in [(True,False),(False,True)]:
        group=[r for r in differences if r['old_retained']==old_keep and r['retained']==new_keep]
        if group: selected.extend(group[i] for i in rng.choice(len(group),min(6,len(group)),replace=False))
    source=Path(filtering['parameters']['embeddings'])
    texts={r['sample_id']:r for r in pq.read_table(source,columns=['sample_id','original_id','url','text','subset']).to_pylist()}
    evidence=[texts[r['sample_id']]|r for r in selected]
    if evidence: pq.write_table(pa.Table.from_pylist(evidence),a.output/'changed_decision_samples.parquet',compression='zstd')
    ev=classifier['evaluation']['runs'][0]['test']
    newly_rejected=sum(r['old_retained'] and not r['retained'] for r in differences)
    recovered=sum(not r['old_retained'] and r['retained'] for r in differences)
    lines=['# Gemma classifier after exhaustive loan-cluster review','',
           f"Imported 96 regular individual user labels: 33 good_text and 63 word_salad. This adds 91 new labels and confirms five existing ones. There are {classifier['data']['available_labels']:,} class labels; {classifier['data']['labeled']:,} outside the original reserved evaluation domains are eligible for this classifier sweep.",'',
           'The pinned Gemma encoder and complete-document chunk aggregation match the earlier pilot. Ten thousand verified pilot vectors were reused and the other 90,000 original working-pool documents were embedded. Training uses the native 768D vectors directly. Existing classifier domain partitions are preserved; newly labeled domains receive deterministic seed/domain hash allocation. All original evaluation domains stay reserved.','',
           f"Selected validation configuration: `{json.dumps(classifier['selected']['config'])}`, epoch {classifier['selected']['epoch']}. Test macro F1 {ev['macro_f1']:.3f}, accuracy {ev['accuracy']:.1%}. Across diagnostic training seeds: {classifier['evaluation']['test_macro_f1_mean']:.3f} ± {classifier['evaluation']['test_macro_f1_std']:.3f} macro F1. Both the encoder and label set changed, so any score change cannot be attributed to Gemma alone.",'',
           f"On exactly the original {len(old_test):,} test documents, with unchanged labels and domain partitions, E5-v2 macro F1 is {paired_test['e5_v2']['macro_f1']:.4f} and Gemma-v1 is {paired_test['gemma2_v1']['macro_f1']:.4f}. This is a paired description, not a fresh independent benchmark or an encoder-only ablation.",'',
           '## Filtering the original 100k','',
           f"Retained {filtering['partitions']['retained']['documents']:,} documents; rejected {filtering['predictions'].get('word_salad',0):,} word-salad and {filtering['predictions'].get('legible_bad',0):,} legible-bad predictions. Class is the maximum raw logit; there is no threshold or annotation override. Relative to E5 FFN-v2, {newly_rejected:,} previously retained documents are now rejected and {recovered:,} previously rejected documents are recovered.",'',
           '| Previous class | New class | Documents |','|---|---|---:|']
    lines += [f'| {old} | {new} | {count:,} |' for (old,new),count in sorted(transitions.items())]
    change_notes=a.filtering/'changed_decision_notes.json'
    if change_notes.exists():
        notes=json.loads(change_notes.read_text())
        if {r['sample_id'] for r in notes['observations']} != {r['sample_id'] for r in selected}:
            raise ValueError('Inspection notes do not match the seeded changed-decision sample')
        lines += ['', 'A seeded spot-check of six newly rejected and six recovered documents found real loan/keyword-spam removals, but also clear regressions among recovered pages: a cross-topic UGG page, parasite-keyword salad and toy-catalog/tech-news stitching. Other recovered examples have mixed extraction, repetitive directory text or awkward product promotion. Therefore the new pool should not be assumed cleaner merely because it is smaller, and the 523 recoveries need review before replacing the earlier filter.', '',
                  'These are exploratory excerpt observations, not a corpus-purity estimate or new classifier labels. Full evidence is in changed_decision_samples.parquet; observations are in the filtering run’s changed_decision_notes.json.', '',
                  '| Transition | Sample ID | Inspection observation |','|---|---|---|']
        for row in notes['observations']:
            lines.append(f"| {row['transition']} | {row['sample_id']} | {row['observation']} |")
    lines += ['', '## User-reviewed loan documents', '',
              'These diagnostics include fitting examples and a targeted cluster chosen after examining the previous model. They are not a fresh random generalization benchmark. Validation/test domains are separate from training; original evaluation domains remain outside the sweep.', '',
              '| Classifier partition | Docs | Correct class | Good retained | Word salad retained |', '|---|---:|---:|---:|---:|']
    for split,r in diagnostics.items(): lines.append(f"| {split} | {r['documents']} | {r['correct']} | {r['good_text_retained']} | {r['word_salad_retained']} |")
    residual_notes=a.filtering/'loan_residual_notes.json'
    if residual_notes.exists():
        notes=json.loads(residual_notes.read_text())
        lines += ['', 'The three retained user-word-salad records were inspected directly. One is clear random-word loan spam; two are readable construction/archive or mortgage-promotional text. Their user labels were preserved. This is a possible taxonomy/quality-label mismatch for the latter two, not evidence that their model predictions meet the desired promotion filter.', '',
                  '| Archived source | Good-text probability | Inspection observation |','|---|---:|---|']
        for row in notes['observations']:
            lines.append(f"| {row['url']} | {row['p_good_text']:.6f} | {row['observation']} |")
        lines += ['', 'Full archived examples and inspection notes are in the filtering run: loan_residual_examples.parquet and loan_residual_notes.json. No threshold changes or manual retention overrides were made.']
    lines += ['', '## Reclustering retained documents', '',
              'Refitted PCA67/full SVD/no whitening + HDBSCAN leaf20/5, and UMAP10/cosine/30 neighbors/min_dist0/seeds42,43 + leaf50/10. A separate 2D UMAP is display only. Full-pool and matched-pilot fits are separate; their cluster IDs do not transfer.', '',
              '| Fit | Documents | Method | Clusters | Assigned | Original-space neighbor agreement | PCA67 variance |', '|---|---:|---|---:|---:|---:|---:|']
    for name,m in [('Full retained',clustering),('Original pilot retained',pilot_fit)]:
        for r in m['results']:
            lines.append(f"| {name} | {r['documents']:,} | {r['method']} | {r['clusters']} | {r['assigned_fraction']:.1%} | {r['original_knn_agreement_assigned']:.3f} | {r['retained_pca_variance']:.1%} |")
    lines += ['', f"Full-pool cross-seed stability: `{json.dumps(clustering['stability'])}`.", '',
              f"Matched-pilot cross-seed stability: `{json.dumps(pilot_fit['stability'])}`.", '',
              'The matched-pilot comparison restricts the earlier Gemma assignments to the identical retained IDs. It avoids confusing an encoder change or sample-size expansion with a filtering effect. Both-assigned ARI excludes noise; directional best Jaccard permits many-to-one matches. These remain geometry metrics, not content-quality scores.', '',
              '| Method | Old clusters on identical retained IDs | Old assigned | Both-assigned ARI | Weighted best Jaccard |', '|---|---:|---:|---:|---:|']
    for r in agreement:
        ari=f"{r['ari_both_assigned']:.3f}" if r['ari_both_assigned'] is not None else 'n/a'
        lines.append(f"| {r['method']} | {r['original_clusters_on_retained']} | {r['original_assigned_fraction_on_retained']:.1%} | {ari} | {r['weighted_best_jaccard']:.3f} |")
    lines += ['', '## Earlier reviewed pilot groups most affected', '',
              '| Old Gemma cluster | Description | Docs | Retained | Removed |', '|---:|---|---:|---:|---:|']
    for r in sorted([r for r in retention if r['reference_cluster']>=0],key=lambda r:(-r['removed_fraction'],-r['documents']))[:15]:
        lines.append(f"| {r['reference_cluster']} | {r['description']} | {r['documents']} | {r['retained']} | {r['removed_fraction']:.1%} |")
    lines += ['', '## Limits and evidence', '',
              'Most labels still come from earlier cluster/domain propagation. The joint clustering used in discovery is transductive, the loan review is targeted, and domains can share campaigns/templates. The old E5 test result and new result have revised labels and some new domains. Neither test accuracy nor fewer clusters proves corpus purity. New retained clusters have archived central/boundary/random examples; their pilot-overlap topic hints are not new quality labels. No predictions are written into the manual label store.', '',
              'See classifier report.md/results.png; full and pilot clustering.png; loan_review_audit.parquet; filter_changes.parquet; pilot_cluster_retention.parquet; full_cluster_reference_hints.parquet; and changed_decision_samples.parquet. Source inputs, model revisions, labels, splits, checksums and seeds are frozen in the linked run manifests.', '']
    (a.output/'report.md').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(__file__,a.output/Path(__file__).name)
    manifest={'status':'completed','created_at':now(),'parameters':{k:str(v) for k,v in vars(a).items()},
              'loan_review_diagnostics':diagnostics,'paired_original_test':paired_test,'newly_rejected':newly_rejected,'recovered':recovered,
              'input_checksums':{str(p):file_hash(p) for p in [a.classifier/'manifest.json',a.filtering/'manifest.json',a.clustering/'manifest.json',a.pilot_clustering/'manifest.json',old/'manifest.json',review/'manifest.json']}}
    manifest['outputs']={p.name:file_hash(p) for p in a.output.iterdir() if p.is_file()}
    save(a.output/'manifest.json',manifest)
    print(a.output/'report.md')


if __name__=='__main__': main()
