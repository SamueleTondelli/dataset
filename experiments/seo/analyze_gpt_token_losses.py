"""Inspect per-token likelihoods in two archived dating-cluster examples."""

import argparse
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import shutil

os.environ.setdefault('MPLCONFIGDIR', '/tmp/dataset-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
from torch.nn import functional as F

import train_gru as shared
from train_gpt import DEFAULT as MODEL, GPTLM

ROOT = shared.ROOT
AUDIT = ROOT / 'artifacts/seo-filtering/gpt-cluster-distributions-v1'
OLD = ROOT / 'artifacts/seo-filtering/gemma2-cluster-score-audit-v1'
REVIEW = ROOT / 'artifacts/seo-filtering/gemma2-cluster-distributions-v1'
OUTPUT = ROOT / 'artifacts/seo-filtering/gpt-dating-token-losses-v1'
EXAMPLES = {'salad': 'replication:A:000_00000.parquet:152450',
            'coherent': 'replication:B:001_00000.parquet:35840'}
STARTS = {
    'salad': ['ma, il discorso', 'contratto di lavoro', 'vicino alle piste', 'michele con',
              'sono chiara', 'il tempo trascorso', 'quest’anno ricorrono',
              'la vincente del match', 'borsa daniela', 'area: sanitaria', 'fu paolo vi',
              'sottoposta la questione', 'università degli studi', 'le enormi sale',
              'le nostre sono chat', 'pon fse', 'la mia vocazione', 'la costa d’orlando',
              'cine20', 'ovviamente servono', 'a costi molto bassi', 'tornare in salute',
              'sono interessato', 'inoltre sempre'],
    'coherent': ['il principe azzurro stagione 2', 'angelo – 30 anni', 'casper – 26 anni',
                 'donavon – 22 anni', 'jacob – 26 anni', 'jimmy – 33 anni',
                 'julian – 27 anni', 'leslie – 31 anni', 'lorenzo – 28 anni',
                 'marcel – 37 anni', 'olaf – 37 anni', 'rick – 34 anni',
                 'scott – 26 anni', '“evangelista di internet']}


@torch.inference_mode()
def token_losses(model, ids, context, device):
    model.eval()
    result = np.full(len(ids) + 1, np.nan, dtype=np.float64)
    chunks = [(start, x, y) for start, (_, x, y) in zip(
        range(0, len(ids) + 1, context), shared.segments([ids], context))]
    chunks.sort(key=lambda r: len(r[1]))
    for offset in range(0, len(chunks), 64):
        batch = chunks[offset:offset + 64]
        x, y = shared.collate(batch, device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
            logits = model(x)
        nll = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                               reduction='none', ignore_index=-100).view_as(y)
        values = nll.double().cpu().numpy() / math.log(2)
        for i, (start, _, targets) in enumerate(batch):
            result[start:start + len(targets)] = values[i, :len(targets)]
    assert np.isfinite(result).all() and (result >= 0).all()
    return result


def describe(values):
    return {'mean': float(np.mean(values)), 'std': float(np.std(values)),
            **{name: float(v) for name, v in zip(['min', 'median', 'p90', 'p95', 'p99', 'max'],
                                                np.quantile(values, [0, .5, .9, .95, .99, 1]))}}


def smooth(values, width):
    return np.convolve(values, np.ones(width) / width, mode='valid')


def analyze(model_dir, output, device):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    output.mkdir(parents=True)
    (output / 'inputs').mkdir()
    archived = {r['sample_id']: r for r in pq.read_table(AUDIT / 'reviewed_scores.parquet').to_pylist()}
    paths = [folder / 'review_documents.parquet' for folder in [REVIEW, OLD, OLD / 'fresh_transfer']]
    texts = {r['sample_id']: r for p in paths for r in pq.read_table(p).to_pylist()
             if r['sample_id'] in EXAMPLES.values()}
    selected, models = shared.load_pair(model_dir, device, GPTLM)
    context = selected['context']
    sp = spm.SentencePieceProcessor(model_file=str(model_dir / 'sentencepiece.model'))
    all_rows, documents, distributions, transitions, windows, extremes = [], [], [], [], [], []
    for name, sample_id in EXAMPLES.items():
        source, ref = texts[sample_id], archived[sample_id]
        text = shared.normalize(source['text'])
        proto = sp.encode(text, out_type='immutable_proto')
        pieces = list(proto.pieces)
        ids = [p.id for p in pieces]
        assert ids == sp.encode(text) and len(ids) == ref['tokens']
        assert all(text[p.begin:p.end] == p.surface for p in pieces)
        good, salad = [token_losses(m, ids, context, device) for m in models]
        delta = good - salad
        assert abs(float(good.mean()) - ref['loss_good']) < .001
        assert abs(float(salad.mean()) - ref['loss_word_salad']) < .001
        n = len(ids)
        rows = []
        for i in range(n + 1):
            piece = pieces[i] if i < n else None
            rows.append({'example': name, 'sample_id': sample_id, 'writing': ref['writing'],
                'token_index': i, 'token_id': piece.id if piece else 2,
                'piece': piece.piece if piece else '</s>', 'surface': piece.surface if piece else '',
                'begin': piece.begin if piece else len(text), 'end': piece.end if piece else len(text),
                'eos': piece is None, 'chunk': i // context, 'position_in_chunk': i % context,
                'loss_good': float(good[i]), 'loss_salad': float(salad[i]), 'difference': float(delta[i])})
        all_rows += rows
        documents.append({'example': name, 'sample_id': sample_id, 'url': ref['url'],
                          'writing': ref['writing'], 'text': source['text'], 'normalized_text': text})
        for feature, values in [('loss_good', good), ('loss_salad', salad), ('difference', delta)]:
            distributions.append({'example': name, 'feature': feature, 'targets': len(values),
                **describe(values), 'fraction_above_zero': float(np.mean(values > 0)),
                'fraction_above_10': float(np.mean(values > 10)),
                'fraction_above_15': float(np.mean(values > 15))})
        for width in [8, 16, 32, 64]:
            for start in range(0, n + 1, width):
                end = min(start + width, n + 1)
                windows.append({'example': name, 'width': width, 'start': start, 'end': end,
                    'loss_good': float(good[start:end].mean()), 'loss_salad': float(salad[start:end].mean()),
                    'difference': float(delta[start:end].mean()),
                    'context_resets': sum(i % context == 0 for i in range(start, end)),
                    'text': ''.join(r['surface'] for r in rows[start:end])})
        missing = []
        for phrase in STARTS[name]:
            pos = text.find(phrase)
            if pos < 0:
                missing.append(phrase)
                continue
            i = next(i for i, p in enumerate(pieces) if p.end > pos)
            for width in [8, 16, 32]:
                end = min(i + width, n + 1)
                background = smooth(good, end - i)
                transitions.append({'example': name, 'phrase': phrase, 'char_start': pos,
                    'token_start': i, 'position_in_chunk': i % context, 'width': end - i,
                    'loss_good': float(good[i:end].mean()), 'loss_salad': float(salad[i:end].mean()),
                    'difference': float(delta[i:end].mean()),
                    'good_loss_window_percentile': float(np.mean(background <= good[i:end].mean())),
                    'crosses_reset': any(j % context == 0 for j in range(i, end)),
                    'text': text[max(0, pos - 50):min(len(text), pos + 160)]})
        for feature in ['loss_good', 'loss_salad', 'difference']:
            order = sorted(rows, key=lambda r: r[feature], reverse=True)[:15]
            for rank, row in enumerate(order, 1):
                extremes.append({'rank_feature': feature, 'rank': rank, **row,
                    'surrounding_text': text[max(0, row['begin'] - 65):min(len(text), row['end'] + 65)]})
        print(json.dumps({'example': name, 'targets': n + 1, 'correlation': float(np.corrcoef(good, salad)[0, 1]),
                          'good': describe(good), 'salad': describe(salad), 'difference': describe(delta),
                          'salad_favored_fraction': float(np.mean(delta > 0)), 'missing_phrases': missing}), flush=True)
    for filename, rows in [('documents.parquet', documents), ('token_losses.parquet', all_rows),
                           ('distributions.parquet', distributions), ('transition_windows.parquet', transitions),
                           ('windows.parquet', windows), ('extreme_tokens.parquet', extremes)]:
        shared.write(output / filename, rows)
    plot(output, all_rows, context)
    heatmap(output, all_rows, documents, context)
    summary(output, all_rows, distributions, transitions)
    for p in [Path(__file__), Path(__file__).with_name('train_gpt.py'), Path(__file__).with_name('train_gru.py')]:
        shutil.copyfile(p, output / 'inputs' / p.name)
    source_paths = [*paths, AUDIT / 'reviewed_scores.parquet', model_dir / 'classifier.json',
                    model_dir / 'sentencepiece.model', *[model_dir / f'{c}.pt' for c in shared.PAIRS[selected['pair']]]]
    shared.save(output / 'manifest.json', {'status': 'completed', 'created_at': datetime.now(timezone.utc).isoformat(),
        'model': str(model_dir), 'selected': selected, 'examples': EXAMPLES, 'device': device,
        'precision': 'FP16 forward autocast on CUDA; FP32 cross entropy; float64 token summaries',
        'method': 'Exactly the frozen128-target nonoverlapping segmentation, BOS/preceding real token inputs and all tails/EOS. Loss = -log2 P(target). Difference = loss_good-loss_salad. Character offsets refer to NFKC/lowercase/whitespace-normalized text.',
        'transitions': 'Manually identified fragment starts versus article sections/contestant profiles; descriptive windows of8/16/32 subsequent targets. Not a blinded or statistically independent boundary benchmark.',
        'smoothing': '32-token rolling averages smooth existing losses only, without changing model context.',
        'validation': 'Target IDs, decoded surfaces/character offsets and complete target/EOS counts checked; mean per-token losses match archived document scores within .001 bits/token.',
        'limits': 'Two deliberately chosen known examples. Tail/transition summaries are diagnostic, not a calibrated detector or population estimate.',
        'inputs': {str(p): shared.digest(p) for p in source_paths},
        'outputs': {str(p.relative_to(output)): shared.digest(p) for p in output.rglob('*') if p.is_file()}})


def plot(output, rows, context):
    fig, axs = plt.subplots(2, 3, figsize=(17, 8))
    for axes, name in zip(axs, EXAMPLES):
        rr = [r for r in rows if r['example'] == name]
        good = np.array([r['loss_good'] for r in rr])
        salad = np.array([r['loss_salad'] for r in rr])
        delta = good - salad
        for values, color, label in [(good, '#2166ac', 'Good LM'), (salad, '#d6604d', 'Salad LM')]:
            axes[0].step(np.sort(values), np.arange(1, len(values) + 1) / len(values),
                         color=color, label=label, where='post')
            axes[1].plot(np.arange(31, len(values)), smooth(values, 32), color=color, label=label, lw=1.2)
        axes[1].scatter(np.arange(len(good)), good, color='#76818b', s=3, alpha=.14, label='Raw good-LM token loss')
        axes[2].plot(delta, color='#a5abb0', lw=.5, alpha=.5)
        axes[2].plot(np.arange(31, len(delta)), smooth(delta, 32), color='#7952a5', lw=1.4, label='32-token average')
        axes[2].axhline(0, color='black', ls='--', lw=.8)
        for ax in axes[1:]:
            for start in range(context, len(rr), context):
                ax.axvline(start, color='#9d82b6', lw=.6, alpha=.35)
        axes[0].set(title=f'{name}: token-loss ECDF · n={len(rr)}', xlabel='Token loss (bits)', ylabel='Fraction of targets', xlim=(0, 25), ylim=(0, 1.02))
        axes[1].set(title='Local losses and individual surprises', xlabel='Target token index', ylabel='Bits/target')
        axes[2].set(title=f'Good − salad · mean {delta.mean():+.3f}', xlabel='Target token index', ylabel='Bits/target difference')
        for ax in axes:
            ax.grid(alpha=.15)
            ax.legend(fontsize=8, loc='best')
    fig.suptitle('Paired GPT token losses: stitched dating page versus coherent dating-show article', fontsize=15)
    fig.text(.5, .005, 'Higher good−salad favors the salad LM. Thin vertical lines:128-token context resets. Smoothing changes no model predictions.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .025, 1, .95))
    fig.savefig(output / 'token_loss_distributions.png', dpi=170)
    plt.close(fig)
    # Zoom in on the exact fragment switches quoted in the conversation.
    rr = [r for r in rows if r['example'] == 'salad' and r['token_index'] < context]
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    x = [r['token_index'] for r in rr]
    axes[0].plot(x, [r['loss_good'] for r in rr], color='#2166ac', marker='.', lw=1, label='Good LM')
    axes[0].plot(x, [r['loss_salad'] for r in rr], color='#d6604d', marker='.', lw=1, label='Salad LM')
    delta = [r['difference'] for r in rr]
    axes[1].bar(x, delta, color=['#d6604d' if v > 0 else '#2166ac' for v in delta], width=.85)
    axes[1].axhline(0, color='black', lw=.8)
    labels = [r for r in pq.read_table(output / 'transition_windows.parquet').to_pylist()
              if r['example'] == 'salad' and r['width'] == 8 and r['token_start'] < context]
    for r, point in zip(labels, [(26, 22), (52, 25), (85, 22), (109, 25)]):
        i = r['token_start']
        axes[0].annotate(r['phrase'], xy=(i, rr[i]['loss_good']), xytext=point,
                         ha='center', fontsize=9, arrowprops={'arrowstyle':'->','color':'#555'})
        for ax in axes:
            ax.axvline(i, color='#555', ls=':', lw=.7, alpha=.5)
    axes[0].set(title='First context of the salad: individual token surprises at fragment switches',
                ylabel='Token loss (bits)', ylim=(0, 27))
    axes[1].set(title='Paired evidence: red favors salad LM; blue favors good LM',
                ylabel='Good − salad (bits)', xlabel='Target token index; all within the original first128-token context')
    axes[0].legend(loc='upper left', ncol=2)
    for ax in axes:
        ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(output / 'first_context_transitions.png', dpi=170)
    plt.close(fig)


def heatmap(output, rows, documents, context):
    sections = []
    for doc in documents:
        chunks = []
        rr = [r for r in rows if r['example'] == doc['example']]
        for chunk in sorted({r['chunk'] for r in rr}):
            spans = []
            for r in [r for r in rr if r['chunk'] == chunk]:
                display = '[EOS]' if r['eos'] else r['surface']
                if not display:
                    display = '·'
                title = f"#{r['token_index']} {r['piece']} | good {r['loss_good']:.3f} | salad {r['loss_salad']:.3f} | difference {r['difference']:+.3f} bits"
                spans.append(f"<span data-g='{r['loss_good']}' data-s='{r['loss_salad']}' data-d='{r['difference']}' title='{html.escape(title, quote=True)}'>{html.escape(display)}</span>")
            chunks.append(f"<div class='chunk'><small>Context {chunk}: targets {chunk*context}–{min((chunk+1)*context-1,len(rr)-1)}</small><div class='text'>{''.join(spans)}</div></div>")
        sections.append(f"<section><h2>{doc['example']}: {html.escape(doc['writing'])}</h2><p>{html.escape(doc['url'])}</p>{''.join(chunks)}</section>")
    header = """<!doctype html><meta charset='utf-8'><title>GPT token losses in two dating samples</title>
<style>body{max-width:1300px;margin:30px auto;padding:0 16px;font:16px system-ui;color:#203040}.text{white-space:pre-wrap;line-height:2.1}.text span{padding:2px 0}small{color:#607080}.chunk{border-top:1px solid #ddd;padding:12px 0}select{padding:8px}section{margin:40px 0}nav{position:sticky;top:0;background:white;padding:15px;border-bottom:1px solid #ddd;z-index:3}</style>
<h1>Per-token paired-GPT losses</h1><p>Exact normalized text and original128-token context resets. Hover a token for its ID/piece and both losses in bits. Dots mark empty-surface tokens; EOS is included.</p>
<nav><label>Color: <select id='mode'><option value='d'>Good−salad difference</option><option value='g'>Good-LM loss</option><option value='s'>Salad-LM loss</option></select></label><p id='legend'></p></nav>"""
    script = """<script>function paint(){let mode=document.getElementById('mode').value;document.querySelectorAll('span[data-g]').forEach(e=>{let v=Number(e.dataset[mode]);let a=mode==='d'?Math.min(Math.abs(v)/4,1)*.72:Math.min(v/18,1)*.8;e.style.backgroundColor=mode==='d'?(v>0?'rgba(220,70,50,'+a+')':'rgba(45,105,185,'+a+')'):'rgba(220,70,50,'+a+')';});document.getElementById('legend').textContent=mode==='d'?'Red: salad LM predicts better. Blue: good LM predicts better. Color saturates at±4 bits.':'Darker red: harder-to-predict target. Color saturates at18 bits.';}document.getElementById('mode').onchange=paint;paint();</script>"""
    (output / 'token_heatmap.html').write_text(header + ''.join(sections) + script)


def summary(output, rows, distributions, transitions):
    lookup = {(r['example'], r['feature']): r for r in distributions}
    diagnostics = {}
    for name in EXAMPLES:
        rr = [r for r in rows if r['example'] == name]
        good, salad, delta = [np.array([r[k] for r in rr])
                              for k in ['loss_good', 'loss_salad', 'difference']]
        nonreset = [r for r in rr if r['position_in_chunk'] >= 8]
        blocks = [delta[i:i+32] for i in range(0, len(delta)-31, 32)]
        diagnostics[name] = {'targets': len(rr),
            'model_loss_correlation': float(np.corrcoef(good, salad)[0, 1]),
            'fraction_salad_lm_better': float(np.mean(delta > 0)),
            'fraction_positive_full_32token_blocks': float(np.mean([b.mean() > 0 for b in blocks])),
            'nonreset_targets': len(nonreset),
            'nonreset_mean_good': float(np.mean([r['loss_good'] for r in nonreset])),
            'nonreset_mean_difference': float(np.mean([r['difference'] for r in nonreset]))}
    shared.save(output / 'diagnostics.json', diagnostics)
    texts = {r['example']: r['normalized_text'] for r in pq.read_table(output / 'documents.parquet').to_pylist()}
    lines = ['# Token losses in the two dating-cluster examples', '',
        'Losses are in bits per target, including EOS. Each document uses exactly the frozen128-token chunks; no additional context or model changes. Difference means good-LM loss minus salad-LM loss.', '',
        'The two absolute-loss distributions overlap heavily. Some fragment changes have sharp first-token spikes that quickly disappear over the following familiar phrase. Both models can be surprised by the same transition, and coherent writing also has large spikes. Averaging dilutes some evidence, while the paired token signal itself is often weak or points in the wrong direction.', '',
        '| Example | Feature | Mean | Median | p90 | p95 | p99 | Max |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in distributions:
        lines.append('| ' + r['example'] + ' | ' + r['feature'] + ' | ' + ' | '.join(f'{r[k]:.3f}' for k in ['mean','median','p90','p95','p99','max']) + ' |')
    lines += ['', '![Loss distributions](token_loss_distributions.png)', '',
        '## Main findings', '',
        f"Good-LM p95 is {lookup['salad','loss_good']['p95']:.3f} bits for salad versus {lookup['coherent','loss_good']['p95']:.3f} for the coherent article. The salad LM predicts better on {diagnostics['salad']['fraction_salad_lm_better']:.1%} of salad targets versus {diagnostics['coherent']['fraction_salad_lm_better']:.1%} of coherent targets. The upper paired-difference tail is also larger in the coherent article: p99 {lookup['coherent','difference']['p99']:.3f} versus {lookup['salad','difference']['p99']:.3f}. Thus replacing the mean with a large-loss or large-positive-difference tail would not cleanly separate this pair.", '',
        'At the employment switch, the first token `contratto` has good/salad loss14.946/14.526 bits, only+.419 bits of paired evidence despite both models being surprised. The following `di` and `lavoro` have differences−1.340 and−2.418. At the skating switch, `vicino` has loss14.521/13.643, difference+.877. These are genuine local surprises, but they do not supply a large, sustained salad-specific signal.', '',
        '![First-context transitions](first_context_transitions.png)', '',
        'The first quoted fragment changes are inside the first128-token context, not at artificial resets. At the employment fragment (token63), the next8-token good-LM loss is5.939 bits (28th percentile of that page’s8-token windows), versus7.901 for the salad LM: paired evidence favors good by1.962 bits/token. The skiing fragment starts at token75; its next8-token difference is−.590. By contrast the later chat/free-registration wording has difference+2.884 over8 targets. This is consistent with topic/style/template affinity contributing more than discourse continuity in this case.', '',
        'The coherent article also has genuine large local surprises: its Leslie profile starts with an8-target good-LM loss of12.715 bits, at the top of that page’s8-token windows. Individual spikes include names, awkward translated phrases and subword continuations. A spike by itself does not identify an incoherent transition.', '',
        f"Excluding the first8 targets of every context chunk leaves good-LM mean loss {diagnostics['salad']['nonreset_mean_good']:.3f}/{diagnostics['coherent']['nonreset_mean_good']:.3f} and paired difference {diagnostics['salad']['nonreset_mean_difference']:+.3f}/{diagnostics['coherent']['nonreset_mean_difference']:+.3f} (salad/coherent). Context resets do not reverse the result. These are selected two-document diagnostics, not a validated alternative scoring rule.", '',
        '## Local windows at manually identified transitions', '',
        'Fragment starts in the salad versus section/profile starts in the coherent article. These are chosen descriptions, not an independent boundary-detection benchmark. Percentile compares the good-LM8-token mean with all such windows in that same document. A context reset can elevate loss without a topic change.', '',
        '| Example | Start | Token / position in128 | Good8 | Salad8 | Difference8 | Good-window percentile | Reset inside window? |', '|---|---|---|---:|---:|---:|---:|---|']
    for r in transitions:
        if r['width'] == 8:
            lines.append(f"| {r['example']} | {r['phrase']} | {r['token_start']} / {r['position_in_chunk']} | {r['loss_good']:.3f} | {r['loss_salad']:.3f} | {r['difference']:+.3f} | {r['good_loss_window_percentile']:.1%} | {r['crosses_reset']} |")
    lines += ['', '## Largest individual surprises under the good LM', '']
    for name in EXAMPLES:
        lines += [f'### {name}', '', '| Token | Good loss | Salad loss | Difference | Normalized surrounding text |', '|---|---:|---:|---:|---|']
        for r in sorted([r for r in rows if r['example'] == name], key=lambda r: r['loss_good'], reverse=True)[:10]:
            context = texts[name][max(0, r['begin']-45):r['end']+45].replace('|', '\\|')
            lines.append(f"| `{r['piece']}` | {r['loss_good']:.3f} | {r['loss_salad']:.3f} | {r['difference']:+.3f} | …{context}… |")
    lines += ['', '`token_heatmap.html` colors every target and exposes both model losses on hover. `token_losses.parquet`, `windows.parquet`, `transition_windows.parquet`, `extreme_tokens.parquet` and `documents.parquet` retain all values and text. This is a two-example diagnosis, not evidence that a tail/window statistic generalizes as a detector.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    analyze(args.model, args.output, args.device)
