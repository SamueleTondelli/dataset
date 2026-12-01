"""Filter the local FineWeb2-HQ 10B dataset across 3 resumable sessions without cloning inputs.

Applies:
  1. BaselineFilter (language_score >= 0.98, 500 <= chars <= 50_000, bad_domains, non_alnum <= 0.30)
  2. Shared XLM-R 3-class FFN classifier (argmax == good_text; no HQ-Plus head)
  3. Paired GPT95 filter (H_good - H_salad <= -0.06563484210991356)

Chunk coherence filtering is intentionally omitted.

Run each session independently against the same output directory:
  uv run --offline --no-sync --group embeddings --group gpt python -u -m pipelines.filter_fineweb2_hq --session 1
  uv run --offline --no-sync --group embeddings --group gpt python -u -m pipelines.filter_fineweb2_hq --session 2
  uv run --offline --no-sync --group embeddings --group gpt python -u -m pipelines.filter_fineweb2_hq --session 3
"""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datatrove.data import Document
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.seo.filter_cluster_fineweb2_hq import (
    XLMRClassifierFilter,
    preload_stage,
    sync_device,
)
from pipelines.fineweb2 import (
    ROOT,
    BaselineFilter,
    FilterConfig,
    git_output,
    load_bad_domains,
    positive_int,
    sha256,
    write_json,
)
from pipelines.filter_fineweb2 import ASSETS, validate_models
from pipelines.filter_fw2_100k import FLYWHEEL
from pipelines.score_filters import GPTScoreFilter


EXTRA_FIELDS = [
    pa.field("source_part", pa.string()),
    pa.field("source_shard", pa.string()),
    pa.field("source_row", pa.int64()),
    pa.field("classifier_score", pa.float64()),
    pa.field("classifier_prediction", pa.string()),
    pa.field("gpt_score", pa.float64()),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, value: dict):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def split_shards_balanced(outputs: list[dict], num_sessions: int = 3) -> list[list[dict]]:
    """Partition ordered shard entries into num_sessions contiguous character-balanced slices."""
    n = len(outputs)
    if num_sessions < 1 or num_sessions > n:
        raise ValueError(f"num_sessions ({num_sessions}) must be in [1, {n}]")
    if num_sessions == 1:
        return [list(outputs)]
    chars = [int(e["characters"]) for e in outputs]
    prefix = [0]
    for c in chars:
        prefix.append(prefix[-1] + c)

    # DP over contiguous partitions minimizing (max_slice - min_slice) or max slice
    if num_sessions == 3:
        best = None
        for i in range(1, n - 1):
            c1 = prefix[i]
            for j in range(i + 1, n):
                c2 = prefix[j] - prefix[i]
                c3 = prefix[n] - prefix[j]
                spread = max(c1, c2, c3) - min(c1, c2, c3)
                key = (spread, max(c1, c2, c3), i, j)
                if best is None or key < best[0]:
                    best = (key, [outputs[:i], outputs[i:j], outputs[j:]])
        return best[1]

    # General fallback for other session counts: greedy prefix targeting equal characters
    target = prefix[n] / num_sessions
    cuts = [0]
    for s in range(1, num_sessions):
        goal = s * target
        lo = cuts[-1] + 1
        hi = n - (num_sessions - s)
        idx = min(range(lo, hi + 1), key=lambda k: abs(prefix[k] - goal))
        cuts.append(idx)
    cuts.append(n)
    return [outputs[a:b] for a, b in zip(cuts, cuts[1:])]


def ensure_split_plan(output_dir: Path, source_dir: Path, source_manifest: dict, num_sessions: int,
                      baseline_config: FilterConfig, policy: dict, bad_domains_count: int) -> dict:
    """Create or verify the frozen multi-session split plan referencing source shards directly."""
    plan_path = output_dir / "splits.json"
    source_manifest_hash = sha256(source_dir / "manifest.json")
    groups = split_shards_balanced(source_manifest["outputs"], num_sessions)
    expected_sessions = {}
    for idx, grp in enumerate(groups, 1):
        expected_sessions[str(idx)] = dict(
            session=idx,
            shards=[e["file"] for e in grp],
            source_shards=[e["source_shard"] for e in grp],
            shard_count=len(grp),
            rows=sum(int(e["rows"]) for e in grp),
            characters=sum(int(e["characters"]) for e in grp),
        )
    expected = dict(
        source_dir=str(source_dir.resolve()),
        source_manifest_sha256=source_manifest_hash,
        source_revision=source_manifest["revision"],
        source_license=source_manifest["license"],
        num_sessions=num_sessions,
        baseline_filters=asdict(baseline_config),
        blocked_domains=bad_domains_count,
        policy=dict(name=policy["name"], gpt_cut=policy["gpt_cut"], chunk_filter="disabled"),
        sessions=expected_sessions,
    )
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing != expected:
            raise ValueError(f"Existing split plan {plan_path} differs from current source/config")
        return existing
    save_json(plan_path, expected)
    return expected


def filter_shard(
    source_path: Path,
    shard_entry: dict,
    out_path: Path,
    baseline: BaselineFilter,
    classifier: XLMRClassifierFilter,
    gpt: GPTScoreFilter,
    *,
    device: str,
    batch_size: int,
    max_docs: int | None = None,
    progress_cb=None,
) -> dict:
    """Stream one shard through BaselineFilter -> XLMRClassifierFilter -> GPTScoreFilter."""
    part_file = shard_entry["file"]
    source_shard = shard_entry["source_shard"]

    counts = Counter()
    rejected = Counter()
    classifier_preds = Counter()
    stage_seconds = dict(baseline=0.0, classifier=0.0, gpt=0.0)
    stage_docs_in = dict(baseline=0, classifier=0, gpt=0)
    stage_chars_in = dict(baseline=0, classifier=0, gpt=0)

    retained_rows = []
    source_schema = pq.read_schema(source_path).remove_metadata()
    out_schema = pa.schema(list(source_schema) + EXTRA_FIELDS)

    pending_docs = []
    pending_records = []

    def flush_gpu():
        nonlocal pending_docs, pending_records
        if not pending_docs:
            return
        # Stage 2: XLM-R FFN classifier
        n_cls = len(pending_docs)
        c_cls = sum(len(d.text) for d in pending_docs)
        sync_device(device)
        t0 = time.perf_counter()
        cls_decisions = classifier.filter_batch(pending_docs)
        sync_device(device)
        stage_seconds["classifier"] += time.perf_counter() - t0
        stage_docs_in["classifier"] += n_cls
        stage_chars_in["classifier"] += c_cls

        gpt_docs, gpt_records = [], []
        for doc, rec, dec in zip(pending_docs, pending_records, cls_decisions):
            pred = doc.metadata.get("classifier_prediction") or "invalid"
            classifier_preds[pred] += 1
            keep, reason = dec if isinstance(dec, tuple) else (dec, None)
            if keep:
                gpt_docs.append(doc)
                gpt_records.append(rec)
            else:
                if reason == "classifier_score":
                    rejected[f"classifier/{pred}"] += 1
                else:
                    rejected[f"classifier/{reason or 'rejected'}"] += 1
        counts["after_classifier"] += len(gpt_docs)

        # Stage 3: paired GPT95
        if gpt_docs:
            n_gpt = len(gpt_docs)
            c_gpt = sum(len(d.text) for d in gpt_docs)
            sync_device(device)
            t0 = time.perf_counter()
            gpt_decisions = gpt.filter_batch(gpt_docs)
            sync_device(device)
            stage_seconds["gpt"] += time.perf_counter() - t0
            stage_docs_in["gpt"] += n_gpt
            stage_chars_in["gpt"] += c_gpt

            for doc, rec, dec in zip(gpt_docs, gpt_records, gpt_decisions):
                keep, reason = dec if isinstance(dec, tuple) else (dec, None)
                if keep:
                    counts["retained_documents"] += 1
                    counts["retained_characters"] += len(doc.text)
                    retained_rows.append(rec | dict(
                        source_part=part_file,
                        source_shard=source_shard,
                        source_row=doc.metadata["source_row"],
                        classifier_score=doc.metadata["classifier_score"],
                        classifier_prediction=doc.metadata["classifier_prediction"],
                        gpt_score=doc.metadata["gpt_score"],
                    ))
                else:
                    rejected[f"gpt/{reason or 'gpt_score'}"] += 1
            counts["after_gpt"] = counts["retained_documents"]

        pending_docs = []
        pending_records = []

    t_shard_start = time.perf_counter()
    with pq.ParquetFile(source_path) as pf:
        row_index = 0
        for batch in pf.iter_batches(batch_size=512):
            records = batch.to_pylist()
            if max_docs is not None:
                remaining = max_docs - row_index
                if remaining <= 0:
                    break
                records = records[:remaining]

            t0 = time.perf_counter()
            for rec in records:
                text = rec["text"]
                counts["input_documents"] += 1
                counts["input_characters"] += len(text)
                stage_docs_in["baseline"] += 1
                stage_chars_in["baseline"] += len(text)
                doc = Document(
                    id=rec["id"],
                    text=text,
                    metadata=dict(
                        url=rec["url"],
                        language_score=rec["language_score"],
                        source_row=row_index,
                    ),
                )
                row_index += 1
                res = baseline.filter(doc)
                if res is True:
                    counts["after_baseline"] += 1
                    pending_docs.append(doc)
                    pending_records.append(rec)
                else:
                    reason = res[1] if isinstance(res, tuple) else "baseline"
                    rejected[f"baseline/{reason}"] += 1
            stage_seconds["baseline"] += time.perf_counter() - t0

            while len(pending_docs) >= batch_size:
                chunk_docs = pending_docs[:batch_size]
                chunk_recs = pending_records[:batch_size]
                rest_docs = pending_docs[batch_size:]
                rest_recs = pending_records[batch_size:]
                pending_docs, pending_records = chunk_docs, chunk_recs
                flush_gpu()
                pending_docs, pending_records = rest_docs, rest_recs
                if progress_cb is not None:
                    progress_cb(counts, rejected, stage_seconds)

            if max_docs is not None and row_index >= max_docs:
                break

    flush_gpu()
    if progress_cb is not None:
        progress_cb(counts, rejected, stage_seconds, force=True)

    if counts["input_documents"] != counts["retained_documents"] + sum(rejected.values()):
        raise ValueError(f"Count reconciliation failed on {part_file}")

    if retained_rows:
        table = pa.Table.from_pylist(retained_rows, schema=out_schema)
    else:
        table = pa.Table.from_pylist([], schema=out_schema)

    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)
    shard_wall = time.perf_counter() - t_shard_start

    return dict(
        file=part_file,
        source_shard=source_shard,
        output_path=str(out_path),
        output_sha256=sha256(out_path),
        output_bytes=out_path.stat().st_size,
        counts=dict(counts),
        rejected=dict(rejected),
        classifier_predictions=dict(classifier_preds),
        stage_seconds=stage_seconds,
        stage_docs_in=stage_docs_in,
        stage_chars_in=stage_chars_in,
        wall_seconds=round(shard_wall, 2),
        completed_at=now(),
    )


def update_top_manifest(output_dir: Path, split_plan: dict, source_manifest: dict):
    """Aggregate completed session manifests into output_dir/manifest.json."""
    sessions_state = {}
    agg_counts = Counter()
    agg_rejected = Counter()
    agg_preds = Counter()
    total_bytes = 0
    all_completed = True

    for sid in sorted(split_plan["sessions"], key=int):
        spath = output_dir / f"sessions/session-{sid}/manifest.json"
        if spath.exists():
            sm = json.loads(spath.read_text(encoding="utf-8"))
            st = sm.get("status", "unknown")
            sessions_state[sid] = dict(
                status=st,
                shards_completed=len(sm.get("completed_shards", {})),
                shards_total=split_plan["sessions"][sid]["shard_count"],
                counts=sm.get("totals", {}).get("counts", {}),
                finished_at=sm.get("finished_at"),
            )
            if st != "completed":
                all_completed = False
            else:
                totals = sm["totals"]
                agg_counts.update(totals["counts"])
                agg_rejected.update(totals["rejected"])
                agg_preds.update(totals["classifier_predictions"])
                total_bytes += totals["output_bytes"]
        else:
            all_completed = False
            sessions_state[sid] = dict(
                status="pending",
                shards_completed=0,
                shards_total=split_plan["sessions"][sid]["shard_count"],
            )

    top = dict(
        status="completed" if all_completed else "in_progress",
        updated_at=now(),
        source=dict(
            dataset="epfml/FineWeb2-HQ",
            url=source_manifest["source"],
            config=source_manifest["config"],
            split=source_manifest["split"],
            revision=source_manifest["revision"],
            license=source_manifest["license"],
            synthetic=False,
            local_dir=split_plan["source_dir"],
            manifest_sha256=split_plan["source_manifest_sha256"],
        ),
        baseline_filters=split_plan["baseline_filters"],
        blocked_domains=split_plan["blocked_domains"],
        policy=split_plan["policy"],
        flywheel=FLYWHEEL,
        sessions=sessions_state,
        completed_sessions_totals=dict(
            counts=dict(agg_counts),
            rejected=dict(agg_rejected),
            classifier_predictions=dict(agg_preds),
            output_bytes=total_bytes,
        ),
    )
    save_json(output_dir / "manifest.json", top)


def run(args):
    import torch

    source_dir = args.source.resolve()
    output_dir = args.output.resolve()
    source_manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete":
        raise ValueError("Source FineWeb2-HQ manifest is not complete")

    baseline_config = FilterConfig(
        args.min_language_score,
        args.max_non_alphanumeric_ratio,
        args.min_chars,
        args.max_chars,
    )
    baseline_config.validate()
    bad_domains, domain_files = load_bad_domains(args.bad_domains_dir)

    model_args = argparse.Namespace(
        classifier_checkpoint=args.classifier_checkpoint,
        gpt_model_dir=args.gpt_model_dir,
        policy_manifest=args.policy_manifest,
    )
    policy, classifier_manifest_path, gpt_manifest_path = validate_models(model_args)

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False

    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(exist_ok=True)

    split_plan = ensure_split_plan(
        output_dir, source_dir, source_manifest, args.sessions,
        baseline_config, policy, len(bad_domains),
    )

    session_key = str(args.session)
    if session_key not in split_plan["sessions"]:
        raise ValueError(f"Invalid session {args.session}; expected 1..{args.sessions}")

    session_dir = output_dir / f"sessions/session-{args.session}"
    session_dir.mkdir(parents=True, exist_ok=True)

    with (session_dir / ".lock").open("w") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        inputs_dir = session_dir / "inputs"
        if not inputs_dir.exists():
            inputs_dir.mkdir()
            for p in [
                Path(__file__),
                ROOT / "pipelines/fineweb2.py",
                ROOT / "pipelines/filter_fineweb2.py",
                ROOT / "pipelines/score_filters.py",
                ROOT / "pipelines/hq_plus.py",
                ROOT / "experiments/seo/filter_cluster_fineweb2_hq.py",
                ROOT / "pyproject.toml",
                ROOT / "uv.lock",
            ]:
                shutil.copyfile(p, inputs_dir / p.name)
            shutil.copyfile(classifier_manifest_path, inputs_dir / "classifier_manifest.json")
            shutil.copyfile(gpt_manifest_path, inputs_dir / "gpt_manifest.json")
            shutil.copyfile(args.policy_manifest, inputs_dir / "policy_manifest.json")
            for df in domain_files:
                dst = inputs_dir / "bad_domains" / df.name
                dst.parent.mkdir(exist_ok=True)
                shutil.copyfile(df, dst)

        session_manifest_path = session_dir / "manifest.json"
        if session_manifest_path.exists():
            session_manifest = json.loads(session_manifest_path.read_text(encoding="utf-8"))
            if session_manifest.get("status") == "completed" and not args.limit_shards and not args.max_docs_per_shard:
                print(f"Session {args.session} already completed.", flush=True)
                update_top_manifest(output_dir, split_plan, source_manifest)
                return
            completed_shards = session_manifest.get("completed_shards", {})
        else:
            completed_shards = {}
            session_manifest = dict(
                status="running",
                session=args.session,
                num_sessions=args.sessions,
                started_at=now(),
                command=shlex.join([
                    "uv", "run", "--offline", "--no-sync", "--group", "embeddings", "--group", "gpt",
                    "python", "-u", "-m", "pipelines.filter_fineweb2_hq", *sys.argv[1:],
                ]),
                source_dir=str(source_dir),
                source_manifest_sha256=split_plan["source_manifest_sha256"],
                shards=split_plan["sessions"][session_key]["shards"],
                baseline_filters=asdict(baseline_config),
                blocked_domains=len(bad_domains),
                policy=split_plan["policy"],
                parameters=dict(
                    device=args.device,
                    batch_size=args.batch_size,
                    inference_batch_size=args.inference_batch_size,
                    threads=args.threads,
                    limit_shards=args.limit_shards,
                    max_docs_per_shard=args.max_docs_per_shard,
                ),
                git_commit=git_output("rev-parse", "HEAD"),
                packages={p: version(p) for p in [
                    "datatrove", "torch", "transformers", "sentencepiece", "pyarrow",
                ]},
                completed_shards=completed_shards,
            )

        session_manifest["status"] = "running"
        save_json(session_manifest_path, session_manifest)

        # Build shard entry list for this session
        entry_by_file = {e["file"]: e for e in source_manifest["outputs"]}
        target_files = list(split_plan["sessions"][session_key]["shards"])
        if args.limit_shards is not None:
            target_files = target_files[:args.limit_shards]
        target_entries = [entry_by_file[f] for f in target_files]

        baseline = BaselineFilter(baseline_config, bad_domains)
        classifier = XLMRClassifierFilter(
            args.classifier_checkpoint,
            device=args.device,
            batch_size=args.batch_size,
            inference_batch_size=args.inference_batch_size,
            cache_dir=args.model_cache_dir,
            local_files_only=True,
        )
        gpt = GPTScoreFilter(
            args.gpt_model_dir,
            max_score=policy["gpt_cut"],
            device=args.device,
            batch_size=args.batch_size,
            inference_batch_size=args.inference_batch_size,
        )
        session_manifest["filters"] = [
            dict(stage="baseline", **asdict(baseline_config)),
            classifier.configuration(),
            gpt.configuration(),
        ]
        save_json(session_manifest_path, session_manifest)

        load_times = dict(
            classifier=preload_stage(classifier, args.device),
            gpt=preload_stage(gpt, args.device),
        )
        print(
            f"Session {args.session}/{args.sessions}: {len(target_entries)} shards "
            f"({target_entries[0]['file']}..{target_entries[-1]['file']}). "
            f"Loaded classifier ({load_times['classifier']:.2f}s) + gpt ({load_times['gpt']:.2f}s).",
            flush=True,
        )

        session_started = time.perf_counter()
        last_heartbeat = session_started
        progress_path = session_dir / "progress.json"
        total_session_rows = sum(
            min(int(e["rows"]), args.max_docs_per_shard) if args.max_docs_per_shard else int(e["rows"])
            for e in target_entries
        )

        # Compute baseline counts from already-completed shards (if resuming)
        done_rows_prior = 0
        done_retained_prior = 0
        for fname in target_files:
            info = completed_shards.get(fname)
            out_file = data_dir / fname
            if info and out_file.is_file() and sha256(out_file) == info["output_sha256"]:
                done_rows_prior += info["counts"]["input_documents"]
                done_retained_prior += info["counts"]["retained_documents"]
            elif fname in completed_shards:
                completed_shards.pop(fname, None)

        run_rows_processed = 0
        run_retained_processed = 0

        try:
            for shard_idx, entry in enumerate(target_entries, 1):
                fname = entry["file"]
                out_file = data_dir / fname
                if fname in completed_shards and out_file.is_file() and sha256(out_file) == completed_shards[fname]["output_sha256"]:
                    print(f"[{shard_idx:02d}/{len(target_entries):02d}] {fname}: already completed (verified SHA-256), skipping.", flush=True)
                    continue

                # Verify input shard integrity against reference manifest before processing
                in_file = source_dir / fname
                if sha256(in_file) != entry["sha256"]:
                    raise ValueError(f"Source shard checksum mismatch: {in_file}")

                def on_progress(cur_counts, cur_rejected, cur_stage_secs, force=False):
                    nonlocal last_heartbeat
                    now_t = time.perf_counter()
                    if not force and (now_t - last_heartbeat) < args.progress_seconds:
                        return
                    last_heartbeat = now_t
                    elapsed = max(now_t - session_started, 1e-6)
                    in_this_run = run_rows_processed + cur_counts["input_documents"]
                    ret_this_run = run_retained_processed + cur_counts["retained_documents"]
                    total_done = done_rows_prior + in_this_run
                    rate = in_this_run / elapsed
                    eta_s = (total_session_rows - total_done) / max(rate, 1e-6)
                    payload = dict(
                        updated_at=now(),
                        session=args.session,
                        shard=fname,
                        shard_index=shard_idx,
                        shards_total=len(target_entries),
                        processed_documents=total_done,
                        total_session_documents=total_session_rows,
                        retained_documents=done_retained_prior + ret_this_run,
                        elapsed_seconds=round(elapsed, 1),
                        input_docs_per_second=round(rate, 2),
                        eta_seconds=round(max(eta_s, 0.0), 1),
                        current_shard_counts=dict(cur_counts),
                        current_shard_rejected=dict(cur_rejected),
                    )
                    save_json(progress_path, payload)
                    print(
                        f"[S{args.session} {shard_idx:02d}/{len(target_entries):02d} {fname}] "
                        f"done={total_done:,}/{total_session_rows:,} ({100*total_done/max(total_session_rows,1):.1f}%) "
                        f"retained={done_retained_prior + ret_this_run:,} "
                        f"rate={rate:.1f} docs/s eta={eta_s/60:.1f}m",
                        flush=True,
                    )

                info = filter_shard(
                    in_file,
                    entry,
                    out_file,
                    baseline,
                    classifier,
                    gpt,
                    device=args.device,
                    batch_size=args.batch_size,
                    max_docs=args.max_docs_per_shard,
                    progress_cb=on_progress,
                )
                completed_shards[fname] = info
                run_rows_processed += info["counts"]["input_documents"]
                run_retained_processed += info["counts"]["retained_documents"]
                session_manifest["completed_shards"] = completed_shards
                save_json(session_manifest_path, session_manifest)
                print(
                    f"[S{args.session} {shard_idx:02d}/{len(target_entries):02d}] Finished {fname}: "
                    f"retained {info['counts']['retained_documents']:,}/{info['counts']['input_documents']:,} "
                    f"({100*info['counts']['retained_documents']/max(info['counts']['input_documents'],1):.1f}%) "
                    f"in {info['wall_seconds']:.1f}s ({info['output_bytes']/1e6:.1f} MB)",
                    flush=True,
                )

            # Aggregate totals for this session
            tot_counts = Counter()
            tot_rejected = Counter()
            tot_preds = Counter()
            tot_stage_secs = Counter()
            tot_stage_docs = Counter()
            tot_stage_chars = Counter()
            tot_bytes = 0
            tot_shard_wall = 0.0
            for fname in target_files:
                info = completed_shards[fname]
                tot_counts.update(info["counts"])
                tot_rejected.update(info["rejected"])
                tot_preds.update(info["classifier_predictions"])
                tot_stage_secs.update(info["stage_seconds"])
                tot_stage_docs.update(info["stage_docs_in"])
                tot_stage_chars.update(info["stage_chars_in"])
                tot_bytes += info["output_bytes"]
                tot_shard_wall += info["wall_seconds"]

            per_stage = {}
            for st in ("baseline", "classifier", "gpt"):
                sec = max(tot_stage_secs[st], 1e-9)
                per_stage[st] = dict(
                    documents_in=tot_stage_docs[st],
                    characters_in=tot_stage_chars[st],
                    seconds=round(tot_stage_secs[st], 2),
                    docs_per_second=round(tot_stage_docs[st] / sec, 2),
                    chars_per_second=round(tot_stage_chars[st] / sec, 1),
                )

            totals = dict(
                counts=dict(tot_counts),
                rejected=dict(tot_rejected),
                classifier_predictions=dict(tot_preds),
                output_bytes=tot_bytes,
                retained_document_fraction=tot_counts["retained_documents"] / max(tot_counts["input_documents"], 1),
                retained_character_fraction=tot_counts["retained_characters"] / max(tot_counts["input_characters"], 1),
                throughput=dict(
                    model_load_seconds=round(sum(load_times.values()), 2),
                    shard_wall_seconds=round(tot_shard_wall, 2),
                    input_docs_per_second=round(tot_counts["input_documents"] / max(tot_shard_wall, 1e-9), 2),
                    input_chars_per_second=round(tot_counts["input_characters"] / max(tot_shard_wall, 1e-9), 1),
                    retained_docs_per_second=round(tot_counts["retained_documents"] / max(tot_shard_wall, 1e-9), 2),
                    per_stage=per_stage,
                ),
            )
            save_json(session_dir / "summary.json", totals)
            session_manifest.update(
                status="completed",
                finished_at=now(),
                totals=totals,
            )
            save_json(session_manifest_path, session_manifest)
            update_top_manifest(output_dir, split_plan, source_manifest)
            print(f"=== SESSION {args.session}/{args.sessions} COMPLETED ===", flush=True)
            print(json.dumps(totals, indent=2), flush=True)
        except BaseException as error:
            session_manifest.update(status="interrupted", error=f"{type(error).__name__}: {error}", interrupted_at=now())
            save_json(session_manifest_path, session_manifest)
            update_top_manifest(output_dir, split_plan, source_manifest)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/fineweb2-hq/ita_Latn-10b")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/fineweb2-hq/ita_Latn-10b-filtered")
    parser.add_argument("--sessions", type=positive_int, default=3)
    parser.add_argument("--session", type=positive_int, required=True, help="1-indexed session to run (1..sessions)")
    parser.add_argument("--classifier-checkpoint", type=Path, default=ASSETS / "classifier/model.pt")
    parser.add_argument("--gpt-model-dir", type=Path, default=ASSETS / "gpt")
    parser.add_argument("--policy-manifest", type=Path, default=ASSETS / "policy.json")
    parser.add_argument("--bad-domains-dir", type=Path, default=ASSETS / "bad_domains")
    parser.add_argument("--model-cache-dir", type=Path, default=ROOT / "artifacts/.cache/huggingface/hub")
    parser.add_argument("--min-language-score", type=float, default=0.98)
    parser.add_argument("--max-non-alphanumeric-ratio", type=float, default=0.30)
    parser.add_argument("--min-chars", type=positive_int, default=500)
    parser.add_argument("--max-chars", type=positive_int, default=50_000)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--inference-batch-size", type=positive_int, default=8)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--progress-seconds", type=float, default=15.0)
    parser.add_argument("--limit-shards", type=positive_int, help="Optional shard cap for smoke testing")
    parser.add_argument("--max-docs-per-shard", type=positive_int, help="Optional per-shard row cap for smoke testing")
    args = parser.parse_args(argv)
    if args.inference_batch_size > 8:
        parser.error("inference-batch-size must be <= 8")
    if args.session > args.sessions:
        parser.error(f"session ({args.session}) cannot exceed sessions ({args.sessions})")
    run(args)


if __name__ == "__main__":
    main()
