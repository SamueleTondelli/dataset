#!/usr/bin/env -S colab run --gpu L4
"""Self-contained bootstrapper for launching FineWeb2-HQ chunk filtering via `colab run`."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_GIT_URL = "https://github.com/SamueleTondelli/dataset.git"
DEFAULT_WORK_REPO = Path("/content/dataset")
REQUIRED_PACKAGES = ["sentencepiece", "huggingface_hub", "pyarrow", "fsspec", "transformers"]


def resolve_hf_token(cli_token: str | None) -> str | None:
    if cli_token:
        return cli_token
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if val := os.environ.get(key):
            return val
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def run_step(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Destination HF dataset repo, e.g. org/fineweb2-hq-ita-filtered")
    parser.add_argument("--num-chunks", type=int, default=6)
    parser.add_argument("--chunk", type=int, help="1-indexed chunk (1..num-chunks)")
    parser.add_argument("--finalize", action="store_true", help="Aggregate chunk manifests and write top-level manifest + README")
    parser.add_argument("--git-url", default=DEFAULT_GIT_URL)
    parser.add_argument("--git-ref", default="main", help="Git branch, tag, or commit to checkout")
    parser.add_argument("--hf-token", help="HF write token (prefer Colab Secret HF_TOKEN or HF_TOKEN env var)")
    parser.add_argument("--xlmr-batch-size", type=int, default=64)
    parser.add_argument("--gpt-batch-size", type=int, default=128)
    parser.add_argument("--upload-every", type=int, default=10)
    parser.add_argument("--work-dir", default="/tmp/fw2hq-colab-work")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--local-only", action="store_true", help="Skip HF upload (for smoke testing)")
    parser.add_argument("--limit-shards", type=int)
    parser.add_argument("--max-docs-per-shard", type=int)
    args = parser.parse_args()

    token = resolve_hf_token(args.hf_token)
    if not token and not args.local_only:
        sys.exit("Error: HF_TOKEN not found. Store HF_TOKEN in Colab Secrets, export HF_TOKEN, or pass --hf-token.")

    repo_dir = DEFAULT_WORK_REPO
    if (repo_dir / ".git").exists():
        run_step(["git", "fetch", "--all", "--prune"], cwd=repo_dir)
        run_step(["git", "checkout", args.git_ref], cwd=repo_dir)
        run_step(["git", "pull", "--ff-only"], cwd=repo_dir)
    else:
        run_step(["git", "clone", "--branch", args.git_ref, "--depth", "1", args.git_url, str(repo_dir)])

    run_step([sys.executable, "-m", "pip", "install", "-q", *REQUIRED_PACKAGES])

    cmd = [
        sys.executable, "-u", "-m", "pipelines.filter_fineweb2_hq_hf",
        "--repo-id", args.repo_id,
        "--num-chunks", str(args.num_chunks),
        "--xlmr-batch-size", str(args.xlmr_batch_size),
        "--gpt-batch-size", str(args.gpt_batch_size),
        "--upload-every", str(args.upload_every),
        "--work-dir", args.work_dir,
    ]
    if args.finalize:
        cmd.append("--finalize")
    else:
        if args.chunk is None:
            sys.exit("Error: --chunk is required unless --finalize is set.")
        cmd += ["--chunk", str(args.chunk)]
    if args.public:
        cmd.append("--public")
    if args.local_only:
        cmd.append("--local-only")
    if args.limit_shards is not None:
        cmd += ["--limit-shards", str(args.limit_shards)]
    if args.max_docs_per_shard is not None:
        cmd += ["--max-docs-per-shard", str(args.max_docs_per_shard)]

    env = os.environ.copy()
    if token:
        env["HF_TOKEN"] = token
    print("Running:", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=repo_dir, env=env)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
