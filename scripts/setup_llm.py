#!/usr/bin/env python3
"""Download, verify, and smoke-test a local CPU GGUF model for parse.py Tier 3.

Usage:
    python scripts/setup_llm.py --model qwen2.5-1.5b
    python scripts/setup_llm.py --model qwen2.5-0.5b --skip-smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

MODELS: dict[str, dict[str, str]] = {
    "qwen2.5-1.5b": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    },
    "qwen2.5-0.5b": {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def smoke_test(model_path: Path, n_threads: int) -> dict[str, float | int]:
    from llama_cpp import Llama  # type: ignore

    t0 = time.monotonic()
    llm = Llama(
        model_path=str(model_path),
        n_ctx=768,
        n_threads=n_threads,
        verbose=False,
    )
    load_s = time.monotonic() - t0

    t1 = time.monotonic()
    resp = llm(
        'Return JSON: {"category":"fibc"} -> {"category":',
        max_tokens=16,
        temperature=0.0,
    )
    infer_s = time.monotonic() - t1
    completion_tokens = int(resp.get("usage", {}).get("completion_tokens", 0) or 0)
    tok_s = (completion_tokens / infer_s) if infer_s > 0 else 0.0
    return {
        "load_s": round(load_s, 3),
        "infer_s": round(infer_s, 3),
        "completion_tokens": completion_tokens,
        "tok_s": round(tok_s, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up local GGUF model for parse.py Tier 3.")
    parser.add_argument(
        "--model",
        choices=sorted(MODELS.keys()),
        default="qwen2.5-1.5b",
        help="Model preset to download (default: qwen2.5-1.5b).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models",
        help="Directory to store GGUF files (default: <repo>/models).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, min(4, os.cpu_count() or 2)),
        help="CPU thread count for smoke test.",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip llama-cpp-python load/decode smoke test.",
    )
    args = parser.parse_args()

    spec = MODELS[args.model]
    models_dir: Path = args.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec["filename"]

    if target.is_file() and target.stat().st_size > 0:
        print(f"Found existing model: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"Downloading {spec['repo_id']}/{spec['filename']} -> {target} ...")
        from huggingface_hub import hf_hub_download  # type: ignore

        downloaded = hf_hub_download(
            repo_id=spec["repo_id"],
            filename=spec["filename"],
            local_dir=str(models_dir),
        )
        target = Path(downloaded)
        print(f"Downloaded: {target} ({target.stat().st_size / 1e6:.1f} MB)")

    print("Computing SHA-256 ...")
    digest = sha256_file(target)
    manifest = {
        "preset": args.model,
        "repo_id": spec["repo_id"],
        "filename": target.name,
        "size_bytes": target.stat().st_size,
        "sha256": digest,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    print(f"SHA-256: {digest}")

    if not args.skip_smoke:
        print(f"Running smoke test (n_threads={args.threads}) ...")
        stats = smoke_test(target, args.threads)
        print(
            f"Smoke test OK: load={stats['load_s']}s, "
            f"infer={stats['infer_s']}s, "
            f"tokens={stats['completion_tokens']}, "
            f"speed={stats['tok_s']} tok/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
