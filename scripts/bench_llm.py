#!/usr/bin/env python3
"""A/B benchmark comparing parse.py Tier 1+2 vs Tier 1+2+3 (local GGUF LLM).

Usage:
    python scripts/bench_llm.py --data my_tests.jsonl
    python scripts/bench_llm.py --data finaltest.jsonl --limit 40 --seed 42
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import parse  # noqa: E402
import score  # noqa: E402

FIELDS = ("category", "quantity", "unit", "gsm", "micron", "location")


def load_rows(path: Path, limit: int | None, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is None or limit >= len(rows):
        return rows
    # Stratified sample across categories when possible
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        cat = str(r.get("expected", {}).get("category", "unknown"))
        by_cat.setdefault(cat, []).append(r)
    rng = random.Random(seed)
    for bucket in by_cat.values():
        rng.shuffle(bucket)
    picked: list[dict] = []
    cats = sorted(by_cat.keys())
    idx = 0
    while len(picked) < limit:
        added = False
        for c in cats:
            if idx < len(by_cat[c]):
                picked.append(by_cat[c][idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        idx += 1
    return picked


def run_pass(rows: list[dict], llm_enabled: bool) -> tuple[list[dict], float, dict]:
    os.environ["KYPSON_LLM_ENABLED"] = "1" if llm_enabled else "0"
    parse.reset_llm_state()
    preds: list[dict] = []
    t0 = time.monotonic()
    for r in rows:
        preds.append(parse.parse_rfq(r["text"]))
    elapsed = time.monotonic() - t0
    stats = parse.get_llm_stats()
    return preds, elapsed, stats


def summarize(label: str, rows: list[dict], preds: list[dict], elapsed: float) -> tuple[int, dict[str, int]]:
    per_field = {f: 0 for f in FIELDS}
    all_ok = 0
    for r, pred in zip(rows, preds):
        exp = r["expected"]
        row_ok = True
        for f in FIELDS:
            ok = score.same(f, pred.get(f), exp.get(f))
            if ok:
                per_field[f] += 1
            else:
                row_ok = False
        if row_ok:
            all_ok += 1
    n = len(rows)
    print(f"\n=== {label} ({n} examples, {elapsed:.2f}s) ===")
    print(f"ALL FIELDS: {all_ok}/{n} ({100.0 * all_ok / max(1, n):.1f}%)")
    for f in FIELDS:
        print(f"  {f:10s}: {per_field[f]}/{n} ({100.0 * per_field[f] / max(1, n):.1f}%)")
    return all_ok, per_field


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Tier 1+2 vs Tier 1+2+3.")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "my_tests.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-diffs", type=int, default=15, help="Max diff rows to print.")
    args = parser.parse_args()

    rows = load_rows(args.data, args.limit, args.seed)
    print(f"Dataset: {args.data.name} | Selected: {len(rows)} rows (seed={args.seed})")

    base_preds, base_s, _ = run_pass(rows, llm_enabled=False)
    base_all, _ = summarize("Baseline (Tier 1+2 only)", rows, base_preds, base_s)

    llm_preds, llm_s, stats = run_pass(rows, llm_enabled=True)
    llm_all, _ = summarize("Hybrid (Tier 1+2+3 local LLM)", rows, llm_preds, llm_s)

    fixes = Counter()
    regressions = Counter()
    diff_rows: list[str] = []
    for i, (r, bp, lp) in enumerate(zip(rows, base_preds, llm_preds)):
        exp = r["expected"]
        changes = []
        for f in FIELDS:
            b_ok = score.same(f, bp.get(f), exp.get(f))
            l_ok = score.same(f, lp.get(f), exp.get(f))
            if bp.get(f) != lp.get(f):
                tag = "FIX" if (not b_ok and l_ok) else ("REG" if (b_ok and not l_ok) else "CHG")
                if tag == "FIX":
                    fixes[f] += 1
                elif tag == "REG":
                    regressions[f] += 1
                changes.append(f"{f}:{tag}({bp.get(f)!r}->{lp.get(f)!r}, exp={exp.get(f)!r})")
        if changes and len(diff_rows) < args.show_diffs:
            diff_rows.append(f"  [{i}] {r['text']!r}\n       " + " | ".join(changes))

    print("\n=== Tier 3 Delta ===")
    print(f"ALL FIELDS delta: {llm_all - base_all:+d}")
    print(f"Wrong -> Right fixes:       {dict(fixes)}")
    print(f"Right -> Wrong regressions: {dict(regressions)}")
    print(f"LLM Stats: {json.dumps(stats)}")
    if diff_rows:
        print("\n=== Sample Changes ===")
        for line in diff_rows:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
