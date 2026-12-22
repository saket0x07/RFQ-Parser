"""Traces per-case pass/fail results of parse_rfq() against a labelled .jsonl file.

Inspired by score.py (leaves score.py unmodified).

Usage:
    python trace.py                         (uses my_tests.jsonl)
    python trace.py other.jsonl
    python trace.py other.jsonl --only fail
    python trace.py other.jsonl --only pass
    python trace.py other.jsonl --field location
    python trace.py other.jsonl --out trace_out.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from parse import parse_rfq
from score import FIELDS, same


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Trace exact pass/fail status for each test case in a .jsonl file."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default="my_tests.jsonl",
        help="Path to labelled .jsonl file (default: my_tests.jsonl)",
    )
    parser.add_argument(
        "--only",
        choices=("all", "pass", "fail"),
        default="all",
        help="Filter printed cases to all, pass, or fail (default: all)",
    )
    parser.add_argument(
        "--field",
        choices=FIELDS,
        default=None,
        help="Only show cases where this field failed (implies --only fail)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write full per-case trace results as JSONL",
    )
    args = parser.parse_args(argv)

    data_path = Path(args.path)
    rows: list[tuple[int, dict]] = []
    with data_path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if line.strip():
                rows.append((line_no, json.loads(line)))

    per_field = {f: 0 for f in FIELDS}
    all_ok = 0
    trace_records: list[dict] = []
    start = time.time()

    only_mode = "fail" if args.field else args.only

    for idx, (line_no, r) in enumerate(rows, start=1):
        t0 = time.perf_counter()
        out = parse_rfq(r["text"])
        ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(out, dict):
            raise TypeError("parse_rfq must return a dict")

        expected = r["expected"]
        field_results: dict[str, bool] = {}
        mismatches: dict[str, dict] = {}
        ok = True
        for f in FIELDS:
            got = out.get(f)
            want = expected[f]
            is_match = same(f, got, want)
            field_results[f] = is_match
            if is_match:
                per_field[f] += 1
            else:
                ok = False
                mismatches[f] = {"got": got, "want": want}

        all_ok += int(ok)
        record = {
            "index": idx,
            "line": line_no,
            "pass": ok,
            "elapsed_ms": round(ms, 2),
            "text": r["text"],
            "fields": field_results,
            "mismatches": mismatches,
            "predicted": out,
            "expected": expected,
        }
        trace_records.append(record)

        should_print = (
            only_mode == "all"
            or (only_mode == "pass" and ok)
            or (only_mode == "fail" and not ok)
        )
        if args.field and args.field not in mismatches:
            should_print = False

        if should_print:
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag}] #{idx:04d} (L{line_no}) [{ms:6.1f}ms] {r['text']!r}")
            if not ok:
                for f in FIELDS:
                    if f in mismatches:
                        mm = mismatches[f]
                        print(f"       - {f:10s} got={mm['got']!r}  want={mm['want']!r}")

    secs = time.time() - start
    n = len(rows)
    print("\n--- Summary ---")
    print(f"Examples: {n}   time: {secs:.2f}s")
    if n:
        for f in FIELDS:
            print(f"  {f:10s} {per_field[f]:3d}/{n}  {per_field[f] / n:6.1%}")
        print(f"  {'ALL FIELDS':10s} {all_ok:3d}/{n}  {all_ok / n:6.1%}")

    if args.out is not None:
        with args.out.open("w", encoding="utf-8") as fh:
            for rec in trace_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote trace JSONL: {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
