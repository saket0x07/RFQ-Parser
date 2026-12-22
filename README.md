# B2B Packaging RFQ Parser

An offline, CPU-only **Cascaded Hybrid RFQ Parser** that converts short, messy B2B packaging inquiries (mixing English, Hinglish, typos, Indian number words, and spec traps) into a strict 6-field structured dictionary.

- **Exact 6-field contract:** `category`, `quantity`, `unit`, `gsm`, `micron`, `location`
- **Zero paid APIs / zero API keys:** runs fully offline on CPU
- **Fast:** `~0.03s` per 40 messages (`<60s` budget) and `2.21s` across all **3,707** examples in `finaltest.jsonl`
- **Clean dependency footprint:** single pure-wheel package (`rapidfuzz==3.14.3`) with automatic stdlib `difflib` fallback

---

## Repository Contents

| File | Description |
|---|---|
| `parse.py` | Main parser exposing `parse_rfq(text: str) -> dict` (Tier 1 rules + Tier 2 fuzzy residual-token scorer + active optional Tier 3 local `Qwen2.5-1.5B-Instruct` GGUF manager that auto-degrades silently when absent) |
| `requirements.txt` | Core pinned dependency: `rapidfuzz==3.14.3` |
| `requirements-llm.txt` | Optional CPU-only Tier 3 runtime: `llama-cpp-python==0.3.38` + `huggingface-hub==0.36.2` |
| `scripts/setup_llm.py` | Downloads & SHA-256 verifies `Qwen2.5-1.5B-Instruct` (or `0.5B`) GGUF into `./models/` and runs a CPU smoke test |
| `scripts/bench_llm.py` | A/B benchmark comparing Tier 1+2 vs Tier 1+2+3 (accuracy delta, fixes/regressions, latency, stats) |
| `trace.py` | Per-case `[PASS]`/`[FAIL]` tracer inspired by `score.py` (supports `--only fail`, `--field`, `--out`) |
| `finaltest.jsonl` | Combined, deduplicated benchmark of **3,707** unique labelled RFQ messages across all 7 categories |
| `NOTE.md` | Concise one-page technical note (4 options evaluated, benchmark score, 3 failing cases + fixes, 1,000-example plan, buyer validation metrics, AI/tools disclosure) |
| `.gitignore` | Excludes `models/`, `*.gguf`, `.venv-llm/`, and caches (model weights are not pushed to GitHub) |
| `README.md` | This overview and setup guide |

*(Note: Place the scoring script `score.py` alongside these files to run evaluation directly.)*

---

## Output Schema

`parse_rfq(text: str) -> dict` always returns a dictionary with **exact keys**:

| Key | Type | Allowed Values / Rules |
|---|---|---|
| `category` | `str` | One of: `bopp_bag`, `woven_sack`, `corrugated_box`, `pouch`, `film`, `mono_carton`, `fibc` |
| `quantity` | `int \| float \| None` | Order quantity only — ignores fill weights (`"25 kg bag"`) and capacities (`"1000 kg capacity"`). Converts Indian/Hinglish numbers (`"1 lakh"` → `100000`, `"20k"` → `20000`, `"40 hazaar"` → `40000`, `"1,50,000"` → `150000`). |
| `unit` | `str \| None` | `"pcs"`, `"kg"`, `"mt"`, or `None` when no order quantity is present (`ton`, `tonne`, `MT` → `"mt"`). |
| `gsm` | `int \| None` | Fabric/board GSM if stated (`gsm`, `g.s.m`, `gm/m2`, `g/sqm`), else `None`. |
| `micron` | `int \| None` | Film/pouch thickness in microns (`mic`, `micron`, `mikron`, `mycron`), else `None`. |
| `location` | `str \| None` | Delivery city/country preserving the buyer's surface spelling (e.g., `"Baroda"`, `"Bombay"`), else `None`. |

### Sample Worked Examples (3/3 Verified)

| Input Message | Output from `parse_rfq()` |
|---|---|
| `"bopp bags chahiye 40 hazaar, 65 gsm, Nagpur"` | `{"category": "bopp_bag", "quantity": 40000, "unit": "pcs", "gsm": 65, "micron": None, "location": "Nagpur"}` |
| `"jumbo bag 1000 kg capacity, 500 pcs, Vadodara"` | `{"category": "fibc", "quantity": 500, "unit": "pcs", "gsm": None, "micron": None, "location": "Vadodara"}` |
| `"need quote for 500 kg shrink wrap 25 mic"` | `{"category": "film", "quantity": 500, "unit": "kg", "gsm": None, "micron": 25, "location": None}` |

---

## Architecture Overview

We evaluated four design options and selected a **cascaded hybrid** combining deterministic rules with a lightweight fuzzy scorer (while keeping an optional local LLM fallback ready to enable later):

1. **Deterministic Rules + Gazetteer (Selected — Tier 1):** Fast and exact for structured formats, Indian number words, spec/trap masking, and known Indian/world trade hubs.
2. **Classic NLP — TF-IDF + spaCy (Rejected):** No training data is provided (training TF-IDF on synthetic templates would be circular), and spaCy performs poorly on short, lowercase Hinglish text.
3. **Fuzzy Residual-Token Scorer via `rapidfuzz` (Selected — Tier 2):** Resolves leftover ambiguities and typos after Tier 1 masking using position, Hinglish cues, and edit similarity—zero training required.
4. **Local CPU GGUF LLM via `llama-cpp-python` (Optional — Tier 3, auto-on when model exists):** `LocalLLMManager` uses `Qwen2.5-1.5B-Instruct` (`Q4_K_M`) with Qwen2.5 ChatML formatting, per-field domain rules, and dynamic GBNF JSON constraints only for flagged/unresolved fields. Silently degrades to Tier 1+2 when `llama_cpp` or `./models/*.gguf` is absent.

```mermaid
flowchart LR
    A["Raw RFQ Message"] --> B["Normalizer (commas, raw offsets, span mask)"]
    B --> C["Tier 1: Rules, Trap Masking, Indian Numbers & Gazetteer"]
    C --> D{"Cross-Field Sanity Gate"}
    D -- "CLEAN" --> F["6-Key Output Validator"]
    D -- "CONFLICT / UNRESOLVED / FLAGGED" --> E["Tier 2: Residual-Token & rapidfuzz Scorer"]
    E --> F
    E -. "Optional (auto-on if .gguf present)" .-> G["Tier 3: Local GGUF LLM (Qwen2.5-1.5B via llama-cpp-python)"]
    G -.-> F
```

Key engineering safeguards built into `parse.py`:
- **Single arithmetic owner:** One pure-Python Indian/Hinglish number parser handles commas (`1,50,000`), decimals, ranges, `k`, `lakh`/`lac`/`L`, `crore`, `hazaar`, `sau`/`so`, `dedh`, `dhai`, `saade`, `quarter`, and English compound words.
- **Trap isolation:** Masks GSM/micron specs, fill weights (`25 kg atta`), FIBC capacities (`1000 kg capacity`, `1.5 ton swl`), dimensions (`90x90x110 cm`), ply counts, prices, phone numbers, and pincodes before selecting order quantities.
- **Surface-preserving locations:** Uses an embedded offline gazetteer covering Indian industrial towns (e.g., `Halol`, `Kadi`, `Sanand`, `Vapi`, `Chakan`, `Dahej`) and global trade cities, while returning the exact spelling written by the buyer.
- **Safe offline fallback:** Falls back automatically to Python stdlib `difflib` if `rapidfuzz` is not installed.

---

## Quickstart

Requires **Python 3.10+**.

```bash
git clone https://github.com/saket0x07/RFQ-Parser.git
cd RFQ-Parser

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run on `finaltest.jsonl` (with `score.py`)

```bash
# Place score.py into this directory, then run:
python score.py finaltest.jsonl
```

### Quick Python Test

```bash
python -c '
from parse import parse_rfq
for msg in [
    "bopp bags chahiye 40 hazaar, 65 gsm, Nagpur",
    "jumbo bag 1000 kg capacity, 500 pcs, Vadodara",
    "need quote for 500 kg shrink wrap 25 mic",
]:
    print(parse_rfq(msg))
'
```

---

## Benchmark Results

Measured in a clean **Python 3.10** virtual environment with `rapidfuzz==3.14.3` (no LLM enabled):

### Combined Benchmark — `finaltest.jsonl` (**3,707** unique examples)

| Field | Exact Match | Accuracy |
|---|---:|---:|
| `category` | 3,615 / 3,707 | **97.5%** |
| `quantity` | 3,613 / 3,707 | **97.5%** |
| `unit` | 3,614 / 3,707 | **97.5%** |
| `gsm` | 3,705 / 3,707 | **99.9%** |
| `micron` | 3,635 / 3,707 | **98.1%** |
| `location` | 3,578 / 3,707 | **96.5%** |
| **ALL FIELDS (exact 6/6)** | **3,354 / 3,707** | **90.5%** |

- **Total runtime (3,707 rows):** `2.21s` on CPU
- **40-message runtime:** `0.027s` (well inside the `<60s` CPU limit)
- **Balanced category distribution:** `corrugated_box` (532), `bopp_bag` (531), `woven_sack` (531), `pouch` (530), `film` (528), `fibc` (528), `mono_carton` (527)

### Individual Test Suite Breakdown

`finaltest.jsonl` was built by merging and deduplicating all development and stress-test suites:

| Suite | Examples | `ALL FIELDS` | Time | What It Tested |
|---|---:|---:|---:|---|
| `my_tests.jsonl` | 50 | **44 / 50 (88.0%)** | 0.03s | Balanced suite + known hard failures from `test5`/`test6` |
| `test2.jsonl` | 800 | **799 / 800 (99.9%)** | 0.45s | `g.s.m`/`gm/m2`, `mycron`, fill traps, `2L`, `"so"` |
| `test3.jsonl` | 800 | **800 / 800 (100.0%)** | 0.49s | Slash delimiters, `saade`/`quarter`/21–99, `Use:`/`ke liye`, synonyms |
| `test4.jsonl` | 800 | **727 / 800 (90.9%)** | 0.51s | Short micron aliases (`mc`/`mikrn`/`mk`), industrial suffixes |
| `test6.jsonl` | 700 | **696 / 700 (99.4%)** | 0.37s | Weight-ordered FIBC edge cases (`1000 kg fibc`, `15 tonnes fibc`) |
| `finaltest.jsonl` | **3,707** | **3,354 / 3,707 (90.5%)** | **2.21s** | Deduplicated union incl. adversarial `test5.jsonl` distractors |

---

## Known Failing Cases & Quick Fixes

Full details are documented in [NOTE.md](NOTE.md). Three representative failures from `finaltest.jsonl`:

1. **Capacity-trap over-masking:** `"want 0.5 mt jumbo bags 1200 kg cap deliver to UK"` → got `quantity=None, unit=None` (expected `0.5, "mt"`).
   - *Fix:* Skip masking `<num> kg/mt` before `jumbo bag(s)` when an explicit `cap`/`capacity`/`swl`/`load` marker is already present (or when value `< 1 mt`).
2. **Origin vs. destination precedence:** `"buying frm Morbi, now deliver to Abidjan: mono carton duplex box (not corrugated) 500-800 pcs 18x28in"` → got `location="Morbi"` (expected `"Abidjan"`).
   - *Fix:* Prioritize explicit destination cues (`deliver to`, `ship to`, `drop`, `dest:`) ahead of bare gazetteer hits and skip places immediately after `from`/`frm`.
3. **Company-name false positive:** `"strch flm/50mic/1200kgs/22BF/Sharma Enterprises, south india"` → got `location="Sharma Enterprises"` (expected `None`).
   - *Fix:* Guard business/person suffixes (`enterprises`, `industries`, `exports`, `traders`, `mills`, `agro`, `foods`, `lead`, `bhai`) in `_LOCATION_NON_PLACE_GUARD`.

---

## Setting Up the Optional Local LLM (Tier 3 — `Qwen2.5-1.5B-Instruct`)

Model weights (`*.gguf`, ~1.12 GB) are **not** stored in this repository. Tier 3 is already wired into `parse.py` (`LocalLLMManager`) and **auto-enables** whenever `llama-cpp-python` is installed and a `.gguf` model exists in `./models/` (otherwise it silently falls back to Tier 1+2).

### 1. Create a Python 3.12 (or 3.10+) environment & install the CPU wheel

`requirements-llm.txt` uses prebuilt CPU wheels — no `cmake` or C++ compilation required:

```bash
# Using uv (recommended)
uv venv --python 3.12 .venv-llm
uv pip install --python .venv-llm/bin/python -r requirements.txt -r requirements-llm.txt

# Or using standard pip
python3 -m venv .venv-llm
source .venv-llm/bin/activate
pip install -r requirements.txt -r requirements-llm.txt
```

### 2. Download & verify the `Qwen2.5-1.5B-Instruct` GGUF model

```bash
# Default: Qwen2.5-1.5B-Instruct Q4_K_M (~1.12 GB) -> ./models/
.venv-llm/bin/python scripts/setup_llm.py --model qwen2.5-1.5b

# Smaller/faster alternative (~0.4 GB):
.venv-llm/bin/python scripts/setup_llm.py --model qwen2.5-0.5b
```

This downloads the model into `./models/`, writes `models/manifest.json` with its SHA-256 checksum, and runs a quick CPU load/decode smoke test.

*(If you already have the `.gguf` file stored elsewhere, skip downloading and set `export KYPSON_LLM_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf`.)*

### 3. Run scoring, tracing, and A/B benchmarks

> **Note:** Always run with `.venv-llm/bin/python` when you want Qwen active; system `python3` will silently skip Tier 3 if `llama-cpp-python` isn't installed globally.

```bash
# Score with Tier 3 active
.venv-llm/bin/python score.py finaltest.jsonl

# Trace exact pass/fail cases (inspired by score.py)
.venv-llm/bin/python trace.py my_tests.jsonl --only fail
.venv-llm/bin/python trace.py finaltest.jsonl --field location --out trace_out.jsonl

# A/B benchmark (Tier 1+2 vs Tier 1+2+3) with debug logs
KYPSON_LLM_DEBUG=1 .venv-llm/bin/python scripts/bench_llm.py --data finaltest.jsonl --limit 40 --seed 42
```

### 4. Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `KYPSON_LLM_ENABLED` | `auto` | `auto` (on if model + runtime exist), `1` (force on), or `0` (Tier 1+2 only) |
| `KYPSON_LLM_MODEL` | `./models/*.gguf` | Explicit path to a local `.gguf` file |
| `KYPSON_LLM_N_THREADS` | `min(4, cpu_count)` | CPU thread count for `llama.cpp` |
| `KYPSON_LLM_N_CTX` | `768` | Context window size |
| `KYPSON_LLM_BATCH_BUDGET_S` | `0` *(unlimited)* | Optional total wall-clock cap in seconds (e.g. `45` for strict `<60s` evals) |
| `KYPSON_LLM_MSG_TIMEOUT_S` | `12.0` | Per-call real-time `StoppingCriteria` timeout in seconds |
| `KYPSON_LLM_DEBUG` | `0` | Set `1` to log per-call JSON, latency, and changes to `stderr` |

### Measured Tier 3 Performance (Intel i5-8250U, 4 CPU threads, `Qwen2.5-1.5B-Instruct Q4_K_M`)
- **Cold load:** `~1.8–2.1s` | **Warm per-call latency:** `~2.3–3.7s`
- **Hard `WRONG & FLAGGED` slice (15 real errors from `finaltest.jsonl`):** **`10 / 15 (66.7%)` fixed** (`category: 5/5`, `quantity: 3/5`, `location: 2/5`), `0` timeouts, `0` errors
- **Anti-hallucination guards:** Both `location` and `quantity` spans must appear verbatim in `raw_text` (prompt-example leaks are rejected); `parse_indian_number_span()` handles ranges like `"1.5-2 ton"` → `1.5`.

---

## Roadmap (With 1,000+ Real Buyer RFQs)

- **Enable Tier 3 & LoRA fine-tuning:** Run a small local GGUF model on flagged/ambiguous messages and evaluate LoRA fine-tuning a `0.8B–2B` specialist while keeping Python responsible for numeric conversion.
- **Error-driven iteration:** Log failed real buyer RFQs into `.jsonl`, cluster errors (new abbreviations, company names, Hindi number variants, capacity traps), and update rules + holdout tests systematically.
- **Production monitoring:** Track buyer field-edit rates on pre-filled RFQ forms (`category`, `quantity`, `unit`, `location`), weekly human audits on 5–10% of parsed RFQs, and downstream supplier quote-match rates.

---

## Compliance & Tools Disclosure

- Python 3.10+, zero paid API calls, zero API keys, `<60s` CPU budget verified (`0.027s` / 40 msgs).
- `score.py` was left completely unmodified (SHA-256 verified).
- **Tools used:** Gemini (AI assistant) and the Antigravity code editor were used to review the specification, build and iterate on `parse.py`, create test sets, and draft documentation; planned local LLM runtime via `llama-cpp-python` (GGUF). All scores and contract checks were executed and verified locally in a clean Python 3.10 virtual environment.
