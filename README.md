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
| `parse.py` | Main parser exposing `parse_rfq(text: str) -> dict` (Tier 1 rules + Tier 2 fuzzy residual-token scorer; optional Tier 3 local GGUF LLM block included and commented out) |
| `requirements.txt` | Pinned dependency: `rapidfuzz==3.14.3` |
| `finaltest.jsonl` | Combined, deduplicated benchmark of **3,707** unique labelled RFQ messages across all 7 categories |
| `NOTE.md` | Concise one-page technical note (4 options evaluated, benchmark score, 3 failing cases + fixes, 1,000-example plan, buyer validation metrics, AI/tools disclosure) |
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
4. **Local CPU GGUF LLM via `llama-cpp-python` (Optional — Tier 3, currently commented out):** Span-only fallback for the hardest flagged messages so deterministic Python still owns all math and city substring checks.

```mermaid
flowchart LR
    A["Raw RFQ Message"] --> B["Normalizer (commas, raw offsets, span mask)"]
    B --> C["Tier 1: Rules, Trap Masking, Indian Numbers & Gazetteer"]
    C --> D{"Cross-Field Sanity Gate"}
    D -- "CLEAN" --> F["6-Key Output Validator"]
    D -- "CONFLICT / UNRESOLVED / FLAGGED" --> E["Tier 2: Residual-Token & rapidfuzz Scorer"]
    E --> F
    E -. "Optional (commented out)" .-> G["Tier 3: Local GGUF LLM (llama-cpp-python)"]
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

## Enabling the Optional Local LLM (Tier 3)

Tier 3 (`OptionalLocalLLMFallback` using `llama-cpp-python` with dynamic GBNF JSON constraints and 35s batch / 5s per-message circuit breakers) is already implemented and **commented out** in `parse.py` so installations stay lightweight and fast.

To enable it locally:
1. Uncomment `OptionalLocalLLMFallback` / `_TIER3_FALLBACK` and its 2-line call inside `parse_rfq()` in `parse.py`.
2. Install the runtime: `pip install llama-cpp-python`
3. Download a small quantized `.gguf` instruct model (e.g., `Qwen2.5-0.5B/1.5B-Instruct-GGUF` or `Qwen3.5-2B` Q4_K_M) into `./models/` (auto-discovered), or point to it using the model-path environment variable referenced in `parse.py`.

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
