# B2B Packaging RFQ Parser — Note

## Approach (4 Options We Looked At & What We Picked)
We started with 4 options:
1. **Pure Rules & City List (Regex + Gazetteer):** Fast and exact for clean formats, Indian numbers, and known cities, but misses weird typos and unseen phrases.
2. **Classic NLP (TF-IDF + spaCy):** Dropped because we have no real training data (training on our own examples would be circular), and spaCy performs poorly on short Hinglish messages.
3. **Fuzzy Residual-Token Scorer (`rapidfuzz`):** Scores leftover words after rule masking using position, Hinglish cues, and typo-tolerant matching—no training needed and lightweight to install.
4. **Local Mini LLM (GGUF via `llama-cpp-python`):** Small offline CPU model (e.g., `Qwen3.5-2B` or `Qwen2.5-0.5B/1.5B`) that only reads raw text spans for hard cases, so Python still does all the math.

**What we use right now:** A cascaded hybrid of **Option 1 + Option 3** in `parse.py` (Tier 1 cleans text, masks traps like fill weights/prices/dimensions, converts Indian number words, and matches categories and cities; Tier 2 resolves leftover conflicts with `rapidfuzz==3.14.3` or stdlib `difflib`). **Option 4** is written in `parse.py` but commented out for now because no local model weights are set up yet.

## Score on `finaltest.jsonl`
Combined and deduplicated from all our test sets (`my_tests.jsonl` + `test2.jsonl`–`test6.jsonl`), run with `python score.py finaltest.jsonl` (Python 3.10 venv, `rapidfuzz==3.14.3`, no LLM):
`Examples: 3707 | time: 2.21s` (~`0.03s` per 40 messages) — **ALL FIELDS: 3354/3707 (90.5%)**
- `category`: **3615/3707 (97.5%)** | `quantity`: **3613/3707 (97.5%)** | `unit`: **3614/3707 (97.5%)**
- `gsm`: **3705/3707 (99.9%)** | `micron`: **3635/3707 (98.1%)** | `location`: **3578/3707 (96.5%)**

*(Score is balanced across all 7 categories: 527–532 messages each, including hard adversarial and unseen formats so gaps stay visible.)*

## 3 Messages Our Parser Gets Wrong, Why, and Quick Fix
1. **`"want 0.5 mt jumbo bags 1200 kg cap deliver to UK"`** *(from `finaltest.jsonl`)*
   - **Got:** `quantity=None, unit=None` (expected `0.5, "mt"`).
   - **Why:** The capacity-trap rule hides any weight placed right before `"jumbo bags"`, even when `"1200 kg cap"` is already clearly marked as the capacity.
   - **Fix (1–2 lines):** Skip masking `<num> kg/mt` before `jumbo bag(s)` when an explicit `cap`/`capacity`/`swl`/`load` word already appears in the message (or when the value is `< 1 mt`).
2. **`"buying frm Morbi, now deliver to Abidjan: mono carton duplex box (not corrugated) 500-800 pcs 18x28in"`** *(from `finaltest.jsonl`)*
   - **Got:** `location="Morbi"` (expected `"Abidjan"`).
   - **Why:** `"Morbi"` is in the built-in city list, so the parser picks it immediately instead of checking the destination cue `"deliver to"`.
   - **Fix (1–2 lines):** Check explicit destination cues (`deliver to`, `ship to`, `drop`, `dest:`) before bare city-list hits, and ignore any city right after `from` / `frm`.
3. **`"strch flm/50mic/1200kgs/22BF/Sharma Enterprises, south india"`** *(from `finaltest.jsonl`)*
   - **Got:** `location="Sharma Enterprises"` (expected `None`).
   - **Why:** When no known city matches, the fallback grabs the text before `", south india"` assuming it is a city name.
   - **Fix (1–2 lines):** Block words like `enterprises`, `industries`, `exports`, `traders`, `mills`, `agro`, `foods`, `lead`, and `bhai` in `_LOCATION_NON_PLACE_GUARD` before accepting an unseen location.

## With 1,000 Real Labelled Examples
- Turn on the **local GGUF LLM** fallback (via `llama-cpp-python`) for hard/ambiguous messages, and consider LoRA fine-tuning a small 0.8B–2B model on the real labelled data (keeping Python for all number math).
- Collect every failed real message into a growing `.jsonl` error log, group the failures by pattern (new typos, traps, slang, company names), and update the rules, test set, and model based on real buyer needs rather than guesses.

## How We Would Know It Works With Real Buyers
- Track how often buyers **edit or correct** the pre-filled fields (`category`, `quantity`, `unit`, `location`) before submitting an RFQ—falling edit rates mean better accuracy.
- Audit a small random sample (5–10%) of parsed RFQs each week for silent mistakes, and watch downstream supplier quote-match and RFQ-to-quote conversion rates.

## Tools Used
Tools used: Gemini (AI assistant) and the Antigravity code editor to review the spec, write and iterate on `parse.py`, build tests, and draft this note; planned local LLM runtime via `llama-cpp-python` (GGUF).
I checked `score.py` is unchanged (SHA-256 verified), ran `python score.py finaltest.jsonl` myself in a clean Python 3.10 venv, verified the 3 worked examples, and reviewed the failing cases and fixes above.
