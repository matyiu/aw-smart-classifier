# Benchmarks

All sweeps are evaluated on the 500-item synthetic benchmark (`testdata/benchmark_dataset.json`: `common: 160`, `niche: 120`, `tricky: 220`; `uncategorized: 350`, `full: 150`; `assign: 350`, `reclassify: 115`, `keep: 35`) using `llama-server` (`b13812`, CUDA 12.8) on:
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM)
- **Target bar:** `Accept >= 90%`, `FP <= 1%`, `Missing ~0%`, interactive run `<= 60s` (~30–50 daily items)

Raw per-run JSON files are stored locally under `.cache/eval-*.json` (gitignored).

> [!WARNING]
> **Single-run limitation (`n = 1`):** Every benchmark number below comes from a **single run** per configuration. Even at `temperature: 0`, minor runtime variance (GPU clocks, batch splits, floating-point nondeterminism) can produce small fluctuations or **outliers**. Before locking final model/flag decisions or publishing claims, run **multiple replicates** (e.g. `n = 3–5`) and report the **median / mean** with spread (**IQR / standard deviation**).

---

## v1 — Baseline Prompt (LLM Outputs Category + Regex + Reason)

**Date:** 2026-12-30  
**Flags:** `--engine llama-server --ctx 4096 --fa on --no-mmproj -np 1` (`repeat_penalty: 1.1`, `max_tokens: 1536`, recursive batch-split retry on truncation/JSON error)

| Model | Batch | Cache | Exact | Accept | Top-Level | Regex | FP | Elapsed | Items/s | <= 60s (500 items) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-4B-GGUF:Q4_K_M` | 12 | `q4_0` | **60.6%** | **68.2%** | **76.2%** | 82.2% | 1.6% | 726.10s | 0.69 | no |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q8_0` | 23.8% | 28.8% | 46.2% | 75.4% | 14.6% | 379.16s | 1.32 | no |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q4_0` | 22.0% | 28.2% | 48.4% | 80.2% | 14.4% | 363.19s | 1.38 | no |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 16 | `q4_0` | 17.4% | 23.4% | 39.4% | 74.4% | 6.6% | 313.52s | 1.59 | no |
| `ibm-granite/granite-4.2-3b-GGUF:Q4_K_M` | 12 | `q4_0` | 16.2% | 20.4% | 30.8% | **95.6%** | 4.8% | 753.32s | 0.66 | no |
| `unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M` | 12 | `q4_0` | 14.4% | 17.8% | 33.8% | 60.0% | **0.8%** | 847.19s | 0.59 | no |

### Granite 4.2 3B Breakdown
- **Action match:** `49.8%` | **Must-match OK:** `48.0%` | **Missing:** `4.0%` | **Avg batch:** `17.52s` (`43` batches)
- `common` (160): Exact `17.5%`, Accept `20.0%`, Top-Level `24.4%`, Regex `93.8%`, FP `1.9%`
- `niche` (120): Exact `13.3%`, Accept `13.3%`, Top-Level `20.0%`, Regex `96.7%`, FP `0.0%`
- `tricky` (220): Exact `16.8%`, Accept `24.5%`, Top-Level `41.4%`, Regex `96.4%`, FP `9.5%`

### Phi-4-mini Breakdown
- **Action match:** `27.0%` | **Must-match OK:** `21.2%` | **Missing:** `27.4%` | **Avg batch:** `18.03s` (`47` batches)
- `common` (160): Exact `11.2%`, Accept `11.2%`, Top-Level `21.2%`, Regex `43.8%`, FP `0.0%`
- `niche` (120): Exact `11.7%`, Accept `11.7%`, Top-Level `33.3%`, Regex `59.2%`, FP `0.8%`
- `tricky` (220): Exact `18.2%`, Accept `25.9%`, Top-Level `43.2%`, Regex `72.3%`, FP `1.4%`

### Key Takeaways (v1)
1. **`Qwen3.5-4B` wins decisively:** +40.0 pts Accept over `Qwen3.5-2B`, 9× lower FP (`1.6%` vs `14.4%`), and even **faster** than both `granite-4.2-3b` (`753s`) and `Phi-4-mini` (`847s`).
2. **`Qwen3.5-2B` is the fast baseline contender:** `2×` faster than `4B` (`363s` vs `726s`, ~`1.38 items/s`). Its v1 failures are dominated by free-form `new_category` spam and overly broad LLM-generated regexes.
3. **`batch=12` beats `batch=16`**, and **`q4_0` KV cache matches `q8_0`** within `0.6%` Accept while running faster and using less VRAM.
4. **`granite-4.2-3b` and `Phi-4-mini` are eliminated** from future sweeps: both are slower than `Qwen3.5-4B` and far less accurate. (Granite had the best raw regex syntax validity at `95.6%` and only `4.0%` missing items, confirming the instruction-following bottleneck is taxonomy + regex generation combined.)

### Caveat
- `testdata/benchmark_dataset.json` is synthetic and has not yet passed the formal verification pipeline (near-duplicate check, $H(Y \mid \text{domain})$, JS divergence vs. local aggregate stats, multi-judge Cohen's κ, and stratified human audit).

---

## v2 — Deterministic Go Regex + Live HF Download Progress Ticker

**Date:** 2026-12-30  
**Commit:** `48db609`  
**Flags:** identical to v1 (`--engine llama-server --ctx 4096 --fa on --no-mmproj -np 1`, same 6 model/flag configs). Only change: `regex` removed from LLM JSON schema/prompt and generated deterministically in Go from `(key, source)`.

| Model | Batch | Cache | Exact | Accept | Top-Level | Regex | Must-Match | FP | Missing | Elapsed | Items/s | Speed vs v1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`unsloth/Qwen3.5-4B-GGUF:Q4_K_M`** | 12 | `q4_0` | **71.6%** (+11.0%) | **79.4%** (+11.2%) | **87.8%** (+11.6%) | **99.4%** | **65.4%** (+21.2%) | 1.4% (-0.2%) | **0.6%** (-17.2%) | 703.43s | 0.71 | +3.1% |
| `ibm-granite/granite-4.2-3b-GGUF:Q4_K_M` | 12 | `q4_0` | 18.8% (+2.6%) | 23.0% (+2.6%) | 37.0% (+6.2%) | 92.0% | 64.0% (+16.0%) | 1.4% (-3.4%) | 8.0% (+4.0%) | 631.85s | 0.79 | +16.1% |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q8_0` | 15.8% (-8.0%) | 19.4% (-9.4%) | 27.4% (-18.8%) | 85.0% | 54.6% (+22.8%) | **1.0%** (-13.6%) | 15.0% (-9.6%) | 313.14s | 1.60 | **+17.4%** |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 16 | `q4_0` | 14.6% (-2.8%) | 18.8% (-4.6%) | 30.2% (-9.2%) | 78.4% | 52.4% (+18.0%) | **1.0%** (-5.6%) | 21.6% (-3.8%) | 291.93s | 1.71 | +6.9% |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q4_0` | 12.8% (-9.2%) | 15.6% (-12.6%) | 21.6% (-26.8%) | 73.6% | 46.8% (+6.8%) | 1.2% (-13.2%) | 26.4% (+6.6%) | 307.76s | 1.62 | +15.3% |
| `unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M` | 12 | `q4_0` | 8.6% (-5.8%) | 11.4% (-6.4%) | 16.6% (-17.2%) | 93.4% | 60.8% (+39.6%) | 1.4% (+0.6%) | 6.6% (-20.8%) | 715.18s | 0.70 | +15.6% |

**Total pure processing time:** `3,382.48s` (`56.37 min`) → **`2,963.28s` (`49.39 min`, +12.4% faster)**.

### Key Takeaways (v2)
1. **Universal safety & speed win:** Every single model landed at **`1.0%–1.4%` FP** (down up to `13.6 pts`!), **`+6.8%` to `+39.6%` Must-Match OK**, **`100%` valid RE2** on all non-missing items, and **`+3.1%` to `+17.4%` faster**.
2. **`Qwen3.5-4B` leaped forward:** **`79.4%` Accept / `87.8%` Top-Level / `0.6%` Missing / `1.4%` FP** (only 3 skipped items out of 500) — and finished `22.7s` faster despite classifying 86 more items than v1.
3. **`granite-4.2-3b` overtook `Qwen3.5-2B` on v2:** `23.0%` Accept / `37.0%` Top-Level / `1.4%` FP, though still far behind `4B`.
4. **Weaker models (`2B`, `Phi-4-mini`) still spam `new_category` without strict `enum`**, explaining why their Accept dipped until strict `category` `enum` + `"NEW"` sentinel lands in v4.

---

## v3 — Optional `--explain` Flag (Default: `none`)

**Date:** 2026-12-30  
**Commit:** `3325f8e`  
**Flags:** identical to v2 (`--engine llama-server --ctx 4096 --fa on --no-mmproj -np 1`), plus `--explain none` (removes `reason` property from JSON schema by default; supports `none`, `before`, `after`).

| Model | Batch | Cache | Exact | Accept | Top-Level | Action | Regex | Must-Match | FP | Missing | Elapsed | Items/s | Speed vs v2 | Speed vs v1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`unsloth/Qwen3.5-4B-GGUF:Q4_K_M`** | 12 | `q4_0` | **64.6%** (-7.0%) | **75.0%** (-4.4%) | **85.4%** (-2.4%) | **71.4%** | **100.0%** | **64.6%** | 1.4% | **0.0%** | 417.97s | 1.20 | **+40.6%** | **+42.4%** |
| `ibm-granite/granite-4.2-3b-GGUF:Q4_K_M` | 12 | `q4_0` | 17.8% (-1.0%) | 23.0% (0.0%) | 36.8% (-0.2%) | 61.2% | 80.0% | 54.2% | 1.2% | 20.0% | 350.54s | 1.43 | **+44.5%** | **+53.5%** |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q4_0` | 14.4% (+1.6%) | 18.0% (+2.4%) | 27.2% (+5.6%) | 32.6% | 85.6% | 56.4% | 1.4% | 14.4% | 240.08s | 2.08 | +22.0% | +33.9% |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q8_0` | 14.0% (-1.8%) | 17.8% (-1.6%) | 27.8% (+0.4%) | 42.4% | 91.8% | 59.4% | 1.2% | 8.2% | 252.15s | 1.98 | +19.5% | +33.5% |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 16 | `q4_0` | 12.0% (-2.6%) | 15.6% (-3.2%) | 26.8% (-3.4%) | 34.2% | 86.8% | 59.6% | **1.0%** | 13.2% | **238.60s** | **2.10** | +18.3% | +23.9% |
| `unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M` | 12 | `q4_0` | 6.8% (-1.8%) | 9.2% (-2.2%) | 16.2% (-0.4%) | 49.4% | 96.8% | 61.0% | 1.4% | 3.2% | 415.75s | 1.20 | +41.9% | +50.9% |

**Total pure processing time:** `3,382.48s` (`56.37 min`, v1) → `2,963.28s` (`49.39 min`, v2) → **`1,915.10s` (`31.92 min`, v3 — +35.4% vs v2, +43.4% vs v1)**.

### Key Takeaways (v3)
1. **Huge speed win across all models:** `Qwen3.5-4B` dropped from `703.4s` → **`418.0s` (`+40.6%` faster)** — equivalent to **~25–40s for a 30–50 item daily run**, well under the 60s target. `granite-4.2-3b` (`+44.5%`) and `Phi-4-mini` (`+41.9%`) saw similar cuts.
2. **Perfect completeness on `Qwen3.5-4B`:** **`Missing = 0.0%`** and **`Regex valid = 100.0%`** (500 / 500 items classified with valid RE2).
3. **Interesting accuracy signal to test in v5:** removing `reason` dipped `Qwen3.5-4B` from `79.4%` → **`75.0%` Accept** (`-4.4%`) and `71.6%` → **`64.6%` Exact** (`-7.0%`). That makes the fresh v5 **`none` vs `before` vs `after`** A/B test (after strict `category` `enum` lands in v4) especially worthwhile.
4. **`b12` + `q4_0` remains the best config** across Qwen runs. `Phi-4-mini` (`9.2%` Accept) and `granite-4.2-3b` (`23.0%` Accept) remain far behind `Qwen3.5-4B` (`75.0%`).

---

## v4 — Strict `category` `enum` + `"NEW"` Sentinel + Missing-Item Retry

**Date:** 2026-12-30  
**Commit:** `e0e10fa`  
**Flags:** identical to v3 (`--engine llama-server --ctx 4096 --fa on --no-mmproj -np 1 --explain none`). Adds dynamic `category` JSON schema `enum` (all existing category paths + `"NEW"`), `new_category` field, and 1× missing-item retry per batch.

| Model | Batch | Cache | Exact | Accept | Top-Level | Action | Regex | Must-Match | FP | Missing | Elapsed | Items/s | Speed vs v1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`unsloth/Qwen3.5-4B-GGUF:Q4_K_M`** | 12 | `q4_0` | **72.6%** (+8.0%) | **82.4%** (+7.4%) | **89.4%** (+4.0%) | **82.8%** | **100.0%** | 64.6% | **1.4%** | **0.0%** | `338.51s` | 1.48 | **+53.4% (2.15×)** |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q4_0` | 42.2% (+27.8%) | 53.4% (+35.4%) | 70.6% (+43.4%) | 62.8% | **100.0%** | 64.4% | **1.4%** | **0.0%** | `281.38s` | 1.78 | +22.5% |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 16 | `q4_0` | 41.0% (+29.0%) | 50.8% (+35.2%) | 65.4% (+38.6%) | 56.0% | 97.2% | 62.0% | **1.4%** | 2.8% | `272.73s` | 1.83 | +13.0% |
| `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | 12 | `q8_0` | 39.4% (+25.4%) | 50.6% (+32.8%) | 66.6% (+38.8%) | 55.2% | 98.0% | 64.8% | **1.4%** | 2.0% | **`270.87s`** | **1.85** | +28.6% |
| `ibm-granite/granite-4.2-3b-GGUF:Q4_K_M` | 12 | `q4_0` | 34.4% (+16.6%) | 43.6% (+20.6%) | 63.4% (+26.6%) | 30.0% | 99.4% | **65.6%** | **1.4%** | 0.6% | `503.32s` | 0.99 | +33.2% |
| `unsloth/Phi-4-mini-instruct-GGUF:Q4_K_M` | 12 | `q4_0` | 24.2% (+17.4%) | 31.6% (+22.4%) | 53.6% (+37.4%) | 73.6% | 99.8% | 61.6% | **1.4%** | 0.2% | `450.65s` | 1.11 | +46.8% |

*(Deltas in parentheses are vs. v3.)*  
**Total pure processing time:** `56.37 min` (v1) → `49.39 min` (v2) → `31.92 min` (v3) → **`35.29 min` (v4 — +37.4% faster vs v1, classifying nearly 100% of items!)**.

### Key Takeaways (v4)
1. **Strict `category` `enum` + `"NEW"` sentinel was the single biggest accuracy jump of the entire project:**
   - **`Qwen3.5-4B`:** **`82.4%` Accept / `89.4%` Top-Level / `72.6%` Exact / `82.8%` Action / `0.0%` Missing / `100.0%` Regex / `1.4%` FP** — in just **`338.5s`** (**~20–34s for a 30–50 item daily run**, **2.15× faster** than v1!).
   - **`Qwen3.5-2B` (`b12`, `q4_0`):** **tripled** Accept (`18.0% → 53.4%`), jumped **`+43.4 pts`** on Top-Level (`27.2% → 70.6%`), and hit **`0.0%` Missing / `100.0%` Regex / `1.4%` FP**, retaking 2nd place ahead of `granite-4.2-3b` (`43.6%`) at nearly `2×` the speed.
   - **`granite-4.2-3b` (`+20.6%`)** and **`Phi-4-mini` (`+22.4%`)** also jumped dramatically, though still well behind `Qwen3.5-4B`.
2. **FP converged to exactly `1.4%` across all 6 runs**, confirming remaining FPs are driven by the deterministic regex on bare ambiguous domains in the synthetic dataset rather than model hallucinations.
3. **`b12` + `q4_0`** is the consistent #1 configuration for both `Qwen3.5-2B` and `Qwen3.5-4B`.

---

## Planned Versions
- **v5:** Clean statistical A/B test on v4 comparing fresh **`none` → `before` → `after`** (`--explain`).
