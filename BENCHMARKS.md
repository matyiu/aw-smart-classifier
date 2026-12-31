# Benchmarks

All runs use the 500-item synthetic dataset (`testdata/benchmark_dataset.json`) on `llama-server` (`b13812`, CUDA 12.8), **RTX 3050 Laptop (4 GB VRAM)**, `--ctx 4096 --fa on --no-mmproj -np 1`.

**Targets:** `Accept >= 90%` · `FP <= 1%` · `Missing ~0%` · daily run (30–50 items) `<= 60s`.

## Table of Contents
- [What the Metrics Mean](#what-the-metrics-mean)
- [Winner](#winner)
- [Experiment 4 — Decision Models & Hybrid Routing (`/v1/systemone`)](#experiment-4--decision-models--hybrid-routing-v1systemone)
- [Experiment 3 — Curiosity & Edge-Case Sweep](#experiment-3--curiosity--edge-case-sweep)
- [Experiment 2 — Challenger Model Sweep](#experiment-2--challenger-model-sweep)
- [Experiment 1 — `Qwen3.5-4B` Quant × KV Cache × Reasoning-Off](#experiment-1--qwen35-4b-quant--kv-cache--reasoning-off)
- [Pipeline Versions (`v1–v5`, `Qwen3.5-4B` `b12 q4_0`)](#pipeline-versions-v1v5-qwen35-4b-b12-q4_0)
- [v5 — `--explain` A/B Test (`before` vs `after` vs `none`)](#v5----explain-ab-test-before-vs-after-vs-none)
- [Full 6-Run Tables (`v1–v4`)](#full-6-run-tables-v1v4)
- [Caveat](#caveat)

## What the Metrics Mean
| Column | Plain Meaning |
|---|---|
| **Exact** | Matches the exact expected category path (e.g., `Work > Coding`). |
| **Accept** | Exact match **or** a pre-approved acceptable alternative category. |
| **Top-Level** | Right broad bucket (e.g., `Work` vs `Media`), even if the subcategory differs. |
| **Action** | Right action (`assign`, `new_category`, `reclassify`, or `keep`). |
| **Regex** | Valid RE2 pattern (non-missing items that compile cleanly). |
| **FP** | False positive: rule matches an unrelated/wrong-polarity item it must **not** match. |
| **Missing** | Items the model skipped (no proposal returned). |
| **Elapsed** | Total wall-clock seconds to process all 500 benchmark items. |

> [!WARNING]
> **Single-run numbers (`n = 1`):** Each row is one local run. Use the [Colab 5× runner](./scripts/benchmarks/colab/README.md) for median ± IQR before publishing close comparisons.

## Winner

### Hybrid Winner *(Live Sequential Tier 1 → Tier 2)*
**`T-Decision-1-2B-SystemOne` (`Q4_K_M`, `/v1/systemone`, `0.70/0.70`) → `Qwen3.5-4B` (`Q5_K_M`, `f16`, `--explain before`)**
- **Best Precision + Velocity:** **86.8% Accept** · **94.0% Top-Level** · **76.8% Exact** · **95.0% Action** *(record!)* · `1.4%` FP · `0.0%` Missing · **`578.4s`** (**1.39× faster** than pure 4B; Tier 1 unloaded cleanly in `34.9s`, Tier 2 ran `313` items in `543.5s`)
- **Stricter Hybrid (`0.90/0.90`):** **87.8% Accept** · **95.0% Top-Level** *(record!)* · **78.8% Exact** · `91.0%` Action · `745.7s` (**1.08× faster**; `72` T1 / `428` T2)
- **Ultra-Fast Standalone (Tier 1 only):** **81.2% Accept** · **88.0% Top-Level** · **70.0% Exact** in **`28.7s`** (**28× faster**, ~2–3s daily!)

### Non-Hybrid Winner *(Single Model)*
**`unsloth/Qwen3.5-4B-GGUF:Q5_K_M` · `--batch-size 12 --ctx 4096 --cache-type f16 --explain before`**
- **Accuracy:** **89.6% Accept** *(highest live Accept!)* · **94.4% Top-Level** · **79.0% Exact** · **91.2% Action** · `1.4%` FP · `0.0%` Missing · **100.0% valid RE2**
- **Speed:** `803.7s` for 500 items (**~48–80s** for a 30–50 item daily run)
- **Fast balanced single model:** `Q4_K_M` + `f16` + `--explain before` (**86.0% Accept** · `92.2%` Top-Level · `76.4%` Exact · `521.0s`)

---

## Experiment 4 — Decision Models & Hybrid Routing (`/v1/systemone`)
Single local run (`n = 1`) on RTX 3050 Laptop (4 GB VRAM), `500 / 500` closed-set items (zero `new_category` items in `testdata/benchmark_dataset.json`), `-b 2048 -ub 2048 --ctx 4096 --cache-type f16`.

| Model | Mode | Exact | Accept | Top-Level | Action | Regex | FP | Missing | Elapsed | Items/s | `<= 60s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`T-Decision-1-2B` → `Qwen3.5-4B`** *(0.90/0.90)* | **Live Hybrid** (`72` T1 / `428` T2) | 78.8% | 87.8% | **95.0%** | 91.0% | 100.0% | 1.4% | **0.0%** | 745.7s | 0.67 | no |
| **`T-Decision-1-2B` → `Qwen3.5-4B`** *(0.70/0.70)* | **Live Hybrid** (`187` T1 / `313` T2) | 76.8% | 86.8% | 94.0% | **95.0%** | 100.0% | 1.4% | **0.0%** | **578.4s** | 0.86 | no |
| `T-Decision-1-2B` → `Qwen3.5-4B` *(0.90/0.90 sim.)* | Offline sim (`14.4%` T1) | 79.0% | 90.0% | 94.4% | — | 100.0% | 1.4% | 0.0% | ~717s | 0.70 | no |
| `T-Decision-1-2B` → `Qwen3.5-4B` *(0.70/0.70 sim.)* | Offline sim (`37.4%` T1) | 79.0% | 89.6% | 94.4% | — | 100.0% | 1.4% | 0.0% | ~532s | 0.94 | no |
| **`Qwen3.5-4B` *(Non-Hybrid Winner)*** | `Q5_K_M`, `f16`, `--explain before` | **79.0%** | **89.6%** | 94.4% | 91.2% | 100.0% | 1.4% | **0.0%** | 803.7s | 0.62 | no |
| **`T-Decision-1-2B-SystemOne`** *(pure T1)* | `Q4_K_M`, `/v1/systemone` | 70.0% | **81.2%** | **88.0%** | 86.8% | **100.0%** | 1.4% | **0.0%** | **28.7s** | **17.43** | **yes** |
| `Qwen3.5-0.8B-ft-decision-8k` *(pure T1)* | `Q8_0`, `/v1/systemone` | 52.2% | 62.0% | 76.0% | 79.6% | **100.0%** | 1.4% | **0.0%** | 43.3s | 11.55 | **yes** |
| `Nexus-TinyDecision-L-1.7B` | `Q8_0` | — | — | — | — | — | — | — | — | — | HTTP 501 (not decision format) |
| `Josev-2B-SystemOne` | `q4_k-down8` | — | — | — | — | — | — | — | — | — | Unsupported arch `josev2b_systemone` |

*Live hybrid note (`578.4s` = `34.9s` Tier 1 incl. unload + `543.5s` Tier 2 on 313 escalated items):* `1.39×` faster than pure `Qwen3.5-4B Q5_K_M` with a **new all-time high `95.0%` Action** and `94.0%` Top-Level, though `Accept` was **`86.8%`** (`-2.8%` vs. the offline simulation's `89.6%`) because re-batching only the hard/escalated items shifted `Qwen3.5-4B`'s batch context.

### `T-Decision-1-2B-SystemOne` Calibration & Hybrid Pareto Curve
*(vs. `Qwen3.5-4B Q5_K_M` on identical items — Oracle upper bound: **93.6% Accept**)*

| T1 Confidence Bucket | Count | T1 Accept | T2 Accept | Delta (T1 − T2) |
|---|---:|---:|---:|---:|
| `[0.00, 0.50)` | 127 | 60.6% | 79.5% | -18.9% |
| `[0.50, 0.70)` | 135 | 80.0% | 91.1% | -11.1% |
| `[0.70, 0.85)` | 97 | 89.7% | 91.8% | -2.1% |
| `[0.85, 0.95)` | 99 | 93.9% | 94.9% | -1.0% |
| `[0.95, 0.99)` | 42 | **97.6%** | **97.6%** | **+0.0%** |

| Min Conf | Min Margin | T1 Cov | T1 Prec | Hyb Exact | Hyb Accept | Hyb Top-Level | Est. Elapsed | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.90** | **0.90** | 14.4% | 95.8% | **79.0%** | **90.0%** | **94.4%** | 717s | 1.12× |
| 0.85 | 0.85 | 22.4% | 95.5% | 78.8% | 89.8% | 94.4% | 652s | 1.23× |
| **0.70** | **0.70** | **37.4%** | 94.7% | **79.0%** | **89.6%** | **94.4%** | **532s** | **1.51×** |
| 0.75 | 0.50 | 41.8% | 93.8% | 78.4% | 89.4% | 94.0% | 496s | 1.62× |

### `Qwen3.5-0.8B-ft-decision-8k` Calibration Diagnostic (Rejected Zero-Shot)

| T1 Confidence Bucket | Count | T1 Accept | T2 Accept | Delta (T1 − T2) |
|---|---:|---:|---:|---:|
| `[0.00, 0.50)` | 110 | 48.2% | 90.0% | -41.8% |
| `[0.50, 0.70)` | 120 | 61.7% | 89.2% | -27.5% |
| `[0.70, 0.85)` | 90 | 61.1% | 92.2% | -31.1% |
| `[0.85, 0.95)` | 86 | 66.3% | 89.5% | -23.3% |
| `[0.95, 0.99)` | 63 | 71.4% | 85.7% | -14.3% |
| `[0.99, 1.01)` | 31 | 83.9% | 90.3% | **-6.5%** |

**Takeaway:** `/v1/systemone` is **18.6× faster** than `Qwen3.5-4B Q5_K_M` (`43.3s` vs `803.7s`, **~4s daily**), zero `"NEW"` hallucinations, and `100.0%` valid RE2. However, the zero-shot `0.8B` weights are **overconfident and strictly worse than Tier 2 in every single confidence bucket** (even at `>= 0.99`, T1 is `83.9%` vs T2 `90.3%`). No `(min_conf, min_margin)` threshold beats `Qwen3.5-4B Q5_K_M` (`89.6%` Accept) — the best near-lossless hybrid (`0.99/0.95`) gives `89.2%` Accept in `797s` (`1.01×`). Keep `Qwen3.5-4B Q5_K_M` as default on `main`, and target **`/v1/systemone` fine-tuning** in Phase E (fixing both domain knowledge and calibration).

---

## Experiment 3 — Curiosity & Edge-Case Sweep
Single local run (`n = 1`) on RTX 3050 Laptop (4 GB VRAM), `--batch-size 12 --ctx 4096 --fa on --no-mmproj -np 1`. Remaining un-run Phase C models (`Gemma 4 E2B`, `Gemma 3 4B IT`, `SmolLM3-3B`, and `LFM2-2.6B` already ran in `v7`).

| Model | Quant | KV Cache | GPU Layers (`-ngl`) | Explain | Exact | Accept | Top-Level | Action | FP | Missing | Elapsed | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-4B` *(v6 winner ref.)*** | **`Q5_K_M`** | **`f16`** | `99` | **`before`** | **79.0%** | **89.6%** | **94.4%** | 91.2% | 1.4% | **0.0%** | 803.7s | Champion (4.5× faster than Gemma) |
| `Gemma 4 E4B` | `Q4_K_M` | `q4_0` | `20` *(spill)* | `before` | 76.0% | **87.2%** | 93.0% | 91.2% | 1.4% | **0.0%** | 3622.2s | **#2 overall / best Western** (too slow) |
| `Qwen3.5-9B` | `UD-IQ2_M` | `q4_0` | `99` | `before` | 71.4% | 81.6% | 88.4% | **93.2%** | 1.4% | **0.0%** | 836.1s | #3 overall; highest Action; fit GPU |
| `Gemma 4 E4B` | `Q4_K_M` | `q4_0` | `20` *(spill)* | `none` | 69.0% | 80.0% | 86.4% | 85.6% | 1.4% | **0.0%** | 2609.9s | Best Western `none` |
| `Qwen3.5-9B` | `UD-IQ2_M` | `q4_0` | `99` | `none` | 64.6% | 74.4% | 85.6% | 90.4% | 1.4% | **0.0%** | 662.9s | Fit GPU (`-ngl 99`) |
| `LFM2.5-1.2B-Thinking` | `Q4_K_M` | `f16` | `99` | `none` | 12.4% | 16.4% | 35.8% | 73.6% | **1.0%** | 7.4% | **142.4s** | Fastest; weak knowledge |

**Takeaways:**
- **`Qwen3.5-4B Q5_K_M + f16 + --explain before` still wins decisively** on both accuracy (**89.6% Accept**) and speed (**803.7s**).
- **`Gemma 4 E4B` (`Q4_K_M`, CPU spill) jumped to `87.2%` Accept / `93.0%` Top-Level** (strongest non-Qwen3.5 model tested, only `-2.4%` behind the winner), **but took 60.4 min (4.5× slower)** due to spilling past 4 GB VRAM. A lower quant (`UD-IQ2_M` / `UD-IQ3_XXS`) that fits on GPU is worth checking later.
- **`Qwen3.5-9B UD-IQ2_M` fit on GPU (`-ngl 99`)**, hit `0.0%` Missing, and achieved our **highest Action score (`93.2%`)** at `81.6%` Accept — validating dynamic 2-bit quants protected by GBNF strict `enum`!

---

## Experiment 2 — Challenger Model Sweep
Single local run (`n = 1`) on RTX 3050 Laptop (4 GB VRAM), `--batch-size 12 --ctx 4096 --fa on --no-mmproj -np 1`. `Dory 2.0 4B` skipped (`b13812` lacks `dory2.num_loops`). Tier 2 models ran Pass 1 (`--explain none`) only because none reached `Accept >= 70%`.

| Model | Quant | KV Cache | Explain | Exact | Accept | Top-Level | Action | FP | Missing | Elapsed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B` *(v6 winner ref.)*** | **`Q5_K_M`** | **`f16`** | **`before`** | **79.0%** | **89.6%** | **94.4%** | **91.2%** | 1.4% | **0.0%** | 803.7s |
| `Qwen3-4B-Instruct-2507` | `Q4_K_M` | `q8_0` | `before` | 65.8% | 77.6% | 87.6% | 91.4% | 1.4% | 0.0% | 689.1s |
| `Qwen3-4B-Instruct-2507` | `Q4_K_M` | `q8_0` | `none` | 62.4% | 73.2% | 83.0% | 90.8% | 1.4% | 0.0% | 440.0s |
| `Ministral-3-3B-Instruct-2512` | `Q6_K` | `f16` | `before` | 58.2% | 70.4% | 82.4% | 87.2% | 1.4% | 0.0% | 658.5s |
| `Ministral-3-3B-Instruct-2512` | `Q6_K` | `f16` | `none` | 56.4% | 68.6% | 80.4% | 79.4% | 1.4% | 0.0% | 454.5s |
| `Gemma 4 E2B` | `Q4_K_M` | `q8_0` | `none` | 55.8% | 65.6% | 76.8% | 43.6% | 1.4% | 0.8% | 411.4s |
| `NVIDIA-Nemotron-3-Nano-4B` | `Q4_K_M` | `f16` | `before` | 47.2% | 57.8% | 74.8% | 86.6% | 1.4% | 0.0% | 573.3s |
| `Gemma 3 4B IT` QAT | `Q4_K_M` | `q8_0` | `none` | 41.0% | 49.2% | 65.8% | 66.2% | **1.0%** | 10.8% | 647.1s |
| `NVIDIA-Nemotron-3-Nano-4B` | `Q4_K_M` | `f16` | `none` | 38.4% | 48.8% | 69.6% | 86.4% | 1.4% | 0.0% | 418.3s |
| `SmolLM3-3B` | `Q4_K_M` | `f16` | `none` | 26.0% | 34.6% | 56.8% | 83.6% | 1.4% | 0.0% | 315.2s |
| `LFM2-2.6B` | `Q4_K_M` | `f16` | `none` | 24.8% | 31.8% | 47.6% | 80.2% | 1.4% | 2.4% | **286.4s** |

**Takeaway:** `Qwen3.5-4B` (`Q5_K_M`, `f16`, `--explain before`) leads the closest challenger (`Qwen3-4B-Instruct-2507`) by **+12.0% Accept** and the strongest Western open-weight model (`Ministral-3-3B-Instruct-2512 Q6_K`) by **+19.2% Accept**. `--explain before` consistently helped every Tier 1 challenger (`+1.8%` to `+9.0%` Accept).

---

## Experiment 1 — `Qwen3.5-4B` Quant × KV Cache × Reasoning-Off
Single local run (`n = 1`) on RTX 3050 Laptop (4 GB VRAM), `--batch-size 12 --ctx 4096 --fa on --no-mmproj -np 1`. Pass 1 ran `--explain none` first to isolate each upgrade cleanly; Pass 2 ran `--explain before` to test stacking with the scratchpad.

| Pass | Quant | KV Cache | Flags | Exact | Accept | Top-Level | Action | FP | Missing | Elapsed | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`before`** | **`Q5_K_M`** | **`f16`** | — | 79.0% | **89.6%** | **94.4%** | 91.2% | **1.4%** | **0.0%** | 803.7s | **New winner (+4.8% Accept vs v5)** |
| `before` | `Q5_K_M` | `f16` | `--reasoning off --reasoning-budget 0` | 79.0% | 89.6% | 94.4% | 91.2% | 1.4% | 0.0% | 805.4s | Identical to default |
| `before` | `Q5_K_S` | `f16` | — | **79.8%** | 88.4% | 93.8% | 88.6% | 1.4% | 0.0% | 797.7s | Highest Exact (+4.4% vs v5) |
| `before` | `Q4_K_M` | `f16` | — | 76.4% | 86.0% | 92.2% | 90.6% | 1.4% | 0.0% | **521.0s** | Best speed/accuracy balance |
| `before` | `UD-Q4_K_XL` | `f16` | — | 76.4% | 85.8% | 92.0% | **92.4%** | 1.4% | 0.0% | 738.3s | Highest Action; tight VRAM |
| `before` | `Q4_K_M` *(v5)* | `q4_0` | — | 75.4% | 84.8% | 92.4% | 89.4% | 1.4% | 0.0% | 521.3s | Previous baseline |
| `none` | `Q4_K_M` *(v4)* | `q4_0` | — | 72.6% | 82.4% | 89.4% | 82.8% | 1.4% | 0.0% | 338.5s | Reference |
| `none` | `Q5_K_M` | `f16` | — | 71.2% | 82.2% | 90.0% | 84.6% | 1.4% | 0.0% | 544.4s | Pass-1 winner (Top/Action) |
| `none` | `Q5_K_M` | `f16` | `--reasoning off --reasoning-budget 0` | 71.2% | 82.2% | 90.0% | 84.6% | 1.4% | 0.0% | 551.4s | Identical to default |
| `none` | `Q5_K_S` | `f16` | — | 72.0% | 81.8% | 89.8% | 83.4% | 1.4% | 0.0% | 510.6s | Clean GPU fit |
| `none` | `Q4_K_M` | `f16` | — | 71.2% | 81.4% | 88.8% | 81.4% | 1.4% | 0.0% | **293.1s** | Fastest 500-item run |
| `none` | `UD-Q4_K_XL` | `f16` | — | — | — | — | — | — | — | — | OOM (~75 MiB short) |

**Takeaways:**
- **Quant + KV cache compound powerfully with `--explain before`:** `Q5_K_M + f16` jumped from **84.8% → 89.6% Accept** (+4.8%) and **92.4% → 94.4% Top-Level** (+2.0%), essentially reaching the 90% Accept target zero-shot on a 4 GB laptop GPU.
- **`--reasoning off --reasoning-budget 0` is redundant** when `CompleteJSON` already sends `chat_template_kwargs: {"enable_thinking": false}` — both Pass 1 and Pass 2 produced bit-for-bit identical scores.

---

## Pipeline Versions (`v1–v5`, `Qwen3.5-4B` `b12 q4_0`)

| Version | Change | Exact | Accept | Top-Level | Action | Regex | FP | Missing | Elapsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **v1** | LLM writes category + regex + reason | 60.6% | 68.2% | 76.2% | 68.8% | 82.2% | 1.6% | 17.8% | 726.1s |
| **v2** | Deterministic Go regex | 71.6% | 79.4% | 87.8% | 76.6% | 99.4% | 1.4% | 0.6% | 703.4s |
| **v3** | Remove `reason` (`--explain none`) | 64.6% | 75.0% | 85.4% | 71.4% | 100.0% | 1.4% | 0.0% | 418.0s |
| **v4** | Strict `category` `enum` + `"NEW"` + retry | 72.6% | 82.4% | 89.4% | 82.8% | 100.0% | 1.4% | 0.0% | **338.5s** |
| **v5 (`before`)** | `--explain before` *(scratchpad first)* | **75.4%** | **84.8%** | **92.4%** | **89.4%** | **100.0%** | **1.4%** | **0.0%** | 521.3s |
| v5 (`after`) | `--explain after` *(reason after choice)* | 70.2% | 80.2% | 88.4% | 85.2% | 100.0% | 1.4% | 0.0% | 573.9s |

**Takeaway:** `before` beats `after` on every accuracy metric *and* is faster. `after` is dominated by both `none` and `before`.

---

## v5 — `--explain` A/B Test (`before` vs `after` vs `none`)
`none` reuses exact v4 runs (`e0e10fa`). **`before` won on 5 of 6 configs** (all 4 Qwen runs + `granite-4.2-3b`).

| Model | Explain | Exact | Accept | Top-Level | Action | FP | Missing | Elapsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B` `b12 q4`** | **`before`** | **75.4%** | **84.8%** | **92.4%** | **89.4%** | **1.4%** | **0.0%** | 521.3s |
| `Qwen3.5-4B` `b12 q4` | `none` (v4) | 72.6% | 82.4% | 89.4% | 82.8% | 1.4% | 0.0% | **338.5s** |
| `Qwen3.5-4B` `b12 q4` | `after` | 70.2% | 80.2% | 88.4% | 85.2% | 1.4% | 0.0% | 573.9s |
| **`Qwen3.5-2B` `b12 q4`** | **`before`** | **46.2%** | **57.2%** | **73.4%** | **73.2%** | 1.4% | 4.0% | 373.1s |
| `Qwen3.5-2B` `b12 q4` | `none` (v4) | 42.2% | 53.4% | 70.6% | 62.8% | 1.4% | **0.0%** | **281.4s** |
| `Qwen3.5-2B` `b12 q4` | `after` | 38.6% | 46.0% | 60.4% | 42.8% | **1.2%** | 13.8% | 333.6s |
| **`Qwen3.5-2B` `b16 q4`** | **`before`** | **45.8%** | **55.6%** | **67.8%** | **81.8%** | **1.2%** | **2.8%** | 406.6s |
| `Qwen3.5-2B` `b16 q4` | `none` (v4) | 41.0% | 50.8% | 65.4% | 56.0% | 1.4% | **2.8%** | **272.7s** |
| `Qwen3.5-2B` `b16 q4` | `after` | 26.2% | 31.4% | 41.4% | 43.6% | **1.2%** | 30.4% | 279.9s |
| **`Qwen3.5-2B` `b12 q8`** | **`before`** | **46.4%** | **54.6%** | **71.6%** | **77.4%** | **1.4%** | **2.0%** | 398.9s |
| `Qwen3.5-2B` `b12 q8` | `none` (v4) | 39.4% | 50.6% | 66.6% | 55.2% | **1.4%** | **2.0%** | **270.9s** |
| `Qwen3.5-2B` `b12 q8` | `after` | 38.6% | 49.8% | 64.2% | 53.6% | **1.4%** | 6.0% | 363.2s |
| **`granite-4.2-3b` `b12 q4`** | **`before`** | **46.4%** | **55.4%** | **70.0%** | **57.0%** | **1.4%** | **0.0%** | 713.3s |
| `granite-4.2-3b` `b12 q4` | `after` | 36.2% | 46.0% | 64.2% | 34.8% | **1.4%** | **0.0%** | 659.5s |
| `granite-4.2-3b` `b12 q4` | `none` (v4) | 34.4% | 43.6% | 63.4% | 30.0% | **1.4%** | 0.6% | **503.3s** |
| `Phi-4-mini` `b12 q4` | `after` | **26.0%** | **33.8%** | **60.8%** | 48.4% | **1.4%** | **0.2%** | 806.5s |
| `Phi-4-mini` `b12 q4` | `none` (v4) | 24.2% | 31.6% | 53.6% | 73.6% | **1.4%** | **0.2%** | **450.7s** |
| `Phi-4-mini` `b12 q4` | `before` | 23.6% | 29.6% | 51.8% | **81.6%** | **1.4%** | 0.4% | 532.5s |

**Takeaway:** `--explain before` consistently improves accuracy (`+2.4%` to **`+11.8%` Accept** vs `none`, up to **`+24.2%`** vs `after`) at ~30–55% extra decode time. `--explain after` is strictly worse than `before` on every Qwen run and `granite-4.2-3b`.

---

## Full 6-Run Tables (`v1–v4`)

### v4 — Strict `category` `enum` + `"NEW"` + Missing Retry (`e0e10fa`, `35.3 min` total)
| Model | Batch | Cache | Exact | Accept | Top-Level | Action | Regex | FP | Missing | Elapsed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** | 12 | `q4_0` | **72.6%** | **82.4%** | **89.4%** | **82.8%** | **100.0%** | **1.4%** | **0.0%** | 338.5s |
| `Qwen3.5-2B` | 12 | `q4_0` | 42.2% | 53.4% | 70.6% | 62.8% | **100.0%** | **1.4%** | **0.0%** | 281.4s |
| `Qwen3.5-2B` | 16 | `q4_0` | 41.0% | 50.8% | 65.4% | 56.0% | 97.2% | **1.4%** | 2.8% | 272.7s |
| `Qwen3.5-2B` | 12 | `q8_0` | 39.4% | 50.6% | 66.6% | 55.2% | 98.0% | **1.4%** | 2.0% | **270.9s** |
| `granite-4.2-3b` | 12 | `q4_0` | 34.4% | 43.6% | 63.4% | 30.0% | 99.4% | **1.4%** | 0.6% | 503.3s |
| `Phi-4-mini` | 12 | `q4_0` | 24.2% | 31.6% | 53.6% | 73.6% | 99.8% | **1.4%** | 0.2% | 450.7s |

*All 6 runs locked at `1.4%` FP (same 7 bare ambiguous domains in the synthetic dataset).*

### v3 — No `reason` (`--explain none`, `3325f8e`, `31.9 min` total)
| Model | Batch | Cache | Exact | Accept | Top-Level | Regex | FP | Missing | Elapsed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** | 12 | `q4_0` | **64.6%** | **75.0%** | **85.4%** | **100.0%** | 1.4% | **0.0%** | 418.0s |
| `granite-4.2-3b` | 12 | `q4_0` | 17.8% | 23.0% | 36.8% | 80.0% | 1.2% | 20.0% | 350.5s |
| `Qwen3.5-2B` | 12 | `q4_0` | 14.4% | 18.0% | 27.2% | 85.6% | 1.4% | 14.4% | 240.1s |
| `Qwen3.5-2B` | 12 | `q8_0` | 14.0% | 17.8% | 27.8% | 91.8% | 1.2% | 8.2% | 252.2s |
| `Qwen3.5-2B` | 16 | `q4_0` | 12.0% | 15.6% | 26.8% | 86.8% | **1.0%** | 13.2% | **238.6s** |
| `Phi-4-mini` | 12 | `q4_0` | 6.8% | 9.2% | 16.2% | 96.8% | 1.4% | 3.2% | 415.8s |

### v2 — Deterministic Go Regex (`48db609`, `49.4 min` total)
| Model | Batch | Cache | Exact | Accept | Top-Level | Regex | FP | Missing | Elapsed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** | 12 | `q4_0` | **71.6%** | **79.4%** | **87.8%** | **99.4%** | 1.4% | **0.6%** | 703.4s |
| `granite-4.2-3b` | 12 | `q4_0` | 18.8% | 23.0% | 37.0% | 92.0% | 1.4% | 8.0% | 631.9s |
| `Qwen3.5-2B` | 12 | `q8_0` | 15.8% | 19.4% | 27.4% | 85.0% | **1.0%** | 15.0% | 313.1s |
| `Qwen3.5-2B` | 16 | `q4_0` | 14.6% | 18.8% | 30.2% | 78.4% | **1.0%** | 21.6% | **291.9s** |
| `Qwen3.5-2B` | 12 | `q4_0` | 12.8% | 15.6% | 21.6% | 73.6% | 1.2% | 26.4% | 307.8s |
| `Phi-4-mini` | 12 | `q4_0` | 8.6% | 11.4% | 16.6% | 93.4% | 1.4% | 6.6% | 715.2s |

### v1 — Baseline (`7fe54c3`, `56.4 min` total)
| Model | Batch | Cache | Exact | Accept | Top-Level | Regex | FP | Elapsed |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B`** | 12 | `q4_0` | **60.6%** | **68.2%** | **76.2%** | 82.2% | 1.6% | 726.1s |
| `Qwen3.5-2B` | 12 | `q8_0` | 23.8% | 28.8% | 46.2% | 75.4% | 14.6% | 379.2s |
| `Qwen3.5-2B` | 12 | `q4_0` | 22.0% | 28.2% | 48.4% | 80.2% | 14.4% | 363.2s |
| `Qwen3.5-2B` | 16 | `q4_0` | 17.4% | 23.4% | 39.4% | 74.4% | 6.6% | **313.5s** |
| `granite-4.2-3b` | 12 | `q4_0` | 16.2% | 20.4% | 30.8% | **95.6%** | 4.8% | 753.3s |
| `Phi-4-mini` | 12 | `q4_0` | 14.4% | 17.8% | 33.8% | 60.0% | **0.8%** | 847.2s |

## Caveat
`testdata/benchmark_dataset.json` is synthetic. Next major milestone before fine-tuning: validate it formally (dedup, conditional entropy, Cohen's κ, Wilson bound, and JS divergence vs. private local summary stats).
