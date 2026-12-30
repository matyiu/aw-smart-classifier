# Benchmarks

All sweeps are evaluated on the 500-item synthetic benchmark (`testdata/benchmark_dataset.json`: `common: 160`, `niche: 120`, `tricky: 220`; `uncategorized: 350`, `full: 150`; `assign: 350`, `reclassify: 115`, `keep: 35`) using `llama-server` (`b13812`, CUDA 12.8) on:
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM)
- **Target bar:** `Accept >= 90%`, `FP <= 1%`, `Missing ~0%`, interactive run `<= 60s` (~30–50 daily items)

Raw per-run JSON files are stored locally under `.cache/eval-*.json` (gitignored).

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

## Planned Versions
- **v2:** Built-in live HF download progress ticker (`engine.go`) + deterministic Go regex generation (`prompt.go`).
- **v3:** Strict JSON schema `category` `enum` (existing categories + `"NEW"` sentinel).
- **v4:** Optional `--explain` (`none` default | `before` | `after`) A/B test on the winning model.
