# aw-smart-classifier

Standalone **Go CLI** (stdlib only) that scans ActivityWatch history with RE2 regexes and uses a local LLM (`llama-server` / `llama.cpp`, or optional Ollama) to classify uncategorized apps/domains and audit existing rules.

## Current Winner
Until we test more models or fine-tune our own, this is the best configuration on our 500-item benchmark (RTX 3050, 4 GB VRAM — full results in [BENCHMARKS.md](./BENCHMARKS.md)):

- **Model:** `unsloth/Qwen3.5-4B-GGUF:Q4_K_M`
- **Flags:** `--batch-size 12 --ctx 4096 --cache-type q4_0 --explain before`
- **Results (500 items):** **84.8% Accept** · **92.4% Top-Level** · **75.4% Exact** · **89.4% Action** · **1.4% FP** · **0.0% Missing** · **100% valid RE2** · `521s` (`~31–52s` for a typical 30–50 item daily run)
- **Faster option:** swap to `--explain none` for **82.4% Accept** / **89.4% Top-Level** in `339s` (`~20–34s` daily)

```bash
./aw-smart-classifier --model unsloth/Qwen3.5-4B-GGUF:Q4_K_M --batch-size 12 --ctx 4096 --cache-type q4_0 --explain before
```

## Key Features
- **Fast local scan:** Concurrent ActivityWatch bucket fetches + Go RE2 matching with exact AW precedence (`priority` → deepest category → list order, `ignore_case`).
- **Deterministic regexes:** The LLM only picks the category; Go builds tight, escaped, 100% valid RE2 rules.
- **Auto-managed runtime:** Downloads official `llama.cpp` Linux binary (CUDA if `nvidia-smi` exists, else Vulkan/CPU) into `~/.cache/aw-smart-classifier/bin/`.
- **Safe by default:** Dry-run unless `--apply` is passed (always saves a timestamped backup JSON first).
- **500-item benchmark:** `testdata/benchmark_dataset.json` tests `common` (160), `niche` (120), and `tricky` (220) items across 21 categories.

## Build & Run
```bash
go test -race ./...
go build -o aw-smart-classifier .

# Dry-run (default)
./aw-smart-classifier --mode uncategorized --min-minutes 5

# Audit existing rules for false positives / negatives
./aw-smart-classifier --mode full --min-minutes 10

# Apply changes (creates backup first)
./aw-smart-classifier --mode uncategorized --apply

# Run benchmark & compare results
./aw-smart-classifier --eval --model unsloth/Qwen3.5-4B-GGUF:Q4_K_M --batch-size 12 --ctx 4096 --cache-type q4_0 --explain before --eval-out .cache/eval.json
./aw-smart-classifier --compare .cache/eval-a.json,.cache/eval-b.json
```

## Main Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--aw-url` | `http://localhost:5600` | ActivityWatch URL |
| `--mode` | `uncategorized` | `uncategorized` or `full` audit |
| `--min-minutes` | `5` | Minimum minutes per item |
| `--batch-size` | `12` | Items per LLM batch |
| `--engine` | `llama-server` | `llama-server` or `ollama` |
| `--model` | `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | HF `repo:quant` or Ollama tag |
| `--ctx` | `2048` | Context size (`4096` recommended for `4B`) |
| `--cache-type` | `q4_0` | KV cache quant (`q4_0`, `q8_0`, `f16`) |
| `--explain` | `none` | `reason` field: `none`, `before`, or `after` |
| `--apply` | `false` | Backup & write rules to AW |
| `--eval` | `false` | Run benchmark dataset |
| `--eval-out` | `""` | Save eval JSON |
| `--compare` | `""` | Compare comma-separated eval JSONs |
| `--json` | `false` | JSON output |

*(Extra flags: `--hf-repo`, `--hf-file`, `--model-path`, `--hf-token`, `--llama-bin`, `--cache-dir`, `--no-auto-install`, `--base-url`, `--ngl`, `--flash-attn`, `--ollama-url`, `--eval-dataset`, `--backup-dir`, `--limit`, `--concurrency`.)*

## Colab Benchmarks (5× Replicates)
- **Notebook:** [Open in Colab](https://colab.research.google.com/github/matyiu/aw-smart-classifier/blob/main/notebooks/colab_benchmark.ipynb)
- **Guide:** [scripts/benchmarks/colab/README.md](./scripts/benchmarks/colab/README.md)

## Layout
```text
main.go / types.go / aw.go / classify.go / engine.go / prompt.go / eval.go (+ *_test.go)
testdata/benchmark_dataset.json   # 500-item synthetic benchmark
BENCHMARKS.md                     # Clean results across v1-v5
notebooks/colab_benchmark.ipynb   # Colab 5x replicate runner
scripts/benchmarks/colab/         # Colab scripts & guide
```

See [PLAN.md](./PLAN.md) and [AGENTS.md](./AGENTS.md) for guidelines.
