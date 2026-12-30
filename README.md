# aw-smart-classifier

Fast, standalone **Go CLI** (standard library only, zero external dependencies) that scans your ActivityWatch history concurrently with RE2 regexes and uses a self-managed local LLM (`llama-server` / `llama.cpp`, with optional Ollama fallback) to classify uncategorized apps/domains and audit existing rules for false positives and false negatives.

> **Status:** Working CLI with 500-item benchmark & recorded results for `v1–v4` (see [BENCHMARKS.md](./BENCHMARKS.md)).

## Features
- **Fast concurrent scanning:** Fetches ActivityWatch window & web buckets concurrently and evaluates all events with Go's RE2 `regexp` engine (zero catastrophic backtracking).
- **Exact AW precedence:** Honors explicit rule `priority` → deepest subcategory (`len(name)`) → original list order (`ignore_case` supported).
- **Self-managed runtime (no global install):** Automatically downloads the official `ggml-org/llama.cpp` Linux prebuilt binary (CUDA when `nvidia-smi` is detected, else Vulkan/CPU) into `~/.cache/aw-smart-classifier/bin/`.
- **Automatic Hugging Face model pulling:** Pass `--model <org/repo>:<quant>` (or `--hf-repo`/`--hf-file` or `--model-path`). Pulls and caches GGUFs via `llama-server -hf` (with `hf download` fallback and `HF_TOKEN` support).
- **Safe by default:** Dry-run by default; `--apply` always writes a timestamped `aw-classes-backup-*.json` before calling `POST /api/0/settings/classes`.
- **500-item ground-truth benchmark:** `testdata/benchmark_dataset.json` covers `common` (160), `niche` (120), and `tricky` (220) items across 21 canonical AW categories — including broad-regex false-positive traps (`\bcode\b`, `git`, `mail`, `zoom`, `teams`, `notion`, `docker`, `steam`) and `keep` audits — scored for accuracy, RE2 validity, false-positive rate, and speed (`<= 60s` target).

## Build & Test
```bash
go test -race ./...
go build -o aw-smart-classifier .
```

## Usage
```bash
# Default dry-run (auto-installs llama-server and pulls HF GGUF)
./aw-smart-classifier --mode uncategorized --min-minutes 5

# Full audit for false positives / false negatives
./aw-smart-classifier --mode full --min-minutes 10

# Apply proposed rules (writes timestamped backup JSON first)
./aw-smart-classifier --mode uncategorized --apply

# Optional Ollama fallback
./aw-smart-classifier --engine ollama --model kamekichi128/qwen3-4b-instruct-2507:latest

# Run 500-item ground-truth benchmark (speed vs. precision)
./aw-smart-classifier --eval --model unsloth/Qwen3.5-2B-GGUF:Q4_K_M --batch-size 12 --ctx 2048 --eval-out .cache/eval-qwen35-2b.json

# Compare saved benchmark runs side by side
./aw-smart-classifier --compare .cache/eval-qwen35-2b.json,.cache/eval-qwen35-4b.json
```

## Key Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--aw-url` | `http://localhost:5600` | ActivityWatch server URL |
| `--mode` | `uncategorized` | `uncategorized` or `full` audit |
| `--min-minutes` | `5` | Minimum total minutes per item sent to the LLM |
| `--batch-size` | `12` | Items per structured JSON-schema batch |
| `--engine` | `llama-server` | `llama-server` or `ollama` |
| `--model` | `unsloth/Qwen3.5-2B-GGUF:Q4_K_M` | Hugging Face `repo:quant` or Ollama model tag |
| `--ctx` | `2048` | Context window size |
| `--ngl` | `99` | GPU layers to offload |
| `--flash-attn` | `on` | Flash attention (`on`/`off`/`auto`) |
| `--cache-type` | `q4_0` | KV cache quantization (`q4_0`, `q8_0`, `f16`) |
| `--explain` | `none` | Include `reason` field in LLM output (`none`, `before`, `after`) |
| `--hf-token` | `$HF_TOKEN` | Hugging Face token for gated repos |
| `--no-auto-install` | `false` | Disable automatic `llama-server` binary install |
| `--apply` | `false` | Write backup & POST updated classes to AW |
| `--eval` | `false` | Run benchmark dataset instead of ActivityWatch |
| `--eval-dataset` | `testdata/benchmark_dataset.json` | Path to benchmark dataset |
| `--eval-out` | `""` | Save benchmark JSON report |
| `--compare` | `""` | Comma-separated eval JSON reports to compare |
| `--json` | `false` | Machine-readable JSON output |

## Colab Benchmarks (5× Replicates, Low CU)
Run all versions (`v1–v4` + optional `v5`) × all 4 models × 5 replicates on Google Colab T4 with automatic Drive saving, median ± IQR output, and auto-shutdown:
- **Open notebook:** [Open in Colab](https://colab.research.google.com/github/matyiu/aw-smart-classifier/blob/main/notebooks/colab_benchmark.ipynb)
- **Step-by-step instructions:** go to [scripts/benchmarks/colab/README.md](./scripts/benchmarks/colab/README.md) and follow the 5 numbered steps. *(Use Colab Secrets — never put `.env` files on Google Drive.)*

## Project Layout
```text
aw-smart-classifier/
├── main.go                          # CLI flags, signal handling, dry-run/apply/eval/compare
├── types.go                         # Shared structs and Engine interface
├── aw.go / aw_test.go               # Concurrent AW HTTP client, backup & POST classes
├── classify.go / classify_test.go   # RE2 matcher (AW precedence), dedup & aggregation
├── engine.go / engine_test.go       # llama-server auto-install/HF pull/lifecycle & Ollama fallback
├── prompt.go / prompt_test.go       # JSON schema prompts, batching, regex validation & merge
├── eval.go / eval_test.go           # Ground-truth scorer, Markdown & comparison tables
├── testdata/benchmark_dataset.json  # 500-item gold dataset (common / niche / tricky)
├── BENCHMARKS.md                    # Recorded benchmark sweeps & takeaways
├── notebooks/colab_benchmark.ipynb  # 4-cell Colab runner (Colab Secrets + auto-disconnect)
└── scripts/benchmarks/colab/        # Version builder, resumable GPU runner, median summary & guide
```

## Roadmap / TODO
- [x] Add terminal progress bars (percentage, elapsed, avg/cur/min MiB/s, avg & worst-case ETA) and resumable downloads (no 5-min abort) for `llama-server` / `cudart` archives.
- [x] Show/forward download progress metrics for Hugging Face GGUF model pulls (streamed live from `llama-server -hf`) and batch progress (`[mode] batch X/Y`).

See [PLAN.md](./PLAN.md) and [AGENTS.md](./AGENTS.md) for architecture and contributor guidelines.
