# aw-smart-classifier

Fast, standalone Go CLI that scans your ActivityWatch history concurrently using RE2 regexes and uses a self-managed local LLM (`llama-server` / `llama.cpp`, with optional Ollama fallback) to classify uncategorized apps/domains and audit existing rules for false positives and negatives.

## Build & Test
```bash
go test -race ./...
go build -o aw-smart-classifier .
```

## Usage
```bash
# Default dry-run (auto-installs llama-server into ~/.cache/aw-smart-classifier/bin/ and pulls HF GGUF)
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

See [PLAN.md](./PLAN.md) and [AGENTS.md](./AGENTS.md) for architecture and contributor guidelines.
