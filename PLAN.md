# Project Plan — `aw-smart-classifier`

A fast, standalone **Go CLI binary** that audits your entire ActivityWatch history, uses a lightweight local LLM via **`llama-server` (`llama.cpp`)** to propose accurate categories and catch-all regex rules, and safely updates ActivityWatch settings with automatic backups.

---

## 1. Goals
- **Blazing fast history scanning:** Process `200,000+` ActivityWatch events concurrently in **~1–2 seconds** using Go + RE2 regexes (zero catastrophic backtracking).
- **Minimal LLM work:** Deduplicate and aggregate events into compact unique items (`domain/app` + sample titles + total minutes) before calling the model in small JSON-schema batches.
- **Self-managing inference engine:** Default to **`llama-server` (`llama.cpp`)** rather than Ollama for lower overhead, **native zero-latency JSON schema/GBNF constrained decoding**, and exact VRAM control (`-ngl 99`, `-c 2048`) on 4 GB GPUs (e.g. RTX 3050 Laptop).
  - Automatically downloads the configured GGUF model to `~/.cache/aw-smart-classifier/models/` (with progress output).
  - Automatically spawns `llama-server` on an available localhost port, waits for `/health`, executes classification batches, and cleanly shuts down the subprocess on exit (`defer` + `SIGINT`/`SIGTERM`).
  - Optional `--engine ollama` fallback for users who already run Ollama.
- **Two operating modes:**
  - `--mode uncategorized` *(default)*: Inspects only `Uncategorized` items above `--min-minutes`, mapping them into existing AW categories or proposing new ones.
  - `--mode full`: Audits **all** categorized items too, flagging likely **false positives** and **false negatives**.
- **Safe by default:** `--dry-run` is the default. Passing `--apply` writes a timestamped backup JSON before calling `POST /api/0/settings/classes`.

---

## 2. Target Hardware & Default Models
Tuned first for **4 GB VRAM GPUs** (e.g. NVIDIA GeForce RTX 3050 Laptop):
- **Primary GGUF recommendations** (all fit comfortably in 4 GB VRAM with `-c 2048`):
  - `qwen3.5:2b` (`Q4_K_M`, ~1.9–2.7 GB) — fast native structured output (disable thinking mode).
  - `granite-4.2:3b` / `granite-4.1:3b` (~2.1 GB) — enterprise-tuned for rigid classification & JSON extraction.
  - `phi-4-mini` (~2.5 GB) — strong categorical logic with tight context (`-c 2048`).
- Override anytime via `--model` / `--hf-repo` / `--model-path`.

---

## 3. Flat File Structure (No DDD)
```text
aw-smart-classifier/
├── AGENTS.md
├── PLAN.md
├── README.md
├── go.mod
├── types.go            # Shared structs (AwClass, AwEvent, ItemSummary, Proposal)
├── aw.go               # Concurrent AW HTTP client, backup & POST classes
├── aw_test.go
├── classify.go         # RE2 matcher (AW deepest-match), dedup & aggregation
├── classify_test.go
├── engine.go           # Engine interface, llama-server auto-pull/spawn/stop, Ollama fallback
├── engine_test.go
├── prompt.go           # JSON-schema prompt builder, batching, regex validation & merge
├── prompt_test.go
└── main.go             # CLI flags, signal handling, dry-run report & --apply wiring
```

---

## 4. Parallel Execution Slices

```mermaid
flowchart TD
  S0["Slice 0: go.mod + types.go"] --> S1["Slice 1: aw.go + aw_test.go"]
  S0 --> S2["Slice 2: classify.go + classify_test.go"]
  S0 --> S3["Slice 3: engine.go + engine_test.go"]
  S0 --> S4["Slice 4: prompt.go + prompt_test.go"]
  S1 --> S5["Slice 5: main.go integration + README usage + live dry-run test"]
  S2 --> S5
  S3 --> S5
  S4 --> S5
```

| Slice | Files Owned | Done Criteria |
|---|---|---|
| **0 — Contract** | `go.mod`, `types.go` | Compiles cleanly with shared structs and `Engine` interface. |
| **1 — AW Client** | `aw.go`, `aw_test.go` | Concurrent bucket fetch, `/api/0/settings`, backup JSON write, `POST /api/0/settings/classes`, unit tests via `httptest`. |
| **2 — Classifier** | `classify.go`, `classify_test.go` | Matches AW deepest-regex semantics (`ignore_case`), aggregates unique web/window items, reports uncategorized % & totals. |
| **3 — Engine** | `engine.go`, `engine_test.go` | GGUF cache/downloader, `llama-server` auto-spawn/health/shutdown, Ollama HTTP fallback, unit tests with mock server. |
| **4 — Prompts & Merge** | `prompt.go`, `prompt_test.go` | Structured JSON schema batching, `uncategorized` vs `full` audit prompts, RE2 validation, non-destructive regex merge. |
| **5 — CLI & Verify** | `main.go`, `README.md` | Full CLI (`--mode`, `--engine`, `--model`, `--min-minutes`, `--apply`), `go test ./... && go build`, live `--dry-run` against `localhost:5600`. |

---

## 5. Planned CLI Interface
```bash
# Default: fast uncategorized pass (dry-run, auto-manages llama-server)
aw-smart-classifier

# Full audit for false positives / false negatives
aw-smart-classifier --mode full --min-minutes 10

# Apply proposed rules (writes timestamped backup first)
aw-smart-classifier --mode uncategorized --apply

# Optional Ollama fallback
aw-smart-classifier --engine ollama --model kamekichi128/qwen3-4b-instruct-2507:latest
```
