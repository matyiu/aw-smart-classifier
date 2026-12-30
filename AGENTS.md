# AGENTS.md — aw-smart-classifier

## Architecture (Simple Flat Go CLI — No DDD)
Keep the codebase small, direct, and idiomatic Go. Do **not** introduce domain-driven design, layers, repositories, or unnecessary abstractions:
- `main.go` — CLI flag parsing and orchestration.
- `aw.go` — ActivityWatch HTTP client, concurrent bucket fetching, backup & apply `/api/0/settings/classes`.
- `classify.go` — RE2 regex matching, deduplication, item aggregation, uncategorized/full-audit preparation.
- `engine.go` — `Engine` interface, `llama-server` subprocess lifecycle (auto-download GGUF, start on free port, health check, shutdown), and optional Ollama HTTP backend.
- `prompt.go` — Structured JSON schema prompt builder, batched LLM calls, safe regex validation & merge.
- `*_test.go` — Fast unit tests next to each file (`httptest`, no live GPU required in CI).

## Code Style
- **Near-zero comments:** Remove ~99% of comments. Only comment non-obvious invariants, edge cases, or external API quirks (e.g. AW deepest-match precedence, `llama-server` shutdown/flag quirks).
- **Safe by default:** Never mutate ActivityWatch settings unless `--apply` is explicitly passed. Always write a timestamped backup JSON before calling `POST /api/0/settings/classes`.
- **Validate every regex:** Compile every proposed pattern with Go's `regexp.Compile` (RE2) before displaying or applying.

## Parallel Sub-Agent Coordination
- Prefer a small shared-types contract (`types.go`) followed by **file-disjoint parallel slices** (`aw.go`, `classify.go`, `engine.go`, `prompt.go` + their `*_test.go` files).
- Only the coordinator edits `main.go` and runs `git add`, `git commit`, and `git push` (to avoid `.git/index.lock` races).
- Commit and push after each completed slice once `go test ./... && go build ./...` passes.

## Verification
```bash
go test ./...
go build -o aw-smart-classifier .
./aw-smart-classifier --mode uncategorized --min-minutes 5
```
