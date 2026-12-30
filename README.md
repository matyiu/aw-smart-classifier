# aw-smart-classifier

Fast, standalone Go CLI that scans your ActivityWatch history concurrently and uses a self-managed local LLM (`llama-server` / `llama.cpp`, with optional Ollama fallback) to classify uncategorized apps/domains and audit existing rules for false positives and negatives.

See [PLAN.md](./PLAN.md) for the architecture and parallel implementation roadmap, and [AGENTS.md](./AGENTS.md) for contributor guidelines.

> Status: Planning complete — ready for implementation.
