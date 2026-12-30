# Colab Benchmark Guide (Copy-Paste Simple)

Runs **v1–v4** × **all 4 models** × **5 runs each** (80 runs total) on Google Colab, saves every JSON to Google Drive, prints the **median ± IQR** table, and **stops the GPU automatically** so you don't waste Compute Units (CU).

> **No `.env` files on Google Drive.** All keys stay in **Colab Secrets** (encrypted, in-memory only).

## Steps

1. **Open the notebook in Colab:**
   [Open in Colab](https://colab.research.google.com/github/matyiu/aw-smart-classifier/blob/main/notebooks/colab_benchmark.ipynb)

2. **Add your keys (only once):**
   - Click the **🔑 (Secrets)** icon on the left sidebar of Colab.
   - Add `HF_TOKEN` *(optional, avoids Hugging Face rate limits)*.
   - Add `GH_TOKEN` *(only if this repo is private — read-only token)*.
   - Turn **Notebook access** **ON** for each one you added.

3. **Build & download on CPU (0 GPU credits):**
   - Make sure runtime is **CPU** (**Runtime → Change runtime type → CPU**).
   - Run **Cell 1**. *(Approve Google Drive access when asked.)*
   - Run **Cell 2**. Wait until it finishes.

4. **Run the benchmark on T4 GPU:**
   - Go to **Runtime → Change runtime type → T4 GPU → Save**.
   - Run **Cell 1** again.
   - Run **Cell 3**. *(Optional: click **Runtime → Run after** on Cell 3 so Cell 4 starts automatically when it finishes.)*
   - Run **Cell 4**. It verifies the saved JSON count, prints the Markdown table, flushes Drive, and **immediately disconnects the GPU VM**.

5. **If Colab disconnects halfway:**
   - Just reconnect to **T4 GPU**, run **Cell 1**, then **Cell 3** again.
   - Completed runs on Drive are **skipped automatically**.

## Adding `v5` later
In **Cell 1**, set:
```python
os.environ['BENCH_EXTRA_VERSIONS'] = 'v5:<commit-sha>'
```
Then run **Cell 2** (CPU) → **Cell 3–4** (T4).

## Files in this folder
- `build_versions.sh` — builds one Go binary per version commit (`v1`–`v4` + optional `v5`).
- `run_colab_bench.sh` — downloads GGUFs once, runs 5 parallel slots (`-c = 5 × 4096` so accuracy is unchanged), skips done files.
- `summarize_medians.py` — prints the **median ± IQR** Markdown table from saved JSONs.

## Useful env vars (Cell 1)
- `BENCH_SLOTS=5` — parallel slots (`1` = strict single-slot sequential).
- `BENCH_RUNS=5` — replicates per `(version, model)`.
- `BENCH_EXTRA_CONFIGS=1` — also run extra `Qwen3.5-2B` `b12/q8_0` and `b16/q4_0` configs.
