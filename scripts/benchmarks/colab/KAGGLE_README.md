# Kaggle Benchmark Guide (`2× T4` Free)

Reuses the exact same scripts as Colab, but **runs 2 models simultaneously across both T4 GPUs** (**~2× faster** for free, ~30 hrs/week quota).

> **No `.env` files.** Keys stay in **Kaggle Secrets** (encrypted, in-memory only).

## Steps

1. **Create a Kaggle notebook:**
   - Go to https://www.kaggle.com/code → **New Notebook**.
   - Click **File → Import Notebook** → upload `notebooks/kaggle_benchmark.ipynb`.

2. **Turn on GPU & Internet (right sidebar → Settings):**
   - **Accelerator:** **`GPU T4 x2`** *(or `GPU P100` for higher single-GPU bandwidth)*.
   - **Internet:** **On**.

3. **Add Secrets (top menu → Add-ons → Secrets):**
   - `HF_TOKEN` *(optional — avoids Hugging Face rate limits)*.
   - `GH_TOKEN` *(only if this repo is private — read-only)*.
   - `GDRIVE_MODELS_FOLDER_ID` *(optional — only if you want to pull your Drive `aw-bench/models` folder instead of downloading straight from Hugging Face; set the Drive folder sharing to **Anyone with the link: Viewer**, and paste the folder ID from its URL)*.
   - Check the box to attach each secret to this notebook.

4. **Run it:**
   - Click **Save Version → Save & Run All (Commit)** — Kaggle runs everything in the background and **stops the GPU automatically** when finished!
   - Results (`eval-*.json`) are saved in the notebook's **Output** tab under `aw-bench/results/` (ready to download and paste the median ± IQR table from Cell 4 into `BENCHMARKS.md`).

## Note on Google Drive models
Honestly, letting **Cell 2** pull from **Hugging Face** directly is usually **faster and simpler** on Kaggle (datacenter speed: ~15s per model), and avoids making your Drive folder link-shared. Only set `GDRIVE_MODELS_FOLDER_ID` if you specifically want to pull from Drive.
