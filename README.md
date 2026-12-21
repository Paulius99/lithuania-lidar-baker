# Lithuania 0.5 m LiDAR → `TLI1` Baker (8-Way GitHub Actions)

Streams official Lithuanian open data **NŽT 2025 `Lidar_DR_LT`** (~15 pts/m², **CC BY 4.0**) directly from `geoportal.lt` via single-GET HTTP Range ZIP streaming into compact **`TLI1`** tiles (`~185 KB/km²`), committing conflict-free batches straight to Hugging Face Datasets (`JonassSp/tenai-lithuania-lidar`).

## Features
- **8× parallel free Ubuntu VMs** on a public GitHub repo (unlimited free minutes, each VM has its own Azure IP → ~5×–8× faster than 2 Colab tabs!).
- **100% resumable & conflict-free:** skips every tile already uploaded to Hugging Face (including Colab runs), shares confirmed 404 border sheets read-only, and writes each shard's state to its own `tli_v1/_shards_gh/shard_{i}_of_8.json`.
- **Automatic 24/7 restarts:** runs for `310 min`, flushes pending tiles cleanly to Hugging Face, exits, and restarts automatically on the 6-hour cron until complete or `20.0 GB` is reached.

## Setup
1. Add your Hugging Face **Write** token under **Settings → Secrets and variables → Actions → New repository secret**:
   - Name: `HF_TOKEN`
2. Go to **Actions → Bake Lithuania LiDAR (8-way Parallel) → Run workflow**!
