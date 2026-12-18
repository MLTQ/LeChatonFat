<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.png" />
  <img alt="Le Chaton Fat — C++20 / CUDA Engine for Mistral 5 NemoChonk-95B" src="assets/banner-dark.png" width="100%" />
</picture>

<br />

**Zero-Python C++20/CUDA inference engine & mechanistic-interpretability workstation for Mistral 5 (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) — 95.2B total / 6.7B active, 1M elastic context, engineered to run on a single RTX 4090 (24 GB).**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-cf3c4e?style=flat-square)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-9e2a3b?style=flat-square&logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%20%7C%20sm__89%20%7C%20sm__120a-e4b267?style=flat-square&logo=nvidia&logoColor=10080a)](CMakePresets.json)
[![Model](https://img.shields.io/badge/Mistral%205-NemoChonk--Nano--95B-cf3c4e?style=flat-square)](DESIGN.md)
[![Context](https://img.shields.io/badge/Context-1M%20Elastic%20FP8%20KV-e4b267?style=flat-square)](#elastic-1m-context--3-tier-streaming)
[![Desktop](https://img.shields.io/badge/Desktop-Qt6%20Quick%20%2B%20Xenobrane-eb7a8d?style=flat-square&logo=qt&logoColor=10080a)](#native-desktop-workstation--xenobrane-flight)

[Highlights](#highlights) · [Elastic 1M Context](#elastic-1m-context--3-tier-streaming) · [Quick Start](#quick-start) · [Desktop Workstation](#native-desktop-workstation--xenobrane-flight) · [HTTP & Mechinterp APIs](#http--mechinterp-apis) · [Architecture Spec](DESIGN.md)

</div>

---

## Highlights

**LeChatonFat** runs the full **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`)** hybrid architecture in pure C++20 and custom CUDA kernels with **zero Python in the inference path** and **zero offline weight conversion**:

- **Direct Stock Safetensors Streaming:** Loads HuggingFace's 4 consolidated `.safetensors` shards (`63.28 GB`) directly — zero GGUF/pack preprocessing. Every one of the 14,848 routed MXFP4 experts (`3.1875 MiB` each) streams via 4 KiB-aligned `O_DIRECT` / `io_uring` into a strictly exclusive **L1A GPU VRAM → L2 Pinned Host RAM → L3 NVMe** hierarchy with full-duplex PCIe H2D/D2H swaps.
- **Complete Mistral 5 ("NemoChonk") Architecture:**
  - **3-Stream Wide Residual** (`num_residuals=3`, `max_forget=0.1`) with fused dual-read + RMSNorm + write kernels.
  - **32× Gated DeltaProduct (GDP)** linear attention (`24` heads, `qk_dim=128`, `v_dim=64`, `conv=4`, `num_householder=3`, softplus decay, Mamba2 `RMSNorm(o * silu(gate))` gate) — **constant `O(1)` 27.1 MiB state** at any context length.
  - **8× DSA Sparse MQA (NoPE)** (`16` Q heads, `1` KV head, `head_dim=256`, `topk=2048`) with 4-head ReLU Lightning Indexer, 11-bit GPU histogram top-K selection up to 1M tokens, and native 528-byte FP8-E4M3 KV + 132-byte FP8 Indexer K caches (**5.8 KiB/token across all 9 DSA layers**).
  - **28× Shortcut Latent MoE** (`512` MXFP4 experts, `top-10`, `expert_latent_dim=768`, `expert_hidden_dim=4096`, `NORMALIZED_SIGMOID` + score biases + `routed_scale=3.16`, clamped squared-ReLU `relu(16 * tanh(x/16))^2`) + shared expert.
  - **Zero-Stall Shortcut-MoE Prefetch Overlap:** Routes on pre-mixer `x_shortcut` *before* GDP/DSA runs, overlapping PCIe H2D and NVMe expert loads behind attention and shared-expert compute.
  - **Online MXFP8 Compression (`--spine-fp8`, `--gdp-fp8`, `--lm-head-fp8`):** Quantizes spine, GDP, and LM head linears to 1×32 UE8M0 MXFP8 on load, leaving ~13+ GiB free on a 24 GB RTX 4090 for ~4,200 hot L1 MXFP4 expert slots.
  - **Lossless Native 3-Step MTP Speculative Decoding (`--spec-mtp`):** Single-layer Sparse MQA + Shortcut MoE drafter (`mtp_layers.0`) with exact GDP state rollback snapshots and lossless verification.
  - **Native Tekken v15 Tokenizer & Mistral v15 Chat Engine:** 262,144-token BPE + 1,000 special tokens, `[MODEL_SETTINGS]{"reasoning_effort":"low|high|max"}[/MODEL_SETTINGS]`, `[THINK]`/`[/THINK]`, and `[TOOL_CALLS]`/`[ARGS]` streaming parser.
- **OpenAI + Anthropic + Zero-Token Decision Server (`lechaton-serve`):** Drop-in `/v1/chat/completions`, `/v1/messages`, zero-output-token `/v1/decisions` + adaptive `/v1/auto_think` with shared-prefix GDP snapshot reuse, `/v1/live` SSE monitor, and instant `0 B VRAM` `/v1/load` & `/v1/unload`.
- **First-Class Mechanistic Interpretability:** All-token mean-pooling at arbitrary mid-blocks (`/v1/xenobrane/extract`), full `[L, T, H]` BF16 trajectories (`/v1/state/extract_trajectory`), live 4-depth `ITAP`/`ITOK` residual streaming over `AF_UNIX`, and live 3-stream Wide Residual steering (`/v1/steering`).
- **Native Qt6 Quick Desktop Workstation (`lechaton`):** Parisian Velvet Bordeaux & Champagne Gold Omarchy desktop app with Telemetry Scope, Live **Xenobrane Activation Flight** (3D cortical fMRI terrain + 3D Planet globe + live top-10 Neuralese mind reader), Affect Lab, 262K 3D Vocabulary Space Map, and Always-On Live Output Monitor.

---

## Elastic 1M Context & 3-Tier Streaming

NemoChonk-Nano-95B natively supports **`1,048,576` tokens (1M)** with pure NoPE (`nope: "nope"`), 32 `O(1)` GDP layers, and only 8 backbone + 1 MTP FP8 DSA layers (`5.8 KiB/token` total).

`lechaton-serve` defaults to **`--max-ctx 1048576`** with **elastic on-demand KV growth**:
- Initial KV allocation starts at `min(max_ctx, 32768)` (**~186 MiB**), preserving all **~4,200 hot L1 MXFP4 expert slots** on a 24 GB RTX 4090 for everyday chats.
- As prompts or conversations grow past 32K → 64K → 128K → 256K → 512K → 1M, the chunked L1A pool (64-slot / ~204 MiB chunks) seamlessly yields only the exact tail VRAM chunks needed while growing KV buffers layer-by-layer (up to **5.80 GiB** at full 1M, still leaving ~2,400–2,900 hot L1 slots on GPU + full L2 RAM coverage).

---

## Quick Start

### 1. Build Engine (RTX 4090 / RTX 5090 / Optional `sm_75` Secondary GPU)

```bash
# Release + FP64 oracle & cache tests (sm_75 + sm_89)
cmake --preset dev
cmake --build --preset dev
CUDA_DEVICE_ORDER=PCI_BUS_ID ctest --test-dir build --output-on-failure

# Release only (RTX 4090 sm_89):   cmake --preset release && cmake --build --preset release
# Blackwell (RTX 5090 sm_120a):    cmake --preset sm120a  && cmake --build --preset sm120a
```

### 2. Download Weights (~63.4 GB)

```bash
# Resumable parallel downloader (supports --meta-only for params.json + index + tekken.json)
python3 tools/download_model.py --out-dir models/NemoChonk-Nano-95B-A7B-Preview
```

### 3. Inspect Budget & Benchmark Kernels

```bash
# Plan VRAM / RAM / NVMe layout at 1M context
./build/apps/inspect/lechaton-inspect \
  --model-dir models/NemoChonk-Nano-95B-A7B-Preview \
  --spine-fp8 --max-ctx 1048576

# Synthetic kernel microbenchmarks (runs without downloaded weights)
./build/apps/bench/lechaton-bench --synthetic
```

### 4. Run CLI Generation (`lechaton-gen`) or Server (`lechaton-serve`)

```bash
# CLI generation (recommended sampling: temp=1.0, top_p=1.0, min_p=0.005)
./build/apps/gen/lechaton-gen \
  --model-dir models/NemoChonk-Nano-95B-A7B-Preview \
  --spine-fp8 --gdp-fp8 --lm-head-fp8 --spec-mtp \
  --reasoning-effort high \
  --prompt "How many primes are there below 100?"

# OpenAI + Anthropic + Mechinterp HTTP server (1M elastic context default on :8007)
./build/apps/serve/lechaton-serve \
  --model-dir models/NemoChonk-Nano-95B-A7B-Preview \
  --spine-fp8 --gdp-fp8 --lm-head-fp8 --spec-mtp \
  --port 8007
```

---

## Native Desktop Workstation & Xenobrane Flight

The native C++ / Qt6 Quick desktop app (`desktop/`) connects to `lechaton-serve` over HTTP + `/v1/live` SSE + `/tmp/lechaton-taps.sock` (`ITAP`/`ITOK` datagrams):

- **1 · Telemetry & Chat:** Multi-GPU VRAM/utilization monitor, live 4-depth residual oscilloscope (`D0=L9, D1=L19, D2=L29, D3=L39`), 64-bin activation spectrum, 3D residual sphere, and quick streaming chat.
- **2 · Live Xenobrane Activation Flight:** Real-time 3D cortical fMRI terrain & **3D Planet Globe** projection onto the universal multi-family Xenobrane concept atlas, with gold token-flight ribbons, rose `D0→D3` depth orbit spirals, live Top-10 Neuralese Mind Reader, and one-click **Fit Live Plato's Key** calibration (`tools/fit_xenobrane.py`).
- **3 · Affect Lab:** Live 3-stream Wide Residual steering (`S0`/`S1`/`S2` stream masks, configurable block range, RMS-distributed injection) with contrastive direction discovery (`/v1/steering/extract`) and side-by-side `-1 / 0 / +1` live probing.
- **4 · 262K Vocabulary Space Map:** 60 FPS interactive 3D UMAP cloud of all 262,144 Tekken v15 output embeddings (`tools/embed_space.py`) with live token trajectories, 4D depth-branch playback, and 30-NN star inspection.
- **Always-On Live Output Drawer (`O`):** Streams every `/v1/chat/completions`, `/v1/messages`, and probe response in real time with separate `[THINK]` and answer panes.

```bash
# Build & run desktop app + Qt tests
./desktop/bin/build
./desktop/bin/test
./desktop/build/lechaton

# Optional: build & install Arch Linux package (adds launcher entry & icon)
./desktop/bin/install
```

---

## HTTP & Mechinterp APIs

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/v1/chat/completions` | `POST` | OpenAI-compatible streaming & non-streaming chat (with reasoning & tool calls) |
| `/v1/messages` | `POST` | Anthropic Messages API (Claude Code / Anthropic SDK compatible) |
| `/v1/decisions` | `POST` | Zero-output-token calibrated choice / rubric scoring with shared-prefix GDP reuse |
| `/v1/auto_think` | `GET`/`POST` | Live adaptive reasoning-effort controller |
| `/v1/xenobrane/extract` | `POST` | Multi-block residual tap extraction (`pool`: `mean` / `mean_no_bos` / `last`, arbitrary `blocks`, early block-exit) |
| `/v1/state/extract_trajectory` | `POST` | Full per-token `[L, T, H]` BF16 binary trajectory (compatible with Qwunner/Whalord tooling) |
| `/v1/steering` & `/v1/steering/extract` | `GET`/`POST` | Live 3-stream Wide Residual steering vectors & contrastive discovery |
| `/v1/live` & `/v1/live/snapshot` | `GET` | Real-time SSE stream & snapshot of all active generations |
| `/v1/load`, `/v1/unload`, `/health`, `/v1/models` | `GET`/`POST` | Zero-VRAM standby lifecycle & live cache/context telemetry |

### Example: All-Token Mean-Pool Mid-Block Extraction

```bash
curl -s http://127.0.0.1:8007/v1/xenobrane/extract \
  -H 'Content-Type: application/json' \
  -d '{
    "prompts": ["Hawking radiation emerges from quantum fields near an event horizon."],
    "pool": "mean",
    "blocks": [12, 16, 20, 24],
    "readout": "final",
    "add_bos": true
  }'
```

### Example: Full `[L, T, H]` BF16 Trajectory Extraction

```bash
curl -sD - http://127.0.0.1:8007/v1/state/extract_trajectory \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Fourier transforms decompose harmonics into spectra.", "layers": [12, 16, 20, 24, 28, 34]}' \
  -o trajectory.bf16
# Headers include: X-LeChaton-Layers, X-LeChaton-Tokens, X-LeChaton-Hidden, X-LeChaton-DType: bf16
```

---

## Architecture Reference

See [DESIGN.md](DESIGN.md) for the complete verified tensor schema, math equations, MXFP4 binary layout, and 3-tier memory hierarchy.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
