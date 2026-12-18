# LeChatonFat Architecture & Verified Mistral 5 (NemoChonk) Specification

Every tensor layout, equation, and scale convention below was verified directly against the official `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint headers (60,861 tensors across 4 consolidated safetensors shards, 63.284 GB total) and Mistral's reference `MistralLarge5` implementation.

## 1. NemoChonk-Nano-95B-A7B Geometry (`params.json`)

- **Model family:** Dynamic `params.json` parsing supports both **`NemoChonk-Nano-95B-A7B-Preview`** (`H=3072`, 72 sublayers / 40 blocks) and **`NemoChonk-Flash-422B-A24B-Preview`** (`H=5632`, 112 sublayers / 60 blocks).
- **Backbone (Nano-95B-A7B):**
  - `dim = 3072`, `hidden_dim = 12288`, `vocab_size = 262144` (`tied_embeddings = false`, `unemb_logits_in_fp32 = true`, `norm_eps = 1e-5`, `max_position_embeddings = 1048576`).
  - `hybrid_layer_pattern` (72 sublayers → 40 fused decoder blocks):
    `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`
    - **32 GDP (`M`)** linear-attention mixers + **8 DSA (`*`)** Sparse MQA full-attention mixers (`sublayer = 5, 12, 21, 30, 39, 48, 57, 64`).
    - **4 Dense FFN (`-`)** sublayers (`1, 3, 69, 71`) + **28 Shortcut Latent MoE (`E`)** sublayers (weights stored under their paired mixer sublayer index!).
    - **8 Mixer-only blocks** (`4, 11, 20, 29, 38, 47, 56, 63, 68` — wait: blocks followed immediately by another mixer have no FFN).
- **3-Stream Wide Residual (`residual.wide_residual`):**
  - `num_residuals = 3`, `max_forget = 0.1`.
  - Initialization: `streams[0..2] = repeat(tok_embeddings[token], 3)` (`[T, 3 * H]`).
  - **Write:**
    - `write[s] = 2 * sigmoid(write_logit[s])`
    - `retention[s] = 1 - max_forget * sigmoid(-retention_logit[s])`
    - `streams'[s] = streams[s] * retention[s] + update * write[s]`
  - **Read + RMSNorm:**
    - `mix = sum_{s=0}^{2} sigmoid(read_logit[s]) * streams[s]`
    - `normed = RMSNorm(mix, weight, eps=1e-5)`
  - Final readout: `wide_residual_readout.read_logit` → `norm.weight` → FP32 `output.weight` logits.
- **Gated DeltaProduct (`gdp`, 32 layers):**
  - `n_qk_heads = 24`, `n_v_heads = 24`, `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4`, `num_householder = 3`, `output_gate = "mamba2"`, `decay = softplus` (`lower_bound = null` on Nano, `-20.0` on Flash).
  - Projections from `x_attn`:
    - `q = wq(x_attn)` `[24, 128]` (`3072`), `k = wk(x_attn)` `[24, 3, 128]` (`9216`), `v = wv(x_attn)` `[24, 3, 64]` (`4608`), `gate = wo_gate(x_attn)` `[24, 64]` (`1536`).
    - Depthwise causal `conv1d` (`k=4`, no bias) + `SiLU` over `[q | k | v]` (`16,896` channels).
    - `decay_logits = w_decay(x_attn)` `[24]`, `beta_logits = w_beta(x_attn)` `[24, 3]`.
    - `log_decay = -exp(A_log) * softplus(decay_logits + dt_bias)` (clamped by `lower_bound` if set); `beta = sigmoid(beta_logits)` in FP32.
  - Recurrence per token (`S` is FP32 `[24, 64, 128]`, **24.0 MiB total across all 32 layers**):
    - L2-normalize `q` and each `k[p]` (`p = 0, 1, 2`) with `eps = 1e-6`: `u / sqrt(sum(u^2) + 1e-6)`.
    - Apply token decay ONCE before step 0: `S *= exp(log_decay)`.
    - For each Householder step `p = 0, 1, 2`:
      `v_delta = beta[p] * (v[p] - S @ k[p])`; `S += outer(v_delta, k[p])`.
    - Read output ONCE after step 2: `o = (1 / sqrt(128)) * (S @ q)`.
  - **Mamba2 Output Gate (`norm_before_gate = false`):**
    - `y_h = RMSNorm_64(o_h * silu(gate_h), o_norm_h, eps=1e-5)` per head `h in [0, 24)`.
    - `mixer_out = wo(y)`.
- **DSA Sparse MQA (NoPE, 8 layers: `5, 12, 21, 30, 39, 48, 57, 64`):**
  - `n_heads = 16`, `n_kv_heads = 1`, `head_dim = 256`, `nope = "nope"` (zero RoPE!), `scale = 1 / sqrt(256) = 0.0625`.
  - **Lightning Indexer (`n_heads = 4`, `head_dim = 128`, `topk = 2048`, `norm_eps = 1e-6`):**
    - `q_idx = LayerNorm(x_attn, q_input_norm, eps=1e-6) @ wq_b.T` → `[4, 128]`.
    - `k_idx = LayerNorm(x_attn @ wk.T, k_norm, eps=1e-6)` → `[128]`.
    - `w_idx = (x_attn @ weights_proj.T) * (128^-0.5 * 4^-0.5)` → `[4]`.
    - Score for past position `t <= pos`: `score[t] = sum_{h=0}^{3} w_idx[h] * ReLU(dot(q_idx[h], k_idx[t]))`.
    - Attend over top-2048 positions (all `0..pos` when `pos < 2048`).
  - **Native FP8 KV + Indexer K Cache:**
    - `528 B/tok/layer` (`[K_e4m3 (256) | V_e4m3 (256) | 4 x fp32 per-128 power-of-2 scales]`) + `132 B/tok/layer` FP8 indexer K = **5,280 B/tok across all 8 layers** (`165 MiB` @ 32K, `660 MiB` @ 128K, `5.16 GiB` @ 1M!).
- **Shortcut Latent MoE (`28` backbone layers + `1` MTP layer):**
  - **Clamped Squared ReLU (non-gated, `w1`/`w2` only):**
    `act(x) = relu(16.0 * tanh(x / 16.0))^2`.
  - **Shortcut Pre-Mixer Read (`shortcut_moe_pos1 = true`):**
    - `x_shortcut = RMSNorm(read(streams_before_mixer, shortcut_moe_reader), shortcut_moe_pre_norm)`.
    - Router runs BEFORE the mixer even finishes (`gate` in FP32 `[512, 3072]`):
      - `scores = sigmoid(logits)`; `keys = scores + router_biases` (`router_bias_space = "score"`, or `logits + bias` for `"logit"`).
      - Top-10 experts (lower ID wins ties), `weights = (scores[topk] / sum(scores[topk])) * 3.16`.
    - **Overlap superpower:** Because routing depends ONLY on pre-mixer `x_shortcut`, LeChatonFat computes `topk_ids` BEFORE running GDP/DSA and issues async PCIe H2D / `O_DIRECT` NVMe expert prefetches completely hidden behind the mixer and shared expert!
  - **Latent MXFP4 Experts:**
    - `routed_in = x_shortcut @ routed_expert_down_proj.T` (`3072 → 768`).
    - Each expert `e in [0, 512)`: `w1` (`MXFP4 [4096, 768]`) → `clamped_relu2(16.0)` → `w2` (`MXFP4 [768, 4096]`).
    - Weighted sum in 768-dim latent space → `RMSNorm(routed_expert_norm)` → `routed_expert_up_proj` (`768 → 3072`).
  - **Shared Expert:** Uses POST-mixer `x_ffn` (`3072 → 4096 → clamped_relu2(16.0) → 3072`).
  - `ffn_out = routed_out + shared_out`, written to `ffn_connection.writer`.
- **Native 3-Step MTP (`mtp.n_layers = 1, depth = 3`):**
  - Single-stream residual (`megatron` norms `mtp_norm_e`, `mtp_norm_h`, `mtp_linear [3072, 6144]` → SparseMQA + Shortcut Latent MoE → `mtp_norm` → shared `output.weight`), drafting 3 speculative tokens verified losslessly in 1 target pass.

## 2. Stock Safetensors Direct Streaming (Zero Offline Conversion!)

Inspection of all 14,848 routed experts (28 × 512 backbone + 512 MTP) across `consolidated-00001..00004-of-00004.safetensors` confirms **100% (14,848 / 14,848)** are stored as a single contiguous **3,342,336-byte (`3.1875 MiB`)** payload in exact order:

```text
[0 .. 1,572,864)          w1.weight       uint8[4096, 384]   E2M1 nibbles (low nibble first)
[1,572,864 .. 1,671,168)  w1.weight_scale uint8[4096, 24]    UE8M0 scales (1 per 32 along K=768)
[1,671,168 .. 3,244,032)  w2.weight       uint8[768, 2048]   E2M1 nibbles (low nibble first)
[3,244,032 .. 3,342,336)  w2.weight_scale uint8[768, 128]    UE8M0 scales (1 per 32 along K=4096)
```

Non-routed spine linears (`attention`, `ffn`, `shared_experts`, `mtp_linear`, `indexer.wq_b`) are stored in **BF16** alongside exact pre-calibrated `F32` `qscale_weight` (`[M, K/32]`, block `1×32` UE8M0). LeChatonFat supports:
- **Full BF16 Spine** (`~8.65 GB` VRAM, zero quantization loss), OR
- **Online MXFP8 Spine (`--spine-fp8`)** quantized at load time with Mistral's exact `qscale_weight` (`~5.4 GB` VRAM, ~1.7× faster spine bandwidth, freeing +3.2 GB VRAM for +1,000 more hot L1 MXFP4 experts!).

## 3. 3-Tier Consumer GPU Hierarchy (RTX 4090 24 GB + 54 GiB RAM + NVMe)

```text
L1A  RTX 4090 VRAM (~21 GiB usable, >= 1.5 GiB display safety guard)
     ├── Spine (GDP + DSA + Shared + Dense + Routers + LM Head)    5.4 GB (MXFP8) / 8.7 GB (BF16)
     ├── GDP State (27 MiB O(1)) + FP8 DSA KV Cache (165 MiB@32K)  0.2 – 0.8 GB
     └── Hot MXFP4 Expert Pool (TinyLFU + Zero-Thrash Staging)     11.5 – 15.0 GB (~3,600 – 4,700 experts!)
            ▲ async H2D PCIe 4.0 x16 (overlapped behind GDP/DSA via Shortcut MoE!)
L1B  Optional Secondary GPU (RTX 2070 SUPER 8 GB, sm_75)
     └── Remote MXFP4 Expert Pool (~1,800 experts) and/or 1M-Context FP8 KV Sidecar (5.16 GiB)
L2   Pinned Host RAM (up to ~38 GiB w/ >= 10 GiB OS safety guard)
     ├── tok_embeddings.weight (BF16, 1.61 GB, 0 GB VRAM)
     └── Warm MXFP4 Expert Pool (~10,500 – 11,500 experts, 4 KiB-aligned for O_DIRECT)
            ▲ multi-threaded 4 KiB-aligned O_DIRECT / io_uring (1 read = 3.1875 MiB/expert)
L3   Stock HuggingFace consolidated-*.safetensors on NVMe (cold tail only, 0 B conversion!)
```
