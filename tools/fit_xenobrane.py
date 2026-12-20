#!/usr/bin/env python3
"""
Fit and export a closed-form Plato's Key Xenobrane Activation Flight pack (`XBRN v1`)
for LeChatonFat (Mistral 5 NemoChonk-Nano-95B-A7B-Preview).

Maps NemoChonk's 4 live depth residual taps (Blocks 9, 19, 29, 39; H=3072) into the frozen
6-Family Frontier Xenobrane manifold (1,000 concepts x 64-D) via thin SVD + Orthogonal Procrustes:
    z_hat(h, d) = unit( (unit(h) - mu_x[d]) @ W_pk[d] + mu_t[d] )

Modes:
  1. Live cortical fMRI calibration (`--server-url http://127.0.0.1:8007`):
     Queries lechaton-serve's `POST /v1/xenobrane/extract` across the 1,000 Xenobrane concepts
     (or a stratified subset with `--max-concepts N`) to extract NemoChonk's exact 4-depth
     residual activations and fit exact per-depth Plato's Key operators W_pk[0..3].
  2. Instant zero-GPU bootstrap (`--bootstrap`):
     Fits an initial Plato's Key map directly from NemoChonk's `tok_embeddings.weight` +
     `tekken.json` in ~3 seconds so the 3D Xenobrane Activation Flight renders real semantic
     continent flights immediately even before running full GPU calibration.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import time
import urllib.request
import os
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview"
XENO_ROOT = Path.home() / "Code" / "Xenobrane"
DEFAULT_ATLAS_CANDIDATES = [
    XENO_ROOT / "cache" / "analysis" / "platos_key" / "fhk_xenobrane_10000_atlas.npz",
    XENO_ROOT / "data" / "fhk_xenobrane_10000_atlas.npz",
    XENO_ROOT / "cache" / "analysis" / "platos_key" / "fhk_xenobrane_1000_atlas.npz",
    XENO_ROOT / "data" / "xenobrane_6fam_1000_atlas_72.npz",
    XENO_ROOT / "data" / "xenosystem_1000_atlas_72.npz",
]
DEFAULT_CONCEPTS_CANDIDATES = [
    XENO_ROOT / "data" / "probes" / "full_human_knowledge_10000.json",
    XENO_ROOT / "data" / "probes" / "full_human_knowledge_1000.json",
    XENO_ROOT / "data" / "probes" / "xenosystem_1000_concepts.json",
]


def _pick_default_atlas_and_concepts() -> tuple[Path, Path, Path]:
    if "XENOBRANE_ATLAS_NPZ" in os.environ and "XENOBRANE_CONCEPTS_JSON" in os.environ:
        a = Path(os.environ["XENOBRANE_ATLAS_NPZ"])
        c = Path(os.environ["XENOBRANE_CONCEPTS_JSON"])
        out_name = "nemochonk-nano-95b-fhk-10k-xenobrane.bin" if "10000" in a.name else "nemochonk-nano-95b-fhk-xenobrane.bin"
        return a, c, REPO_ROOT / "results" / "xenobrane" / out_name
    if DEFAULT_ATLAS_CANDIDATES[0].exists() and DEFAULT_CONCEPTS_CANDIDATES[0].exists():
        return DEFAULT_ATLAS_CANDIDATES[0], DEFAULT_CONCEPTS_CANDIDATES[0], REPO_ROOT / "results" / "xenobrane" / "nemochonk-nano-95b-fhk-10k-xenobrane.bin"
    if DEFAULT_ATLAS_CANDIDATES[1].exists() and DEFAULT_CONCEPTS_CANDIDATES[0].exists():
        return DEFAULT_ATLAS_CANDIDATES[1], DEFAULT_CONCEPTS_CANDIDATES[0], REPO_ROOT / "results" / "xenobrane" / "nemochonk-nano-95b-fhk-10k-xenobrane.bin"
    if DEFAULT_ATLAS_CANDIDATES[2].exists() and DEFAULT_CONCEPTS_CANDIDATES[1].exists():
        return DEFAULT_ATLAS_CANDIDATES[2], DEFAULT_CONCEPTS_CANDIDATES[1], REPO_ROOT / "results" / "xenobrane" / "nemochonk-nano-95b-fhk-xenobrane.bin"
    return (
        Path(os.environ.get("XENOBRANE_ATLAS_NPZ", str(DEFAULT_ATLAS_CANDIDATES[3]))),
        Path(os.environ.get("XENOBRANE_CONCEPTS_JSON", str(DEFAULT_CONCEPTS_CANDIDATES[2]))),
        REPO_ROOT / "results" / "xenobrane" / "nemochonk-nano-95b-xenobrane.bin",
    )


DEFAULT_ATLAS_NPZ, DEFAULT_CONCEPTS_JSON, DEFAULT_OUT = _pick_default_atlas_and_concepts()
DEFAULT_ATLAS_FALLBACK = Path(
    os.environ.get("XENOBRANE_ATLAS_FALLBACK", str(DEFAULT_ATLAS_CANDIDATES[-1]))
)


def unit_rows(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def centered_unit(H: np.ndarray) -> np.ndarray:
    X = unit_rows(H)
    X = X - X.mean(axis=0, keepdims=True)
    return unit_rows(X)


def vecs_to_lonlat(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon = np.arctan2(U[:, 1], U[:, 0]) / math.pi
    lat = np.arcsin(np.clip(U[:, 2], -1.0, 1.0)) / (0.46 * math.pi)
    return lon.astype(np.float32), np.clip(lat, -1.0, 1.0).astype(np.float32)


def fit_platos_key_linear(H_src: np.ndarray, Z_tgt: np.ndarray, k_dim: int = 64):
    """Exact closed-form Plato's Key linear operator R^D -> R^k_dim via primal/dual thin SVD + Procrustes."""
    X = unit_rows(H_src)
    mu_x = X.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    n_samples, feat_dim = Xc.shape
    eff_k = min(k_dim, n_samples - 1, feat_dim)

    if n_samples > feat_dim:
        # Primal covariance path (fast when N = 10,000 > H = 3,072)
        evals, evecs = np.linalg.eigh(Xc.T @ Xc)
        V_k = evecs[:, -eff_k:][:, ::-1]  # [D, eff_k]
    else:
        # Dual Gram path (fast when N <= H)
        evals, evecs = np.linalg.eigh(Xc @ Xc.T)
        top_e = np.maximum(evals[-eff_k:][::-1], 1e-10)
        top_u = evecs[:, -eff_k:][:, ::-1]
        S = np.sqrt(top_e)
        V_k = (Xc.T @ top_u) / S[None, :]  # [D, eff_k]

    Z_src = Xc @ V_k
    Zt = Z_tgt[:, :eff_k].astype(np.float64)
    mu_t = Zt.mean(axis=0, keepdims=True)
    Zt_c = Zt - mu_t
    R, _ = orthogonal_procrustes(Z_src, Zt_c)
    W_eff = V_k @ R  # [D, eff_k]

    W_pk = np.zeros((feat_dim, k_dim), dtype=np.float64)
    mu_t_full = np.zeros((k_dim,), dtype=np.float64)
    W_pk[:, :eff_k] = W_eff
    mu_t_full[:eff_k] = mu_t[0]
    return mu_x[0], W_pk, mu_t_full


def query_server_tap_blocks(server_url: str) -> tuple[list[int] | None, int]:
    """Query /v1/health to match the live server's exact ITAP tap_blocks (e.g. 8-layer full-model stack)."""
    try:
        url = server_url.rstrip("/") + "/v1/health"
        with urllib.request.urlopen(url, timeout=10) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        n_layers = int(obj.get("model_layers", 40))
        tb = obj.get("tap_blocks")
        if isinstance(tb, list) and len(tb) >= 1:
            return [int(x) for x in tb], n_layers
        return None, n_layers
    except Exception:
        return None, 40


def extract_live_from_server(
    server_url: str,
    prompts: list[str],
    batch_size: int = 20,
    log=print,
    pool: str = "mean",
    blocks: list[int] | None = None,
    readout: str = "final",
) -> tuple[np.ndarray, list[int]]:
    url = server_url.rstrip("/") + "/v1/xenobrane/extract"
    n = len(prompts)
    chunks: list[np.ndarray] = []
    tap_blocks = list(blocks) if blocks else [4, 9, 14, 19, 24, 29, 34, 39]
    for a in range(0, n, batch_size):
        b = min(n, a + batch_size)
        body = {"prompts": prompts[a:b], "pool": pool, "readout": readout}
        if blocks:
            body["blocks"] = blocks
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=600) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        raw = base64.b64decode(obj["taps_f16_b64"])
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        arr = arr.reshape(obj["count"], obj["num_taps"], obj["hidden_dim"])
        chunks.append(arr)
        if "tap_blocks" in obj:
            tap_blocks = [int(x) for x in obj["tap_blocks"]]
        log(f"  extracted {b}/{n} concepts from {server_url} (pool={pool}, blocks={tap_blocks})...")
    return np.concatenate(chunks, axis=0), tap_blocks  # [N, num_taps, H]


def extract_bootstrap_from_embeddings(model_dir: Path, prompts: list[str], log=print) -> tuple[np.ndarray, list[int]]:
    import torch
    from safetensors import safe_open

    idx_path = model_dir / "consolidated.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    shard_name = idx["weight_map"]["tok_embeddings.weight"]
    shard_path = model_dir / shard_name
    log(f"loading tok_embeddings.weight from {shard_name} for zero-GPU Xenobrane bootstrap...")
    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor("tok_embeddings.weight").float()  # [V, H]
    V, H = emb.shape

    tok_data = json.loads((model_dir / "tekken.json").read_text(encoding="utf-8"))
    n_spec = int(tok_data["config"].get("default_num_special_tokens", 1000))
    # Build fast lowercase word->token_id lookup for instant bootstrap bag-of-tokens embedding
    word_to_id: dict[str, int] = {}
    for entry in tok_data["vocab"]:
        tid = n_spec + int(entry["rank"])
        if tid >= V:
            continue
        raw = base64.b64decode(entry["token_bytes"]).decode("utf-8", errors="ignore")
        key = raw.strip().lower()
        if len(key) >= 2 and key not in word_to_id:
            word_to_id[key] = tid

    import re
    emb_unit = emb / torch.clamp(torch.linalg.norm(emb, dim=1, keepdim=True), min=1e-8)
    H_boot = np.zeros((len(prompts), H), dtype=np.float32)
    for i, text in enumerate(prompts):
        words = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
        ids = [word_to_id[w] for w in words if w in word_to_id]
        if not ids:
            # Subword fallback: try prefixes of length 4..6
            for w in words:
                for L in (6, 5, 4, 3):
                    if w[:L] in word_to_id:
                        ids.append(word_to_id[w[:L]])
                        break
        if ids:
            vec = emb_unit[torch.tensor(ids, dtype=torch.long)].mean(dim=0)
            H_boot[i] = vec.numpy()
        else:
            H_boot[i] = emb_unit[n_spec + (i % 1024)].numpy()

    # Replicate across all 4 tap slots for bootstrap mode
    H4 = np.stack([H_boot, H_boot, H_boot, H_boot], axis=1)  # [N, 4, H]
    return H4, [9, 19, 29, 39]


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Plato's Key Xenobrane pack (XBRN v1) for LeChatonFat")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--atlas-npz", default=str(DEFAULT_ATLAS_NPZ))
    ap.add_argument("--concepts-json", default=str(DEFAULT_CONCEPTS_JSON))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--server-url", default="", help="Live lechaton-serve URL for exact 4-depth cortical calibration")
    ap.add_argument("--bootstrap", action="store_true", help="Zero-GPU tok_embeddings bootstrap calibration (~3s)")
    ap.add_argument("--max-concepts", type=int, default=1000, help="Stratified concepts to extract in live mode (100..1000)")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--k-dim", type=int, default=64)
    ap.add_argument("--pool", default="mean", choices=["mean", "last", "mean_no_bos"],
                    help="Token pooling mode for /v1/xenobrane/extract (default: mean)")
    ap.add_argument("--blocks", default="",
                    help="Optional comma-separated block indices (e.g. 12,16,20,24; default: 9,19,29,39)")
    ap.add_argument("--readout", default="final", choices=["final", "next", "mean_streams"],
                    help="3-stream wide-residual readout mode (default: final)")
    args = ap.parse_args()

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)

    atlas_path = Path(args.atlas_npz)
    if not atlas_path.exists():
        atlas_path = DEFAULT_ATLAS_FALLBACK
    if not atlas_path.exists():
        raise FileNotFoundError(f"Xenobrane atlas NPZ not found at {args.atlas_npz} or {DEFAULT_ATLAS_FALLBACK}")

    atlas = np.load(str(atlas_path), allow_pickle=True)
    meta_c = json.loads(Path(args.concepts_json).read_text(encoding="utf-8"))
    concepts = meta_c["concepts"]
    C = len(concepts)
    K_DIM = int(args.k_dim)

    n_fam = int(atlas["n_families"]) if "n_families" in atlas else 3
    fam_str = (
        " · ".join(str(x) for x in atlas["family_names"].tolist())
        if "family_names" in atlas
        else "LFM3 · RoBERTa · BGE"
    )
    Z_xeno = (atlas["Z_xenobrane"] if "Z_xenobrane" in atlas else atlas["Z_xeno"]).astype(np.float64)
    U_xeno64 = centered_unit(Z_xeno[:, :K_DIM]).astype(np.float32)

    # Global whitened 360° continent coordinates (exact match to Xenobrane Activation Flight Studio!)
    mu_g = Z_xeno[:, :3].mean(axis=0, keepdims=True)
    sd_g = np.maximum(Z_xeno[:, :3].std(axis=0, keepdims=True), 1e-6)
    U_glob = unit_rows((Z_xeno[:, :3] - mu_g) / sd_g)
    lon_g, lat_g = vecs_to_lonlat(U_glob)

    # Chunked exact frozen Xenobrane continent canopy density (scales effortlessly to C = 10,000+)
    top_k = min(25, max(1, C - 1))
    top_sim = np.empty((C,), dtype=np.float64)
    for a in range(0, C, 1000):
        b = min(C, a + 1000)
        S_blk = U_xeno64[a:b] @ U_xeno64.T
        for r in range(b - a):
            S_blk[r, a + r] = -2.0
        top_sim[a:b] = np.partition(S_blk, -top_k, axis=1)[:, -top_k:].mean(axis=1)
    canopy_h = ((top_sim - top_sim.min()) / (top_sim.max() - top_sim.min() + 1e-8)).astype(np.float32)

    # 20-Domain continent centroids & palette metadata
    dom_palette = [
        "#38bdf8", "#a78bfa", "#fb7185", "#fbbf24", "#34d399",
        "#22d3ee", "#f472b6", "#fb923c", "#60a5fa", "#c084fc",
        "#f87171", "#facc15", "#4ade80", "#2dd4bf", "#818cf8",
        "#e879f9", "#fda4af", "#fde047", "#67e8f9", "#86efac",
    ]
    dom_order, dom_colors, dom_seen = [], [], {}
    for c in concepts:
        dname = c["domain"]
        if dname not in dom_seen:
            di = len(dom_order)
            dom_seen[dname] = di
            dom_order.append(dname)
            dom_colors.append(c.get("color", dom_palette[di % len(dom_palette)]))
    dom_idx_arr = np.array([dom_seen[c["domain"]] for c in concepts], dtype=np.int32)
    dom_centers = []
    for di, dname in enumerate(dom_order):
        idx = np.where(dom_idx_arr == di)[0]
        u_mean = unit_rows(U_glob[idx].mean(axis=0, keepdims=True))
        lo_c, la_c = vecs_to_lonlat(u_mean)
        dom_centers.append({
            "n": dname[:32],
            "c": dom_colors[di],
            "lon": round(float(lo_c[0]), 4),
            "lat": round(float(la_c[0]), 4),
        })

    all_prompts = [c["prompt"] for c in concepts]
    is_live_fit = False
    n_model_layers = 40
    if args.server_url and not args.bootstrap:
        n_fit = max(64, min(C, int(args.max_concepts)))
        if n_fit < C:
            sel_idx = np.linspace(0, C - 1, n_fit, dtype=int)
        else:
            sel_idx = np.arange(C, dtype=int)
        sel_prompts = [all_prompts[i] for i in sel_idx]
        if args.blocks:
            if args.blocks.strip().lower() == "all":
                sel_blocks = list(range(40))
            else:
                sel_blocks = [int(x.strip()) for x in args.blocks.split(",") if x.strip()]
        else:
            sel_blocks, n_model_layers = query_server_tap_blocks(args.server_url)
        log(f"Running LIVE NemoChonk-95B Plato's Key calibration ({len(sel_prompts)} concepts, pool={args.pool}, blocks={sel_blocks}) via {args.server_url}...")
        H_taps, tap_blocks = extract_live_from_server(
            args.server_url, sel_prompts, args.batch_size, log,
            pool=args.pool, blocks=sel_blocks, readout=args.readout,
        )
        Z_fit = Z_xeno[sel_idx]
        U_fit = U_xeno64[sel_idx].astype(np.float64)
        is_live_fit = True
        mode_str = f"Live NemoChonk-95B Plato's Key ({len(sel_prompts)} probes, {args.pool})"
    else:
        H_taps, tap_blocks = extract_bootstrap_from_embeddings(Path(args.model_dir), all_prompts, log)
        Z_fit = Z_xeno
        U_fit = U_xeno64.astype(np.float64)
        is_live_fit = False
        mode_str = "Readout Bootstrap (click FIT LIVE for 4-depth cortical calibration)"

    _, num_taps, hidden_dim = H_taps.shape
    mu_x_all = np.zeros((num_taps, hidden_dim), dtype=np.float32)
    w_pk_all = np.zeros((num_taps, hidden_dim, K_DIM), dtype=np.float32)
    mu_t_all = np.zeros((num_taps, K_DIM), dtype=np.float32)
    probe_cos = np.zeros((num_taps,), dtype=np.float32)

    for d in range(num_taps):
        mu_x, W_pk, mu_t = fit_platos_key_linear(H_taps[:, d, :], Z_fit, k_dim=K_DIM)
        Z_hat = centered_unit(((unit_rows(H_taps[:, d, :]) - mu_x) @ W_pk) + mu_t)
        cos_val = float(np.mean(np.sum(Z_hat * U_fit, axis=1)))
        mu_x_all[d] = mu_x.astype(np.float32)
        w_pk_all[d] = W_pk.astype(np.float32)
        mu_t_all[d] = mu_t.astype(np.float32)
        probe_cos[d] = cos_val
        log(f"  Depth D{d} (Block {tap_blocks[d]:2d}): probe alignment cos = {cos_val:+.4f}")

    tap_labels = [f"B{tap_blocks[d]}/{n_model_layers}" for d in range(num_taps)]
    c_meta = [
        {
            "n": c["name"].split(":")[0][:32],
            "fn": c["name"][:74],
            "d": c["domain"][:24],
            "x": 1 if c.get("source_kind") == "xeno" else 0,
        }
        for c in concepts
    ]
    meta_bytes = json.dumps(
        {
            "fam_tag": f"{n_fam}-Family Frontier Xenobrane ({fam_str})",
            "mode": mode_str,
            "tap_labels": tap_labels,
            "domains": dom_centers,
            "concepts": c_meta,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.bin")
    flags = 1 if is_live_fit else 0
    hdr = struct.pack(
        "<4sIIIIIII",
        b"XBRN",
        1,
        C,
        K_DIM,
        num_taps,
        hidden_dim,
        flags,
        len(meta_bytes),
    )
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(np.array(tap_blocks, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(probe_cos, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(lon_g, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(lat_g, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(canopy_h, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(U_xeno64, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(mu_x_all, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(w_pk_all, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(mu_t_all, dtype=np.float32).tobytes())
        f.write(meta_bytes)
    tmp.replace(out_path)
    log(f"DONE -> {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB) | {mode_str}")


if __name__ == "__main__":
    main()
