#!/usr/bin/env python3
"""
Build the Embedded Vocabulary Space (SSPC v1) + Live 4-Depth Tap-Lens (QTPL v1)
for LeChatonFat (Mistral 5 NemoChonk-Nano-95B-A7B-Preview, 262,144-token Tekken v15).

Reads NemoChonk's BF16 `output.weight` [262144, 3072] + `norm.weight` [3072] + `tekken.json`
and exports:
  1. Compact QTPL v1 live tap-lens (`<stem>-taplens.bin`) for live 4-depth ITAP decoding.
  2. Full 262,144-token PCA-128 -> Cosine 30-NN -> UMAP A3/A3L/A2 -> 64 Semantic Regions
     exported as SSPC v1 (`<stem>-space.bin`) for the native Qt6 3D SpaceViewerItem!
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import struct
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview"
DEFAULT_OUT = REPO_ROOT / "results" / "space"
NN_K = 30

SCRIPTS = [
    ("CJK", "cjk"),
    ("HIRAGANA", "japanese"),
    ("KATAKANA", "japanese"),
    ("HANGUL", "korean"),
    ("CYRILLIC", "cyrillic"),
    ("ARABIC", "arabic"),
    ("HEBREW", "hebrew"),
    ("DEVANAGARI", "indic"),
    ("GREEK", "greek"),
    ("THAI", "thai"),
]
CODE_CHARS = set("{}[]()<>;:=+-*/\\|&^%$#@!~`_")


def slugify_model(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    return s or "nemochonk-nano-95b"


def load_nemochonk_readout(model_dir: Path) -> tuple[torch.Tensor, torch.Tensor, int, str]:
    idx_path = model_dir / "consolidated.safetensors.index.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"Missing {idx_path}")
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    out_shard = model_dir / wm["output.weight"]
    norm_shard = model_dir / wm["norm.weight"]

    with safe_open(str(out_shard), framework="pt", device="cpu") as sf:
        W_out = sf.get_tensor("output.weight").float()
    with safe_open(str(norm_shard), framework="pt", device="cpu") as sf:
        norm_w = sf.get_tensor("norm.weight").float()

    return W_out, norm_w, 40, "output.weight"


def load_tekken_vocab_strings(model_dir: Path, max_rows: int) -> tuple[list[str], set[int], int]:
    tekken_path = model_dir / "tekken.json"
    if not tekken_path.exists():
        raise FileNotFoundError(f"tekken.json not found in {model_dir}")
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    n_spec = int(data["config"].get("default_num_special_tokens", 1000))
    n_tok = min(max_rows, int(data["config"].get("default_vocab_size", max_rows)))

    strings = [""] * n_tok
    special: set[int] = set()
    for st in data.get("special_tokens", []):
        r = int(st["rank"])
        if 0 <= r < n_tok:
            strings[r] = str(st["token_str"])
            special.add(r)
    for r in range(min(n_spec, n_tok)):
        special.add(r)
        if not strings[r]:
            strings[r] = f"<SPECIAL_{r}>"

    for entry in data.get("vocab", []):
        tid = n_spec + int(entry["rank"])
        if 0 <= tid < n_tok:
            strings[tid] = base64.b64decode(entry["token_bytes"]).decode("utf-8", errors="replace")

    return strings, special, n_tok


def classify_token(i: int, s: str, n_tok: int, special: set[int]) -> str:
    if i >= n_tok:
        return "padding"
    if i in special or (s.startswith("[") and s.endswith("]") and s.isupper()):
        return "special"
    if "\ufffd" in s:
        return "byte fragment"
    core = s.strip()
    if not core:
        return "whitespace"
    for c in core:
        if c.isalpha() and ord(c) > 127:
            name = unicodedata.name(c, "")
            for key, cat in SCRIPTS:
                if key in name:
                    return cat
            if "LATIN" in name:
                return "latin (accented)"
            return "other script"
    if core.isdigit():
        return "digits"
    if not any(c.isalnum() for c in core):
        return "punctuation/symbol"
    if any(c in CODE_CHARS for c in core) or ("." in core and len(core) > 1 and not core.endswith(".")):
        return "code/markup"
    return "english/latin"


def compute_layout_fidelity(coords: np.ndarray, true_nn15: np.ndarray, k_screen: int = 150) -> np.ndarray:
    from scipy.spatial import cKDTree

    tree = cKDTree(coords)
    n = coords.shape[0]
    fid = np.zeros(n, dtype=np.uint8)
    batch = 16384
    for a in range(0, n, batch):
        b = min(n, a + batch)
        _, idx = tree.query(coords[a:b], k=k_screen + 1, workers=-1)
        t_sub = true_nn15[a:b]
        for r in range(b - a):
            s = set(idx[r].tolist())
            fid[a + r] = sum(1 for nb in t_sub[r].tolist() if nb in s)
    return fid


def build_regions(Z_unit: np.ndarray, strings: list[str], cats: list[str], n_regions: int = 64) -> tuple[np.ndarray, list[dict]]:
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=n_regions, batch_size=8192, n_init=3, random_state=42, max_iter=80)
    labels = km.fit_predict(Z_unit).astype(np.uint16)
    centers = km.cluster_centers_.astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)

    regions: list[dict] = []
    for cid in range(n_regions):
        members = np.nonzero(labels == cid)[0]
        if len(members) == 0:
            regions.append({"id": cid, "size": 0, "coherence": 0.0, "label": ""})
            continue
        sims = Z_unit[members] @ centers[cid]
        coh = float(np.mean(sims))
        order = np.argsort(-sims)[:80]
        reps: list[str] = []
        seen: set[str] = set()
        for oi in order:
            tid = int(members[oi])
            tok = strings[tid].strip()
            if not tok or len(tok) > 18 or "\ufffd" in tok or tok.lower() in seen:
                continue
            if cats[tid] in ("whitespace", "byte fragment", "special", "padding"):
                continue
            seen.add(tok.lower())
            reps.append(tok)
            if len(reps) >= 3:
                break
        if not reps:
            sub_cats = [cats[int(m)] for m in members[:500]]
            dom = max(set(sub_cats), key=sub_cats.count)
            label = dom
        else:
            label = " · ".join(reps)
        regions.append({"id": cid, "size": int(len(members)), "coherence": round(coh, 3), "label": label})
    return labels, regions


def normalize_coords(Y: np.ndarray) -> np.ndarray:
    Y = Y.astype(np.float32)
    Y -= Y.mean(axis=0, keepdims=True)
    m = float(np.max(np.abs(Y)))
    if m > 1e-8:
        Y /= m
    return np.ascontiguousarray(Y, dtype=np.float32)


def tensor_to_bf16_u16(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.to(dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy())


def write_sspc_binary(
    path: Path,
    *,
    model_name: str,
    readout_key: str,
    coords_a3: np.ndarray,
    coords_a3l: np.ndarray,
    coords_a2: np.ndarray,
    cat_ids: np.ndarray,
    norms: np.ndarray,
    iso: np.ndarray,
    fid_a3: np.ndarray,
    fid_a3l: np.ndarray,
    fid_a2: np.ndarray,
    nn_ids: np.ndarray,
    nn_sim_u16: np.ndarray,
    region_of: np.ndarray,
    regions: list[dict],
    cat_names: list[str],
    strings: list[str],
) -> None:
    n = int(coords_a3.shape[0])
    k_nn = int(nn_ids.shape[1])
    tok_chunks: list[bytes] = []
    tok_offs = np.zeros(n + 1, dtype=np.uint32)
    off = 0
    for i, s in enumerate(strings):
        b = s.encode("utf-8", errors="replace")
        tok_chunks.append(b)
        off += len(b)
        tok_offs[i + 1] = off
    tok_blob = b"".join(tok_chunks)

    meta_bytes = json.dumps(
        {
            "model": model_name,
            "space": f"unit({readout_key}) -> PCA128 -> UMAP (cosine)",
            "categories": cat_names,
            "regions": regions,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    hdr = struct.pack("<4sIIIIIII", b"SSPC", 1, n, k_nn, len(cat_names), len(regions), len(tok_blob), len(meta_bytes))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.bin")
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(coords_a3, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(coords_a3l, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(coords_a2, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(cat_ids, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(norms, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(iso, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(fid_a3, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(fid_a3l, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(fid_a2, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(nn_ids, dtype=np.uint32).tobytes())
        f.write(np.ascontiguousarray(nn_sim_u16, dtype=np.uint16).tobytes())
        f.write(np.ascontiguousarray(region_of, dtype=np.uint16).tobytes())
        f.write(np.ascontiguousarray(tok_offs, dtype=np.uint32).tobytes())
        f.write(tok_blob)
        f.write(meta_bytes)
    tmp.replace(path)


def write_taplens_binary(
    path: Path,
    *,
    raw_readout: torch.Tensor,
    norm_weight: torch.Tensor,
    strings: list[str],
    special: set[int],
    num_layers: int,
    v_scan: int = 4096,
) -> dict:
    n_rows, hidden = raw_readout.shape
    v_scan = min(v_scan, n_rows)

    # First 64 control tokens + top 4,032 frequent Tekken BPE merge tokens (1000..5031)!
    top_ids_list = list(range(min(64, n_rows))) + list(range(1000, min(n_rows, 1000 + v_scan - 64)))
    top_ids = np.array(top_ids_list[:v_scan], dtype=np.uint32)

    W_top_f = raw_readout[torch.from_numpy(top_ids.astype(np.int64))].float() * norm_weight[None, :]
    W_top_bf16 = tensor_to_bf16_u16(W_top_f)

    W_unit = W_top_f / torch.clamp(torch.linalg.norm(W_top_f, dim=1, keepdim=True), min=1e-8)
    _, _, V3 = torch.pca_lowrank(W_unit, q=3, center=True, niter=4)
    Q3 = V3[:, :3].T.contiguous().numpy().astype(np.float32)
    Q3_q, _ = np.linalg.qr(Q3.T)
    Q3 = np.ascontiguousarray(Q3_q[:, :3].T, dtype=np.float32)
    proj = W_unit[: min(512, len(top_ids))].numpy() @ Q3.T
    mean_r = float(np.mean(np.linalg.norm(proj, axis=1)))
    cloud_scale = float(0.60 / max(mean_r, 1e-4))

    tap_layers = np.array([max(0, min(num_layers - 1, ((d + 1) * num_layers) // 4 - 1)) for d in range(4)], dtype=np.int32)

    tok_chunks: list[bytes] = []
    tok_offs = np.zeros(len(top_ids) + 1, dtype=np.uint32)
    off = 0
    for tid in top_ids.tolist():
        b = strings[tid].encode("utf-8", errors="replace")
        tok_chunks.append(b)
        off += len(b)
        tok_offs[len(tok_chunks)] = off
    tok_blob = b"".join(tok_chunks)

    hdr = struct.pack("<4sIIIIIII", b"QTPL", 1, int(hidden), int(len(top_ids)), 4, 0, len(tok_blob), 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.bin")
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(tap_layers.tobytes())
        f.write(struct.pack("<ff", 1.0, float(cloud_scale)))
        f.write(Q3.tobytes())
        f.write(top_ids.tobytes())
        f.write(W_top_bf16.tobytes())
        f.write(tok_offs.tobytes())
        f.write(tok_blob)
    tmp.replace(path)

    return {
        "taplens_path": str(path),
        "taplens_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "v_scan": int(len(top_ids)),
        "tap_layers": tap_layers.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build LeChatonFat NemoChonk-95B Embedded Vocabulary Space (SSPC v1 + QTPL v1)")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--name", default="")
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--neighbors", type=int, default=NN_K)
    ap.add_argument("--v-scan", type=int, default=4096)
    ap.add_argument("--no-tap-lens", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)
    torch.set_num_threads(max(1, args.jobs))

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name.strip() or slugify_model(model_dir.name)

    raw_W, norm_w, num_layers, readout_key = load_nemochonk_readout(model_dir)
    strings, special, n_tok = load_tekken_vocab_strings(model_dir, int(raw_W.shape[0]))
    raw_W = raw_W[:n_tok]
    n_rows, width = raw_W.shape
    log(f"loaded {readout_key} {tuple(raw_W.shape)} from {model_dir.name} | vocab={n_tok}")

    taplens_info: dict = {}
    if not args.no_tap_lens:
        tl_path = out_dir / f"{stem}-taplens.bin"
        taplens_info = write_taplens_binary(
            tl_path,
            raw_readout=raw_W,
            norm_weight=norm_w,
            strings=strings,
            special=special,
            num_layers=num_layers,
            v_scan=args.v_scan,
        )
        log(f"wrote live tap-lens -> {tl_path.name} ({taplens_info['taplens_mb']:.1f} MB | layers={taplens_info['tap_layers']})")

    U = raw_W
    norms_t = torch.linalg.norm(U, dim=1)
    norms = norms_t.numpy().astype(np.float32)
    U /= torch.clamp(norms_t[:, None], min=1e-8)
    log(f"normalized readout matrix {tuple(U.shape)} | norm median={float(np.median(norms)):.3f}")

    cats = [classify_token(i, strings[i], n_tok, special) for i in range(n_rows)]
    cat_names = sorted(set(cats))
    cat_to_idx = {c: idx for idx, c in enumerate(cat_names)}
    cat_ids = np.array([cat_to_idx[c] for c in cats], dtype=np.uint8)
    counts = {c: int(np.sum(cat_ids == idx)) for c, idx in cat_to_idx.items()}
    log("categories: " + json.dumps(counts))

    mean = U.mean(dim=0, keepdim=True)
    _, S, V = torch.pca_lowrank(U, q=args.pca, center=True, niter=4)
    Z = ((U - mean) @ V[:, : args.pca]).numpy().astype(np.float32)
    del U, raw_W, mean, V
    Z_unit = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    ev = (S ** 2) / (S ** 2).sum()
    log(f"PCA {Z.shape} done | top-5 var share={np.round(ev[:5].numpy(), 3).tolist()}")

    import umap
    from umap.umap_ import nearest_neighbors

    k_nn = int(args.neighbors)
    knn = nearest_neighbors(
        Z, n_neighbors=k_nn + 1, metric="cosine", metric_kwds=None,
        angular=False, random_state=42, n_jobs=args.jobs, low_memory=True,
    )
    knn_indices, knn_dists = knn[0], knn[1]
    log(f"cosine kNN({k_nn + 1}) graph done")

    nn_ids = np.zeros((n_rows, k_nn), dtype=np.uint32)
    nn_sim = np.zeros((n_rows, k_nn), dtype=np.float32)
    for i in range(n_rows):
        row_i, row_d = knn_indices[i], knn_dists[i]
        pos = 0
        for idx, dist in zip(row_i, row_d):
            if int(idx) == i:
                continue
            nn_ids[i, pos] = int(idx)
            nn_sim[i, pos] = max(0.0, min(1.0, 1.0 - float(dist)))
            pos += 1
            if pos >= k_nn:
                break
    iso = np.clip(1.0 - nn_sim[:, 0], 0.0, 1.0).astype(np.float32)
    nn_sim_u16 = np.clip(np.round(nn_sim * 65535.0), 0, 65535).astype(np.uint16)
    log(f"extracted top-{k_nn} NN & isolation (median iso={float(np.median(iso)):.3f})")

    knn30 = (knn_indices[:, : min(30, knn_indices.shape[1])], knn_dists[:, : min(30, knn_dists.shape[1])], knn[2])
    knn15 = (knn_indices[:, : min(15, knn_indices.shape[1])], knn_dists[:, : min(15, knn_dists.shape[1])], knn[2])

    coords_a3 = normalize_coords(
        umap.UMAP(
            n_components=3, n_neighbors=30, min_dist=0.08, metric="cosine",
            precomputed_knn=knn30, random_state=42, n_jobs=args.jobs, low_memory=True, verbose=False,
        ).fit_transform(Z)
    )
    log("UMAP A3 (Global 3D, k=30, md=0.08) done")

    coords_a3l = normalize_coords(
        umap.UMAP(
            n_components=3, n_neighbors=15, min_dist=0.0, metric="cosine",
            precomputed_knn=knn15, random_state=42, n_jobs=args.jobs, low_memory=True, verbose=False,
        ).fit_transform(Z)
    )
    log("UMAP A3L (Local-Faithful 3D, k=15, md=0.0) done")

    coords_a2 = normalize_coords(
        umap.UMAP(
            n_components=2, n_neighbors=30, min_dist=0.08, metric="cosine",
            precomputed_knn=knn30, random_state=42, n_jobs=args.jobs, low_memory=True, verbose=False,
        ).fit_transform(Z)
    )
    log("UMAP A2 (Flat 2D, k=30, md=0.08) done")

    true15 = nn_ids[:, : min(15, k_nn)]
    fid_a3 = compute_layout_fidelity(coords_a3, true15)
    fid_a3l = compute_layout_fidelity(coords_a3l, true15)
    fid_a2 = compute_layout_fidelity(coords_a2, true15)
    log(
        f"layout fidelity (loose 15/150): A3={fid_a3.mean() / 15 * 100:.1f}% | "
        f"A3L={fid_a3l.mean() / 15 * 100:.1f}% | A2={fid_a2.mean() / 15 * 100:.1f}%"
    )

    region_of, regions = build_regions(Z_unit, strings, cats, n_regions=64)
    log(f"built {len(regions)} semantic cluster regions")

    bin_path = out_dir / f"{stem}-space.bin"
    write_sspc_binary(
        bin_path,
        model_name=model_dir.name,
        readout_key=readout_key,
        coords_a3=coords_a3,
        coords_a3l=coords_a3l,
        coords_a2=coords_a2,
        cat_ids=cat_ids,
        norms=norms,
        iso=iso,
        fid_a3=fid_a3,
        fid_a3l=fid_a3l,
        fid_a2=fid_a2,
        nn_ids=nn_ids,
        nn_sim_u16=nn_sim_u16,
        region_of=region_of,
        regions=regions,
        cat_names=cat_names,
        strings=strings,
    )
    summary = {
        "model": model_dir.name,
        "readout_key": readout_key,
        "n_tokens": n_rows,
        "hidden_size": int(width),
        "pca_dim": args.pca,
        "nn_k": k_nn,
        "category_counts": counts,
        "fidelity_loose_pct": {
            "A3": round(float(fid_a3.mean() / 15 * 100), 2),
            "A3L": round(float(fid_a3l.mean() / 15 * 100), 2),
            "A2": round(float(fid_a2.mean() / 15 * 100), 2),
        },
        "median_isolation": round(float(np.median(iso)), 4),
        "median_norm": round(float(np.median(norms)), 4),
        "n_regions": len(regions),
        "bin_mb": round(bin_path.stat().st_size / (1024 * 1024), 2),
        **taplens_info,
    }
    (out_dir / f"{stem}-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"DONE -> {bin_path} ({bin_path.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
