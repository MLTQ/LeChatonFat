#!/usr/bin/env python3
"""
Empirical calibration & live verification suite for Xenobrane Interactive Concept Sculpting,
Directional Ablation, Persistent Locked Excitations, and Counterfactual Branch-Steer
on LeChatonFat (NemoChonk-Nano-95B-A7B-Preview).
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np


DEFAULT_PACK = Path("/home/m/Code/LeChatonFat/results/xenobrane/nemochonk-nano-95b-fhk-10k-xenobrane.bin")


def http_json(url: str, payload: dict | None = None, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_pack_anchor(pack_path: Path):
    raw = pack_path.read_bytes()
    assert raw[:4] == b"XBRN", f"Invalid pack magic in {pack_path}"
    ver, C, K, T, H, flags, meta_bytes = struct.unpack_from("<7I", raw, 4)
    off = 4 + 28
    tap_blocks = list(struct.unpack_from(f"<{T}i", raw, off)); off += T * 4
    probe_cos = np.frombuffer(raw, dtype=np.float32, count=T, offset=off).copy(); off += T * 4
    lon = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += C * 4
    lat = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += C * 4
    canopy = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += C * 4
    u_xeno = np.frombuffer(raw, dtype=np.float32, count=C * K, offset=off).reshape(C, K).copy(); off += C * K * 4
    mu_x = np.frombuffer(raw, dtype=np.float32, count=T * H, offset=off).reshape(T, H).copy(); off += T * H * 4
    w_pk = np.frombuffer(raw, dtype=np.float32, count=T * H * K, offset=off).reshape(T, H, K).copy(); off += T * H * K * 4
    mu_t = np.frombuffer(raw, dtype=np.float32, count=T * K, offset=off).reshape(T, K).copy(); off += T * K * 4
    meta = json.loads(raw[off:off + meta_bytes].decode("utf-8"))
    d_anchor = min(range(T), key=lambda d: abs(tap_blocks[d] - 19))
    return {
        "C": C, "K": K, "T": T, "H": H,
        "tap_blocks": tap_blocks, "d_anchor": d_anchor,
        "anchor_block": tap_blocks[d_anchor],
        "u_xeno": u_xeno, "mu_x": mu_x[d_anchor],
        "w_pk": w_pk[d_anchor], "mu_t": mu_t[d_anchor],
        "concepts": meta.get("concepts", []),
    }


def vec_to_f16_b64(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    arr = (arr / max(1e-7, rms)).astype(np.float16)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def extract_contrastive(base_url: str, text: str, pk: dict) -> tuple[np.ndarray, list[tuple[str, float]]]:
    resp = http_json(f"{base_url}/v1/xenobrane/extract", {
        "prompts": [text],
        "blocks": [pk["anchor_block"]],
        "pool": "mean_no_bos",
        "readout": "final",
        "add_bos": True,
    })
    raw = base64.b64decode(resp["taps_f16_b64"])
    h = np.frombuffer(raw, dtype=np.float16).astype(np.float32)[:pk["H"]]
    hu = h / max(1e-8, float(np.linalg.norm(h)))
    h_centered = hu - pk["mu_x"]
    z = h_centered @ pk["w_pk"] + pk["mu_t"]
    z = z / max(1e-8, float(np.linalg.norm(z)))
    sims = pk["u_xeno"] @ z
    top_idx = np.argsort(sims)[::-1][:5]
    top = [(pk["concepts"][i]["n"], float(sims[i])) for i in top_idx]
    return h_centered, top


def lift_concept_vec(pk: dict, query_sub: str) -> tuple[int, str, np.ndarray]:
    q = query_sub.lower()
    cid = next((i for i, c in enumerate(pk["concepts"]) if q in c["n"].lower()), 0)
    W = pk["w_pk"].astype(np.float64)
    G = W.T @ W + 1e-3 * np.eye(W.shape[1])
    pinv = np.linalg.solve(G, W.T)
    zc = pk["u_xeno"][cid].astype(np.float64) - pk["mu_t"].astype(np.float64)
    v = (zc @ pinv).astype(np.float32)
    return cid, pk["concepts"][cid]["n"], v


def chat_once(base_url: str, prompt: str, max_tokens: int = 120, temp: float = 0.0) -> str:
    resp = http_json(f"{base_url}/v1/chat/completions", {
        "model": "nemochonk-nano-95b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": False,
        "enable_thinking": False,
    })
    msg = resp["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def snippet(txt: str, n: int = 300) -> str:
    s = " ".join(txt.split())
    return s[:n] + ("…" if len(s) > n else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8007")
    ap.add_argument("--pack", default=str(DEFAULT_PACK))
    args = ap.parse_args()
    base = args.url.rstrip("/")

    health = http_json(f"{base}/health")
    if not health.get("loaded", False):
        print("ERROR: model not loaded on server", file=sys.stderr)
        return 1

    pk = load_pack_anchor(Path(args.pack))
    print(f"Loaded pack: C={pk['C']}, H={pk['H']}, anchor=D{pk['d_anchor']}(B{pk['anchor_block']})")

    try:
        http_json(f"{base}/v1/xenobrane/sculpt_locks", {"clear": True})

        print("\n=== 1. EXTRACT CONTRASTIVE CONCEPT DIRECTIONS ===")
        v_thermo, top_thermo = extract_contrastive(base, "thermodynamics, heat engines, entropy, and steam pressure", pk)
        print("  thermo  top-3:", [(n, round(c, 3)) for n, c in top_thermo[:3]])
        v_pirate, top_pirate = extract_contrastive(base, "pirate slang, ahoy matey, treasure, and sailing ships", pk)
        print("  pirate  top-3:", [(n, round(c, 3)) for n, c in top_pirate[:3]])
        v_monarch, top_monarch = extract_contrastive(base, "monarchy, kings, King Charles I, royalists, crown, throne", pk)
        print("  monarch top-3:", [(n, round(c, 3)) for n, c in top_monarch[:3]])
        cid_jazz, jazz_name, v_jazz_lift = lift_concept_vec(pk, "jazz")
        print(f"  W_PK^+ lifted concept: #{cid_jazz} '{jazz_name}'")

        print("\n=== 2. BASELINE GENERATION (enable_thinking=False) ===")
        ecw_prompt = "Explain the causes of the English Civil War in 3 concise sentences."
        base_txt = chat_once(base, ecw_prompt, max_tokens=130, temp=0.0)
        last = http_json(f"{base}/v1/xenobrane/last_run")
        print(f"  last_run: {last}")
        print(f"  baseline: {snippet(base_txt, 400)}")
        branch_pos = last["prompt_tokens"] + min(18, max(4, last["generated_tokens"] // 3))

        print(f"\n=== 3. CALIBRATED POSITIVE BRANCH-STEER (branch_at_pos={branch_pos}, UI +1.0 / +1.5) ===")
        for s in (1.0, 1.5):
            chat_once(base, ecw_prompt, max_tokens=130, temp=0.0)
            t0 = time.time()
            res = http_json(f"{base}/v1/xenobrane/branch_steer", {
                "branch_at_pos": branch_pos,
                "mode": "sustained",
                "max_tokens": 90,
                "temperature": 0.0,
                "pins": [{
                    "id": "thermo",
                    "label": "Thermodynamics",
                    "vec_f16_b64": vec_to_f16_b64(v_thermo),
                    "strength": s,
                }],
            })
            dt = time.time() - t0
            kept = res.get("kept_content") or res.get("kept_reasoning") or ""
            fork = res.get("new_content") or res.get("new_reasoning") or ""
            print(f"  [sustained UI=+{s:.1f}] ({dt:.1f}s, {res.get('decode_tps', 0):.1f} tok/s)")
            print(f"    KEPT: {snippet(kept, 110)}")
            print(f"    FORK: {snippet(fork, 260)}")

        print("\n=== 4. CALIBRATED NEGATIVE BLINDNESS LOCK (Monarchy/Kings UI -1.0 -> ECW + Photosynthesis) ===")
        http_json(f"{base}/v1/xenobrane/sculpt_locks", {
            "pins": [{
                "id": "no_monarch",
                "label": "Monarchy/Kings",
                "vec_f16_b64": vec_to_f16_b64(v_monarch),
                "strength": -1.0,
            }]
        })
        out_ecw = chat_once(base, ecw_prompt, max_tokens=120, temp=0.0)
        hits = sum(out_ecw.lower().count(w) for w in ("king", "charles", "monarch", "royal", "crown", "throne"))
        out_photo = chat_once(base, "Explain how photosynthesis works in plants in 2 sentences.", max_tokens=90, temp=0.0)
        print(f"  [ECW   UI=-1.0 | monarch_hits={hits}] {snippet(out_ecw, 280)}")
        print(f"  [Photo UI=-1.0 | side-effect check ] {snippet(out_photo, 260)}")

        print("\n=== 5. CALIBRATED GLOBAL POSITIVE LOCK (Pirate UI +1.1 -> Photosynthesis) ===")
        http_json(f"{base}/v1/xenobrane/sculpt_locks", {
            "pins": [{
                "id": "pirate_lock",
                "label": "Pirate",
                "vec_f16_b64": vec_to_f16_b64(v_pirate),
                "strength": 1.1,
            }]
        })
        print(f"  [Pirate UI=+1.1] {snippet(chat_once(base, 'Explain how photosynthesis works in plants in 2 sentences.', 95, 0.0), 280)}")

        print(f"\n=== 6. CALIBRATED W_PK^+ LIFTED 10K CONCEPT ('{jazz_name}' UI +1.2 -> Photosynthesis) ===")
        http_json(f"{base}/v1/xenobrane/sculpt_locks", {
            "pins": [{
                "id": f"c_{cid_jazz}",
                "label": jazz_name,
                "vec_f16_b64": vec_to_f16_b64(v_jazz_lift),
                "strength": 1.2,
            }]
        })
        print(f"  [W_PK^+ {jazz_name} UI=+1.2] {snippet(chat_once(base, 'Explain how photosynthesis works in plants in 2 sentences.', 95, 0.0), 280)}")

    finally:
        clr = http_json(f"{base}/v1/xenobrane/sculpt_locks", {"clear": True})
        print(f"\nCleaned up locks: {clr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
