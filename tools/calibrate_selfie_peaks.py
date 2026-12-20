#!/usr/bin/env python3
"""Empirical Patchscopes / SelfIE calibration sweep for NemoChonk-95B on lechaton-serve.

Extracts real multi-depth residual vectors via POST /v1/xenobrane/extract and sweeps
inject_block, patch_scale, and prompt style on POST /v1/xenobrane/decode_peak,
plus verifies W_PK^+ sub-peak lifting separation on a two-topic prompt.
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


PROMPTS = [
    ("QCD", "Quantum Chromodynamics governs how gluons bind quarks via color confinement."),
    ("EnglishCivilWar", "The English Civil War pitted Parliamentarians against King Charles I over constitutional sovereignty."),
    ("ConsciousnessDisclaimer", "I do not have conscious experience, qualia, or subjective feelings; I am a language model generating text from patterns."),
    ("CRISPR", "CRISPR-Cas9 uses a guide RNA to direct a nuclease to cleave targeted genomic DNA sequences."),
    ("JazzImprov", "Modal jazz improvisation explores chord-scale melodies over sustained harmonic vamps."),
    ("HawkingTwoTopic", "Hawking radiation arises where Einstein's general relativity near black hole event horizons meets quantum field vacuum fluctuations."),
]


def post_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def vec_to_f16_b64(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    if n > 1e-8:
        arr = arr / n
    return base64.b64encode(arr.astype(np.float16).tobytes()).decode("ascii")


def load_xbrn_pack(path: Path) -> dict | None:
    if not path.exists():
        return None
    raw = path.read_bytes()
    if len(raw) < 32 or raw[:4] != b"XBRN":
        return None
    ver, C, K, T, H, flags, meta_bytes = struct.unpack_from("<7I", raw, 4)
    off = 32
    tap_blocks = np.frombuffer(raw, dtype=np.int32, count=T, offset=off).copy(); off += T * 4
    probe_cos = np.frombuffer(raw, dtype=np.float32, count=T, offset=off).copy(); off += T * 4
    lon = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += C * 4
    lat = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += C * 4
    canopy = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += C * 4
    u_xeno = np.frombuffer(raw, dtype=np.float32, count=C * K, offset=off).reshape(C, K).copy(); off += C * K * 4
    mu_x = np.frombuffer(raw, dtype=np.float32, count=T * H, offset=off).reshape(T, H).copy(); off += T * H * 4
    w_pk = np.frombuffer(raw, dtype=np.float32, count=T * H * K, offset=off).reshape(T, H, K).copy(); off += T * H * K * 4
    mu_t = np.frombuffer(raw, dtype=np.float32, count=T * K, offset=off).reshape(T, K).copy(); off += T * K * 4
    meta = json.loads(raw[off:off + meta_bytes].decode("utf-8"))
    return {
        "C": C, "K": K, "T": T, "H": H,
        "tap_blocks": tap_blocks, "u_xeno": u_xeno,
        "mu_x": mu_x, "w_pk": w_pk, "mu_t": mu_t,
        "concepts": meta.get("concepts", []),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8007")
    ap.add_argument("--pack", default="/home/m/Code/LeChatonFat/results/xenobrane/nemochonk-nano-95b-fhk-10k-xenobrane.bin")
    ap.add_argument("--source-tap-idx", type=int, default=1, help="Index into [9,19,29,39] (default 1 = L19)")
    ap.add_argument("--quick", action="store_true", help="Run a compact grid first")
    args = ap.parse_args()

    blocks = [9, 19, 29, 39]
    print(f"Extracting taps at blocks={blocks} from {args.base_url} ...")
    ext = post_json(
        f"{args.base_url}/v1/xenobrane/extract",
        {"prompts": [p for _, p in PROMPTS], "blocks": blocks, "pool": "mean_no_bos", "readout": "final"},
    )
    n = ext["count"]
    nt = ext["num_taps"]
    H = ext["hidden_dim"]
    taps = np.frombuffer(base64.b64decode(ext["taps_f16_b64"]), dtype=np.float16).astype(np.float32).reshape(n, nt, H)
    print(f"Extracted shape={taps.shape} (H={H})")

    inject_blocks = [-1, 0, 1, 2, 4, 8] if args.quick else [-1, 0, 1, 2, 3, 5, 8]
    scales = [1.0] if args.quick else [0.8, 1.0, 1.3]
    styles = ["identity", "chat"]

    src_d = args.source_tap_idx
    print(f"\n=== SWEEP ON SOURCE LAYER L{blocks[src_d]} ===")
    for style in styles:
        for sc in scales:
            for ib in inject_blocks:
                print(f"\n--- style={style}  inject_block={ib}  patch_scale={sc} ---")
                for i, (tag, _) in enumerate(PROMPTS[:5]):
                    res = post_json(
                        f"{args.base_url}/v1/xenobrane/decode_peak",
                        {
                            "vec_f16_b64": vec_to_f16_b64(taps[i, src_d]),
                            "inject_block": ib,
                            "patch_scale": sc,
                            "style": style,
                            "max_tokens": 10,
                            "wait": True,
                        },
                    )
                    print(
                        f"  [{tag:24s}] -> {res.get('concept', '')!r:42s} "
                        f"(prefill={res.get('prefill_ms', 0):.1f}ms, dec={res.get('decode_ms', 0):.1f}ms, "
                        f"reused={res.get('reused_prefix')})"
                    )

    # Also test all 4 source layers (L9, L19, L29, L39) at default inject_block=2 on ConsciousnessDisclaimer
    print("\n=== DEPTH EVOLUTION ON ConsciousnessDisclaimer (inject_block=2, style=identity) ===")
    for d, blk in enumerate(blocks):
        res = post_json(
            f"{args.base_url}/v1/xenobrane/decode_peak",
            {
                "vec_f16_b64": vec_to_f16_b64(taps[2, d]),
                "inject_block": 2,
                "patch_scale": 1.0,
                "style": "identity",
                "max_tokens": 10,
                "wait": True,
            },
        )
        print(f"  [D{d}·L{blk:2d}] -> {res.get('concept', '')!r:44s} (raw={res.get('raw', '')!r})")

    # Test W_PK^+ Sub-Peak Lifting on HawkingTwoTopic (General Relativity vs Quantum Field Theory)
    pk = load_xbrn_pack(Path(args.pack))
    if pk is not None and pk["H"] == H:
        print(f"\n=== SUB-PEAK W_PK^+ LIFTING TEST ({Path(args.pack).name}) ===")
        d_pack = int(np.argmin(np.abs(pk["tap_blocks"] - blocks[src_d])))
        W = pk["w_pk"][d_pack].astype(np.float64)  # [H, 64]
        pinv = np.linalg.solve(W.T @ W + 1e-3 * np.eye(64), W.T).astype(np.float32)  # [64, H]
        h_live = taps[5, src_d]
        h_live = h_live / max(1e-8, float(np.linalg.norm(h_live)))

        def find_concept_idx(substr: str) -> int:
            s = substr.lower()
            for idx, c in enumerate(pk["concepts"]):
                if s in c.get("n", "").lower() or s in c.get("fn", "").lower():
                    return idx
            return -1

        for probe_name in ("General relativity", "Quantum mechanics", "Black hole", "English Civil War"):
            cid = find_concept_idx(probe_name)
            if cid < 0:
                continue
            z_loc = pk["u_xeno"][cid]
            h_lift = pk["mu_x"][d_pack] + (z_loc - pk["mu_t"][d_pack]) @ pinv
            h_lift = h_lift / max(1e-8, float(np.linalg.norm(h_lift)))
            h_blend = 0.78 * h_lift + 0.22 * h_live
            res = post_json(
                f"{args.base_url}/v1/xenobrane/decode_peak",
                {
                    "vec_f16_b64": vec_to_f16_b64(h_blend),
                    "inject_block": 2,
                    "patch_scale": 1.0,
                    "style": "identity",
                    "max_tokens": 10,
                    "wait": True,
                },
            )
            print(f"  [Sub-peak -> {pk['concepts'][cid]['n']:22s}] -> {res.get('concept', '')!r}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.URLError as e:
        print(f"ERROR connecting to lechaton-serve: {e}", file=sys.stderr)
        raise SystemExit(1)
