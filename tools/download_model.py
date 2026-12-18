#!/usr/bin/env python3
"""Resumable parallel downloader for mistralai/NemoChonk-Nano-95B-A7B-Preview.

Supports:
  --meta-only : Download only params.json, consolidated.safetensors.index.json, tekken.json (~38 MB)
  (default)   : Download full checkpoint (~63.4 GB) with automatic disk-space safety check and HTTP Range resume.
"""

import argparse
import concurrent.futures
import os
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main"

META_FILES = [
    "params.json",
    "consolidated.safetensors.index.json",
    "tekken.json",
    "README.md",
    "LICENSE.md",
]

WEIGHT_FILES = [
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
]


def remote_size(url: str, token: str | None) -> int:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, method="HEAD", headers=headers)
    with urllib.request.urlopen(req) as r:
        return int(r.headers.get("Content-Length", "0"))


def download_file(fname: str, out_dir: Path, token: str | None) -> None:
    url = f"{BASE_URL}/{fname}"
    dst = out_dir / fname
    total = remote_size(url, token)
    existing = dst.stat().st_size if dst.exists() else 0

    if total > 0 and existing == total:
        print(f"[skip] {fname} ({total / 1e9:.3f} GB already complete)")
        return

    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    mode = "wb"
    if 0 < existing < total:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"[resume] {fname} from {existing / 1e9:.3f} / {total / 1e9:.3f} GB")
    else:
        existing = 0
        print(f"[download] {fname} ({total / 1e9:.3f} GB)")

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as r, open(dst, mode) as f:
        got = existing
        last_pct = -1
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total > 0:
                pct = int(100 * got / total)
                if pct >= last_pct + 5:
                    last_pct = pct
                    print(f"  {fname}: {pct:3d}% ({got / 1e9:.2f} / {total / 1e9:.2f} GB)", flush=True)
    print(f"[done] {fname}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Resumable downloader for NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--out-dir", type=Path, default=Path("models/NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--meta-only", action="store_true", help="Download only metadata + tekken.json (~38 MB)")
    ap.add_argument("--workers", type=int, default=2, help="Parallel file downloads (default 2)")
    ap.add_argument("--min-free-gb", type=float, default=70.0, help="Require at least this much free disk for full download")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    files = list(META_FILES)
    if not args.meta_only:
        free_gb = shutil.disk_usage(args.out_dir).free / (1024 ** 3)
        if free_gb < args.min_free_gb:
            print(
                f"ERROR: Only {free_gb:.1f} GiB free at {args.out_dir} (need >= {args.min_free_gb:.1f} GiB "
                f"for the 63.4 GB checkpoint). Free disk space first or pass --meta-only.",
                file=sys.stderr,
            )
            return 2
        files.extend(WEIGHT_FILES)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(download_file, f, args.out_dir, token) for f in files]
        for fut in futs:
            fut.result()

    print(f"\nAll requested files saved to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
