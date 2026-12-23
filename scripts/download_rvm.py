#!/usr/bin/env python3
"""Download official RobustVideoMatting ONNX weights from the upstream release.

Note: upstream RobustVideoMatting is GPL-3.0. Weights are downloaded separately
by the user and are never committed to this MIT-licensed repository.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0"
MODELS = [
    "rvm_mobilenetv3_fp32.onnx",
    "rvm_resnet50_fp32.onnx",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="rvm_resnet50_fp32.onnx", choices=MODELS)
    p.add_argument("--out-dir", default="models")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / args.model
    if dest.exists():
        print(f"Already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return 0

    url = f"{BASE_URL}/{args.model}"
    tmp = dest.with_suffix(".onnx.part")
    print(f"Downloading {url} ...")
    sha = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            sha.update(chunk)
            fh.write(chunk)
    tmp.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB), sha256={sha.hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
