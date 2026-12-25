"""Download the WANDS dataset (Wayfair, MIT licence) at a pinned commit into a directory you choose.

Usage: python3 -I scripts/fetch_wands.py --dest /tmp/wands

The files (~96 MB) stay outside the repo. Each file is checked against the SHA-256 recorded in data/meta.json.
The download is treated as untrusted data: it is only ever parsed as tab-separated text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    with open(os.path.join(ROOT, "data", "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)["dataset"]
    os.makedirs(a.dest, exist_ok=True)
    for name, sha in meta["sha256"].items():
        path = os.path.join(a.dest, name)
        if not os.path.exists(path):
            url = f"https://raw.githubusercontent.com/wayfair/WANDS/{meta['commit']}/dataset/{name}"
            print("fetching", url)
            with urllib.request.urlopen(url, timeout=300) as r, open(path + ".part", "wb") as out:
                while chunk := r.read(1 << 20):
                    out.write(chunk)
            os.replace(path + ".part", path)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        if h.hexdigest() != sha:
            raise SystemExit(f"{name}: SHA-256 mismatch ({h.hexdigest()} != {sha})")
        print("ok", name)


if __name__ == "__main__":
    main()
