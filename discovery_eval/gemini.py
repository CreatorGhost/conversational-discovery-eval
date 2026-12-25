"""Minimal Gemini REST client: throttled, retries on 429/5xx, disk-cached, records latency and token usage.

The API key is read at runtime from the file named by GEMINI_API_KEY_FILE (or the GEMINI_API_KEY env var).
It is sent only in the x-goog-api-key header. It is never printed, logged or written to the cache: cache
file names are SHA-256 hashes of the request body, and cached files hold only the response plus timing.
The raw cache lives outside the repo (pass --gemini-cache); the repo keeps compact transcripts instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
MIN_INTERVAL_S = float(os.environ.get("GEMINI_MIN_INTERVAL_S", "0.5"))


def _read_key() -> str:
    path = os.environ.get("GEMINI_API_KEY_FILE")
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set GEMINI_API_KEY_FILE (path to a file containing the key) or GEMINI_API_KEY")
    return key


class Gemini:
    def __init__(self, cache_dir: str, model: str):
        self.cache_dir = cache_dir
        self.model = model
        os.makedirs(cache_dir, exist_ok=True)
        self._key = None
        self._last = 0.0
        self.calls = 0
        self.cache_hits = 0

    def generate(self, payload: dict) -> dict:
        """POST generateContent. Returns {"response": ..., "latency_ms": ..., "cached": bool}."""
        path = f"models/{self.model}:generateContent"
        body = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        h = hashlib.sha256(path.encode() + b"\n" + body).hexdigest()
        fn = os.path.join(self.cache_dir, f"{h}.json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                rec = json.load(f)
            self.cache_hits += 1
            return {**rec, "cached": True}
        if self._key is None:
            self._key = _read_key()
        delay = 2.0
        for attempt in range(8):
            wait = MIN_INTERVAL_S - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            req = urllib.request.Request(
                f"{API}/{path}", data=body, method="POST",
                headers={"Content-Type": "application/json", "x-goog-api-key": self._key})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    out = json.loads(r.read())
                rec = {"response": out, "latency_ms": round((time.perf_counter() - t0) * 1000)}
                self.calls += 1
                with open(fn, "w", encoding="utf-8") as f:
                    json.dump(rec, f)
                return {**rec, "cached": False}
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 7:
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                msg = e.read()[:300].decode(errors="replace")
                raise RuntimeError(f"Gemini HTTP {e.code}: {msg}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt < 7:
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise
        raise RuntimeError("unreachable")
