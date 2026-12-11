"""Local-first vector embeddings (zero-dependency hashed n-gram + optional Ollama adapter)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from typing import Sequence

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 1) & 1) == 0 else -1.0
    return bucket, sign


def embed_local(text: str, *, dim: int = 256) -> list[float]:
    """Deterministic L2-normalized token + character trigram embedding (zero dependencies)."""
    vec = [0.0] * dim
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not tokens:
        return vec

    for tok in tokens:
        # Word-level feature (stronger weight)
        b, s = _hash_bucket(f"w:{tok}", dim)
        vec[b] += 2.0 * s
        # Character trigrams for morphological / typo resilience
        padded = f"<{tok}>"
        for i in range(len(padded) - 2):
            tri = padded[i : i + 3]
            tb, ts = _hash_bucket(f"c:{tri}", dim)
            vec[tb] += 0.6 * ts

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def embed_ollama(text: str, *, model: str = "nomic-embed-text", base_url: str = "http://127.0.0.1:11434") -> list[float]:
    """Optional local neural embedding via Ollama REST API."""
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/embeddings",
        data=json.dumps({"model": model, "prompt": text[:8000]}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    vec = [float(x) for x in data["embedding"]]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return sum(x * y for x, y in zip(a, b))
