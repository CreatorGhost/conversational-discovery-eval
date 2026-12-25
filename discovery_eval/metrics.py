"""Per-turn metrics. Pure functions over ids, labels and product facets, so they run offline."""
from __future__ import annotations

import math

from . import constraints as C

GAIN = {"Exact": 2, "Partial": 1}


def gain(pid: str, labels: dict[str, str], product: dict | None, cons: dict) -> int:
    """WANDS label gain for the product need, zeroed when the product does not verifiably meet the constraints."""
    g = GAIN.get(labels.get(pid, ""), 0)
    if g and product is not None and C.satisfies(product, cons):
        return g
    return 0


def dcg(gains: list[int]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(gains: list[int], n_exact: int, n_partial: int, k: int = 5) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    ideal = ([2] * n_exact + [1] * n_partial)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        raise ValueError("turn has no relevant products; it should not be in the eval")
    return dcg(gains[:k]) / idcg


def score_turn(top: list[str], labels: dict[str, str], products: dict[str, dict], cons: dict,
               n_exact: int, n_partial: int, k: int = 5) -> dict:
    top = top[:k]
    gains = [gain(p, labels, products.get(p), cons) for p in top]
    checks = [C.check(products[p], cons) if p in products else {} for p in top]
    violating = [p for p, ch in zip(top, checks) if "violated" in ch.values()]
    unknown = [p for p, ch in zip(top, checks) if "unknown" in ch.values() and "violated" not in ch.values()]
    return {
        "ndcg@5": ndcg_at_k(gains, n_exact, n_partial, k),
        "hit@5": 1.0 if any(g == 2 for g in gains) else 0.0,
        "violations@5": len(violating),
        "unverifiable@5": len(unknown),
        "judged@5": (sum(1 for p in top if p in labels) / len(top)) if top else 0.0,
        "empty": not top,
        "gains": gains,
        "violating_ids": violating,
    }


def state_matches(sent: dict | None, gold: dict, width_tol: float = 0.6) -> bool:
    """Did the system send exactly the gold filters? Widths may differ by rounding (cm -> in)."""
    a, b = C.normalise(sent or {}), C.normalise(gold)
    if set(a) != set(b):
        return False
    for k in a:
        if k in C.LIST_KEYS:
            if a[k] != b[k]:
                return False
        elif abs(a[k] - b[k]) > (width_tol if k.startswith("width") else 0.01):
            return False
    return True


def state_diff(sent: dict | None, gold: dict, width_tol: float = 0.6) -> dict:
    """Which constraint keys were missing, extra or wrong."""
    a, b = C.normalise(sent or {}), C.normalise(gold)
    out = {"missing": sorted(set(b) - set(a)), "extra": sorted(set(a) - set(b)), "wrong": []}
    for k in set(a) & set(b):
        if not state_matches({k: a[k]}, {k: b[k]}, width_tol):
            out["wrong"].append(k)
    out["wrong"].sort()
    return out


def mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def percentile(xs, q: float) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)
