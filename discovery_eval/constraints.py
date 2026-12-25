"""Shopper constraints (the hard filters a conversation accumulates) and how a product is checked against them.

A constraint set is a dict with any of these keys:
  color_in      list of colour families; the product must have at least one of them
  color_not     list of colour families; the product must have none of them
  material_in   list of material families; at least one
  material_not  list of material families; none
  width_max     inches, inclusive
  width_min     inches, inclusive
  rating_min    average customer rating, inclusive

check() returns, per constraint key, "ok", "violated" or "unknown" (the product lacks the attribute).
"""
from __future__ import annotations

KEYS = ("color_in", "color_not", "material_in", "material_not", "width_max", "width_min", "rating_min")
LIST_KEYS = {"color_in": "colors", "color_not": "colors", "material_in": "materials", "material_not": "materials"}


def normalise(cons: dict | None) -> dict:
    """Drop empty values and unknown keys, sort lists, so two constraint sets compare equal when they mean the same."""
    out = {}
    for k in KEYS:
        v = (cons or {}).get(k)
        if v is None or v == [] or v == "":
            continue
        out[k] = sorted(set(v)) if k in LIST_KEYS else float(v)
    return out


def check(product: dict, cons: dict) -> dict[str, str]:
    res = {}
    for k, v in normalise(cons).items():
        if k in LIST_KEYS:
            have = set(product.get(LIST_KEYS[k]) or [])
            if not have:
                res[k] = "unknown"
            elif k.endswith("_in"):
                res[k] = "ok" if have & set(v) else "violated"
            else:
                res[k] = "violated" if have & set(v) else "ok"
        else:
            attr = "width_in" if k.startswith("width") else "rating"
            x = product.get(attr)
            if x is None:
                res[k] = "unknown"
            elif k.endswith("_max"):
                res[k] = "ok" if x <= v + 1e-9 else "violated"
            else:
                res[k] = "ok" if x >= v - 1e-9 else "violated"
    return res


def satisfies(product: dict, cons: dict) -> bool:
    """True only when every constraint is verifiably met (unknown counts as not met)."""
    return all(s == "ok" for s in check(product, cons).values())


def violates(product: dict, cons: dict) -> bool:
    """True when at least one constraint is verifiably broken."""
    return any(s == "violated" for s in check(product, cons).values())


def describe(cons: dict) -> str:
    c = normalise(cons)
    parts = []
    if "color_in" in c:
        parts.append("colour " + " or ".join(c["color_in"]))
    if "color_not" in c:
        parts.append("not " + "/".join(c["color_not"]))
    if "material_in" in c:
        parts.append("material " + " or ".join(c["material_in"]))
    if "material_not" in c:
        parts.append("no " + "/".join(c["material_not"]))
    if "width_min" in c:
        parts.append(f"width >= {c['width_min']:g} in")
    if "width_max" in c:
        parts.append(f"width <= {c['width_max']:g} in")
    if "rating_min" in c:
        parts.append(f"rating >= {c['rating_min']:g}")
    return ", ".join(parts) or "none"
