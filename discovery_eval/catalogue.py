"""Load the WANDS catalogue (Wayfair ANnotation DataSet, MIT) and normalise the facets used by the eval.

The raw files are treated as untrusted input: they are parsed as tab-separated text only, every field is
kept as a string until it is explicitly converted, and nothing in them is executed or used as a path.

Facets derived per product:
  colors     set of colour families from the `color` feature (e.g. "navy blue" -> {"blue"})
  materials  set of material families from every feature whose key contains "material"
  width_in   overall width in inches (`overallwidth-sidetoside`), or None
  rating     average customer rating, or None when the product has no reviews
"""
from __future__ import annotations

import csv
import os
import re
from collections import defaultdict

COLOR_FAMILIES = ["black", "white", "grey", "beige", "brown", "blue", "green", "red", "pink", "orange",
                  "yellow", "purple", "gold", "silver", "bronze", "clear", "multicolor"]
MATERIAL_FAMILIES = ["wood", "metal", "glass", "fabric", "leather", "plastic", "wicker", "stone"]

# Multi-word phrases are checked before single words. Order matters inside each list only for readability.
_COLOR_PHRASES = [
    ("rose gold", "gold"), ("off white", "white"), ("off-white", "white"), ("antique white", "white"),
    ("stainless steel", "silver"), ("brushed nickel", "silver"), ("satin nickel", "silver"),
    ("oil rubbed bronze", "bronze"), ("multi-color", "multicolor"), ("multi-colored", "multicolor"),
    ("multi color", "multicolor"),
]
_COLOR_WORDS = {
    "black": "black", "ebony": "black", "onyx": "black", "jet": "black",
    "white": "white", "snow": "white", "pearl": "white", "alabaster": "white",
    "gray": "grey", "grey": "grey", "charcoal": "grey", "slate": "grey", "pewter": "grey", "anthracite": "grey",
    "gunmetal": "grey", "dove": "grey", "graphite": "grey", "ash": "grey", "smoke": "grey", "stone": "grey",
    "beige": "beige", "ivory": "beige", "cream": "beige", "tan": "beige", "taupe": "beige", "khaki": "beige",
    "sand": "beige", "linen": "beige", "ecru": "beige", "wheat": "beige", "camel": "beige", "oatmeal": "beige",
    "mushroom": "beige", "champagne": "beige", "natural": "beige", "flax": "beige", "bisque": "beige",
    "brown": "brown", "espresso": "brown", "walnut": "brown", "cherry": "brown", "chocolate": "brown",
    "mahogany": "brown", "oak": "brown", "coffee": "brown", "mocha": "brown", "cappuccino": "brown",
    "chestnut": "brown", "caramel": "brown", "honey": "brown", "java": "brown", "truffle": "brown",
    "teak": "brown", "pecan": "brown", "cognac": "brown", "saddle": "brown", "driftwood": "brown",
    "latte": "brown", "hickory": "brown", "maple": "brown", "acacia": "brown", "cinnamon": "brown",
    "blue": "blue", "navy": "blue", "teal": "blue", "turquoise": "blue", "aqua": "blue", "indigo": "blue",
    "cobalt": "blue", "denim": "blue", "ocean": "blue", "sky": "blue", "spa": "blue", "sapphire": "blue",
    "green": "green", "sage": "green", "olive": "green", "mint": "green", "emerald": "green", "lime": "green",
    "evergreen": "green", "seafoam": "green", "jade": "green", "forest": "green", "hunter": "green",
    "red": "red", "burgundy": "red", "maroon": "red", "wine": "red", "bordeaux": "red", "crimson": "red",
    "cranberry": "red", "brick": "red", "scarlet": "red",
    "pink": "pink", "blush": "pink", "rose": "pink", "fuchsia": "pink", "magenta": "pink",
    "orange": "orange", "rust": "orange", "coral": "orange", "terracotta": "orange", "amber": "orange",
    "tangerine": "orange", "copper": "bronze",
    "yellow": "yellow", "mustard": "yellow", "lemon": "yellow",
    "purple": "purple", "lavender": "purple", "plum": "purple", "lilac": "purple", "violet": "purple",
    "eggplant": "purple", "mauve": "purple", "aubergine": "purple",
    "gold": "gold", "brass": "gold", "silver": "silver", "chrome": "silver", "nickel": "silver",
    "steel": "silver", "platinum": "silver", "aluminum": "silver", "bronze": "bronze",
    "clear": "clear", "transparent": "clear",
    "multicolor": "multicolor", "multi": "multicolor", "rainbow": "multicolor",
}
_MATERIAL_WORDS = {
    "wood": "wood", "wooden": "wood", "mdf": "wood", "bamboo": "wood", "rubberwood": "wood", "acacia": "wood",
    "oak": "wood", "pine": "wood", "teak": "wood", "walnut": "wood", "plywood": "wood", "particleboard": "wood",
    "metal": "metal", "steel": "metal", "iron": "metal", "aluminum": "metal", "brass": "metal", "zinc": "metal",
    "wire": "metal", "chrome": "metal",
    "glass": "glass", "mirrored": "glass", "crystal": "glass",
    "polyester": "fabric", "microfiber": "fabric", "cotton": "fabric", "velvet": "fabric", "fabric": "fabric",
    "wool": "fabric", "chenille": "fabric", "mesh": "fabric", "linen": "fabric", "nylon": "fabric", "polypropylene": "plastic",
    "leather": "leather", "faux leather": "leather", "bonded leather": "leather", "leatherette": "leather",
    "plastic": "plastic", "acrylic": "plastic", "resin": "plastic", "pvc": "plastic", "vinyl": "plastic",
    "melamine": "plastic", "polyethylene": "plastic",
    "wicker": "wicker", "rattan": "wicker", "seagrass": "wicker", "jute": "wicker",
    "marble": "stone", "stone": "stone", "concrete": "stone", "granite": "stone", "ceramic": "stone",
    "porcelain": "stone", "slate": "stone", "travertine": "stone",
}

_WORD = re.compile(r"[a-z]+")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def color_families(raw: str) -> set[str]:
    s = (raw or "").lower()
    out = set()
    for phrase, fam in _COLOR_PHRASES:
        if phrase in s:
            out.add(fam)
            s = s.replace(phrase, " ")
    for w in _WORD.findall(s):
        if w in _COLOR_WORDS:
            out.add(_COLOR_WORDS[w])
    return out


def material_families(raw: str) -> set[str]:
    s = (raw or "").lower()
    out = set()
    for phrase in ("faux leather", "bonded leather"):
        if phrase in s:
            out.add("leather")
    for w in _WORD.findall(s):
        if w in _MATERIAL_WORDS:
            out.add(_MATERIAL_WORDS[w])
    return out


def parse_features(s: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for kv in (s or "").split("|"):
        if ":" in kv:
            k, v = kv.split(":", 1)
            k, v = k.strip().lower(), v.strip()
            if k and v:
                out[k].append(v)
    return dict(out)


def _first_number(vals: list[str] | None) -> float | None:
    for v in vals or []:
        m = _NUM.search(v)
        if m:
            x = float(m.group())
            if 0 < x < 10000:
                return x
    return None


def _float(s: str) -> float | None:
    try:
        x = float(s)
    except (TypeError, ValueError):
        return None
    return x if x == x else None  # drop NaN


def normalise_product(r: dict) -> dict:
    """Turn one raw WANDS row into the compact product record used everywhere else."""
    f = parse_features(r.get("product_features", ""))
    raw_colors = f.get("color", [])
    colors = set()
    for c in raw_colors:
        colors |= color_families(c)
    mats = set()
    raw_mats = []
    for k, vals in f.items():
        if "material" in k:
            for v in vals:
                raw_mats.append(v)
                mats |= material_families(v)
    reviews = _float(r.get("review_count", "")) or 0
    rating = _float(r.get("average_rating", "")) if reviews > 0 else None
    return {
        "id": str(r["product_id"]).strip(),
        "name": (r.get("product_name") or "").strip(),
        "cls": (r.get("product_class") or "").strip(),
        "hier": (r.get("category hierarchy") or "").strip(),
        "desc": (r.get("product_description") or "").strip(),
        "raw_color": "; ".join(raw_colors),
        "colors": sorted(colors),
        "materials": sorted(mats),
        "raw_material": "; ".join(dict.fromkeys(raw_mats)),
        "width_in": _first_number(f.get("overallwidth-sidetoside")),
        "rating": rating,
        "reviews": int(reviews),
        "feature_text": " ".join(v for k, vals in f.items() if k in _INDEXED_FEATURES for v in vals),
    }


# Feature values that a shop's search index would plausibly expose as text.
_INDEXED_FEATURES = {"color", "primarymaterial", "material", "framematerial", "topmaterial", "upholsterymaterial",
                     "style", "dsprimaryproductstyle", "shape", "producttype", "pattern", "upholstered"}


def _read_tsv(path: str):
    csv.field_size_limit(10 ** 8)
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def load_products(wands_dir: str) -> dict[str, dict]:
    return {p["id"]: p for p in (normalise_product(r) for r in _read_tsv(os.path.join(wands_dir, "product.csv")))}


def load_queries(wands_dir: str) -> dict[str, dict]:
    return {r["query_id"].strip(): {"query": r["query"].strip(), "cls": (r.get("query_class") or "").strip()}
            for r in _read_tsv(os.path.join(wands_dir, "query.csv"))}


def load_labels(wands_dir: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for r in _read_tsv(os.path.join(wands_dir, "label.csv")):
        lab = r["label"].strip()
        if lab in ("Exact", "Partial", "Irrelevant"):
            out[r["query_id"].strip()][r["product_id"].strip()] = lab
    return dict(out)
