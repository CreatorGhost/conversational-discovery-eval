"""A plain keyword search engine (BM25 over product text) with hard facet filters.

This stands in for "the existing search engine". Both the non-LLM baselines and the LLM agent call the same
engine; the only thing that differs between systems is the query text and filters they send to it.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from . import constraints as C
from .catalogue import COLOR_FAMILIES, MATERIAL_FAMILIES

STOP = set("""a an and are as at be but by for from has have i i'm im in is it its it's me my of on or our please
that the their them then there these they this to too was we were what which with would you your want wanted
looking look need needs needed get got find show some something any anything one ones just also like
can could should will maybe really very much more less than thing things buy help hi hello thanks thank
actually instead okay ok so if do does don't dont not no without but now still only though good nice great
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    toks = _TOKEN.findall((text or "").lower().replace("'", ""))
    return [stem(t) for t in toks if not (drop_stop and t in STOP)]


def doc_text(p: dict) -> str:
    # name and class repeated: a cheap field boost, as most shop search configs weight titles higher.
    desc = " ".join((p.get("desc") or "").split()[:60])
    return " ".join([p["name"]] * 3 + [p["cls"]] * 2 + [p.get("hier", ""), p.get("feature_text", ""), desc])


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = list(docs)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.dl = []
        for i, did in enumerate(self.ids):
            tf = Counter(tokenize(docs[did]))
            self.dl.append(sum(tf.values()))
            for t, n in tf.items():
                self.postings[t].append((i, n))
        self.N = len(self.ids)
        self.avgdl = (sum(self.dl) / self.N) if self.N else 1.0

    def idf(self, t: str) -> float:
        n = len(self.postings.get(t, ()))
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def scores(self, query: str) -> dict[str, float]:
        acc: dict[int, float] = defaultdict(float)
        for t, qtf in Counter(tokenize(query)).items():
            idf = self.idf(t)
            for i, tf in self.postings.get(t, ()):
                denom = tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                acc[i] += idf * tf * (self.k1 + 1) / denom
        return {self.ids[i]: s for i, s in acc.items()}


class SearchEngine:
    def __init__(self, products: dict[str, dict]):
        self.products = products
        self.bm25 = BM25({pid: doc_text(p) for pid, p in products.items()})

    def search(self, query: str, cons: dict | None = None, limit: int = 10) -> dict:
        cons = C.normalise(cons)
        scored = self.bm25.scores(query)
        hits = [(s, pid) for pid, s in scored.items() if not cons or C.satisfies(self.products[pid], cons)]
        hits.sort(key=lambda x: (-x[0], int(x[1]) if x[1].isdigit() else x[1]))
        facet = Counter(c for _, pid in hits for c in self.products[pid]["colors"])
        return {
            "total_hits": len(hits),
            "ids": [pid for _, pid in hits[:limit]],
            "color_facet": dict(facet.most_common()),
        }


def elevate_style_params(query: str, cons: dict) -> str:
    """Render a constraint set as Voyado Elevate-style storefront query parameters, for illustration only.

    The documented syntax is f.[id]=v1|v2 for value facets and f.[id].min / f.[id].max for ranges. Value facets
    are include-lists, so an exclusion is rendered as the complement of the vocabulary. Facet ids
    (color, material, width, rating) are this project's names, not any real store's configuration.
    Nothing is sent anywhere; this string is shown in the transcripts to make the mapping concrete.
    """
    c = C.normalise(cons)
    parts = ["q=" + "+".join(query.split())]
    colors = set(c.get("color_in", COLOR_FAMILIES)) - set(c.get("color_not", []))
    if "color_in" in c or "color_not" in c:
        parts.append("f.color=" + "|".join(x for x in COLOR_FAMILIES if x in colors))
    mats = set(c.get("material_in", MATERIAL_FAMILIES)) - set(c.get("material_not", []))
    if "material_in" in c or "material_not" in c:
        parts.append("f.material=" + "|".join(x for x in MATERIAL_FAMILIES if x in mats))
    for k, fid in (("width_min", "width.min"), ("width_max", "width.max"), ("rating_min", "rating.min")):
        if k in c:
            parts.append(f"f.{fid}={c[k]:g}")
    return "&".join(parts)
