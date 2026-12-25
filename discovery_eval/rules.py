"""Non-LLM baseline: a hand-written rule parser that turns shopper messages into filters (English only).

It is deliberately the kind of thing a team might write in an afternoon: colour / material words, negation
words in a short window before them (cut at punctuation), "under N inches/cm/feet", "N stars". It keeps
state across turns: a new positive colour list replaces the old one ("too"/"also" adds to it), negations
accumulate, a later positive mention of a negated value lifts the negation, "forget the gold" removes a
value and "forget the colour" clears the constraint.

Honesty note: the same author wrote this parser and the eval cases, and several regex bugs were fixed after
running it on the cases (see README). Treat it as an optimistic, eval-tuned rule baseline.
"""
from __future__ import annotations

import re

from .catalogue import _COLOR_WORDS, _MATERIAL_WORDS
from . import constraints as C

NEG = {"not", "no", "without", "except", "avoid", "nothing", "never", "dont", "don't", "isn't"}
DROP = {"forget", "drop", "ignore"}  # "forget the gold": remove the value, do not negate it
ADD = {"too", "also", "either"}       # "blue is fine too": add to the colour list instead of replacing it
_TOK = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)?|[,.;!?]")
_NUM = r"(\d+(?:[.,]\d+)?)"
_UNIT = r"\s*(inches|inch|in\b|\"|”|″|''|cm|centimet(?:er|re)s?|feet|foot|ft\b)"
_MAX = re.compile(r"(?:under|below|less than|at most|max(?:imum)?|(?:no|not|n't be|cannot be) (?:more|wider) than|"
                  r"up to|smaller than|narrower than|fit(?:s)? (?:in )?(?:a )?)\s*" + _NUM + _UNIT)
_MAX_POST = re.compile(_NUM + _UNIT + r"(?:\s*wide)?\s*(?:max(?:imum)?|at most|or less|or narrower)")
_MIN = re.compile(r"(?:at least|over|more than|minimum|min|wider than|bigger than|larger than)\s*" + _NUM + _UNIT)
_BETWEEN = re.compile(r"between\s*" + _NUM + r"\s*(?:and|-|to)\s*" + _NUM + _UNIT)
_STARS = re.compile(_NUM + r"\s*\+?\s*(?:stars?|star rating)|rated (?:at least |over |above )?" + _NUM)
_FORGET_COLOR = re.compile(r"(forget|drop|ignore|never ?mind|any) (about )?(the )?colou?r")
_FORGET_MAT = re.compile(r"(forget|drop|ignore|never ?mind|any) (about )?(the )?material")

COLOR_VOCAB = {k: v for k, v in _COLOR_WORDS.items() if k not in {"natural", "stone", "steel", "aluminum", "jet",
                                                                   "spa", "sky", "ocean", "forest", "hunter",
                                                                   "wine", "honey", "java", "brick", "ash", "smoke"}}
MATERIAL_VOCAB = dict(_MATERIAL_WORDS)
MATERIAL_VOCAB.update({"mesh": "fabric", "marble": "stone"})
for _w in ("oak", "walnut", "teak", "acacia", "chrome"):  # ambiguous colour/material words: treat as material
    COLOR_VOCAB.pop(_w, None)


def _to_inches(x: str, unit: str) -> float:
    v = float(x.replace(",", "."))
    u = unit.strip().lower()
    if u.startswith("c"):
        return round(v / 2.54, 2)
    if u.startswith("f"):
        return v * 12
    return v


def parse_turn(text: str) -> dict:
    """Constraints mentioned in one message: {'color_pos', 'color_neg', 'mat_pos', 'mat_neg', 'width_max', ...}."""
    t = re.sub(r"anything (but|other than|except)|other than|apart from", " not ", text.lower())
    t = t.replace("’", "'").replace("can't", "cannot")
    out: dict = {"color_pos": [], "color_neg": [], "mat_pos": [], "mat_neg": [], "color_drop": [], "mat_drop": []}
    toks = _TOK.findall(t)
    mode, window = None, 0
    for tok in toks:
        if tok in NEG or tok in DROP:
            mode, window = ("neg" if tok in NEG else "drop"), 4
            continue
        if tok in ",.;!?":
            window = 0
            continue
        cur = mode if window > 0 else "pos"
        if tok in COLOR_VOCAB:
            out["color_" + cur].append(COLOR_VOCAB[tok])
        elif tok in MATERIAL_VOCAB:
            out["mat_" + cur].append(MATERIAL_VOCAB[tok])
        window = max(0, window - 1)
    out["additive"] = any(tok in ADD for tok in toks)
    m = _BETWEEN.search(t)
    if m:
        a, b = _to_inches(m.group(1), m.group(3)), _to_inches(m.group(2), m.group(3))
        out["width_min"], out["width_max"] = min(a, b), max(a, b)
    else:
        max_spans = []
        for rx in (_MAX, _MAX_POST):
            for m in rx.finditer(t):
                out["width_max"] = _to_inches(m.group(1), m.group(2))
                max_spans.append(m.span())
        for m in _MIN.finditer(t):
            overlaps = any(a <= m.start() < b or m.start() <= a < m.end() for a, b in max_spans)
            if not overlaps:
                out["width_min"] = _to_inches(m.group(1), m.group(2))
    m = _STARS.search(t)
    if m:
        v = float((m.group(1) or m.group(2)).replace(",", "."))
        if 0 < v <= 5:
            out["rating_min"] = v
    out["forget_color"] = bool(_FORGET_COLOR.search(t))
    out["forget_material"] = bool(_FORGET_MAT.search(t))
    return out


def update_state(state: dict, text: str) -> dict:
    p = parse_turn(text)
    s = {k: (list(v) if isinstance(v, list) else v) for k, v in state.items()}
    if p["forget_color"]:
        s.pop("color_in", None)
        s.pop("color_not", None)
    if p["forget_material"]:
        s.pop("material_in", None)
        s.pop("material_not", None)
    for pos, neg, kin, knot in (("color_pos", "color_neg", "color_in", "color_not"),
                                ("mat_pos", "mat_neg", "material_in", "material_not")):
        drop = p["color_drop" if kin == "color_in" else "mat_drop"]
        if drop:
            s[kin] = [x for x in s.get(kin, []) if x not in drop]
            s[knot] = [x for x in s.get(knot, []) if x not in drop]
        if p[pos]:
            s[kin] = sorted(set(p[pos]) | (set(s.get(kin, [])) if p["additive"] else set()))
            s[knot] = [x for x in s.get(knot, []) if x not in p[pos]]
        if p[neg]:
            s[knot] = sorted(set(s.get(knot, [])) | set(p[neg]))
            if kin in s:
                s[kin] = [x for x in s[kin] if x not in p[neg]]
    for k in ("width_max", "width_min", "rating_min"):
        if k in p:
            s[k] = p[k]
    return C.normalise(s)


def strip_constraint_words(text: str) -> str:
    """Remove the words the parser consumed, so the keyword query keeps only the product need."""
    t = text.lower()
    for rx in (_BETWEEN, _MAX, _MIN, _STARS, _FORGET_COLOR, _FORGET_MAT):
        t = rx.sub(" ", t)
    words = [w for w in re.findall(r"[a-z0-9']+", t) if w not in COLOR_VOCAB and w not in MATERIAL_VOCAB
             and w not in NEG]
    return " ".join(words)
