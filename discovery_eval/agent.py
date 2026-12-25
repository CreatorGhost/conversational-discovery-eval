"""The LLM agent: Gemini function calling over one tool, search_products, which wraps the keyword engine.

Every shopper message is one turn. Inside a turn the model may call the tool (up to MAX_SEARCHES times),
then writes a short reply. The products scored for a turn are the top 5 of the last *valid* search call
in that turn. Invalid calls are answered with an error message (the model can retry) and are counted.
"""
from __future__ import annotations

import json

from . import constraints as C
from .catalogue import COLOR_FAMILIES, MATERIAL_FAMILIES
from .search import SearchEngine, elevate_style_params

MAX_MODEL_CALLS = 4   # per turn
MAX_SEARCHES = 2      # per turn
RESULTS_SHOWN = 8     # products returned to the model per search

SYSTEM = """You are the product-discovery assistant of a home-furnishing web shop. The catalogue is in English;
shoppers may write in any language.

For every shopper message, call search_products with the shopper's complete current request: the product they
want plus every constraint still in force from earlier messages, updated by the latest message (shoppers add,
change and remove constraints as they go). Rules:
- `query` holds only the product type and descriptive words, in English (e.g. "storage dresser"). Put colours,
  materials, widths and ratings in the filter parameters, not in `query`.
- Use only filters the shopper asked for. Do not invent constraints.
- Widths are in inches. Convert: 1 cm = 0.3937 in, 1 ft = 12 in.
- If a search returns no products you may search once more with one constraint relaxed, and say so.
After the results arrive, reply in one or two short sentences in the shopper's language."""

TOOL = {
    "name": "search_products",
    "description": "Keyword search over the catalogue with hard filters. Returns total hits, the top products "
                   "and a colour facet with counts.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {"type": "STRING", "description": "Product type and descriptive keywords, in English."},
            "colors": {"type": "ARRAY", "items": {"type": "STRING", "enum": COLOR_FAMILIES},
                       "description": "Keep products with at least one of these colour families. Shades map to "
                                      "families: navy/teal/turquoise=blue, cream/ivory/tan=beige, "
                                      "espresso/walnut/oak=brown, charcoal=grey, brass=gold, chrome/nickel=silver."},
            "exclude_colors": {"type": "ARRAY", "items": {"type": "STRING", "enum": COLOR_FAMILIES},
                               "description": "Drop products that have any of these colour families."},
            "materials": {"type": "ARRAY", "items": {"type": "STRING", "enum": MATERIAL_FAMILIES},
                          "description": "Keep products made (at least partly) of one of these. fabric covers "
                                         "polyester, velvet, linen, cotton, mesh; stone covers marble, ceramic, "
                                         "concrete; plastic covers resin, acrylic; wicker covers rattan."},
            "exclude_materials": {"type": "ARRAY", "items": {"type": "STRING", "enum": MATERIAL_FAMILIES},
                                  "description": "Drop products that contain any of these materials."},
            "max_width_inches": {"type": "NUMBER", "description": "Overall width, inclusive upper bound."},
            "min_width_inches": {"type": "NUMBER", "description": "Overall width, inclusive lower bound."},
            "min_rating": {"type": "NUMBER", "description": "Minimum average customer rating, 1 to 5."},
        },
        "required": ["query"],
    },
}

ARG_TO_CONS = {"colors": "color_in", "exclude_colors": "color_not", "materials": "material_in",
               "exclude_materials": "material_not", "max_width_inches": "width_max",
               "min_width_inches": "width_min", "min_rating": "rating_min"}


def validate_args(args) -> tuple[dict | None, str | None]:
    """Strictly validate tool arguments. Returns (constraints, None) or (None, error message)."""
    if not isinstance(args, dict):
        return None, "arguments must be an object"
    unknown = set(args) - set(ARG_TO_CONS) - {"query"}
    if unknown:
        return None, f"unknown argument(s): {sorted(unknown)}"
    q = args.get("query")
    if not isinstance(q, str) or not q.strip():
        return None, "query must be a non-empty string"
    cons = {}
    for a, k in ARG_TO_CONS.items():
        if a not in args or args[a] is None:
            continue
        v = args[a]
        if k in C.LIST_KEYS:
            vocab = COLOR_FAMILIES if k.startswith("color") else MATERIAL_FAMILIES
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                return None, f"{a} must be a list of strings"
            bad = [x for x in v if x not in vocab]
            if bad:
                return None, f"{a}: unknown value(s) {bad}; allowed: {vocab}"
            if v:
                cons[k] = v
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None, f"{a} must be a number"
            if k == "rating_min" and not 0 <= v <= 5:
                return None, "min_rating must be between 0 and 5"
            if k.startswith("width") and not 0 < v <= 1000:
                return None, f"{a} must be between 0 and 1000 inches"
            cons[k] = float(v)
    return C.normalise(cons), None


def tool_result(engine: SearchEngine, query: str, cons: dict) -> tuple[dict, dict]:
    """Run the search. Returns (response for the model, record for the transcript)."""
    res = engine.search(query, cons, limit=10)
    prods = []
    for pid in res["ids"][:RESULTS_SHOWN]:
        p = engine.products[pid]
        prods.append({"id": pid, "name": p["name"], "class": p["cls"], "color": p["raw_color"] or None,
                      "materials": p["materials"] or None, "width_in": p["width_in"], "rating": p["rating"]})
    facet = dict(list(res["color_facet"].items())[:10])
    out = {"total_hits": res["total_hits"], "products": prods, "color_facet": facet}
    if not res["total_hits"]:
        out["note"] = "No products match all filters."
    rec = {"total_hits": res["total_hits"], "ids": res["ids"], "elevate": elevate_style_params(query, cons)}
    return out, rec


class Agent:
    def __init__(self, client, engine: SearchEngine, profile: dict):
        self.client = client
        self.engine = engine
        self.profile = profile  # {"generationConfig": {...}}

    def _payload(self, contents: list) -> dict:
        return {
            "systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": contents,
            "tools": [{"functionDeclarations": [TOOL]}],
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
            "generationConfig": self.profile["generationConfig"],
        }

    def run_case(self, case: dict) -> list[dict]:
        contents: list = []
        turns = []
        for t in case["turns"]:
            contents.append({"role": "user", "parts": [{"text": t["text"]}]})
            turns.append(self._run_turn(contents))
        return turns

    def _run_turn(self, contents: list) -> dict:
        rec = {"calls": [], "reply": "", "llm_calls": 0, "latency_ms": 0, "prompt_tokens": 0, "output_tokens": 0,
               "errors": [], "searches": 0}
        for _ in range(MAX_MODEL_CALLS):
            try:
                r = self.client.generate(self._payload(contents))
            except RuntimeError as e:
                rec["errors"].append(f"api_error: {str(e)[:160]}")
                break
            resp = r["response"]
            rec["llm_calls"] += 1
            rec["latency_ms"] += r.get("latency_ms", 0)
            um = resp.get("usageMetadata", {})
            rec["prompt_tokens"] += um.get("promptTokenCount", 0)
            rec["output_tokens"] += um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)
            cands = resp.get("candidates") or []
            parts = (cands[0].get("content") or {}).get("parts") if cands else None
            if not parts:
                rec["errors"].append("empty_response:" + str(cands[0].get("finishReason") if cands else "none"))
                break
            contents.append({"role": "model", "parts": parts})
            fcalls = [p["functionCall"] for p in parts if "functionCall" in p]
            text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
            if not fcalls:
                rec["reply"] = text.strip()
                break
            responses = []
            for fc in fcalls:
                call = {"name": fc.get("name"), "args": fc.get("args", {}), "valid": False}
                if fc.get("name") != "search_products":
                    call["error"] = f"unknown function {fc.get('name')!r}"
                    out = {"error": call["error"]}
                elif rec["searches"] >= MAX_SEARCHES:
                    call["error"] = "search budget for this turn used up"
                    out = {"error": call["error"]}
                else:
                    cons, err = validate_args(fc.get("args", {}))
                    if err:
                        call["error"] = err
                        out = {"error": err}
                    else:
                        rec["searches"] += 1
                        out, res = tool_result(self.engine, fc["args"]["query"], cons)
                        call.update(valid=True, cons=cons, query=fc["args"]["query"], **res)
                rec["calls"].append(call)
                responses.append({"functionResponse": {"name": fc.get("name") or "unknown", "response": out}})
            contents.append({"role": "user", "parts": responses})
        else:
            rec["errors"].append("model_call_limit")
        valid = [c for c in rec["calls"] if c["valid"]]
        rec["final"] = ({"query": valid[-1]["query"], "cons": valid[-1]["cons"], "ids": valid[-1]["ids"][:5],
                         "elevate": valid[-1]["elevate"], "total_hits": valid[-1]["total_hits"]}
                        if valid else None)
        for c in rec["calls"]:
            c["ids"] = c.get("ids", [])[:5]
        return rec


def to_jsonable(x):
    return json.loads(json.dumps(x, ensure_ascii=False))
