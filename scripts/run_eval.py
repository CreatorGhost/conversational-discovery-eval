"""Run every system on the eval cases and write compact transcripts to results/runs/.

Usage:
  export GEMINI_API_KEY_FILE=/path/to/file/containing/key     # read at runtime, never printed
  python3 -I scripts/run_eval.py --wands /tmp/wands --gemini-cache /tmp/gcache [--models gemini-2.5-flash ...]

Needs the full WANDS files (scripts/fetch_wands.py). Writes:
  results/runs/<suite>__<system>.json   per-turn transcripts (query, filters sent, top-5 ids, tool calls, timing)
  data/gold_stats.json                  per turn: number of labelled products that are relevant AND meet the constraints
  data/products_slim.json               facets of every product that any system returned in a top 5
  data/labels_slim.json                 WANDS labels for those products (only for the case queries)
After this, scripts/score.py and scripts/build_site.py work offline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from discovery_eval import constraints as C  # noqa: E402
from discovery_eval import rules  # noqa: E402
from discovery_eval.agent import Agent  # noqa: E402
from discovery_eval.catalogue import load_labels, load_products  # noqa: E402
from discovery_eval.gemini import Gemini  # noqa: E402
from discovery_eval.search import SearchEngine  # noqa: E402

SUITES = {"main": "data/cases.json", "heldout": "data/cases_heldout.json"}
PROFILES = {
    "gemini-2.5-flash": {"generationConfig": {"temperature": 0, "thinkingConfig": {"thinkingBudget": 0}}},
    # Gemini 3 models are documented to work best at the default temperature (1.0).
    "gemini-3.1-flash-lite": {"generationConfig": {"thinkingConfig": {"thinkingLevel": "minimal"}}},
}
SLIM_KEYS = ("id", "name", "cls", "raw_color", "colors", "materials", "raw_material", "width_in", "rating", "reviews")


def load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def dump(rel, obj, compact=False):
    path = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        else:
            json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def run_keyword(engine, case):
    out, msgs = [], []
    for t in case["turns"]:
        msgs.append(t["text"])
        q = " ".join(msgs)
        r = engine.search(q, None, limit=5)
        out.append({"query": q, "cons": {}, "ids": r["ids"], "total_hits": r["total_hits"]})
    return out


def run_rules(engine, case):
    out, msgs, state = [], [], {}
    for t in case["turns"]:
        msgs.append(t["text"])
        state = rules.update_state(state, t["text"])
        q = " ".join(rules.strip_constraint_words(m) for m in msgs)
        r = engine.search(q, state, limit=5)
        out.append({"query": q, "cons": state, "ids": r["ids"], "total_hits": r["total_hits"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wands", required=True)
    ap.add_argument("--gemini-cache", required=True)
    ap.add_argument("--models", nargs="*", default=["gemini-2.5-flash"])
    ap.add_argument("--suites", nargs="*", default=list(SUITES))
    a = ap.parse_args()

    t0 = time.time()
    products = load_products(a.wands)
    labels = load_labels(a.wands)
    engine = SearchEngine(products)
    print(f"catalogue {len(products)} products, index built in {time.time() - t0:.1f}s", flush=True)

    gold_stats = {}
    used_ids: set[str] = set()
    used_pairs: set[tuple[str, str]] = set()
    for suite in a.suites:
        cases = load(SUITES[suite])
        for c in cases:
            stats = []
            for t in c["turns"]:
                lab = labels[t["qid"]]
                ne = sum(1 for p, l in lab.items() if l == "Exact" and C.satisfies(products[p], t["gold"]))
                np_ = sum(1 for p, l in lab.items() if l == "Partial" and C.satisfies(products[p], t["gold"]))
                stats.append({"n_exact": ne, "n_partial": np_})
            gold_stats[c["id"]] = stats

        systems = {"keyword": lambda c: run_keyword(engine, c), "rules": lambda c: run_rules(engine, c)}
        for m in a.models:
            client = Gemini(a.gemini_cache, m)
            agent = Agent(client, engine, PROFILES[m])
            systems[f"agent:{m}"] = (lambda ag: (lambda c: ag.run_case(c)))(agent)
        for name, fn in systems.items():
            runs = {}
            ts = time.time()
            for i, c in enumerate(cases):
                runs[c["id"]] = fn(c)
                if name.startswith("agent") and (i + 1) % 10 == 0:
                    print(f"  {suite} {name}: {i + 1}/{len(cases)} cases", flush=True)
            dump(f"results/runs/{suite}__{name.replace(':', '_')}.json",
                 {"suite": suite, "system": name, "cases": runs}, compact=True)
            print(f"{suite} {name}: done in {time.time() - ts:.1f}s", flush=True)

    # Slim data covers every run file present, so runs can be added one model at a time.
    for fn in sorted(os.listdir(os.path.join(ROOT, "results", "runs"))):
        run = load(f"results/runs/{fn}")
        cases = {c["id"]: c for c in load(SUITES[run["suite"]])}
        for cid, turns in run["cases"].items():
            for t, r in zip(cases[cid]["turns"], turns):
                ids = (r.get("final") or {}).get("ids", []) if run["system"].startswith("agent") else r["ids"]
                for pid in ids:
                    used_ids.add(pid)
                    used_pairs.add((t["qid"], pid))
    old = load("data/gold_stats.json") if os.path.exists(os.path.join(ROOT, "data/gold_stats.json")) else {}
    dump("data/gold_stats.json", {**old, **gold_stats})
    dump("data/products_slim.json", {pid: {k: products[pid][k] for k in SLIM_KEYS} for pid in sorted(used_ids, key=int)},
         compact=True)
    slim_labels: dict[str, dict[str, str]] = {}
    for qid, pid in sorted(used_pairs):
        if pid in labels.get(qid, {}):
            slim_labels.setdefault(qid, {})[pid] = labels[qid][pid]
    dump("data/labels_slim.json", slim_labels, compact=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
