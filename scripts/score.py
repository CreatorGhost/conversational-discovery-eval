"""Score the cached transcripts in results/runs/ offline. No network, no WANDS download needed.

Usage:  python3 -I scripts/score.py

Reads   data/cases*.json, data/gold_stats.json, data/products_slim.json, data/labels_slim.json, results/runs/*.json
Writes  results/summary.json      aggregate metrics per suite / system / language / turn scope
        results/per_turn.json     every turn, every system: query, filters sent, top 5, gains, violations
        results/results_table.md  the headline table in Markdown

Every turn is scored against the GOLD constraints (what the shopper asked for), not against the filters the
system sent, so a system that drops a constraint is penalised for the products that break it.
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from discovery_eval import metrics as M  # noqa: E402

SUITES = {"main": "data/cases.json", "heldout": "data/cases_heldout.json"}
SYSTEM_ORDER = ["keyword", "rules", "agent:gemini-2.5-flash", "agent:gemini-3.1-flash-lite"]
# Gemini 2.5 Flash paid-tier list price per 1M tokens (input, output) used only for a rough cost estimate.
PRICE_PER_M = {"agent:gemini-2.5-flash": (0.30, 2.50)}
BOOT_N = 2000
BOOT_SEED = 7


def load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def r4(x):
    return None if x is None else round(x, 4)


def load_runs():
    runs = {}
    d = os.path.join(ROOT, "results", "runs")
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            run = load(f"results/runs/{fn}")
            runs[(run["suite"], run["system"])] = run["cases"]
    return runs


def turn_row(system, rec, turn, lab, products, stats):
    """Score one system on one turn."""
    is_agent = system.startswith("agent")
    if is_agent:
        final = rec.get("final")
        ids = final["ids"] if final else []
        sent = final["cons"] if final else None
        query = final["query"] if final else None
        failed = sum(1 for c in rec["calls"] if not c["valid"])
    else:
        ids, sent, query, failed = rec["ids"], rec["cons"], rec["query"], 0
    s = M.score_turn(ids, lab, products, turn["gold"], stats["n_exact"], stats["n_partial"])
    row = {
        "query": query, "sent": sent, "ids": ids, "gains": s["gains"],
        "ndcg": r4(s["ndcg@5"]), "hit": s["hit@5"], "viol": s["violations@5"], "unver": s["unverifiable@5"],
        "judged": r4(s["judged@5"]), "empty": s["empty"],
        "state_ok": sent is not None and M.state_matches(sent, turn["gold"]),
        "diff": M.state_diff(sent, turn["gold"]) if sent is not None else None,
    }
    if is_agent:
        row.update(failed_calls=failed, no_search=rec.get("final") is None, llm_calls=rec["llm_calls"],
                   latency_ms=rec["latency_ms"], prompt_tokens=rec["prompt_tokens"],
                   output_tokens=rec["output_tokens"], errors=rec["errors"], reply=rec["reply"],
                   n_searches=rec.get("searches", 0),
                   call_errors=[c.get("error") for c in rec["calls"] if not c["valid"]],
                   elevate=(rec.get("final") or {}).get("elevate"))
    return row


def aggregate(rows, system):
    if not rows:
        return None
    out = {
        "turns": len(rows),
        "ndcg@5": r4(M.mean(r["ndcg"] for r in rows)),
        "hit@5": r4(M.mean(r["hit"] for r in rows)),
        "violations_per_turn": r4(M.mean(r["viol"] for r in rows)),
        "turns_with_violation": sum(1 for r in rows if r["viol"]),
        "unverifiable_per_turn": r4(M.mean(r["unver"] for r in rows)),
        "judged@5": r4(M.mean(r["judged"] for r in rows)),
        "empty_turns": sum(1 for r in rows if r["empty"]),
        "state_exact": sum(1 for r in rows if r["state_ok"]),
        # Filter errors split by kind: a filter the shopper never asked for vs one missed or got wrong.
        "turns_with_invented_filter": sum(1 for r in rows if r["diff"] and r["diff"]["extra"]),
        "turns_with_missed_or_wrong_filter": sum(1 for r in rows if r["diff"] is None or r["diff"]["missing"]
                                                 or r["diff"]["wrong"]),
    }
    out["state_accuracy"] = r4(out["state_exact"] / len(rows))
    if system.startswith("agent"):
        lat = [r["latency_ms"] for r in rows]
        out.update(
            failed_tool_calls=sum(r["failed_calls"] for r in rows),
            turns_without_valid_search=sum(1 for r in rows if r["no_search"]),
            turns_with_api_error=sum(1 for r in rows if r["errors"]),
            llm_calls=sum(r["llm_calls"] for r in rows),
            searches=sum(r["n_searches"] for r in rows),
            latency_ms_p50=r4(M.percentile(lat, 0.5)), latency_ms_p90=r4(M.percentile(lat, 0.9)),
            latency_ms_max=max(lat),
            prompt_tokens_per_turn=r4(M.mean(r["prompt_tokens"] for r in rows)),
            output_tokens_per_turn=r4(M.mean(r["output_tokens"] for r in rows)),
        )
        if system in PRICE_PER_M:
            pin, pout = PRICE_PER_M[system]
            usd = sum(r["prompt_tokens"] * pin + r["output_tokens"] * pout for r in rows) / 1e6
            out["est_usd_per_1000_turns"] = r4(usd / len(rows) * 1000)
    return out


def paired_bootstrap(case_rows_a, case_rows_b, key="ndcg"):
    """Case-level paired bootstrap of mean(a) - mean(b) over turns. Returns (diff, lo95, hi95)."""
    cases = sorted(set(case_rows_a) & set(case_rows_b))
    diffs = {c: [ra[key] - rb[key] for ra, rb in zip(case_rows_a[c], case_rows_b[c])] for c in cases}

    def stat(sample):
        xs = [d for c in sample for d in diffs[c]]
        return sum(xs) / len(xs)

    rng = random.Random(BOOT_SEED)
    boots = sorted(stat([rng.choice(cases) for _ in cases]) for _ in range(BOOT_N))
    return r4(stat(cases)), r4(boots[int(0.025 * BOOT_N)]), r4(boots[int(0.975 * BOOT_N) - 1])


def compute():
    products = load("data/products_slim.json")
    labels = load("data/labels_slim.json")
    gold_stats = load("data/gold_stats.json")
    runs = load_runs()
    systems = [s for s in SYSTEM_ORDER if any(k[1] == s for k in runs)]
    per_turn = []
    summary = {"systems": systems, "suites": {}}
    for suite, path in SUITES.items():
        cases = load(path)
        rows = {s: [] for s in systems if (suite, s) in runs}
        by_case = {s: {} for s in rows}
        for c in cases:
            n = len(c["turns"])
            for i, t in enumerate(c["turns"]):
                lab = labels.get(t["qid"], {})
                st = gold_stats[c["id"]][i]
                entry = {"suite": suite, "case": c["id"], "turn": i + 1, "n_turns": n, "lang": c["lang"],
                         "tags": c["tags"], "text": t["text"], "qid": t["qid"], "gold": t["gold"],
                         "n_exact": st["n_exact"], "n_partial": st["n_partial"], "systems": {}}
                for s in rows:
                    row = turn_row(s, runs[(suite, s)][c["id"]][i], t, lab, products, st)
                    entry["systems"][s] = row
                    meta = dict(row, lang=c["lang"], tags=c["tags"], final=(i == n - 1), constrained=bool(t["gold"]))
                    rows[s].append(meta)
                    by_case[s].setdefault(c["id"], []).append(meta)
                per_turn.append(entry)
        su = {"cases": {"en": sum(1 for c in cases if c["lang"] == "en"),
                        "sv": sum(1 for c in cases if c["lang"] == "sv")},
              "turns": {"en": sum(len(c["turns"]) for c in cases if c["lang"] == "en"),
                        "sv": sum(len(c["turns"]) for c in cases if c["lang"] == "sv")},
              "by_system": {}}
        for s, rs in rows.items():
            d = {}
            for lang in ("en", "sv", "all"):
                sel = [r for r in rs if lang == "all" or r["lang"] == lang]
                d[lang] = {"all_turns": aggregate(sel, s),
                           "constrained_turns": aggregate([r for r in sel if r["constrained"]], s),
                           "final_turns": aggregate([r for r in sel if r["final"]], s)}
            tags = sorted({t for r in rs for t in r["tags"]})
            d["en_by_tag"] = {tg: aggregate([r for r in rs if r["lang"] == "en" and tg in r["tags"]], s)
                              for tg in tags}
            su["by_system"][s] = d
        # Paired comparisons of every agent against each baseline, English turns, case-level bootstrap.
        comps = {}
        for a in [s for s in rows if s.startswith("agent")]:
            for b in [s for s in rows if not s.startswith("agent")]:
                for lang in ("en", "sv"):
                    ca = {k: v for k, v in by_case[a].items() if v[0]["lang"] == lang}
                    cb = {k: v for k, v in by_case[b].items() if v[0]["lang"] == lang}
                    if not ca:
                        continue
                    pa = [r for v in ca.values() for r in v]
                    pb = [r for v in cb.values() for r in v]
                    diff, lo, hi = paired_bootstrap(ca, cb)
                    comps[f"{a} vs {b} [{lang}]"] = {
                        "ndcg_diff": diff, "ci95": [lo, hi],
                        "turns_better": sum(1 for x, y in zip(pa, pb) if x["ndcg"] > y["ndcg"] + 1e-9),
                        "turns_worse": sum(1 for x, y in zip(pa, pb) if x["ndcg"] < y["ndcg"] - 1e-9),
                        "turns_tied": sum(1 for x, y in zip(pa, pb) if abs(x["ndcg"] - y["ndcg"]) <= 1e-9),
                    }
        su["comparisons"] = comps
        summary["suites"][suite] = su
    return summary, per_turn


def fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{x * 100:.0f}%" if pct else f"{x:.3f}"


def table_md(summary):
    lines = []
    for suite, su in summary["suites"].items():
        for lang in ("en", "sv"):
            if not su["cases"][lang]:
                continue
            lines.append(f"### {suite} suite, {'English' if lang == 'en' else 'Swedish'} "
                         f"({su['cases'][lang]} cases, {su['turns'][lang]} turns)\n")
            lines.append("| system | nDCG@5 | hit@5 | violations / turn | turns with a violation | filters exactly right "
                         "| failed tool calls | latency p50 / p90 |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for s, d in su["by_system"].items():
                a = d[lang]["all_turns"]
                lat = (f"{a['latency_ms_p50'] / 1000:.1f} s / {a['latency_ms_p90'] / 1000:.1f} s"
                       if "latency_ms_p50" in a else "-")
                lines.append(f"| {s} | {fmt(a['ndcg@5'])} | {fmt(a['hit@5'], True)} | {a['violations_per_turn']:.2f} "
                             f"| {a['turns_with_violation']}/{a['turns']} | {a['state_exact']}/{a['turns']} "
                             f"| {a.get('failed_tool_calls', '-')} | {lat} |")
            lines.append("")
    return "\n".join(lines)


def main():
    summary, per_turn = compute()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(ROOT, "results", "per_turn.json"), "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(e, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                                     for e in per_turn) + "\n]\n")
    with open(os.path.join(ROOT, "results", "results_table.md"), "w", encoding="utf-8") as f:
        f.write(table_md(summary))
    print(table_md(summary))


if __name__ == "__main__":
    main()
