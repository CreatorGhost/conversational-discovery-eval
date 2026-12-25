"""Render docs/index.html (one static page, inline CSS, no scripts, no external assets) from results/*.json.

Usage: python3 -I scripts/build_site.py      (offline; run scripts/score.py first)
"""
from __future__ import annotations

import html
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from discovery_eval import constraints as C  # noqa: E402
from discovery_eval.agent import TOOL  # noqa: E402

AGENT = "agent:gemini-2.5-flash"
LABEL = {"keyword": "Keyword search (BM25, no filters)", "rules": "Rule parser + filters",
         "agent:gemini-2.5-flash": "LLM agent (Gemini 2.5 Flash)",
         "agent:gemini-3.1-flash-lite": "LLM agent (Gemini 3.1 Flash-Lite)"}
SHORT = {"keyword": "keyword", "rules": "rules", "agent:gemini-2.5-flash": "agent 2.5F",
         "agent:gemini-3.1-flash-lite": "agent 3.1FL"}
COLS = {"keyword": "#9aa5b1", "rules": "#e08a1e", "agent:gemini-2.5-flash": "#1f5fbf",
        "agent:gemini-3.1-flash-lite": "#2a9d6f"}


def load(rel, default=None):
    p = os.path.join(ROOT, rel)
    if default is not None and not os.path.exists(p):
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def f2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def secs(ms) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def chart(by_sys: dict, systems: list[str], lang: str) -> str:
    """Grouped horizontal bars: nDCG@5 and hit@5 (0..1) plus violations per turn (0..5 scale)."""
    mets = [("ndcg@5", "nDCG@5", 1.0), ("hit@5", "hit@5", 1.0), ("violations_per_turn", "rule-breaking products in top 5", 5.0)]
    lw, bw, step, bh = 250, 420, 13, 10
    row_h = step * len(mets) + 12
    h = 34 + row_h * len(systems)
    out = [f'<svg viewBox="0 0 {lw + bw + 70} {h}" role="img" aria-label="Scoreboard chart" class="chart">']
    shades = ["#1f5fbf", "#7aa7e8", "#b3261e"]
    for i, (_, name, _) in enumerate(mets):
        x = lw + i * 140
        out.append(f'<rect x="{x}" y="4" width="11" height="11" fill="{shades[i]}"/>'
                   f'<text x="{x + 15}" y="14" class="lg">{esc(name)}</text>')
    for r, s in enumerate(systems):
        a = by_sys[s][lang]["all_turns"]
        y0 = 28 + r * row_h
        out.append(f'<text x="{lw - 8}" y="{y0 + row_h / 2}" text-anchor="end" class="sys">{esc(LABEL[s])}</text>')
        for i, (k, name, scale) in enumerate(mets):
            v = a[k] or 0
            y = y0 + i * step
            w = v / scale * bw
            out.append(f'<rect x="{lw}" y="{y}" width="{w:.1f}" height="{bh}" fill="{shades[i]}">'
                       f'<title>{esc(LABEL[s])}: {esc(name)} = {v:.3f}</title></rect>'
                       f'<text x="{lw + w + 4:.1f}" y="{y + 9}" class="val">{v:.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def score_table(su: dict, systems: list[str], lang: str, scope: str = "all_turns") -> str:
    rows = []
    for s in [x for x in systems if x in su["by_system"]]:
        a = su["by_system"][s][lang][scope]
        ag = "failed_tool_calls" in a
        rows.append(
            f"<tr><td>{esc(LABEL[s])}</td><td>{f2(a['ndcg@5'])}</td><td>{pct(a['hit@5'])}</td>"
            f"<td>{a['violations_per_turn']:.2f}</td><td>{a['turns_with_violation']}/{a['turns']}</td>"
            f"<td>{a['state_exact']}/{a['turns']}</td><td>{pct(a['judged@5'])}</td>"
            f"<td>{a['failed_tool_calls'] if ag else '-'}</td>"
            f"<td>{secs(a['latency_ms_p50']) + ' / ' + secs(a['latency_ms_p90']) if ag else '-'}</td></tr>")
    return ("<table class='score'><thead><tr><th>System</th><th>nDCG@5</th><th>hit@5</th><th>Rule-breaking "
            "products per top 5</th><th>Turns with any</th><th>Filters exactly right</th><th>Top 5 labelled</th>"
            "<th>Failed tool calls</th><th>Latency p50 / p90 per turn</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def tag_table(su: dict, systems: list[str]) -> str:
    tags = sorted(t for t, v in su["by_system"][systems[0]]["en_by_tag"].items() if v)
    head = "".join(f"<th>{esc(SHORT[s])}</th>" for s in systems)
    rows = []
    for t in tags:
        n = su["by_system"][systems[0]]["en_by_tag"][t]["turns"]
        cells = "".join(f"<td>{f2(su['by_system'][s]['en_by_tag'][t]['ndcg@5'])} "
                        f"<span class='sub'>({su['by_system'][s]['en_by_tag'][t]['state_exact']}/{n})</span></td>"
                        for s in systems)
        rows.append(f"<tr><td>{esc(t)}</td><td>{n}</td>{cells}</tr>")
    return (f"<table class='score'><thead><tr><th>Tag</th><th>Turns</th>{head}</tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def comp_table(su: dict) -> str:
    rows = []
    for k, v in su["comparisons"].items():
        a, rest = k.split(" vs ")
        b, lang = rest.split(" [")
        rows.append(f"<tr><td>{esc(LABEL[a])} minus {esc(SHORT[b])}, {'English' if lang[:2] == 'en' else 'Swedish'}"
                    f"</td><td>{v['ndcg_diff']:+.3f}</td><td>[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]</td>"
                    f"<td>{v['turns_better']} / {v['turns_worse']} / {v['turns_tied']}</td></tr>")
    return ("<table class='score'><thead><tr><th>Paired comparison (nDCG@5, all turns)</th><th>Difference</th>"
            "<th>95% bootstrap interval</th><th>Turns better / worse / tied</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def headline(summary: dict) -> tuple[str, str]:
    su = summary["suites"]["main"]
    n_c, n_t = su["cases"]["en"], su["turns"]["en"]
    a = su["by_system"][AGENT]["en"]["all_turns"]
    k = su["by_system"]["keyword"]["en"]["all_turns"]
    r = su["by_system"]["rules"]["en"]["all_turns"]
    vs_rules = "above" if a["ndcg@5"] > r["ndcg@5"] else "below"
    first = (f"On {n_c} hand-written English multi-turn shopping conversations ({n_t} turns) over the public WANDS "
             f"furniture catalogue, a Gemini 2.5 Flash agent that turns each message into a filtered search call "
             f"scored nDCG@5 {a['ndcg@5']:.2f} against {k['ndcg@5']:.2f} for plain keyword search "
             f"(rule-breaking products in the top 5: {a['violations_per_turn']:.2f} vs "
             f"{k['violations_per_turn']:.2f} per turn) and came out slightly {vs_rules} a hand-written rule parser "
             f"tuned on these same cases ({r['ndcg@5']:.2f}), but it added filters the shopper never asked for on "
             f"{a['turns_with_invented_filter']} of {n_t} turns.")
    h = summary["suites"].get("heldout")
    second = ""
    if h and AGENT in h["by_system"]:
        ha, hk, hr = (h["by_system"][s]["en"]["all_turns"] for s in (AGENT, "keyword", "rules"))
        second = (f"On {h['cases']['en']} reworded held-out conversations ({h['turns']['en']} turns) written after "
                  f"the rules were frozen, the agent scored {ha['ndcg@5']:.2f}, the rules {hr['ndcg@5']:.2f} and "
                  f"keyword search {hk['ndcg@5']:.2f}; the agent sent exactly the right filters on "
                  f"{ha['state_exact']}/{ha['turns']} turns against {hr['state_exact']}/{hr['turns']} for the rules.")
    return first, second


def cons_html(c) -> str:
    if c is None:
        return "<span class='bad'>no valid search</span>"
    return esc(C.describe(c))


def per_turn_html(per_turn: list[dict], systems: list[str]) -> str:
    out = []
    by_case: dict[tuple, list] = {}
    for e in per_turn:
        by_case.setdefault((e["suite"], e["case"]), []).append(e)
    all_systems = systems
    for (suite, cid), turns in by_case.items():
        systems = [s for s in all_systems if s in turns[0]["systems"]]
        head = "".join(f"<th>{esc(SHORT[s])}</th>" for s in systems)
        ag_ok = all(t["systems"].get(AGENT, {}).get("state_ok", True) for t in turns)
        mark = "" if ag_ok else " <span class='bad'>agent filters wrong on a turn</span>"
        rows = []
        for t in turns:
            cells = []
            for s in systems:
                r = t["systems"][s]
                st = "" if r["state_ok"] else " <span class='bad'>&#10007;</span>"
                v = f" <span class='bad'>{r['viol']}&#9888;</span>" if r["viol"] else ""
                extra = ""
                if s.startswith("agent") and not r["state_ok"]:
                    extra = f"<div class='sub'>sent: {cons_html(r['sent'])}</div>"
                if s.startswith("agent") and r.get("failed_calls"):
                    extra += f"<div class='sub bad'>{r['failed_calls']} failed call(s)</div>"
                cells.append(f"<td>{r['ndcg']:.2f}{v}{st}{extra}</td>")
            ag = t["systems"].get(AGENT, {})
            el = f"<div class='el'>{esc(ag['elevate'])}</div>" if ag.get("elevate") else ""
            rows.append(f"<tr><td>{t['turn']}</td><td>{esc(t['text'])}{el}</td><td>{cons_html(t['gold'])}</td>"
                        + "".join(cells) + "</tr>")
        out.append(f"<details><summary><b>{esc(cid)}</b> <span class='sub'>{esc(suite)}, {esc(t['lang'])}, "
                   f"{esc(', '.join(t['tags']))}</span>{mark}</summary><table><thead><tr><th>#</th>"
                   f"<th>Shopper message <span class='sub'>(agent's last search as storefront-style params)</span></th>"
                   f"<th>Gold filters</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></details>")
    return "".join(out)


def main() -> None:
    summary = load("results/summary.json")
    per_turn = load("results/per_turn.json")
    meta = load("data/meta.json")["dataset"]
    notes = load("data/failure_notes.json", default=[])
    systems = summary["systems"]
    main_su = summary["suites"]["main"]
    held = summary["suites"]["heldout"]
    first, second = headline(summary)
    a = main_su["by_system"][AGENT]["en"]["all_turns"]
    ae = main_su["by_system"][AGENT]["en"]["all_turns"]
    k = main_su["by_system"]["keyword"]["en"]["all_turns"]
    r = main_su["by_system"]["rules"]["en"]["all_turns"]
    ha = held["by_system"][AGENT]["en"]["all_turns"]
    hr = held["by_system"]["rules"]["en"]["all_turns"]
    tot_turns = sum(su["turns"]["en"] + su["turns"]["sv"] for su in summary["suites"].values())
    tot_failed0 = sum(su["by_system"][AGENT]["all"]["all_turns"]["failed_tool_calls"] for su in summary["suites"].values())
    tot_calls = tot_failed0 + sum(su["by_system"][AGENT]["all"]["all_turns"]["searches"] for su in summary["suites"].values())
    tot_failed = sum(su["by_system"][AGENT]["all"]["all_turns"]["failed_tool_calls"] for su in summary["suites"].values())
    sv = main_su["by_system"]
    lite_html = ""
    if "agent:gemini-3.1-flash-lite" in sv:
        lt = sv["agent:gemini-3.1-flash-lite"]["en"]["all_turns"]
        lite_html = (f"<p>Gemini 3.1 Flash-Lite on the {lt['turns']} English main-set turns: p50 {secs(lt['latency_ms_p50'])}, "
                     f"p90 {secs(lt['latency_ms_p90'])} per turn (2.5 Flash: {secs(ae['latency_ms_p50'])}, "
                     f"{secs(ae['latency_ms_p90'])}), slowest turn {secs(lt['latency_ms_max'])}; "
                     f"{lt['prompt_tokens_per_turn']:,.0f} prompt tokens per turn; nDCG@5 {f2(lt['ndcg@5'])} against "
                     f"{f2(ae['ndcg@5'])}; filters exactly right {lt['state_exact']}/{lt['turns']} against "
                     f"{ae['state_exact']}/{ae['turns']}. The cheaper model halves the median wait but not the tail.</p>")

    notes_html = "".join(
        f"<li><b>{esc(n['title'])}.</b> {esc(n['text'])}"
        + (f" <span class='sub'>(cases: {esc(', '.join(n['cases']))})</span>" if n.get("cases") else "") + "</li>"
        for n in notes)
    params = TOOL["parameters"]["properties"]
    tool_rows = "".join(f"<tr><td><code>{esc(p)}</code></td><td>{esc(m)}</td></tr>" for p, m in [
        ("query", "q"), ("colors / exclude_colors", "f.color=v1|v2 (exclusion rendered as the complement)"),
        ("materials / exclude_materials", "f.material=v1|v2 (same)"),
        ("max_width_inches / min_width_inches", "f.width.max / f.width.min"), ("min_rating", "f.rating.min")]
        if p.split(" / ")[0] in params)
    sv_rows = "".join(
        f"<tr><td>{esc(LABEL[s])}</td><td>{f2(sv[s]['sv']['all_turns']['ndcg@5'])}</td>"
        f"<td>{sv[s]['sv']['all_turns']['state_exact']}/{sv[s]['sv']['all_turns']['turns']}</td></tr>"
        for s in systems)

    page = f"""<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Conversational product discovery eval: LLM agent vs keyword search with filters</title>
<style>
:root{{--fg:#16202c;--mut:#5b6775;--bd:#dde3ea;--ok:#1d7a4f;--bad:#b3261e}}
body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--fg);background:#fff;margin:0}}
main{{max-width:1120px;margin:0 auto;padding:24px 18px 60px}}
h1{{font-size:25px;margin:0 0 6px}} h2{{font-size:19px;margin:34px 0 8px;border-bottom:1px solid var(--bd);padding-bottom:4px}}
.lead{{font-size:16.5px;margin:0 0 10px}} .mut{{color:var(--mut)}}
.kpis{{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}}
.kpi{{border:1px solid var(--bd);border-radius:8px;padding:10px 14px;min-width:200px;flex:1}}
.kpi b{{display:block;font-size:21px}} .kpi span{{color:var(--mut);font-size:13px}}
.chart{{width:100%;max-width:760px;height:auto}} .chart .sys{{font-size:12px;fill:var(--fg)}}
.chart .val,.chart .lg{{font-size:11px;fill:var(--mut)}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;margin:6px 0}}
th,td{{border-bottom:1px solid var(--bd);padding:5px 6px;vertical-align:top;text-align:left}}
th{{background:#f5f7fa}} table.score td:not(:first-child){{white-space:nowrap}}
.sub{{color:var(--mut);font-size:12px}} .ok{{color:var(--ok)}} .bad{{color:var(--bad)}}
.el{{font:11.5px/1.35 ui-monospace,Menlo,Consolas,monospace;color:var(--mut);word-break:break-all;margin-top:2px}}
code{{font:12.5px ui-monospace,Menlo,Consolas,monospace;background:#f5f7fa;padding:0 3px}}
.note{{background:#f5f7fa;border-left:3px solid #e08a1e;padding:8px 12px;font-size:14px}}
details{{border-bottom:1px solid var(--bd);padding:4px 0}} summary{{cursor:pointer}}
footer{{color:var(--mut);font-size:13px;margin-top:40px}}
</style></head><body><main>
<h1>Conversational product discovery: an LLM agent vs keyword search with filters</h1>
<p class="lead"><b>{esc(first)}</b></p>
<p class="lead">{esc(second)}</p>
<p class="note"><b>Caveats.</b> One person wrote the cases, the gold filters and the rule parser, and the rules were
debugged on the main cases, so the rule score there is an optimistic upper bound; the held-out set is the fairer test.
Relevance labels come from WANDS (human-labelled by Wayfair); whether a product meets a filter comes from its catalogue
attributes, and products lacking the attribute get no credit. WANDS has no prices, so numeric filters are tested on
width and rating, not price. The catalogue is English, so the Swedish cases are reported separately. Small sample:
treat differences under about 0.05 nDCG as noise (see the intervals below). Built on public data, not affiliated with
Voyado or Wayfair.</p>

<div class="kpis">
<div class="kpi"><b>{f2(k['ndcg@5'])} / {f2(r['ndcg@5'])} / {f2(ae['ndcg@5'])}</b><span>nDCG@5, English main set: keyword / rules / agent</span></div>
<div class="kpi"><b>{k['violations_per_turn']:.2f} &rarr; {ae['violations_per_turn']:.2f}</b><span>rule-breaking products in the top 5 per turn, keyword &rarr; agent</span></div>
<div class="kpi"><b>{hr['state_exact']}/{hr['turns']} vs {ha['state_exact']}/{ha['turns']}</b><span>held-out turns with exactly the right filters: rules vs agent</span></div>
<div class="kpi"><b>{tot_failed} of {tot_calls}</b><span>Gemini 2.5 Flash tool calls rejected, by the schema check or the 2-searches-per-turn budget ({tot_turns} turns, both suites)</span></div>
<div class="kpi"><b>{secs(a['latency_ms_p50'])} / {secs(a['latency_ms_p90'])}</b><span>Gemini 2.5 Flash latency per turn, p50 / p90, English main set ({a['llm_calls'] / a['turns']:.1f} model calls per turn)</span></div>
</div>

<h2>What is being compared</h2>
<p>A shopper types a few messages in a row ("a dresser" &rarr; "in white" &rarr; "no wider than 40 inches" &rarr;
"actually grey is fine too"). After every message each system runs one search over the same
{meta['products']:,}-product catalogue, through the same BM25 engine with the same hard filters, and its top 5
is scored. The only difference is how the conversation becomes a search request:</p>
<ul>
<li><b>Keyword search</b>: every message so far, concatenated, as the query; no filters. What a plain search box does with a chat transcript.</li>
<li><b>Rule parser</b>: hand-written English regexes for colours, materials, negation ("anything but black"), widths in in/cm/ft, star ratings, "too", "forget the gold"; keeps state across turns.</li>
<li><b>LLM agent</b>: Gemini 2.5 Flash with one function, <code>search_products(query, colors, exclude_colors, materials, exclude_materials, max_width_inches, min_width_inches, min_rating)</code>, called once per message with the full current request. Arguments are schema-checked; a rejected call is counted as failed and the model may retry. Temperature 0, no thinking budget.</li>
<li><b>Same agent, Gemini 3.1 Flash-Lite</b> (thinking set to minimal), on the main set only, to see what a cheaper, faster model gives up.</li>
</ul>
<p>Scoring per turn: nDCG@5 with WANDS labels (Exact = 2, Partial = 1), where a product only earns its gain if it
verifiably meets the shopper's constraints at that point in the conversation; hit@5 = an Exact, constraint-meeting product in the top 5;
"rule-breaking products" = top-5 products whose attributes contradict a constraint; "filters exactly right" = the
filters sent equal the gold filters (width within 0.6 in).</p>

<h2>Scoreboard: main set, English ({main_su['cases']['en']} cases, {main_su['turns']['en']} turns)</h2>
{chart(main_su['by_system'], systems, 'en')}
{score_table(main_su, systems, 'en')}
<h3>Only the turns that carry a constraint</h3>
{score_table(main_su, systems, 'en', 'constrained_turns')}

<h2>Held-out paraphrases, English ({held['cases']['en']} cases, {held['turns']['en']} turns)</h2>
<p>Written after the rule parser was frozen, with phrasings it had not been debugged on ("I'd like to steer clear of black",
"the wall is only 3 feet long", "glass is a no-go, I have cats"). This is the fairer comparison of rules against the agent.</p>
{score_table(held, systems, 'en')}

<h2>How sure are these differences?</h2>
{comp_table(main_su)}
{comp_table(held)}
<p class="sub">Paired bootstrap over conversations (2,000 resamples, fixed seed): each resample draws whole cases with
replacement and recomputes the mean per-turn difference.</p>

<h2>By kind of request (main set, English)</h2>
<p class="sub">nDCG@5 per tag; in brackets, turns with exactly the right filters. A turn can carry several tags.</p>
{tag_table(main_su, systems)}

<h2>Where the agent is worse, and other failures</h2>
<ul>{notes_html}</ul>

<h2>Swedish shoppers, English catalogue</h2>
<p>{main_su['cases']['sv'] + held['cases']['sv']} short Swedish conversations. Keyword search and the English rules
cannot read Swedish at all against an English catalogue, so this mostly shows that the agent translates; a real
Swedish store would index Swedish text and the gap would be smaller.</p>
<table class='score'><thead><tr><th>System (main set, Swedish, {main_su['turns']['sv']} turns)</th><th>nDCG@5</th><th>Filters exactly right</th></tr></thead><tbody>{sv_rows}</tbody></table>

<h2>Latency and cost</h2>
<p>Gemini 2.5 Flash on the {a['turns']} English main-set turns: {a['llm_calls'] / a['turns']:.2f} model calls per turn (one to pick the search, one to
write the reply), p50 {secs(a['latency_ms_p50'])}, p90 {secs(a['latency_ms_p90'])} per turn measured end to end against the public API from
one machine, about {a['prompt_tokens_per_turn']:,.0f} prompt and {a['output_tokens_per_turn']:,.0f} output tokens per turn. At the
public list price (USD 0.30 / 2.50 per million input / output tokens) that is roughly USD {a.get('est_usd_per_1000_turns', 0):.2f} per
1,000 turns. The search itself takes milliseconds; the time is the two model calls. A storefront could show the results as soon as
the first call returns and stream the reply, or skip the reply call entirely.</p>

{lite_html}

<h2>Mapping to a storefront search API</h2>
<p>The tool arguments map one-to-one onto the documented Voyado Elevate storefront query parameters (value facets
<code>f.[id]=v1|v2</code>, ranges <code>f.[id].min</code> / <code>f.[id].max</code>). Each agent turn below shows the request as such a
parameter string. It is illustration only: nothing is sent to any real store, and the facet ids are this project's own.</p>
<table class='score'><thead><tr><th>Tool argument</th><th>Storefront-style parameter</th></tr></thead><tbody>{tool_rows}</tbody></table>

<h2>Every conversation</h2>
<p class="sub">Cells: nDCG@5, then <span class="bad">N&#9888;</span> = rule-breaking products in the top 5 and
<span class="bad">&#10007;</span> = filters not exactly right. Cases marked in red have at least one turn where the agent's filters were wrong.</p>
{per_turn_html(per_turn, systems)}

<footer>Code and data: <a href="https://github.com/CreatorGhost/conversational-discovery-eval">github.com/CreatorGhost/conversational-discovery-eval</a>. Built on public data, not affiliated with Voyado or Wayfair. Catalogue and relevance labels: WANDS (Wayfair
ANnotation DataSet, MIT licence), commit {esc(meta['commit'][:10])}. The repository keeps only the attributes of products that some
system returned, plus the scripts that rebuild everything from the pinned download. Run date {esc(meta['fetched'])}. Model:
gemini-2.5-flash via the public Gemini API. MIT licence.</footer>
</main></body></html>"""
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    with open(os.path.join(ROOT, "docs", "index.html"), "w", encoding="utf-8") as fh:
        fh.write(page)
    print("docs/index.html", len(page.encode()), "bytes")


if __name__ == "__main__":
    main()
