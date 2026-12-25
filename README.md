# conversational-discovery-eval

On 51 hand-written English multi-turn shopping conversations (149 turns) over the public WANDS furniture catalogue, a Gemini 2.5 Flash agent that turns each message into a filtered search call scored nDCG@5 0.83 against 0.48 for plain keyword search (0 vs 1.38 rule-breaking products per top 5) and came out slightly above a hand-written rule parser tuned on these same cases (0.77), but it added filters the shopper never asked for on 10 of 149 turns.

> Built on public data, not affiliated with Voyado or Wayfair. One person wrote the cases, the gold filters and the rule parser, and the rules were debugged on the main cases. WANDS has no prices, so numeric filters are tested on width and rating.

The page `docs/index.html` (static, no scripts) has the scoreboard, paired confidence intervals, a per-tag breakdown, the failure analysis and every conversation turn by turn, with the agent's search rendered as storefront-style query parameters.

## The question

A shopper types several messages in a row: "a dresser" -> "in white" -> "no wider than 40 inches" -> "actually grey is fine too". After each message a search runs. How much better is the result list if an LLM turns the conversation so far into a search request with hard filters, compared with (a) sending the chat text to a keyword search box and (b) a rule-based parser? And what does it cost in latency and failure modes?

All three systems use **the same BM25 engine and the same hard filters** over the same 42,994 products. The only difference is how the conversation becomes a request:

| System | How the conversation becomes a request |
|---|---|
| `keyword` | every message so far, concatenated, as the query; no filters |
| `rules` | hand-written English regexes for colours, materials, negation, widths in in/cm/ft, star ratings, "too", "forget the gold"; stateful across turns (`discovery_eval/rules.py`) |
| `agent:gemini-2.5-flash` | Gemini function calling with one tool, `search_products(query, colors, exclude_colors, materials, exclude_materials, max_width_inches, min_width_inches, min_rating)`, called with the full current request on every message; arguments are schema-checked, rejected calls are counted and answered with the error; temperature 0, no thinking budget (`discovery_eval/agent.py`) |
| `agent:gemini-3.1-flash-lite` | same agent, cheaper model, main set only, for the latency / quality trade-off |

## Results (measured, `results/summary.json`)

See `results/results_table.md` for every suite and language. English turns:

**Main set, 51 conversations, 149 turns (the rules were tuned on these)**

| System | nDCG@5 | hit@5 | Rule-breaking products per top 5 | Filters exactly right | Invented a filter | Failed tool calls | Latency p50 / p90 |
|---|---|---|---|---|---|---|---|
| keyword | 0.48 | 71% | 1.38 | 43/149 | 0 | - | - |
| rules | 0.77 | 98% | 0.00 | 149/149 | 0 | - | - |
| agent, Gemini 2.5 Flash | 0.83 | 96% | 0.00 | 138/149 | 10 | 2 | 3.3 s / 6.6 s |
| agent, Gemini 3.1 Flash-Lite | 0.79 | 95% | 0.01 | 144/149 | 4 | 0 | 1.6 s / 7.9 s |

**Held-out paraphrases, 18 conversations, 53 turns (written after the rules were frozen)**

| System | nDCG@5 | hit@5 | Rule-breaking products per top 5 | Filters exactly right | Invented a filter | Failed tool calls | Latency p50 / p90 |
|---|---|---|---|---|---|---|---|
| keyword | 0.44 | 64% | 1.49 | 16/53 | 0 | - | - |
| rules | 0.51 | 75% | 0.70 | 34/53 | 7 | - | - |
| agent, Gemini 2.5 Flash | 0.76 | 92% | 0.00 | 52/53 | 1 | 0 | 3.3 s / 5.3 s |

Main findings:

- **Filters do most of the work against keyword search.** Keyword search returns products that break a stated constraint on half the turns; the rules and Gemini 2.5 Flash return none (by construction, when their filters are right), and Flash-Lite returns 2 on one turn where it dropped a constraint.
- **Against the rule parser, the main-set gap is small and mostly comes from the query, not the filters.** The tuned rules get every main-set filter right; on the 97 constrained turns where both systems sent the right filters, the agent still scores 0.82 against 0.77, because its English product-type query is cleaner than the chat text with filter words removed. Paired bootstrap interval for agent minus rules on the main set: [+0.01, +0.10].
- **On held-out phrasings the rules break and the agent does not.** On 18 reworded conversations written after the rules were frozen: filters exactly right 52/53 (agent) against 34/53 (rules); nDCG@5 0.76 against 0.51.
- **Where the agent is worse:** it over-trims queries ("office chair that's good for long days at the computer" -> "office chair"), it invents filters ("small" -> max width 24 in), and once its reply claimed a fabric filter it had not applied. It is worse than the rules on 17 of 149 main-set turns and worse than keyword search on 8. Details with case ids: `data/failure_notes.json`.
- **Tool calls are reliable:** 2 rejected out of 235 (both for exceeding the 2-searches-per-turn budget), none for bad arguments.
- **The cheaper model trades the other way.** Gemini 3.1 Flash-Lite sent the right filters more often (144/149, it invented fewer) but scored lower (0.79), because its longer queries matched worse; its median latency was half (1.6 s) but its tail was worse (p90 7.9 s, slowest turn 118 s).
- **Latency is the cost.** About 2 model calls per turn (pick the search, write the reply), p50 3.3 s per turn end to end on the public API, roughly 3.8k prompt tokens per turn. The reply call is avoidable: results can be shown as soon as the first call returns.

How to read the numbers:

- Keyword search sends no filters, so its "filters exactly right" count is just the turns with no constraint yet.
- nDCG@5 uses the WANDS human labels (Exact = 2, Partial = 1). A product only earns its gain if it **verifiably** meets the shopper's constraints at that turn; a product that lacks the attribute (no colour listed, say) earns nothing.
- "Rule-breaking products" are top-5 products whose catalogue attributes contradict a constraint. "Filters exactly right" compares the filters sent with the gold filters (widths within 0.6 in, so 100 cm = 39.37 in is fine).
- Unlabelled products count as misses. 90% of the agent's top-5 products are labelled, 84% for keyword search, 88% for the rules.
- 149 turns is a small sample and turns within a conversation are correlated. The intervals on the page resample whole conversations. Treat differences under about 0.05 nDCG as noise.
- Swedish: 10 short Swedish conversations are reported separately. The catalogue is English, so the baselines' low scores (0.00 on the main set) mostly show that keyword search cannot read Swedish against English text, which a Swedish store would not have.

## How the cases were built and checked

1. 29 WANDS queries that name a product type and have many labelled products (for example "storage dresser", "anti fatigue mat", "sofa with ottoman") were picked as the product needs. Each conversation is tied to one WANDS query id and its opening message paraphrases that query, so the relevance labels are Wayfair's human labels, not generated ones. The assumption is that the label for the query still describes what the shopper wants after rewording.
2. Each conversation was written by hand as 2-3 shopper messages that add, change, negate or remove constraints, with the gold filter state after every message (`data/cases.json`). Tags mark the kind of request (colour, negation, revision, size, units, rating, material, swedish).
3. A turn is kept only if the full catalogue holds at least 3 Exact-labelled products that meet its gold constraints (`data/gold_stats.json`; a test re-checks this).
4. The rule parser was run against the cases, and the bugs this exposed were fixed (for example "no wider than" read as a minimum, "blue is fine too" replacing instead of adding, negation running past a comma). That makes it an eval-tuned, optimistic baseline on the main set.
5. The held-out set (`data/cases_heldout.json`, 20 conversations, 59 turns) was written afterwards with new phrasings. The rules were not changed after it was written.

The cases, gold filters and review were done by one author with no second annotator. Spot-check a few conversations on the page before relying on the numbers.

## What maps to a storefront search API

The tool arguments map one-to-one onto documented Voyado Elevate storefront query parameters: value facets `f.[id]=v1|v2`, ranges `f.[id].min` / `f.[id].max`. There is no documented exclusion syntax, so exclusions are rendered as the complement of the vocabulary. Every agent turn in `results/runs/` and on the page carries such a string, for example `q=storage+dresser&f.color=grey|beige|brown|...&f.rating.min=4.5`. This is an illustration of the mapping only. Nothing is sent to any store, and the facet ids are this project's own.

## Run it

Python 3.10+, standard library only.

```bash
python3 -m unittest                                   # offline: metrics, rules, agent loop, re-scoring of the cached runs
python3 -I scripts/score.py                           # offline: results/summary.json, per_turn.json, results_table.md
python3 -I scripts/build_site.py                      # offline: docs/index.html

# full re-run (downloads WANDS, about 95 MB, and calls Gemini about 470 times per model)
WANDS=$(mktemp -d); GCACHE=$(mktemp -d)
python3 -I scripts/fetch_wands.py --dest "$WANDS"     # pinned commit, SHA-256 checked
export GEMINI_API_KEY_FILE=/path/to/file/containing/key   # read at runtime, never printed or cached
python3 -I scripts/run_eval.py --wands "$WANDS" --gemini-cache "$GCACHE" --models gemini-2.5-flash
python3 -I scripts/run_eval.py --wands "$WANDS" --gemini-cache "$GCACHE" --models gemini-3.1-flash-lite --suites main
```

- `run_eval.py` writes compact transcripts to `results/runs/` (per turn: the tool calls with arguments, validation errors, filters, top 5, the reply, model calls, latency, tokens) and the slim product and label files that make scoring offline.
- Gemini calls are throttled, retried on 429/5xx, and cached by request hash in a directory outside the repo. With temperature 0 a re-run without the cache can still differ slightly.
- Run date: 2026-12-25.

## Layout

```
discovery_eval/   catalogue.py (WANDS parsing, colour/material families), constraints.py, search.py (BM25 + filters,
                  storefront-style params), rules.py, agent.py (tool schema, validation, loop), gemini.py, metrics.py
scripts/          fetch_wands.py, run_eval.py, score.py, build_site.py
tests/            test_core.py, test_results.py (offline)
data/             cases.json, cases_heldout.json, gold_stats.json, products_slim.json, labels_slim.json,
                  failure_notes.json, meta.json
results/          runs/*.json, summary.json, per_turn.json, results_table.md
docs/index.html   static report (no scripts, fonts or trackers)
```

## Licence

MIT. WANDS is MIT-licensed by Wayfair; `data/products_slim.json` and `data/labels_slim.json` hold the subset of it needed to score the committed runs.
