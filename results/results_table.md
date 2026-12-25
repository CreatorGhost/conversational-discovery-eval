### main suite, English (51 cases, 149 turns)

| system | nDCG@5 | hit@5 | violations / turn | turns with a violation | filters exactly right | failed tool calls | latency p50 / p90 |
|---|---|---|---|---|---|---|---|
| keyword | 0.478 | 71% | 1.38 | 74/149 | 43/149 | - | - |
| rules | 0.772 | 98% | 0.00 | 0/149 | 149/149 | - | - |
| agent:gemini-2.5-flash | 0.826 | 96% | 0.00 | 0/149 | 138/149 | 2 | 3.3 s / 6.6 s |
| agent:gemini-3.1-flash-lite | 0.792 | 95% | 0.01 | 1/149 | 144/149 | 0 | 1.6 s / 7.9 s |

### main suite, Swedish (8 cases, 22 turns)

| system | nDCG@5 | hit@5 | violations / turn | turns with a violation | filters exactly right | failed tool calls | latency p50 / p90 |
|---|---|---|---|---|---|---|---|
| keyword | 0.000 | 0% | 1.64 | 13/22 | 8/22 | - | - |
| rules | 0.000 | 0% | 1.64 | 11/22 | 9/22 | - | - |
| agent:gemini-2.5-flash | 0.837 | 100% | 0.00 | 0/22 | 22/22 | 0 | 1.6 s / 2.8 s |
| agent:gemini-3.1-flash-lite | 0.840 | 91% | 0.00 | 0/22 | 22/22 | 0 | 1.4 s / 1.9 s |

### heldout suite, English (18 cases, 53 turns)

| system | nDCG@5 | hit@5 | violations / turn | turns with a violation | filters exactly right | failed tool calls | latency p50 / p90 |
|---|---|---|---|---|---|---|---|
| keyword | 0.437 | 64% | 1.49 | 31/53 | 16/53 | - | - |
| rules | 0.507 | 75% | 0.70 | 13/53 | 34/53 | - | - |
| agent:gemini-2.5-flash | 0.756 | 92% | 0.00 | 0/53 | 52/53 | 0 | 3.3 s / 5.3 s |

### heldout suite, Swedish (2 cases, 6 turns)

| system | nDCG@5 | hit@5 | violations / turn | turns with a violation | filters exactly right | failed tool calls | latency p50 / p90 |
|---|---|---|---|---|---|---|---|
| keyword | 0.260 | 50% | 1.00 | 3/6 | 2/6 | - | - |
| rules | 0.260 | 50% | 1.00 | 3/6 | 2/6 | - | - |
| agent:gemini-2.5-flash | 0.978 | 100% | 0.00 | 0/6 | 6/6 | 0 | 1.6 s / 1.9 s |
