"""Consistency tests over the committed data and cached results. Offline; no API key, no WANDS download."""
import json
import os
import re
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import score  # noqa: E402
from discovery_eval import constraints as C  # noqa: E402
from discovery_eval.catalogue import COLOR_FAMILIES, MATERIAL_FAMILIES  # noqa: E402


def load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


class TestCases(unittest.TestCase):
    def test_case_files_are_well_formed(self):
        ids = set()
        for path in score.SUITES.values():
            for c in load(path):
                self.assertNotIn(c["id"], ids)
                ids.add(c["id"])
                self.assertIn(c["lang"], ("en", "sv"))
                self.assertGreaterEqual(len(c["turns"]), 2, c["id"])
                for t in c["turns"]:
                    self.assertTrue(set(t["gold"]) <= set(C.KEYS), c["id"])
                    for k, v in t["gold"].items():
                        if k in C.LIST_KEYS:
                            vocab = COLOR_FAMILIES if k.startswith("color") else MATERIAL_FAMILIES
                            self.assertTrue(set(v) <= set(vocab), (c["id"], v))
        self.assertGreaterEqual(len(ids), 40)

    def test_every_turn_is_answerable(self):
        """Each turn has at least 3 Exact-labelled products that meet its constraints (checked on full WANDS)."""
        gs = load("data/gold_stats.json")
        for path in score.SUITES.values():
            for c in load(path):
                self.assertEqual(len(gs[c["id"]]), len(c["turns"]))
                for st in gs[c["id"]]:
                    self.assertGreaterEqual(st["n_exact"], 3, c["id"])


class TestResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary, cls.per_turn = score.compute()

    def test_rescoring_reproduces_summary(self):
        self.assertEqual(self.summary, load("results/summary.json"))

    def test_rescoring_reproduces_per_turn(self):
        self.assertEqual(self.per_turn, load("results/per_turn.json"))

    def test_all_systems_ran_on_all_turns(self):
        """Every system in a suite has a record for every turn of that suite (Flash-Lite ran on main only)."""
        n = sum(len(c["turns"]) for p in score.SUITES.values() for c in load(p))
        self.assertEqual(len(self.per_turn), n)
        for e in self.per_turn:
            expected = set(self.summary["suites"][e["suite"]]["by_system"])
            self.assertEqual(set(e["systems"]), expected)
            self.assertTrue({"keyword", "rules", "agent:gemini-2.5-flash"} <= expected)

    def test_agent_scored_ids_come_from_last_valid_call(self):
        for fn in os.listdir(os.path.join(ROOT, "results", "runs")):
            run = load(f"results/runs/{fn}")
            if not run["system"].startswith("agent"):
                continue
            for turns in run["cases"].values():
                for t in turns:
                    valid = [c for c in t["calls"] if c["valid"]]
                    if valid:
                        self.assertEqual(t["final"]["ids"], valid[-1]["ids"][:5])
                        self.assertEqual(t["final"]["cons"], valid[-1]["cons"])
                    else:
                        self.assertIsNone(t["final"])

    def test_returned_products_have_facets(self):
        prods = load("data/products_slim.json")
        for e in self.per_turn:
            for r in e["systems"].values():
                for pid in r["ids"]:
                    self.assertIn(pid, prods)


class TestSite(unittest.TestCase):
    def test_page_is_static_small_and_leads_with_sample_size(self):
        with open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8") as f:
            page = f.read()
        self.assertLess(len(page.encode()), 300_000)
        self.assertNotIn("<script", page.lower())
        self.assertIsNone(re.search(r'src="https?:|<link ', page))
        first = re.search(r'<p class="lead"><b>(.*?)</b>', page).group(1)
        self.assertRegex(first, r"^On \d+ hand-written English multi-turn")
        self.assertIn("not affiliated", page)


if __name__ == "__main__":
    unittest.main()
