"""Unit tests for the pure parts: constraints, metrics, rule parser, catalogue normalisation, search, agent loop.

All offline. Run from the project root:  python3 -m unittest
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from discovery_eval import constraints as C  # noqa: E402
from discovery_eval import metrics as M  # noqa: E402
from discovery_eval import rules  # noqa: E402
from discovery_eval.agent import Agent, validate_args  # noqa: E402
from discovery_eval.catalogue import color_families, material_families, normalise_product, parse_features  # noqa: E402
from discovery_eval.search import SearchEngine, elevate_style_params  # noqa: E402

SOFA = {"id": "1", "colors": ["grey"], "materials": ["fabric", "wood"], "width_in": 80.0, "rating": 4.6}
BARE = {"id": "2", "colors": [], "materials": [], "width_in": None, "rating": None}


def toy_products():
    rows = [
        ("1", "grey fabric sofa", "Sofas", "Color:Grey|PrimaryMaterial:Polyester|OverallWidth-SidetoSide:80", "4.5", "10"),
        ("2", "white storage dresser", "Dressers", "Color:White|PrimaryMaterial:Solid Wood|OverallWidth-SidetoSide:38",
         "4.8", "20"),
        ("3", "black storage dresser", "Dressers", "Color:Black|PrimaryMaterial:Metal|OverallWidth-SidetoSide:52",
         "3.9", "5"),
        ("4", "dresser with drawers", "Dressers", "OverallWidth-SidetoSide:30", "", "0"),
    ]
    return {r[0]: normalise_product({"product_id": r[0], "product_name": r[1], "product_class": r[2],
                                     "product_features": r[3], "average_rating": r[4], "review_count": r[5]})
            for r in rows}


class TestConstraints(unittest.TestCase):
    def test_normalise_sorts_and_drops_empty(self):
        self.assertEqual(C.normalise({"color_in": ["red", "blue", "red"], "color_not": [], "width_max": 40, "x": 1}),
                         {"color_in": ["blue", "red"], "width_max": 40.0})

    def test_check_ok_violated_unknown(self):
        cons = {"color_in": ["grey"], "material_not": ["wood"], "width_max": 90, "rating_min": 4.7}
        self.assertEqual(C.check(SOFA, cons),
                         {"color_in": "ok", "material_not": "violated", "width_max": "ok", "rating_min": "violated"})
        self.assertEqual(set(C.check(BARE, cons).values()), {"unknown"})

    def test_unknown_is_not_satisfied_but_not_violated(self):
        self.assertFalse(C.satisfies(BARE, {"width_max": 40}))
        self.assertFalse(C.violates(BARE, {"width_max": 40}))
        self.assertTrue(C.satisfies(BARE, {}))

    def test_bounds_inclusive(self):
        self.assertTrue(C.satisfies(SOFA, {"width_max": 80, "width_min": 80, "rating_min": 4.6}))

    def test_describe(self):
        self.assertEqual(C.describe({"color_not": ["black"], "width_max": 40}), "not black, width <= 40 in")
        self.assertEqual(C.describe({}), "none")


class TestMetrics(unittest.TestCase):
    def test_ndcg_perfect_and_zero(self):
        self.assertAlmostEqual(M.ndcg_at_k([2, 2, 2, 1, 1], 3, 2), 1.0)
        self.assertEqual(M.ndcg_at_k([0, 0, 0, 0, 0], 3, 2), 0.0)
        self.assertAlmostEqual(M.ndcg_at_k([2], 1, 0), 1.0)

    def test_ndcg_order_matters(self):
        self.assertGreater(M.ndcg_at_k([2, 0, 0], 1, 0), M.ndcg_at_k([0, 0, 2], 1, 0))

    def test_ndcg_rejects_unanswerable_turn(self):
        with self.assertRaises(ValueError):
            M.ndcg_at_k([0], 0, 0)

    def test_gain_zeroed_by_constraint(self):
        labels = {"1": "Exact"}
        self.assertEqual(M.gain("1", labels, SOFA, {"color_in": ["grey"]}), 2)
        self.assertEqual(M.gain("1", labels, SOFA, {"color_in": ["red"]}), 0)
        self.assertEqual(M.gain("1", {"1": "Partial"}, SOFA, {}), 1)
        self.assertEqual(M.gain("1", {"1": "Irrelevant"}, SOFA, {}), 0)

    def test_score_turn(self):
        prods = {"1": SOFA, "2": BARE, "3": dict(SOFA, id="3", colors=["red"])}
        s = M.score_turn(["3", "2", "1"], {"1": "Exact", "3": "Exact"}, prods, {"color_in": ["grey"]}, 2, 0)
        self.assertEqual(s["gains"], [0, 0, 2])
        self.assertEqual(s["violations@5"], 1)
        self.assertEqual(s["violating_ids"], ["3"])
        self.assertEqual(s["unverifiable@5"], 1)
        self.assertEqual(s["hit@5"], 1.0)
        self.assertAlmostEqual(s["judged@5"], 2 / 3)
        self.assertTrue(M.score_turn([], {}, prods, {}, 1, 0)["empty"])

    def test_state_match_width_tolerance(self):
        self.assertTrue(M.state_matches({"width_max": 39.37}, {"width_max": 39.4}))
        self.assertFalse(M.state_matches({"width_max": 38}, {"width_max": 39.4}))
        self.assertFalse(M.state_matches({}, {"color_in": ["red"]}))
        self.assertTrue(M.state_matches(None, {}))
        self.assertEqual(M.state_diff({"color_in": ["red"], "width_max": 10}, {"width_max": 20, "rating_min": 4}),
                         {"missing": ["rating_min"], "extra": ["color_in"], "wrong": ["width_max"]})

    def test_percentile(self):
        self.assertEqual(M.percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertIsNone(M.percentile([], 0.5))


class TestRules(unittest.TestCase):
    def run_turns(self, turns):
        s = {}
        for t in turns:
            s = rules.update_state(s, t)
        return C.normalise(s)

    def test_no_wider_than_is_a_maximum(self):
        self.assertEqual(self.run_turns(["no wider than 40 inches"]), {"width_max": 40.0})

    def test_too_adds_and_forget_removes(self):
        self.assertEqual(self.run_turns(["white please", "grey is fine too"]), {"color_in": ["grey", "white"]})
        self.assertEqual(self.run_turns(["white please", "grey is fine too", "forget the white"]),
                         {"color_in": ["grey"]})

    def test_negation_stops_at_punctuation(self):
        self.assertEqual(self.run_turns(["not wicker, I prefer metal"]),
                         {"material_in": ["metal"], "material_not": ["wicker"]})

    def test_anything_but_and_stars(self):
        self.assertEqual(self.run_turns(["anything but white or black", "at least 4.5 stars"]),
                         {"color_not": ["black", "white"], "rating_min": 4.5})

    def test_units(self):
        self.assertEqual(self.run_turns(["under 100 cm"]), {"width_max": 39.37})
        self.assertEqual(self.run_turns(["between 30 and 40 inches"]), {"width_min": 30.0, "width_max": 40.0})

    def test_forget_the_colour(self):
        self.assertEqual(self.run_turns(["white please", "under 40 inches", "forget the colour"]), {"width_max": 40.0})

    def test_strip(self):
        self.assertEqual(rules.strip_constraint_words("Something in white, please."), "something in please")


class TestCatalogue(unittest.TestCase):
    def test_families(self):
        self.assertEqual(color_families("Navy Blue"), {"blue"})
        self.assertEqual(color_families("Espresso"), {"brown"})
        self.assertEqual(material_families("Solid + Manufactured Wood"), {"wood"})
        self.assertEqual(material_families("Rattan"), {"wicker"})

    def test_parse_features(self):
        f = parse_features("Color:Grey|PrimaryMaterial:Polyester|Color:White")
        self.assertEqual(f["color"], ["Grey", "White"])

    def test_normalise_product(self):
        p = toy_products()
        self.assertEqual(p["1"]["colors"], ["grey"])
        self.assertEqual(p["1"]["materials"], ["fabric"])
        self.assertEqual(p["1"]["width_in"], 80.0)
        self.assertEqual(p["2"]["materials"], ["wood"])
        self.assertIsNone(p["4"]["rating"])  # no reviews -> no rating, not 0
        self.assertEqual(p["4"]["colors"], [])


class TestSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SearchEngine(toy_products())

    def test_keyword_and_filters(self):
        r = self.engine.search("storage dresser")
        self.assertEqual(set(r["ids"][:2]), {"2", "3"})
        r = self.engine.search("storage dresser", {"color_not": ["white"], "width_max": 60})
        self.assertEqual(r["ids"], ["3"])
        self.assertEqual(r["color_facet"], {"black": 1})
        # A product with no reviews has no rating, so it does not pass a rating filter.
        self.assertIn("4", self.engine.search("dresser", {"width_max": 60})["ids"])
        self.assertNotIn("4", self.engine.search("dresser", {"rating_min": 1})["ids"])

    def test_elevate_params(self):
        s = elevate_style_params("storage dresser", {"color_not": ["black", "white"], "width_max": 40, "rating_min": 4.5})
        self.assertTrue(s.startswith("q=storage+dresser&f.color=grey|beige|brown"))
        self.assertNotIn("black", s.split("f.color=")[1].split("&")[0])
        self.assertIn("f.width.max=40", s)
        self.assertIn("f.rating.min=4.5", s)
        self.assertEqual(elevate_style_params("mat", {}), "q=mat")


class TestAgent(unittest.TestCase):
    def test_validate_args(self):
        cons, err = validate_args({"query": "dresser", "exclude_colors": ["white"], "max_width_inches": 40})
        self.assertIsNone(err)
        self.assertEqual(cons, {"color_not": ["white"], "width_max": 40.0})
        for bad in ({"colors": ["red"]}, {"query": ""}, {"query": "x", "colors": ["navy"]},
                    {"query": "x", "max_width_inches": "40"}, {"query": "x", "min_rating": 7},
                    {"query": "x", "price_max": 10}, {"query": "x", "colors": "red"},
                    {"query": "x", "min_rating": True}, "not a dict"):
            self.assertIsNone(validate_args(bad)[0], bad)

    def test_loop_with_fake_model(self):
        """One invalid call, a retry, then a text reply. Scored ids come from the last valid call."""
        script = [
            [{"functionCall": {"name": "search_products", "args": {"query": "dresser", "colors": ["navy"]}}}],
            [{"functionCall": {"name": "search_products", "args": {"query": "storage dresser",
                                                                   "exclude_colors": ["white"]}}}],
            [{"text": "Here is a black dresser."}],
        ]

        class Fake:
            def __init__(self):
                self.i = 0

            def generate(self, payload):
                parts = script[self.i]
                self.i += 1
                return {"response": {"candidates": [{"content": {"role": "model", "parts": parts}}],
                                     "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10}},
                        "latency_ms": 50}

        agent = Agent(Fake(), SearchEngine(toy_products()), {"generationConfig": {}})
        [t] = agent.run_case({"turns": [{"text": "a dresser, not white"}]})
        self.assertEqual(t["llm_calls"], 3)
        self.assertEqual([c["valid"] for c in t["calls"]], [False, True])
        self.assertIn("unknown value", t["calls"][0]["error"])
        self.assertEqual(t["final"]["cons"], {"color_not": ["white"]})
        self.assertNotIn("2", t["final"]["ids"])
        self.assertEqual(t["reply"], "Here is a black dresser.")
        self.assertEqual((t["prompt_tokens"], t["output_tokens"], t["latency_ms"]), (300, 30, 150))


if __name__ == "__main__":
    unittest.main()
