import unittest

import numpy as np

from game_theory_experiments_v8_6_semantic_edits.embeddings import text_key
from game_theory_experiments_v11_5_sequential_router.embeddings import (
    claim_text,
    p_report_text,
    pool_text,
)
from game_theory_experiments_v11_5_sequential_router.fit_sequential_router import (
    a_response_examples,
    best_fixed_action,
    fit_models,
    guarded_select,
    oof_traces,
)
from game_theory_experiments_v11_5_sequential_router.semantic_features import (
    A_FEATURE_NAMES,
    P_FEATURE_NAMES,
    SemanticCache,
    a_features,
    fit_projectors,
    pre_features,
)


P_ACTIONS = ("P-DECOMPOSE", "P-CHAIN")
A_ACTIONS = ("A-FALSIFY", "A-BOUNDARY")


def base_row(index, p_action, a_action):
    p_position = P_ACTIONS.index(p_action)
    return {
        "index": index,
        "statement": f"Claim {index} says Alpha is always Beta after 2020.",
        "numbered_ruling": (
            f"1. Alpha evidence for claim {index}.\n"
            f"2. Beta boundary evidence after 2020 for claim {index}."
        ),
        "true_label": index % 3,
        "gold_evidence_sets": [[1]],
        "p_action": p_action,
        "a_action": a_action,
        "proposer": {
            "label": (index + p_position) % 3,
            "evidence": [1 + p_position],
            "claim_components": "Alpha; Beta; time boundary",
            "reason": f"Strategy {p_action} checks component {p_position} carefully.",
            "citations_valid": True,
            "parsed_ok": True,
        },
        "adversary": {"label": 2, "evidence": [2], "reason": "not observable"},
        "judge": {"winner": "P"},
        "outcome": {"final": {"label": 0}},
    }


def synthetic_game(claims=15):
    game = {}
    for index in range(claims):
        cells = {}
        preferred_p = P_ACTIONS[index % 2]
        preferred_a = A_ACTIONS[(index // 2) % 2]
        for p_action in P_ACTIONS:
            for a_action in A_ACTIONS:
                row = base_row(index, p_action, a_action)
                p_gain = 0.35 if p_action == preferred_p else 0.0
                a_gain = 0.30 if a_action == preferred_a else 0.0
                interaction = 0.20 if (p_action, a_action) == (preferred_p, preferred_a) else 0.0
                row["payoffs"] = {
                    "proposer_utility": 1.5 + p_gain - 0.05 * A_ACTIONS.index(a_action),
                    "adversary_utility": 1.2 + a_gain + 0.05 * P_ACTIONS.index(p_action),
                    "joint_utility": 1.7 + p_gain + a_gain + interaction,
                }
                cells[f"{p_action}|{a_action}"] = row
        game[index] = cells
    return game


def make_cache(rows, dimensions=20):
    values = {}
    texts = {
        text
        for row in rows
        for text in (claim_text(row), pool_text(row), p_report_text(row))
    }
    for position, text in enumerate(sorted(texts)):
        rng = np.random.default_rng(position + 71)
        values[text_key(text)] = rng.normal(size=dimensions).astype(np.float32)
    return SemanticCache(values)


class TestSequentialRouter(unittest.TestCase):
    def setUp(self):
        self.game = synthetic_game()
        self.rows = [row for cells in self.game.values() for row in cells.values()]
        self.cache = make_cache(self.rows)
        self.projectors = fit_projectors(self.rows, self.cache)

    def test_p_features_exist_before_and_ignore_all_reports_and_gold(self):
        first = self.rows[0]
        changed = dict(first)
        changed["true_label"] = 2
        changed["gold_evidence_sets"] = [[2]]
        changed["proposer"] = {"label": 2, "evidence": [2], "reason": "changed"}
        changed["adversary"] = {"label": 0, "reason": "changed"}
        changed["judge"] = {"winner": "A"}
        self.assertEqual(
            pre_features(first, self.cache, self.projectors),
            pre_features(changed, self.cache, self.projectors),
        )

    def test_a_features_use_p_report_but_ignore_a_judge_and_gold(self):
        decompose = next(row for row in self.rows if row["p_action"] == "P-DECOMPOSE")
        chain = next(
            row for row in self.rows
            if row["index"] == decompose["index"] and row["p_action"] == "P-CHAIN"
        )
        self.assertNotEqual(
            a_features(decompose, self.cache, self.projectors),
            a_features(chain, self.cache, self.projectors),
        )
        changed = dict(decompose)
        changed["true_label"] = 2
        changed["gold_evidence_sets"] = [[2]]
        changed["adversary"] = {"label": 0, "reason": "changed"}
        changed["judge"] = {"winner": "A"}
        self.assertEqual(
            a_features(decompose, self.cache, self.projectors),
            a_features(changed, self.cache, self.projectors),
        )

    def test_feature_schemas_do_not_contain_gold_or_post_a_fields(self):
        forbidden = ("gold", "true_label", "adversary", "judge", "outcome", "payoff")
        for name in P_FEATURE_NAMES + A_FEATURE_NAMES:
            self.assertFalse(any(value in name for value in forbidden), name)
        self.assertTrue(any(name.startswith("semantic_p_report_") for name in A_FEATURE_NAMES))
        self.assertFalse(any(name.startswith("semantic_p_report_") for name in P_FEATURE_NAMES))

    def test_a_falsify_relative_target_is_zero_within_each_p_context(self):
        examples = a_response_examples(self.game, self.cache, self.projectors)
        zeros = [row["target"] for row in examples if row["action"] == "A-FALSIFY"]
        self.assertEqual(len(zeros), 2 * len(self.game))
        self.assertTrue(all(abs(value) < 1.0e-12 for value in zeros))

    def test_grouped_oof_sequential_traces_cover_every_claim(self):
        fixed, _ = best_fixed_action(self.game)
        models = fit_models(self.game, fixed, self.cache, self.projectors)
        traces = oof_traces(self.game, models, fixed, self.cache, self.projectors)
        self.assertEqual(set(traces), set(self.game))
        for trace in traces.values():
            self.assertIn(trace["leader_candidate_p_action"], P_ACTIONS)
            self.assertEqual(
                set(trace["anticipated_a_probabilities_by_p"]), set(P_ACTIONS),
            )
            self.assertEqual(set(trace["followers_by_p"]), set(P_ACTIONS))
            for follower in trace["followers_by_p"].values():
                self.assertIn(follower["a_candidate"], A_ACTIONS)

    def test_late_a_guard_never_replaces_the_deployed_p_strategy(self):
        fixed, _ = best_fixed_action(self.game)
        models = fit_models(self.game, fixed, self.cache, self.projectors)
        traces = oof_traces(self.game, models, fixed, self.cache, self.projectors)
        _, open_a = guarded_select(
            self.game, traces, fixed, p_margin=0.0, a_margin=0.0,
        )
        _, closed_a = guarded_select(
            self.game, traces, fixed, p_margin=0.0, a_margin=1.0e9,
        )
        for before, after in zip(open_a, closed_a):
            self.assertEqual(before["deployed_p_action"], after["deployed_p_action"])
            self.assertEqual(after["deployed_a_action"], "A-FALSIFY")


if __name__ == "__main__":
    unittest.main()
