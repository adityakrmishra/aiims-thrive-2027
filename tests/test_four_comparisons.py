"""Offline regression checks for the four-condition evaluator."""
import importlib.util
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE = Path(__file__).resolve().parents[1] / "src" / "04_evaluate_kaggle.py"
spec = importlib.util.spec_from_file_location("four_eval", SOURCE)
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)

N_BOOTSTRAP, SEED = 73, 19
COMPARISONS = {
    "verified_vs_noisy", "verified_vs_random_control", "verified_vs_clean",
    "random_control_vs_noisy", "clean_vs_noisy",
}


def reference_stats(gold, candidate, reference):
    """Score paired draws row by row, independently of the evaluator's batch code."""
    rows = list(zip(gold, candidate, reference, strict=True))

    def f1(sample, column):
        positives = sum(row[0] for row in sample)
        tp = predicted = 0
        for row in sample:
            answer = row[column] if row[column] is not None else 1 - row[0]
            predicted += answer
            tp += answer * row[0]
        return 2 * tp / max(1, positives + predicted)

    def delta(sample):
        return f1(sample, 1) - f1(sample, 2)

    rng = np.random.default_rng(SEED)
    draws = [delta([rows[i] for i in rng.integers(len(rows), size=len(rows))])
             for _ in range(N_BOOTSTRAP)]
    # The first and last of 39 inclusive cut points are the 2.5% and 97.5% quantiles.
    cuts = statistics.quantiles(draws, n=40, method="inclusive")
    ref_only = sum(r == y and c != y for y, c, r in rows)
    cand_only = sum(c == y and r != y for y, c, r in rows)
    n = ref_only + cand_only
    tail = sum(math.comb(n, k) for k in range(min(ref_only, cand_only) + 1))
    return {
        "delta_f1": delta(rows), "ci_95_lower": cuts[0], "ci_95_upper": cuts[-1],
        "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
        "mcnemar_p": min(1.0, 2 * tail / 2**n),
        "reference_only_correct": ref_only, "candidate_only_correct": cand_only,
        "yes_to_no": sum((r, c) == (1, 0) for _, c, r in rows),
        "no_to_yes": sum((r, c) == (0, 1) for _, c, r in rows),
        "invalid_pairs": sum(None in (r, c) for _, c, r in rows),
    }


class FourComparisonTests(unittest.TestCase):
    def check_comparisons(self, gold, parsed):
        df = pd.DataFrame({"text": [f"row {i}" for i in range(len(gold))], "label": gold})
        tokens = {1: " yes. ", 0: "NO!", None: "Yes or No"}
        raw = {name: [tokens[v] for v in values] for name, values in parsed.items()}
        with tempfile.TemporaryDirectory() as tmp:
            results = evaluator.evaluate_from_raw_outputs(
                df, raw["noisy"], raw["verified"], Path(tmp),
                n_bootstrap=N_BOOTSTRAP, bootstrap_seed=SEED,
                clean_raw=raw["clean"], random_control_raw=raw["random_control"],
            )
            saved = json.loads((Path(tmp) / "final_results.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, results)
        self.assertEqual(saved["paired_comparison"], "verified_minus_baseline")
        self.assertEqual(set(saved["comparisons"]), COMPARISONS)
        for name, actual in saved["comparisons"].items():
            with self.subTest(comparison=name):
                candidate, reference = name.split("_vs_")
                expected = reference_stats(gold, parsed[candidate], parsed[reference])
                for key, value in expected.items():
                    with self.subTest(field=key):
                        if isinstance(value, int):
                            self.assertIs(type(actual[key]), int)
                            self.assertEqual(actual[key], value)
                        else:
                            self.assertAlmostEqual(actual[key], value, places=12)

    def test_direction_and_conservative_scoring(self):
        # Every comparison has unequal flip counts. The last row has two
        # invalid answers for verified vs random_control and counts as one pair.
        self.check_comparisons([1, 0] * 6, {
            "noisy":          [0, 1, None, 1, 1, 1,    0, 0, 0, 1, 0, 1],
            "random_control": [1, 1, 1,    0, 0, 1,    1, 1, 0, 1, 0, None],
            "verified":       [1, 0, 1,    0, 1, None, 1, 0, 1, 1, 1, None],
            "clean":          [1, 0, 1,    0, 1, 0,    1, 0, 1, 0, 1, 0],
        })

    def test_no_discordance_or_valid_transitions(self):
        self.check_comparisons([0, 1, 0, 1], {
            name: [None] * 4 for name in ("noisy", "random_control", "verified", "clean")
        })


if __name__ == "__main__":
    unittest.main()
