"""In-memory synthetic controls and candidates, with no access to a live run."""
import math
import unittest

import numpy as np

if __package__:
    from . import phase_b_audit as audit, phase_b_stats as stats
else:
    import phase_b_audit as audit
    import phase_b_stats as stats

SELECTED = ("prior_matched_noisy", "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")


def row(i, gold, delta):
    # Repeated logits force ties. One output deliberately contains both answers.
    z = math.log(1 + math.exp(delta) + .01)
    yes = delta > 0
    answer = "Yes" if yes else "No"
    ambiguous = i == 1
    return dict(id=i, gold=int(gold), first_token=9175 if yes else 2665,
                raw=answer + (" Yes/No" if ambiguous else ""),
                greedy_pred=None if ambiguous else int(yes),
                parse_status="ambiguous_both" if ambiguous else "valid_" + answer.lower(),
                yes_logit=delta, no_logit=0, log_z=z, logit_margin=delta,
                raw_yes_no_mass=1 - .01 * math.exp(-z), p_yes=1 / (1 + math.exp(-delta)))


class TestIndependentAudit(unittest.TestCase):
    def test_pair_plan(self):
        ready, skip = audit.contrasts(SELECTED)
        self.assertEqual((len(ready), len(skip)), (8, 7))
        self.assertIn(("asymmetric_fn_cleanlab", "asymmetric_fn_noisy"), ready)
        self.assertEqual(skip["asymmetric_fn_verified_vs_clean"], ["asymmetric_fn_verified"])
        self.assertEqual(skip["causal_evidence_verified_vs_verified"], ["causal_evidence_verified"])

    def test_declared_inputs(self):
        common = dict(model="example", revision="toy", prompt_mode="chat", batch_size=16,
                      dtype="float16", generation={}, prompt_template="toy", enable_thinking=False)
        signals = {k: {"mass_min": 0.95} for k in (*audit.REFERENCE, *SELECTED)}
        hashes = {k + ".jsonl": k for k in SELECTED}
        original = dict(**common, mass_checks={k: signals[k] for k in audit.REFERENCE},
                        loaded_adapter_sha256={k: k for k in audit.REFERENCE})
        manifest = dict(**common, mass_checks={k: signals[k] for k in SELECTED},
                        loaded_adapter_sha256={k: k for k in SELECTED}, outputs=hashes,
                        test_sha256=audit.TEST_SHA256, test_rows=3135, gpu="T4",
                        synthetic_only=False, conditions=list(SELECTED), finished="example")
        def check(record):
            audit.check_manifests(original, record, list(SELECTED), hashes, signals, [])
        check(manifest)
        for change in (dict(outputs={}), dict(mass_checks={}), dict(test_rows=123),
                       dict(batch_size=8), dict(loaded_adapter_sha256={k: "clean" for k in SELECTED})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check({**manifest, **change})

    def test_ties_and_tampering(self):
        first = row(0, 1, 0)
        y = np.array([1])
        audited, probabilities, _ = audit.verify_rows("synthetic", [first], y)
        self.assertEqual((audited[0], probabilities[0]), (0, 0.5))
        for key, bad in (("first_token", 9175), ("first_token", 2233), ("raw", "Yes"),
                         ("parse_status", "empty"), ("p_yes", .5001), ("id", 1),
                         ("gold", 0), ("log_z", 5), ("logit_margin", -.01),
                         ("greedy_pred", None), ("raw_yes_no_mass", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify_rows("synthetic", [dict(first, **{key: bad})], y)

    def test_independent_pairing(self):
        y = np.array([i % 3 == 0 for i in range(45)], dtype=np.int8)
        rng = np.random.default_rng(973)
        scored, scores, greedy, raw_predictions = {}, {}, {}, {}
        for name in (*audit.REFERENCE, *SELECTED):
            data = [row(i, label, float(rng.integers(-2, 3))) for i, label in enumerate(y)]
            raw, p, _ = audit.verify_rows(name, data, y)
            scores[name] = p
            raw_predictions[name] = raw
            greedy[name] = np.array([-1 if x is None else x for x in raw])
            scored[name] = np.where(greedy[name] == -1, 1 - y, greedy[name])
        summary = stats.summarize(y, greedy, scores, SELECTED, {})
        errors = []
        cv = audit.independent._call(audit.StratifiedKFold, 5, shuffle=True, random_state=42)
        splits = list(audit.independent._call(cv.split, np.arange(len(y)), y))
        for name, p in scores.items():
            auc, ap = audit.independent._ranks(p[y == 1], p[y == 0])
            reconstructed = dict(greedy=audit.independent._confusion(y, raw_predictions[name]),
                                 auroc=auc, auprc=ap, subgroups={},
                                 **audit.independent._calibration(y, p),
                                 **audit.independent._operating_points(y, p, splits))
            audit.compare(reconstructed, summary["conditions"][name], errors, name)
        original = stats.contrasts(y, greedy, scores, summary)
        original.pop("method")
        expected = audit.compare_pairs(y, scored, scores, SELECTED)
        audit.compare(expected, original, errors, "all_pairs")
        self.assertEqual(expected["n_bootstrap"], 10_000)
        self.assertLessEqual(max(errors), 1e-12)
        original["comparisons"]["verified_vs_prior_matched_noisy"]["auprc"]["ci_95_upper"] += .01
        with self.assertRaises(ValueError):
            audit.compare(expected, original, [], "all_pairs")

    def test_mcnemar_and_comparator(self):
        yes = np.ones(8, dtype=bool)
        no = ~yes
        self.assertEqual(audit.exact_mcnemar(yes, yes)["p_value"], 1)
        self.assertEqual(audit.exact_mcnemar(yes, no)["p_value"], 2 / 256)
        with self.assertRaises(ValueError):
            audit.compare(1e-28, 0, [], "comparison.p_value")
        with self.assertRaises(ValueError):
            audit.compare(.5, .5 + 1e-14, [], "oracle.tau")


if __name__ == "__main__":
    unittest.main()
