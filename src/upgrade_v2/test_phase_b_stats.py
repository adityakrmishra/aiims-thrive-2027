"""Synthetic-only validation of the Phase B paired analysis. No API clients."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __package__:
    from . import phase_b_stats as stats
else:
    import phase_b_stats as stats


SELECTED = ("prior_matched_noisy", "cleanlab_verified", "asymmetric_fn_noisy", "asymmetric_fn_cleanlab")
NAMES = (*stats.phase_a.CONDITIONS, *SELECTED)


def independent_metrics(y, answers, p):
    """Explicit counts and all positive-negative comparisons on an expanded sample."""
    tp = sum(a == b == 1 for a, b in zip(y, answers, strict=True))
    errors = sum(a != b for a, b in zip(y, answers, strict=True))
    pos, neg = p[y == 1], p[y == 0]
    wins = sum(float(x > z) + 0.5 * float(x == z) for x in pos for z in neg)
    precisions = [int((pos >= x).sum()) / int((p >= x).sum()) for x in pos]
    return 2 * tp / (2 * tp + errors), wins / (len(pos) * len(neg)), np.mean(precisions)


class PhaseBStatsTests(unittest.TestCase):
    def test_available_and_skipped(self):
        pairs, skipped = stats.plan(SELECTED)
        self.assertEqual(set(pairs), {
            ("verified", "prior_matched_noisy"),
            ("cleanlab_verified", "noisy"),
            ("cleanlab_verified", "random_control"),
            ("cleanlab_verified", "prior_matched_noisy"),
            ("cleanlab_verified", "verified"),
            ("asymmetric_fn_cleanlab", "asymmetric_fn_noisy"),
            ("asymmetric_fn_cleanlab", "clean"),
            ("asymmetric_fn_noisy", "clean"),
        })
        self.assertEqual(len(pairs), 8)
        self.assertEqual(len(skipped), 7)
        self.assertEqual(skipped["asymmetric_fn_verified_vs_clean"], ["asymmetric_fn_verified"])
        self.assertEqual(skipped["causal_evidence_verified_vs_noisy"], ["causal_evidence_verified"])
        pairs, skipped = stats.plan((stats.PRIOR, stats.CAUSAL, stats.CLEANLAB, stats.ASYM, stats.ORACLE))
        self.assertEqual(len(pairs), 13)
        self.assertEqual(skipped, {})
        for selection in ((), ("verified",), ("../bad",), SELECTED + (SELECTED[0],)):
            with self.assertRaises(ValueError):
                stats.plan(selection)

    def test_exact_mcnemar_direction_and_no_discordance(self):
        y = np.array([1, 0, 0, 1, 0, 0, 1])
        first = np.array([1, 0, 0, 1, 0, 1, 1])
        second = np.array([0, 1, 1, -1, 0, 1, 1])
        self.assertEqual(stats.mcnemar(y, first, second),
                         {"first_only_correct": 4, "second_only_correct": 0, "p_value": 0.125})
        self.assertEqual(stats.mcnemar(y, second, first)["second_only_correct"], 4)
        self.assertEqual(stats.mcnemar(y, first, first)["p_value"], 1.0)

    def test_bootstrap_against_direct_replicates(self):
        # Exact ties, invalid answers in both classes and strongly discordant greedy labels.
        y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 1], dtype=np.int8)
        p = np.array([0., .1, .5, .5, .4, .6, .6, .8, .1, 1.])
        pred = np.array([-1, 0, 0, 0, -1, 1, 1, 1, 0, 1])
        scores = {k: np.roll(p, i) for i, k in enumerate(NAMES)}
        answers = {k: np.roll(pred, i) for i, k in enumerate(NAMES)}
        summary = stats.summarize(y, answers, scores, SELECTED, {})
        clean = summary["conditions"]["clean"]
        self.assertEqual(clean["greedy"]["invalid_by_true_label"], {"0": 1, "1": 1})
        self.assertEqual(clean["greedy"]["tp"], 3)
        self.assertEqual(clean["oracle"]["0.80"]["tau"], .5)
        self.assertEqual(len(clean["oof"]["0.80"]["tau_by_fold"]), 5)
        replicates = 10_000
        result = stats.contrasts(y, answers, scores, summary)
        self.assertEqual(result["n_bootstrap"], replicates)
        a, b = "cleanlab_verified", "noisy"
        comparison = result["comparisons"][f"{a}_vs_{b}"]
        rng = np.random.default_rng(42)
        samples = []
        rejected = 0
        while len(samples) < replicates:
            rows = rng.integers(len(y), size=len(y))
            if len(np.unique(y[rows])) == 1:
                rejected += 1
                continue
            samples.append(rows)
        self.assertGreater(rejected, 0)
        self.assertEqual(result["single_class_draws_replaced"], rejected)

        def paired(rows):
            return np.subtract(independent_metrics(y[rows], answers[a][rows], scores[a][rows]),
                               independent_metrics(y[rows], answers[b][rows], scores[b][rows]))

        base = paired(np.arange(len(y)))
        draws = np.asarray([paired(ids) for ids in samples])
        for i, key in enumerate(("f1", "auroc", "auprc")):
            self.assertAlmostEqual(comparison[key]["delta"], base[i])
            low, high = np.quantile(draws[:, i], [.025, .975])
            self.assertAlmostEqual(comparison[key]["ci_95_lower"], low)
            self.assertAlmostEqual(comparison[key]["ci_95_upper"], high)
        json.dumps([summary, result], allow_nan=False)

    def test_file_pairing_and_provenance(self):
        with tempfile.TemporaryDirectory(dir=stats.UPGRADE) as folder:
            root = Path(folder)
            a, b, test = root / "old", root / "new", root / "held_out_test.jsonl"
            a.mkdir()
            b.mkdir()
            test.write_bytes(b'{"label":1}\n' * 641 + b'{"label":0}\n' * 2494)
            raw = b"".join((json.dumps(dict(id=i, gold=int(i < 641), greedy_pred=None, p_yes=.5)) +
                            "\n").encode() for i in range(3135))
            for name in NAMES:
                ((b if name in SELECTED else a) / (name + ".jsonl")).write_bytes(raw)
            audit = {p.name: stats.digest(p) for p in a.glob("*.jsonl")}
            (a / "independent_audit.json").write_text(
                json.dumps({"status": "passed", "input_sha256": audit}), encoding="utf8")
            (a / "manifest.json").write_text(
                json.dumps({"synthetic_only": False, "inputs": {"verified": {test.name: stats.digest(test)}}}),
                encoding="utf8")
            with patch.multiple(stats, A_DIR=a, B_DIR=b, TEST=test):
                y, answers, _, hashes = stats.load_inputs(SELECTED)
                self.assertEqual(len(hashes), len(NAMES) + 1)
                self.assertEqual(int(y.sum()), 641)
                self.assertTrue((answers["verified"] == -1).all())
                candidate = b / "cleanlab_verified.jsonl"
                for changed in [raw.replace(b'"id": 0', b'"id": 1', 1),
                                raw.replace(b'"gold": 1', b'"gold": 0', 1),
                                raw.replace(b'"p_yes": 0.5', b'"p_yes": 1.2', 1)]:
                    candidate.write_bytes(changed)
                    with self.assertRaises(ValueError):
                        stats.load_inputs(SELECTED)
                candidate.write_bytes(raw)
                (a / "clean.jsonl").write_bytes(raw + b"\n")
                with self.assertRaisesRegex(ValueError, "Archived"):
                    stats.load_inputs(SELECTED)


if __name__ == "__main__":
    unittest.main()
