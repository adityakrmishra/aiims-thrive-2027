"""
Step 2 (REVISED after Phase 1's real finding).

What the first run of this script found: in ADE Corpus V2 as released, every
single "Related" sentence already has a matching entry in the relation
config (3630 train + 641 test = 4271 Related sentences; the relation file
has exactly 4271 unique texts). The two configs were built from the same
underlying judgment, not two independent signals -- so the original
one-sided filter had nothing to catch. That's a real, useful finding about
this dataset, not a bug, and the honest move is to change the experiment,
not to fudge the filter until it drops something.

Revised design: since there's no natural label noise to find in this
dataset, we INJECT a known, controlled amount of it -- a standard, accepted
way to study label-noise robustness, not a workaround. It mirrors your
CodeSaathi R2/R3 situation on purpose: those rows were "verified" by a weak
no-crash check that let bad rows through. Here we simulate that explicitly:

  1. Flip NOISE_RATE of the training labels at random (seeded, reproducible)
     -> this is the "baseline" condition: training on data that LOOKS fully
     labeled but has unverified errors in it, same as R2/R3 did.
  2. Use the (untouched) relation file as an independent check: flag any
     row where the (possibly-flipped) label disagrees with whether a real
     drug-effect relation exists for that text. This catches flips in BOTH
     directions, unlike the original one-sided rule.
  3. Drop flagged rows -> this is the "verified" condition.

HONEST CAVEAT for your Methods/Discussion section: because this dataset's
two configs are perfectly aligned in their original, uncorrupted form, this
filter will catch injected noise at close to 100% precision and recall --
that's a property of this dataset's construction, not evidence the method
is a generally powerful noisy-label detector. Don't claim more than that.
The real, non-trivial question this experiment answers is downstream: given
a known amount of label noise, how much of a fine-tuned model's accuracy is
recovered by removing the flagged rows before training -- THAT number isn't
guaranteed in advance, and is your actual Results section.

Run: python src/02_build_verified_subset.py  (after 01_load_and_split.py)
"""
import pandas as pd

from utils import DATA_DIR, save_jsonl

NOISE_RATE = 0.20
RANDOM_SEED = 42


def main():
    baseline = pd.read_json(DATA_DIR / "baseline_train.jsonl", lines=True)
    relations = pd.read_json(DATA_DIR / "drug_ade_relations.jsonl", lines=True)
    corroborated_texts = set(relations["text"])

    # --- 1. Inject controlled, reproducible label noise ---
    noisy = baseline.copy()
    noisy["original_label"] = noisy["label"]
    flip_idx = noisy.sample(frac=NOISE_RATE, random_state=RANDOM_SEED).index
    noisy["was_flipped"] = False
    noisy.loc[flip_idx, "label"] = 1 - noisy.loc[flip_idx, "label"]
    noisy.loc[flip_idx, "was_flipped"] = True
    print(f"Training rows: {len(noisy)}")
    print(f"Injected flips ({NOISE_RATE:.0%} noise rate): {noisy['was_flipped'].sum()}")

    # This noisy set (minus bookkeeping columns) is the BASELINE training data --
    # what 03_finetune.py uses for the "baseline" run.
    save_jsonl(noisy[["text", "label"]].to_dict("records"), DATA_DIR / "noisy_train.jsonl")

    # --- 2. Two-sided corroboration check (catches flips in BOTH directions) ---
    def is_mismatched(row):
        has_corroboration = row["text"] in corroborated_texts
        return (row["label"] == 1 and not has_corroboration) or (row["label"] == 0 and has_corroboration)

    noisy["flagged"] = noisy.apply(is_mismatched, axis=1)
    verified = noisy[~noisy["flagged"]]

    # --- 3. Score the filter against the ground truth we injected ourselves ---
    caught = noisy[noisy["was_flipped"] & noisy["flagged"]]
    missed = noisy[noisy["was_flipped"] & ~noisy["flagged"]]
    false_alarms = noisy[~noisy["was_flipped"] & noisy["flagged"]]
    n_flipped = int(noisy["was_flipped"].sum())
    print("\nFilter results against the known injected noise:")
    if n_flipped:
        print(f"  caught (recall):  {len(caught)}/{n_flipped}  ({len(caught) / n_flipped:.1%})")
    print(f"  missed:           {len(missed)}")
    print(f"  false alarms:     {len(false_alarms)}  (flagged a row that was never flipped)")
    print(f"\nVerified train rows after dropping flagged rows: {len(verified)} (of {len(noisy)})")
    print("  >>> Expect this to look very strong -- see the module docstring for why,")
    print("  >>> and don't overstate it as a general noisy-label detector.")

    save_jsonl(verified[["text", "label"]].to_dict("records"), DATA_DIR / "verified_train.jsonl")

    # Full audit trail -- useful to show a reviewer who asks "prove it."
    noisy.to_json(DATA_DIR / "noise_injection_audit.jsonl", orient="records", lines=True)
    print("Saved full audit trail -> data/noise_injection_audit.jsonl")
    print("\nDone. Next: python src/03_finetune.py")


if __name__ == "__main__":
    main()
