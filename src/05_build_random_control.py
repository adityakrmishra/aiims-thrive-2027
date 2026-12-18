"""
Step 5 (new condition, added after the first full result).

Closes the gap Codex's scientific review flagged and deliberately didn't
run: the verified model (14,209 rows) beat the noisy baseline (17,761
rows), but that comparison can't separate two possible causes --
(a) removing specifically the corrupted rows, or
(b) simply training on fewer rows (different step count, less overfitting
    to noise by volume alone).

This script builds a THIRD training set: randomly remove the SAME NUMBER
of rows as the verification filter removed (so the row count matches
verified_train.jsonl exactly), but remove them at random -- no
corroboration check, no targeting of flagged rows at all. If training on
THIS set performs like the noisy baseline (not like verified), that
isolates the real effect to "removing the right rows", not "having fewer
rows". If it performs like verified, the honest conclusion changes, and
that's just as worth reporting as the opposite finding.

Also builds the fourth condition for free: the ORIGINAL clean
baseline_train.jsonl (17,761 rows, no injected noise at all) already sits
in data/ from Phase 1 -- that's your noise-free ceiling. No new script
needed for it; 03_finetune.py just needs a third/fourth --condition
pointed at it (see prompts_for_your_ai_assistant.md for the exact ask).

Run: python src/05_build_random_control.py  (after 02_build_verified_subset.py)
"""
import pandas as pd

from utils import DATA_DIR, save_jsonl

RANDOM_SEED = 777  # deliberately different from the noise-injection seed (42)
                    # so this subsample isn't a deterministic function of it


def main():
    noisy = pd.read_json(DATA_DIR / "noisy_train.jsonl", lines=True)
    verified = pd.read_json(DATA_DIR / "verified_train.jsonl", lines=True)
    target_size = len(verified)

    print(f"Noisy training rows: {len(noisy)}")
    print(f"Target size (matching verified_train.jsonl): {target_size}")

    control = noisy.sample(n=target_size, random_state=RANDOM_SEED).reset_index(drop=True)
    save_jsonl(control.to_dict("records"), DATA_DIR / "random_control_train.jsonl")

    # Transparency check: unlike the verification filter (which removes
    # 100% of the flipped rows it was built to find), a random subsample
    # removes flipped and clean rows in proportion to their share of the
    # data -- so most of the original noise is still in there. Report
    # exactly how much, using the same audit file the verification step
    # already produced.
    try:
        audit = pd.read_json(DATA_DIR / "noise_injection_audit.jsonl", lines=True)
        flipped_texts = set(audit[audit["was_flipped"]]["text"])
        remaining_flips = control["text"].isin(flipped_texts).sum()
        original_flips = len(flipped_texts)
        print(f"\nOriginal injected flips: {original_flips}")
        print(f"Flipped rows still present in this random-removal control: {remaining_flips} "
              f"({remaining_flips / original_flips:.1%} of all injected noise)")
        print("  >>> This is the point: unlike verified_train.jsonl (0 remaining flips),")
        print("  >>> this control is still noisy -- only smaller. That's exactly what makes")
        print("  >>> it a fair test of 'is it the size, or is it the cleaning'.")
    except FileNotFoundError:
        print("\n(noise_injection_audit.jsonl not found -- skipping the noise-retention check,")
        print(" but the row-count-matched file was still written correctly.)")

    print(f"\nDone. {len(control)} rows written -> data/random_control_train.jsonl")
    print("Next: extend 03_finetune.py to add this as a third fine-tuning condition")
    print("(see prompts_for_your_ai_assistant.md).")


if __name__ == "__main__":
    main()
