"""
Step 1: download ADE Corpus V2 (public, de-identified -- no new ethics
approval needed), dedupe it, and carve out a held-out test set that both
the baseline and verified models will be scored against.

Run: python src/01_load_and_split.py
"""
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from utils import DATA_DIR, save_jsonl

TEST_FRACTION = 0.15
RANDOM_SEED = 42  # fixed seed = your split is reproducible; CodeSaathi's eval
                   # wasn't seed-fixed at first and that cost you a 12.5-point
                   # swing re-running the same model -- don't repeat that here.


def main():
    print("Loading Ade_corpus_v2_classification ...")
    clf = load_dataset("ade-benchmark-corpus/ade_corpus_v2", "Ade_corpus_v2_classification")["train"]
    df = clf.to_pandas()
    print(f"  raw rows: {len(df)}")

    # Dedupe exact-duplicate sentences first, same principle as the
    # patient-level split for image data: a sentence that appears in both
    # train and test quietly inflates your reported accuracy.
    before = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"  after de-dup: {len(df)} (removed {before - len(df)})")
    print(f"  label balance: {df['label'].value_counts().to_dict()}  (1 = Related/ADE, 0 = Not-Related)")

    train_df, test_df = train_test_split(
        df, test_size=TEST_FRACTION, random_state=RANDOM_SEED, stratify=df["label"]
    )
    print(f"  train: {len(train_df)}  |  held-out test: {len(test_df)}")

    # This is the BASELINE training set: every row, trusted as-is.
    save_jsonl(train_df.to_dict("records"), DATA_DIR / "baseline_train.jsonl")
    # Same held-out test set will be used to score BOTH baseline and verified models.
    save_jsonl(test_df.to_dict("records"), DATA_DIR / "held_out_test.jsonl")

    # Also pull the relation-extraction config -- script 02 uses this to
    # check which "Related" rows are actually corroborated by an extracted
    # drug-effect pair, instead of trusting the classification label alone.
    print("\nLoading Ade_corpus_v2_drug_ade_relation ...")
    rel = load_dataset("ade-benchmark-corpus/ade_corpus_v2", "Ade_corpus_v2_drug_ade_relation")["train"]
    rel_df = rel.to_pandas()
    print(f"  relation rows: {len(rel_df)}")
    rel_df.to_json(DATA_DIR / "drug_ade_relations.jsonl", orient="records", lines=True)

    print("\nDone. Next: python src/02_build_verified_subset.py")


if __name__ == "__main__":
    main()
