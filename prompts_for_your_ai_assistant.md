# Historical prompts from the two-condition pilot

These early development notes refer to superseded scripts and predate the
current protocol. For the completed study use the
[reproduction guide](docs/REPRODUCIBILITY_AND_PROOFS.md).

## 1. First run / sanity check

```
Open this ade-verified-pipeline project. Create a virtualenv, install
requirements.txt, and run src/01_load_and_split.py. Show me the printed
label balance and row counts, and tell me if anything looks wrong before
I spend credits on fine-tuning.
```

## 2. If an Adaption SDK call throws a TypeError (signatures drift between versions)

```
The adaption package installed here is a newer/older version than this
code expects -- run `pip show adaption` to check the version, then
`python -c "import inspect; from adaption.resources.autoscientist import
AutoscientistResource; print(inspect.signature(AutoscientistResource.create))"`
(swap in whichever resource/method the traceback points at) to see the
REAL current signature, and fix the call in src/03_finetune.py or
src/04_evaluate.py to match -- don't guess, read the installed source.
```

## 3. Eyeball the verification filter before trusting it

```
Read data/verified_train.jsonl and the dropped-rows list that
02_build_verified_subset.py printed. Show me 15 random dropped rows and
15 random kept "Related" rows side by side. I want to sanity-check by eye
that the corroboration rule is actually separating weak labels from solid
ones, not just dropping things at random.
```

## 4. After 03_finetune.py finishes

```
Read data/trained_models.json. Tell me the status and best_win_rate for
both runs. If either status is "failed", print its error field and help
me debug before I move to evaluation.
```

## 5. Once 04_evaluate.py gives you real numbers

```
Read data/final_results.json. Help me write the Results and Conclusion
paragraphs of the THRIVE 2027 abstract (300-word limit total, Background/
Objectives/Methods/Results/Conclusion format) using these exact numbers --
don't round them to look nicer, and if verified underperformed baseline on
any metric, say so plainly rather than cherry-picking the metrics that
look good.
```

## 6. Stretch goal, if you have time before the 15th

```
Add a statistical significance check (e.g., McNemar's test on the paired
predictions) comparing the baseline and verified models' correctness on
the held-out test set, and add that p-value to final_results.json. A
reviewer's next question after seeing a delta is always "is that real or
noise."
```
