"""Compare the two tuning procedures at n = 200 and all, on validation data only.

The first full run tuned the networks at n = 200 and all by early stopping on the fixed
validation split, and by grouped 5-fold cross-validation inside the training rows at
n <= 100. The results now use cross-validation at every size, and this check is the evidence
for that change. It covers the HF-only and MF networks with all features. Each seed's
validation mixes are cut into two halves. The first run's procedure selects on one half and
is scored on the other, both ways round; cross-validation, which never sees the validation
split, is scored on the same two halves. The weight decay the first run's procedure picks on
the whole validation split is also recorded, unscored. The test split is never used.

    python -m src.check_tuning      # about 4.5 minutes with 10 workers

Writes tuning_check.csv (one row per seed, size, model, method and scored half) and
tuning_check.md to the results folder.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import FEATURES, TARGET, load_data, split_by_mix
from .run_experiments import OUT_DIR, SEEDS, SIZES, setup_worker, training_rows
from .train import WEIGHT_DECAYS, fit_tuned

VARIANT = "all_features"
MODELS = {"hf_only": "HF-only NN", "mf": "MF NN, no physics"}
CHECK_SIZES = (200, "all")
METHODS = {"validation": "Validation split, as in the first run (select on one half, score on the other)",
           "cv": "Cross-validation inside the training rows, as now (score on each half)"}


def validation_halves(mix, val, seed):
    """Cut the validation rows into two halves, keeping each mix in one half."""
    mixes = np.random.default_rng(10_000 + seed).permutation(np.unique(mix[val]))
    first = np.isin(mix[val], mixes[:len(mixes) // 2])
    return val[first], val[~first]


def rmse(model, x, y):
    with torch.no_grad():
        return float(torch.sqrt(((model(x) - y) ** 2).mean()))


def check_job(job):
    seed, size, name = job
    df = load_data()
    x = torch.tensor(df[FEATURES[VARIANT]].to_numpy(), dtype=torch.float32)
    y = torch.tensor(df[TARGET].to_numpy(), dtype=torch.float32)
    mix = df["mix_id"].to_numpy()
    train, val, _ = split_by_mix(mix, seed)                  # the test rows are not used
    rows = training_rows(train, size)
    halves = validation_halves(mix, val, seed)

    def fit(**kwargs):                                       # same seed as the pipeline's job
        return fit_tuned(name, x[rows], y[rows], mix[rows], 1000 * seed + SIZES.index(size), **kwargs)

    out = []
    for k in (0, 1):
        model, best = fit(cv=False, x_val=x[halves[k]], y_val=y[halves[k]])
        out.append(("validation", 1 - k, rmse(model, x[halves[1 - k]], y[halves[1 - k]]), best))
    model, best = fit(cv=True)
    for k in (0, 1):
        out.append(("cv", k, rmse(model, x[halves[k]], y[halves[k]]), best))
    _, best = fit(cv=False, x_val=x[val], y_val=y[val])      # the first run's own choice
    out.append(("validation_whole", None, None, best))
    return [{"seed": seed, "size": str(size), "model": name, "method": method, "scored_half": half,
             "val_rmse": score, "weight_decay": best["weight_decay"], "epochs": best["epochs"]}
            for method, half, score, best in out]


def write_markdown(checks, out, elapsed, workers):
    scored = checks[checks.method.isin(list(METHODS))]
    per_seed = scored.groupby(["model", "method", "size", "seed"]).val_rmse.mean().unstack("size")
    lines = ["# Tuning check at n = 200 and all (validation data only)", "",
             f"Written by `python -m src.check_tuning`. All features, {checks.seed.nunique()} seeds. "
             "Each seed's validation split is cut into two halves by mix design; the test split is "
             f"never used. Run time: {elapsed / 60:.1f} minutes with {workers} worker processes.", "",
             "## Validation RMSE (MPa)", "",
             "Mean over seeds of the RMSE on the half not used for selecting the setting, averaged "
             "over the two halves. Last column: seeds in which the RMSE with all rows is lower than "
             "with 200.", "",
             "| Model | Tuning | n = 200 | n = all | All rows better in |", "|---|---|---|---|---|"]
    for name, label in MODELS.items():
        for method, how in METHODS.items():
            d = per_seed.loc[(name, method)]
            lines.append(f"| {label} | {how} | {d['200'].mean():.2f} | {d['all'].mean():.2f} | "
                         f"{int((d['all'] < d['200']).sum())}/{len(d)} |")
    lines += ["", "## Weight decay chosen with all rows (seeds)", "",
              "By the first run's procedure on the whole validation split (the choice the first run "
              "made) and by cross-validation (the choice the current results make).", "",
              "| Model | Tuning | " + " | ".join(f"{wd:g}" for wd in WEIGHT_DECAYS) + " |",
              "|---|---|" + "---|" * len(WEIGHT_DECAYS)]
    for name, label in MODELS.items():
        d = checks[(checks["size"] == "all") & (checks.model == name)]
        for method, how in (("validation_whole", "Validation split (first run)"), ("cv", "Cross-validation (now)")):
            counts = d[d.method == method].drop_duplicates("seed").weight_decay.value_counts()
            lines.append(f"| {label} | {how} | "
                         + " | ".join(str(int(counts.get(wd, 0))) for wd in WEIGHT_DECAYS) + " |")
    (out / "tuning_check.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="worker processes")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, size, name) for seed in SEEDS for size in CHECK_SIZES for name in MODELS]
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker) as pool:
        checks = pd.DataFrame([row for rows in pool.map(check_job, jobs, chunksize=1) for row in rows])
    checks["scored_half"] = checks["scored_half"].astype("Int64")
    checks.to_csv(args.out / "tuning_check.csv", index=False)
    write_markdown(checks, args.out, time.time() - start, args.workers)
    print(f"Done in {(time.time() - start) / 60:.1f} minutes; wrote {args.out / 'tuning_check.md'}")


if __name__ == "__main__":
    main()
