"""Check the tuning used at n = 200 and all, on validation data only.

At those sizes the pipeline tunes each network by early stopping on the fixed validation
split; at n <= 100 it uses grouped 5-fold cross-validation inside the training rows. This
check compares the two for the HF-only and MF networks with all features. Each seed's
validation mixes are cut into two halves. Validation-split tuning selects on one half and
is scored on the other, both ways round; cross-validation tuning, which never sees the
validation split, is scored on the same two halves. The test split is never used.

    python -m src.check_tuning      # about 4 minutes with 10 workers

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
CHECK_SIZES = ("200", "all")
METHODS = {"validation": "Validation split, as in the results (select on one half, score on the other)",
           "cv": "Cross-validation inside the training rows (score on each half)"}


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
    rows = training_rows(train, size if size == "all" else int(size))
    halves = validation_halves(mix, val, seed)
    tune_seed = 1000 * seed + SIZES.index(size if size == "all" else int(size))  # as in the pipeline
    out = []
    for k in (0, 1):
        model, best = fit_tuned(name, x[rows], y[rows], mix[rows], x[halves[k]], y[halves[k]],
                                tune_seed, cv=False)
        out.append(("validation", 1 - k, rmse(model, x[halves[1 - k]], y[halves[1 - k]]), best))
    model, best = fit_tuned(name, x[rows], y[rows], mix[rows], None, None, tune_seed, cv=True)
    for k in (0, 1):
        out.append(("cv", k, rmse(model, x[halves[k]], y[halves[k]]), best))
    return [{"seed": seed, "size": size, "model": name, "method": method, "scored_half": half,
             "val_rmse": score, "weight_decay": best["weight_decay"], "epochs": best["epochs"]}
            for method, half, score, best in out]


def write_markdown(checks, runs, out, elapsed, workers):
    per_seed = (checks.groupby(["model", "method", "size", "seed"]).val_rmse.mean()
                .unstack("size"))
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
              "By the pipeline (`results/runs.csv`, early stopping on the whole validation split) "
              "and by cross-validation in this check.", "",
              "| Model | Tuning | " + " | ".join(f"{wd:g}" for wd in WEIGHT_DECAYS) + " |",
              "|---|---|" + "---|" * len(WEIGHT_DECAYS)]
    for name, label in MODELS.items():
        piped = runs[(runs.variant == VARIANT) & (runs["size"] == "all") & (runs.model == name)]
        cv = checks[(checks["size"] == "all") & (checks.model == name) & (checks.method == "cv")
                    & (checks.scored_half == 0)]
        for how, d in (("Validation split (pipeline)", piped), ("Cross-validation", cv)):
            counts = d.weight_decay.value_counts()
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
    checks.to_csv(args.out / "tuning_check.csv", index=False)
    runs = pd.read_csv(OUT_DIR / "runs.csv", dtype={"size": str})
    write_markdown(checks, runs, args.out, time.time() - start, args.workers)
    print(f"Done in {(time.time() - start) / 60:.1f} minutes; wrote {args.out / 'tuning_check.md'}")


if __name__ == "__main__":
    main()
