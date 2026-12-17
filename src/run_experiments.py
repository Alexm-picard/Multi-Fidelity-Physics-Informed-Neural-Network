"""Run every experiment and write all tables and figures to results/.

    python -m src.run_experiments                # everything the README reports
    python -m src.run_experiments --workers 4    # same numbers with fewer processes

Each (input set, seed, training-set size, model) job seeds itself, so the numbers do not
depend on the number of workers or the order in which jobs finish.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import report
from .data import FEATURES, TARGET, load_data, split_by_mix
from .low_fidelity import f_lf
from .train import NEURAL_MODELS, fit_linear, fit_tuned

SEEDS = tuple(range(10))
SIZES = (25, 50, 100, 200, "all")
WB_GRID = np.linspace(0.2, 1.0, 161)   # ratios for the fitted-curve figure (ratio-only inputs)
OUT_DIR = Path(__file__).resolve().parent.parent / "results"


def setup_worker():
    """One thread per process and deterministic kernels, so reruns give identical numbers."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def training_rows(train, size):
    """The first `size` rows of the seeded training order, or all of them."""
    return train if size == "all" else train[:size]


def run_job(job):
    """Tune and fit one neural model for one input set, seed and training-set size."""
    variant, seed, size, name = job
    df = load_data()
    x = torch.tensor(df[FEATURES[variant]].to_numpy(), dtype=torch.float32)
    y = torch.tensor(df[TARGET].to_numpy(), dtype=torch.float32)
    mix = df["mix_id"].to_numpy()
    train, val, test = split_by_mix(mix, seed)
    rows = training_rows(train, size)
    model, best = fit_tuned(name, x[rows], y[rows], mix[rows], x[val], y[val],
                            seed=1000 * seed + SIZES.index(size))
    with torch.no_grad():
        pred = model(x[test]).double().numpy()
        grid = None
        if variant == "ratio_only":
            grid = model(torch.tensor(WB_GRID, dtype=torch.float32)[:, None]).double().numpy()
    return {"variant": variant, "seed": seed, "size": size, "model": name,
            "n_train": len(rows), **best, "pred": pred, "grid": grid}


def run_baselines(df, variant, seed, size):
    """The low-fidelity formula alone and linear regression, on the same split."""
    x, y = df[FEATURES[variant]].to_numpy(), df[TARGET].to_numpy()
    train, _, test = split_by_mix(df["mix_id"].to_numpy(), seed)
    rows = training_rows(train, size)
    predict = fit_linear(x[rows], y[rows])
    curve = variant == "ratio_only"
    common = {"variant": variant, "seed": seed, "size": size, "n_train": len(rows)}
    return [
        {**common, "model": "lf_formula", "pred": f_lf(x[test, 0]),
         "grid": f_lf(WB_GRID) if curve else None},
        {**common, "model": "linear", "pred": predict(x[test]),
         "grid": predict(WB_GRID[:, None]) if curve else None},
    ]


def main():
    parser = argparse.ArgumentParser(description="Regenerate every table and figure.")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="processes to use (default: all CPU cores)")
    parser.add_argument("--seeds", type=int, default=len(SEEDS),
                        help="use only the first K seeds, for a quick check")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output folder")
    args = parser.parse_args()
    seeds = SEEDS[:args.seeds]

    df = load_data()
    jobs = [(v, s, n, m) for m in NEURAL_MODELS for v in FEATURES for s in seeds for n in SIZES]
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker) as pool:
        runs = list(pool.map(run_job, jobs))
    runs += [r for v in FEATURES for s in seeds for n in SIZES for r in run_baselines(df, v, s, n)]
    elapsed = time.time() - start

    y = df[TARGET].to_numpy()
    for r in runs:
        r.update(report.metrics(y[split_by_mix(df["mix_id"].to_numpy(), r["seed"])[2]], r["pred"]))
    report.write_all(df, pd.DataFrame(runs), args.out, SIZES, WB_GRID, elapsed, args.workers)
    print(f"Wrote results to {args.out} in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
