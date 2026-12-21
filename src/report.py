"""Metrics, tables and figures for results/."""
import math
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402

from . import train as cfg  # noqa: E402
from .data import FEATURES, MIX, TARGET, WB, split_by_mix  # noqa: E402
from .low_fidelity import A, B, PCA_TABLE, TABLE_RANGE, f_lf  # noqa: E402
from .models import StrengthNet  # noqa: E402

LABELS = {"lf_formula": "Low-fidelity formula", "hf_only": "HF-only NN",
          "linear": "Linear regression", "mf": "MF NN, no physics", "mf_pinn": "MF-PINN"}
ORDER = ["lf_formula", "hf_only", "linear", "mf", "mf_pinn"]   # the five models, in README order
VARIANTS = {"all_features": "All features", "ratio_only": "Ratio only"}
# Reference-palette slots 1 to 4 in fixed order, plus a marker shape per model as a second
# cue. The formula is a gray reference line or gray points, never a series color.
COLORS = {"mf_pinn": "#257de0", "mf": "#f47230", "hf_only": "#00b894", "linear": "#f2a600"}
MARKERS = {"mf_pinn": "o", "mf": "s", "hf_only": "^", "linear": "D"}
INK, INK_2, GRID, AXIS, WASH = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
                     "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 150})


def metrics(y, pred):
    """RMSE, MAE (MPa) and R^2 of predictions against measured strengths."""
    err = np.asarray(pred, dtype=float) - y
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "r2": float(1.0 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}


def pm(mean, std, digits=2):
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


PSI_TO_MPA = 0.006894757          # 1 psi in MPa
KGF_CM2_TO_MPA = 0.0980665         # 1 kgf/cm² in MPa


def _range(values):
    return f"{np.min(values):.2f} to {np.max(values):.2f}"


def data_facts(df, seeds):
    """Facts about the data, the formula and the splits that the README quotes."""
    groups = df.groupby("mix_id").size()
    splits = [split_by_mix(df["mix_id"].to_numpy(), s) for s in seeds]
    sizes = np.array([[len(p) for p in s] for s in splits])
    lf_on_data = f_lf(df[WB].to_numpy())
    table = np.array(PCA_TABLE, dtype=float)
    return [
        ("Rows", len(df)),
        ("Mix designs", len(groups)),
        ("Mix designs with more than one row", int((groups > 1).sum())),
        ("Rows that repeat another row exactly", int(len(df) - len(df.drop_duplicates(MIX + ["Age (day)", TARGET])))),
        ("Ages (days)", ", ".join(str(a) for a in sorted(df["Age (day)"].unique()))),
        ("Water-to-binder ratio, min to max", f"{df[WB].min():.4f} to {df[WB].max():.4f}"),
        ("Compressive strength (MPa), min to max", f"{df[TARGET].min():.2f} to {df[TARGET].max():.2f}"),
        ("Compressive strength (MPa), mean and std", f"{df[TARGET].mean():.2f}, {df[TARGET].std():.2f}"),
        ("Low-fidelity A (MPa) and B", f"{A:.2f}, {B:.3f}"),
        ("Largest gap between the fit and a table row (MPa)", f"{np.abs(f_lf(table[:, 1]) - table[:, 0]).max():.2f}"),
        ("Low-fidelity formula over the data's ratios (MPa)", f"{lf_on_data.min():.2f} to {lf_on_data.max():.2f}"),
        ("Strength factor per 0.1 rise in the ratio, B**-0.1", f"{B ** -0.1:.3f}"),
        ("Original notebook's low-fidelity values, 1000 / (3.5 * ratio)", _range(1000 / (3.5 * df[WB]))),
        ("Original notebook's physics relation, 984 / 4**ratio", _range(984 / 4 ** df[WB])),
        ("14,000 psi in MPa and in kgf/cm²", f"{14000 * PSI_TO_MPA:.2f}, {14000 * PSI_TO_MPA / KGF_CM2_TO_MPA:.1f}"),
        ("Train rows per seed, min to max", f"{sizes[:, 0].min()} to {sizes[:, 0].max()}"),
        ("Validation rows per seed, min to max", f"{sizes[:, 1].min()} to {sizes[:, 1].max()}"),
        ("Test rows per seed, min to max", f"{sizes[:, 2].min()} to {sizes[:, 2].max()}"),
    ]


def parameter_counts():
    """Trainable parameters of each fitted model, for each input set."""
    rows = []
    for v, title in VARIANTS.items():
        d = len(FEATURES[v])
        x, y = torch.rand(8, d) + 0.5, torch.rand(8) + 20.0    # shapes only
        for m, use_lf in (("hf_only", False), ("mf", True)):
            n = sum(p.numel() for p in StrengthNet(x, y, use_lf).parameters())
            rows.append((title, "MF NN and MF-PINN" if use_lf else LABELS[m], n))
        rows.append((title, LABELS["linear"], d + 1))
    return md_table(["Inputs", "Model", "Trainable parameters"], rows)


def main_table(runs, variant):
    """The five models with the full training split: mean ± std over seeds."""
    rows = []
    for m in ORDER:
        r = runs[(runs.variant == variant) & (runs["size"] == "all") & (runs.model == m)]
        rows.append([LABELS[m], pm(r.rmse.mean(), r.rmse.std()), pm(r.mae.mean(), r.mae.std()),
                     pm(r.r2.mean(), r.r2.std(), 3)])
    return md_table(["Model", "Test RMSE (MPa)", "Test MAE (MPa)", "Test R²"], rows)


def size_table(runs, variant, sizes):
    """Test RMSE against the number of measured training rows."""
    rows = []
    for m in ORDER:
        r = runs[(runs.variant == variant) & (runs.model == m)]
        rows.append([LABELS[m]] + [pm(r[r["size"] == s].rmse.mean(), r[r["size"] == s].rmse.std())
                                   for s in sizes])
    return md_table(["Model"] + [f"n = {s}" for s in sizes], rows)


COMPARISONS = [("mf_pinn", "hf_only"), ("mf", "hf_only"), ("mf_pinn", "mf"), ("mf_pinn", "linear")]


def sign_test_p(wins, n):
    """Two-sided exact sign test: the chance of a split of wins at least this uneven
    if each model were equally likely to win each seed."""
    k = min(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilcoxon_p(d):
    """Two-sided exact Wilcoxon signed-rank test on paired differences (zeros dropped),
    by enumerating every pattern of signs, which is exact for ten seeds."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    ranks = pd.Series(np.abs(d)).rank().to_numpy()             # average ranks for ties
    signs = (np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1
    w_null, center = signs @ ranks, ranks.sum() / 2            # W+ under every sign pattern
    w = ranks[d > 0].sum()
    return float(np.mean(np.abs(w_null - center) >= abs(w - center) - 1e-9))


def paired_diffs(runs, variant, size, a, b):
    """Per-seed test RMSE of model a minus model b."""
    p = runs[runs.variant == variant].pivot_table(index=["size", "seed"], columns="model", values="rmse")
    return (p.loc[size, a] - p.loc[size, b]).to_numpy()


def paired_table(runs, variant, sizes):
    """Per-seed RMSE differences (first model minus second), wins and a Wilcoxon p-value."""
    rows = []
    for s in sizes:
        cells = []
        for a, b in COMPARISONS:
            d = paired_diffs(runs, variant, s, a, b)
            cells.append(f"{d.mean():+.2f} ± {d.std(ddof=1):.2f} ({int((d < 0).sum())}/{len(d)}, "
                         f"p = {wilcoxon_p(d):.3f})")
        rows.append([f"n = {s}"] + cells)
    return md_table(["Training rows"] + [f"{LABELS[a]} minus {LABELS[b]}" for a, b in COMPARISONS], rows)


def tests_table(runs, variant, sizes, a="mf_pinn", b="hf_only"):
    """Paired tests of one model against another at each training size."""
    rows = []
    for s in sizes:
        d = paired_diffs(runs, variant, s, a, b)
        wins, n = int((d < 0).sum()), int((d != 0).sum())
        rows.append([f"n = {s}", f"{d.mean():+.2f} ± {d.std(ddof=1):.2f}", f"{wins}/{len(d)}",
                     f"{sign_test_p(wins, n):.3f}", f"{wilcoxon_p(d):.3f}"])
    return md_table(["Training rows", "Mean difference (MPa)", f"{LABELS[a]} lower in",
                     "Sign test p", "Wilcoxon signed-rank p"], rows)


def choice_table(runs, variant, sizes):
    """How often each physics weight (and weight decay) was chosen for the PINN."""
    r = runs[(runs.variant == variant) & (runs.model == "mf_pinn")]
    rows = []
    for s in sizes:
        rs = r[r["size"] == s]
        rows.append([f"n = {s}", rs.tuning.iloc[0]]
                    + [int((rs.lam == lam).sum()) for lam in cfg.LAMBDAS]
                    + [int((rs.weight_decay == wd).sum()) for wd in cfg.WEIGHT_DECAYS])
    return md_table(["Training rows", "Tuned by"] + [f"λ = {lam:g}" for lam in cfg.LAMBDAS]
                    + [f"weight decay {wd:g}" for wd in cfg.WEIGHT_DECAYS], rows)


def write_markdown(df, runs, out, sizes, elapsed, workers):
    n_all = runs[runs["size"] == "all"].n_train
    parts = ["# Results", "",
             "Generated by `python -m src.run_experiments`. Every value is the mean ± sample "
             "standard deviation over the seeds of the test-set metric; full precision is in "
             "`summary.csv` and `runs.csv`.", "",
             f"Seeds: {runs.seed.nunique()}. `all` means the whole training split: "
             f"{n_all.min()} to {n_all.max()} rows depending on the seed.", ""]
    n_seeds = runs.seed.nunique()
    pvals = [wilcoxon_p(paired_diffs(runs, v, s, a, b)) for v in VARIANTS for s in sizes for a, b in COMPARISONS]
    n_tests = len(pvals)
    for v, title in VARIANTS.items():
        parts += [f"## {title}: all training rows", "", main_table(runs, v), "",
                  f"## {title}: test RMSE (MPa) against training rows", "", size_table(runs, v, sizes), "",
                  f"## {title}: paired RMSE differences (MPa)", "",
                  "First model minus second, per seed, then mean ± std; negative means the first "
                  "model is better. In brackets: seeds where the first model had the lower RMSE, "
                  "and the two-sided exact Wilcoxon signed-rank p-value of the per-seed differences.", "",
                  paired_table(runs, v, sizes), "",
                  f"## {title}: MF-PINN against HF-only NN, paired tests", "",
                  tests_table(runs, v, sizes), "",
                  f"## {title}: settings chosen for the MF-PINN", "", choice_table(runs, v, sizes), ""]
    parts += ["## About the p-values", "",
              f"Both tests are two-sided and exact, on the {n_seeds} per-seed differences. They treat "
              "the seeds as independent, but the seeds' test splits overlap, so the p-values are if "
              f"anything too small. They are not corrected for the {n_tests} comparisons in the paired "
              f"tables: {sum(p < 0.05 for p in pvals)} of the {n_tests} Wilcoxon p-values are below "
              f"0.05, and {sum(p < 0.05 / n_tests for p in pvals) or 'none'} below {0.05 / n_tests:.5f}, the "
              f"Bonferroni threshold for {n_tests} comparisons. With {n_seeds} seeds the sign test gives p = "
              + ", ".join(f"{sign_test_p(k, n_seeds):.3f} for {k} of {n_seeds}"
                          for k in range(n_seeds, max(n_seeds - 4, 0), -1)) + ".", ""]
    parts += ["## Data, formula and splits", "", md_table(["Quantity", "Value"], data_facts(df, sorted(runs.seed.unique()))), "",
              "## Model sizes", "", parameter_counts(), "",
              "## Run", "",
              md_table(["Item", "Value"], [
                  ("Wall-clock time (min)", f"{elapsed / 60:.1f}"), ("Worker processes", workers),
                  ("Python", platform.python_version()), ("PyTorch", torch.__version__),
                  ("NumPy", np.__version__), ("pandas", pd.__version__),
                  ("scikit-learn", sklearn.__version__), ("Matplotlib", matplotlib.__version__),
                  ("Platform", platform.platform())]), ""]
    (out / "results.md").write_text("\n".join(parts))


def write_csvs(runs, out):
    cols = ["variant", "seed", "size", "model", "n_train", "rmse", "mae", "r2",
            "weight_decay", "lam", "epochs", "held_out_mse", "tuning"]
    runs[cols].to_csv(out / "runs.csv", index=False)
    summary = runs.groupby(["variant", "size", "model"], sort=False)[["rmse", "mae", "r2"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_rmse_vs_n(runs, out, sizes):
    """Test RMSE against training rows, one line per model, ± 1 std band over seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (v, title) in zip(axes, VARIANTS.items()):
        r = runs[runs.variant == v]
        xs = [r[r["size"] == s].n_train.mean() for s in sizes]
        for m in ["mf_pinn", "mf", "hf_only", "linear"]:
            g = r[r.model == m].groupby("size", sort=False).rmse
            mean, std = g.mean().reindex(sizes), g.std().reindex(sizes)
            ax.fill_between(xs, mean - std, mean + std, color=COLORS[m], alpha=0.10, lw=0)
            ax.plot(xs, mean, color=COLORS[m], lw=1.8, marker=MARKERS[m], ms=6, mec="white",
                    mew=1, label=LABELS[m], solid_capstyle="round")
        lf = r[r.model == "lf_formula"].rmse.mean()
        ax.axhline(lf, color=INK_2, lw=1.2, ls=(0, (6, 4)), label="Low-fidelity formula alone")
        ax.annotate(f"formula alone: {lf:.2f} MPa", (xs[-1], lf), xytext=(0, 5),
                    textcoords="offset points", ha="right", va="bottom", color=INK_2, fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(xs, [str(s) for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Measured training rows (n)")
        ax.set_ylabel("Test RMSE (MPa)")
        ax.set_title(title, loc="left", fontsize=11)
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig_rmse_vs_n.png")
    plt.close(fig)


def fig_pred_vs_measured(df, runs, out, seed=0):
    """Predicted against measured strength on one seed's test split, full training split."""
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.6), sharex=True, sharey=True)
    y = df[TARGET].to_numpy()
    test = split_by_mix(df["mix_id"].to_numpy(), seed)[2]
    lim = (0, 90)
    for row, (v, title) in zip(axes, VARIANTS.items()):
        for ax, m in zip(row, ORDER):
            r = runs[(runs.variant == v) & (runs.seed == seed) & (runs["size"] == "all") & (runs.model == m)].iloc[0]
            ax.plot(lim, lim, color=AXIS, lw=1)
            ax.scatter(y[test], r.pred, s=16, color=COLORS.get(m, INK_2), marker=MARKERS.get(m, "o"),
                       edgecolors="white", linewidths=0.5, alpha=0.9)
            ax.text(0.04, 0.96, f"RMSE {r.rmse:.2f} MPa", transform=ax.transAxes, va="top",
                    color=INK_2, fontsize=9)
            ax.set_title(f"{LABELS[m]}" if v == "all_features" else "", fontsize=10)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_aspect("equal")
            style(ax)
        row[0].set_ylabel(f"{title}\nPredicted (MPa)")
    for ax in axes[-1]:
        ax.set_xlabel("Measured (MPa)")
    fig.suptitle(f"Test split of seed {seed}, models trained on the full training split",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_pred_vs_measured.png")
    plt.close(fig)


def fig_curves(df, runs, out, wb_grid, seed=0, sizes=(25, "all")):
    """Ratio-only fits against the water-to-binder ratio, with the formula and the data."""
    fig, axes = plt.subplots(1, len(sizes), figsize=(11, 4.6), sharey=True)
    wb, y = df[WB].to_numpy(), df[TARGET].to_numpy()
    train, _, test = split_by_mix(df["mix_id"].to_numpy(), seed)
    r = runs[(runs.variant == "ratio_only") & (runs.seed == seed)]
    for ax, s in zip(axes, sizes):
        rows = train if s == "all" else train[:int(s)]
        ax.axvspan(*TABLE_RANGE, color=WASH, lw=0, zorder=0)
        ax.text(np.mean(TABLE_RANGE), 2, "physics term applies here\n(range of the PCA table)",
                ha="center", va="bottom", color=INK_2, fontsize=8)
        ax.scatter(wb[test], y[test], s=14, facecolors="none", edgecolors=AXIS, linewidths=0.8,
                   label="Measured, test rows")
        ax.scatter(wb[rows], y[rows], s=14, color=INK_2, edgecolors="white", linewidths=0.4,
                   label="Measured, training rows")
        ax.plot(wb_grid, f_lf(wb_grid), color=INK_2, lw=1.2, ls=(0, (6, 4)),
                label="Low-fidelity formula (Abrams' law)")
        for m in ["linear", "hf_only", "mf", "mf_pinn"]:      # MF-PINN drawn last, on top
            ax.plot(wb_grid, r[(r["size"] == s) & (r.model == m)].iloc[0].grid, color=COLORS[m],
                    lw=1.8, label=LABELS[m])
        ax.set_title(f"n = {len(rows)} training rows" + (" (all)" if s == "all" else ""),
                     loc="left", fontsize=11)
        ax.set_xlabel(WB)
        ax.set_xlim(wb_grid[0], wb_grid[-1])
        ax.set_ylim(0, 90)
        style(ax)
    axes[0].set_ylabel("Compressive strength (MPa)")
    handles, labels = axes[-1].get_legend_handles_labels()
    order = [labels.index(lab) for lab in ["Measured, training rows", "Measured, test rows",
                                           "Low-fidelity formula (Abrams' law)"]
             + [LABELS[m] for m in ["mf_pinn", "mf", "hf_only", "linear"]]]
    axes[-1].legend([handles[i] for i in order], [labels[i] for i in order],
                    loc="upper right", fontsize=8.5)
    fig.suptitle(f"Ratio-only models, seed {seed}", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_curves_ratio_only.png")
    plt.close(fig)


def write_all(df, runs, out, sizes, wb_grid, elapsed, workers):
    """Write every table and figure."""
    out.mkdir(parents=True, exist_ok=True)
    runs = runs.copy()
    runs["size"] = runs["size"].astype(str)
    sizes = [str(s) for s in sizes]
    write_csvs(runs, out)
    write_markdown(df, runs, out, sizes, elapsed, workers)
    fig_rmse_vs_n(runs, out, sizes)
    fig_pred_vs_measured(df, runs, out)
    fig_curves(df, runs, out, wb_grid, sizes=("25", "all"))
