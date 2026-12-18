# Multi-Fidelity Physics-Informed Neural Network for Concrete Strength

A neural network that predicts the compressive strength of concrete by correcting a published empirical formula (Abrams' law) with measured data, trained with a physics term that penalizes departures from the formula's rate of decline. It is compared with four baselines on 10 random splits of the UCI concrete data, grouped by mix design, at five training-set sizes. With all eight inputs, the physics-informed model had the lowest mean test RMSE of the five models at four of the five sizes, but its differences from a plain network were small and none is statistically significant. The largest, and the closest to significance, is with 25 measured rows: 9.44 MPa against 9.97, lower in 8 of 10 splits (Wilcoxon signed-rank p = 0.064). The amount of measured data and the choice of inputs matter far more than the choice of model. Details are in [Results](#5-results). The tuning procedure was changed after a first full run; the reasons, and what had been seen before the change, are [in the method](#why-cross-validation-at-every-size).

## 1. What this is

This repository started as my final project for ECE 491 (Deep Learning), built with Max Ernenwein. That version is kept exactly as submitted in [`original/`](original/) and at the tag [`v1-class-project`](https://github.com/Alexm-picard/Multi-Fidelity-Physics-Informed-Neural-Network/tree/v1-class-project).

Everything else is my follow-up after the course: the same idea rebuilt as a reproducible study, with a published low-fidelity model on the right scale, a properly constrained physics term, held-out test data, four baselines, ten seeds and an experiment that varies how much measured data the models get. Every number and figure below can be regenerated from a clean checkout ([How to run](#8-how-to-run)).

## 2. The problem and the multi-fidelity idea

Concrete strength is measured by casting cylinders, curing them for weeks and crushing them, so measurements are slow and expensive. Empirical formulas are free but rough. Multi-fidelity learning combines the two: plenty of cheap, approximate (low-fidelity) information and a few accurate (high-fidelity) measurements. This study asks one question: **when only a few measurements are available, does starting from a formula and a physics constraint help a neural network predict strength?**

Here the low-fidelity source is a closed-form formula, so its "plentiful data" costs nothing: it can be evaluated at any input. The network therefore takes the formula's value as an input and learns a correction to it, and a physics term keeps that correction consistent with how the formula depends on the water-to-binder ratio. That makes the method closer to **physics-informed residual learning** than to classic multi-fidelity learning, where the low-fidelity source (a cheap simulator, say) is only available as a set of samples and a separate network has to learn it first. The repository keeps its original name.

## 3. The data

The data is the [Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) from the UCI Machine Learning Repository (I-Cheng Yeh, 1998, [doi:10.24432/C5PK67](https://doi.org/10.24432/C5PK67), CC BY 4.0). Each of its 1,030 rows is one laboratory test: the amounts of seven ingredients in kg per m³ of concrete (cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate and fine aggregate), the age of the specimen in days and its measured compressive strength in MPa.

- **The 28-day filter.** `original/Concrete Compressive Strength.csv` keeps the 706 rows tested at 28 days or more (ages 28 to 365 days). Checked against the raw UCI file (`Concrete_Data.xls`), it holds exactly the UCI rows aged 28 days or more, with the same values up to floating-point rounding, in a different order, plus one added column. (That check needs the raw file and an extra package to read it, so it is not part of the run script.)
- **The water-to-binder ratio.** The added column is labeled "Water/Cement Ratio", but in every row it equals water / (cement + blast furnace slag + fly ash), all by mass. Slag and fly ash count as binder alongside cement, so this is the water-to-binder ratio (w/b). The new code renames the column "Water-to-binder ratio", recomputes it from the raw columns and checks that the two agree. The CSV itself is unchanged.
- **Repeated mixes.** The 706 rows come from 421 mix designs. 141 of them appear more than once, mostly the same mix tested at different ages, and 16 rows repeat another row exactly. Every split therefore keeps all rows of a mix on one side, so no test mix is ever seen in training.

Across the 706 rows, w/b runs from 0.2351 to 0.9000 and strength from 8.54 to 82.60 MPa (mean 41.45, standard deviation 15.35).

## 4. The method

### Low-fidelity model: Abrams' law with published constants

`f_LF(w/b) = A / B^(w/b)`

A and B come from Table 9-3 (metric) of the Portland Cement Association's *Design and Control of Concrete Mixtures* (S. H. Kosmatka, B. Kerkhoff and W. C. Panarese, 14th ed., 2002). The table relates the water-to-cementitious-materials ratio by mass to the 28-day compressive strength of non-air-entrained concrete, from 45 MPa at 0.38 down to 15 MPa at 0.79. [`src/low_fidelity.py`](src/low_fidelity.py) fits ln f = ln A - (w/b) ln B to the table's seven rows by least squares, which gives **A = 122.32 MPa and B = 13.927**, within 0.50 MPa of every row. No project data goes into the fit, so the formula is the same for every split and cannot leak test information.

On this data's ratios (0.2351 to 0.9000) the formula gives 11.43 to 65.86 MPa, the same scale as the measured 8.54 to 82.60 MPa. It is still expected to be biased. The table describes plain portland-cement concrete at 28 days, while this data includes slag, fly ash, superplasticizer and ages up to 365 days, and feeding it w/b treats slag and fly ash as if they were cement. That is what makes it low fidelity.

**Source check.** The table's values were taken from two reproductions: a [university course handout](https://faculty.kfupm.edu.sa/ce/sud/Teaching/CE%20303-131/Tables-Conc-Des.doc) (King Fahd University of Petroleum and Minerals, Word document) that reproduces the metric table, and a [Pennsylvania Aggregates and Concrete Association flyer](https://www.pacaweb.org/uploads/documents/WaterToCement.pdf) that reproduces the inch-pound version and attributes it to ACI 211.1. The PCA book itself was not available to check, and ACI 211.1 was not checked directly.

Why this source and not the alternatives:
- Fitting A and B on the training split would build the low-fidelity source from the same measurements it is meant to supplement, and the 25-row runs would have to refit it on those 25 rows.
- Abrams' own constants, as secondary sources give them (14,000 psi and B = 7), come from tests on 1918 cements, and whether his ratio was by volume or by mass could not be confirmed: the 1918 bulletin itself was not readable.

### Inputs

Two input sets run on the same splits:
- **All features:** w/b, binder content (cement + slag + fly ash), slag share of the binder, fly-ash share of the binder, superplasticizer, coarse aggregate, fine aggregate and the log of age. This is an invertible rewrite of the eight raw UCI inputs, so it carries exactly the same information. It makes w/b a separate input, so the physics term can change the ratio while the rest of the mix stays fixed.
- **Ratio only:** w/b alone, as in the original project.

### Networks

Every neural model uses the same small network: a linear layer plus a multilayer perceptron with two hidden layers of 32 tanh units, on inputs standardized with statistics of its own training rows.
- **HF-only NN:** `strength = mean + std * net(x)`.
- **MF NN:** `strength = f_LF(w/b) + mean_r + std_r * net([x, f_LF(w/b)])`, where `mean_r` and `std_r` describe the training residuals (measured minus formula). The formula enters twice: as an extra input and as the baseline the network corrects. The linear layer lets the correction rescale the formula; splitting the correction into a linear and a nonlinear part follows the composite multi-fidelity network of Meng and Karniadakis (2020).
- **MF-PINN:** the MF NN trained with the physics term below.

With all features, the HF-only network has 1,386 trainable parameters and the MF networks 1,419 (the formula adds one input); with the ratio only, 1,155 and 1,188. Linear regression has 9 and 2.

The formula is fed in directly rather than through a separate network trained on thousands of its samples, which is the classic multi-fidelity setup. Such a network would only reproduce a closed-form curve up to its own fitting error, and it would add choices (how many samples, over what range, what architecture) without adding information.

### Physics term

Abrams' law is the solution of df/d(w/b) = -ln(B) f: every 0.1 rise in w/b multiplies strength by the same factor, B^-0.1 = 0.768. The PINN adds this term to its loss:

```
λ * mean( ((∂ŷ/∂(w/b) + ln(B) * ŷ) / s_y)² )
```

Here ŷ is the predicted strength, the derivative comes from autograd with the other inputs held fixed, and s_y is the standard deviation of strength in the training rows. The term is evaluated at 256 collocation points per run: training inputs with w/b redrawn uniformly between 0.38 and 0.79, the range the PCA table covers and so the range where the published relation is supported.
- **What it constrains:** how fast strength falls as w/b rises, not its level. It is zero for C / B^(w/b) with any C, so the model can rescale the formula (and with all features, C can depend on the rest of the mix), but it pays for bending away from Abrams' rate of decline.
- **Why it can't be gamed:** it is squared, so it is zero only when the model follows the relation, and departures in either direction cost. Pushing the output up or down can't lower it, unlike the original signed term.
- **Its weight:** λ is chosen from {0.01, 0.1, 1, 10} together with the weight decay, on held-out data, as described next.

### Training, tuning and splits

- **Loss:** mean squared error on strength (scaled by s_y), plus an L2 penalty on the MLP weights (weight decay), plus the physics term for the PINN. Full-batch Adam with learning rate 1e-3, for up to 6,000 epochs.
- **Tuning:** each neural model picks its weight decay from {1e-4, 1e-3, 1e-2}; the PINN picks weight decay and λ together (12 settings). At every training size, grouped 5-fold cross-validation inside the n training rows, with folds split by mix design, picks the setting and the number of epochs (in steps of 10), and the model is then retrained on all n rows. The reasons for this procedure are [below](#why-cross-validation-at-every-size).
- **Splits:** for each of 10 seeds, the 421 mix designs are shuffled and 15% go to test, 15% to validation and 70% to training. Depending on the seed, that is 475 to 512 training rows, 95 to 126 validation rows and 95 to 118 test rows. The results don't use the validation split; only the tuning check below does. It stays out of training, so the training rows are the same as in the first run.
- **Sample sizes:** the training rows are put in a seeded random order and the first n are used, for n = 25, 50, 100, 200 and all, so smaller training sets are nested inside larger ones. All five models see the same rows for a given seed and n, so their differences are paired.

Nothing is fitted on test data:

| Fitted quantity | Fitted on |
|---|---|
| Formula constants A and B | The published table only |
| Input and output scaling | The n training rows of the run (in cross-validation, the fold's training rows) |
| Network weights, linear regression coefficients | The n training rows |
| Weight decay, λ and number of epochs | Cross-validation inside the n training rows |

### Why cross-validation at every size

Tuning uses the same procedure at every training size, for three reasons:
- **One procedure throughout.** A switch of procedure between n = 100 and n = 200 could move the results between those sizes by itself, and that would be hard to tell apart from the effect of more data.
- **No extra labeled data.** Cross-validation uses only the n training rows. Tuning on a separate validation split would give the networks labeled data that linear regression and the formula don't use.
- **The alternative proved unreliable here.** [`src/check_tuning.py`](src/check_tuning.py) compares the two procedures at n = 200 and all, on validation data only. It cuts each seed's validation split into two halves by mix design. Early stopping on the validation split selects on one half and is scored on the other, both ways round; cross-validation, which never sees the validation split, is scored on the same two halves.

**Validation RMSE (MPa), all features, mean over 10 seeds.** From [`results/tuning_check.md`](results/tuning_check.md); no test data is used.

| Model | Tuning | n = 200 | n = all | All rows better in |
|---|---|---|---|---|
| HF-only NN | Early stopping on the validation split | 6.79 | 6.84 | 4/10 |
| HF-only NN | Cross-validation inside the training rows | 7.01 | 6.49 | 9/10 |
| MF NN, no physics | Early stopping on the validation split | 6.85 | 6.89 | 4/10 |
| MF NN, no physics | Cross-validation inside the training rows | 6.71 | 6.44 | 8/10 |

With early stopping on the validation split, neither network does better with all rows than with 200, and with all rows the HF-only network most often chooses the weakest weight decay (1e-4, in 7 of 10 seeds). With cross-validation, both networks do better with all rows. Cross-validation is not better for the HF-only network at n = 200 (7.01 against 6.79), so it is not a uniform win, but only under cross-validation do both networks improve with more data.

**A change after the first full run.** The first full run of all 10 seeds used cross-validation only at n ≤ 100, and early stopping on the validation split at n = 200 and all. In that run the HF-only network's test RMSE with all features rose from 6.89 at n = 200 to 7.28 with all rows, while linear regression's fell. The check above, which uses no test data, traced the rise to the tuning, so tuning was switched to cross-validation at every size and all 10 seeds were rerun. The decision was not blind to the test set: the first run's test results, including how each seed's RMSE changed from n = 200 to all, had been seen before it was made. The training rows, seeds and everything else stayed the same, so only the networks' n = 200 and all results changed.

**Test RMSE (MPa), mean over 10 seeds: first run → rerun.**

| Model | All features, n = 200 | All features, all | Ratio only, n = 200 | Ratio only, all |
|---|---|---|---|---|
| HF-only NN | 6.89 → 7.07 | 7.28 → 6.82 | 9.96 → 9.97 | 9.85 → 10.14 |
| MF NN, no physics | 6.77 → 7.05 | 6.73 → 6.68 | 10.02 → 10.17 | 9.85 → 10.21 |
| MF-PINN | 6.91 → 6.91 | 6.70 → 6.58 | 10.10 → 10.15 | 9.96 → 10.22 |

The change lowered the networks' RMSE with all features and all rows, and raised it in the other nine cells, though for the MF-PINN at n = 200 only in the fourth decimal. It also shrank the multi-fidelity networks' lead over the HF-only network with all features and all rows, from 0.58 to 0.23 MPa for the MF-PINN and from 0.55 to 0.14 MPa for the MF NN. The first run's results are archived in [`results/first_run_results.md`](results/first_run_results.md).

### Baselines and metrics

The five models, all on the same splits and inputs:
1. **Low-fidelity formula alone** (no training).
2. **HF-only NN.**
3. **Linear regression** (ordinary least squares).
4. **MF NN, no physics** (the MF network with λ = 0).
5. **MF-PINN.**

Each is scored with RMSE, MAE and R² on the test split, reported as mean ± sample standard deviation over the 10 seeds.

## 5. Results

Every number below is a test-set metric over the 10 seeds, copied from [`results/results.md`](results/results.md), which the run script writes. RMSE and MAE are in MPa; for scale, measured strengths have a standard deviation of 15.35 MPa.

![Test RMSE against the number of measured training rows, for both input sets](results/fig_rmse_vs_n.png)

*Test RMSE against the number of measured training rows, mean over 10 seeds; bands show ± one standard deviation. The bands are wide partly because some test splits are harder than others for every model: the formula alone, which involves no training, varies by ± 1.51 MPa across seeds. The paired comparison below removes that shared variation.*

**All features: test RMSE (MPa)**

| Model | n = 25 | n = 50 | n = 100 | n = 200 | n = all |
|---|---|---|---|---|---|
| Low-fidelity formula | 10.58 ± 1.51 | 10.58 ± 1.51 | 10.58 ± 1.51 | 10.58 ± 1.51 | 10.58 ± 1.51 |
| HF-only NN | 9.97 ± 1.38 | 8.32 ± 1.09 | 7.38 ± 0.95 | 7.07 ± 0.96 | 6.82 ± 1.09 |
| Linear regression | 9.97 ± 1.40 | 8.20 ± 0.95 | 7.72 ± 0.99 | 7.44 ± 1.11 | 7.25 ± 0.99 |
| MF NN, no physics | 9.84 ± 1.18 | 8.37 ± 1.16 | 7.47 ± 0.90 | 7.05 ± 0.90 | 6.68 ± 1.04 |
| MF-PINN | 9.44 ± 1.59 | 8.42 ± 0.91 | 7.21 ± 0.92 | 6.91 ± 1.07 | 6.58 ± 0.94 |

**Ratio only: test RMSE (MPa)**

| Model | n = 25 | n = 50 | n = 100 | n = 200 | n = all |
|---|---|---|---|---|---|
| Low-fidelity formula | 10.58 ± 1.51 | 10.58 ± 1.51 | 10.58 ± 1.51 | 10.58 ± 1.51 | 10.58 ± 1.51 |
| HF-only NN | 12.71 ± 3.19 | 10.77 ± 1.79 | 10.57 ± 1.74 | 9.97 ± 1.40 | 10.14 ± 1.72 |
| Linear regression | 11.39 ± 2.06 | 10.86 ± 1.36 | 10.66 ± 1.50 | 10.59 ± 1.48 | 10.50 ± 1.43 |
| MF NN, no physics | 11.16 ± 1.94 | 10.94 ± 1.90 | 10.19 ± 1.55 | 10.17 ± 1.27 | 10.21 ± 1.74 |
| MF-PINN | 10.73 ± 1.34 | 10.11 ± 1.36 | 9.98 ± 1.54 | 10.15 ± 1.91 | 10.22 ± 1.97 |

**All features, all training rows: every metric**

| Model | Test RMSE (MPa) | Test MAE (MPa) | Test R² |
|---|---|---|---|
| Low-fidelity formula | 10.58 ± 1.51 | 8.59 ± 1.12 | 0.516 ± 0.100 |
| HF-only NN | 6.82 ± 1.09 | 5.06 ± 0.82 | 0.795 ± 0.061 |
| Linear regression | 7.25 ± 0.99 | 5.65 ± 0.76 | 0.773 ± 0.046 |
| MF NN, no physics | 6.68 ± 1.04 | 5.03 ± 0.78 | 0.800 ± 0.073 |
| MF-PINN | 6.58 ± 0.94 | 4.91 ± 0.70 | 0.808 ± 0.057 |

**All features: is the MF-PINN better than the HF-only network?** For each seed, the MF-PINN's test RMSE minus the HF-only network's; then the mean ± standard deviation of those differences, and two-sided exact tests on them.

| Training rows | Mean difference (MPa) | MF-PINN lower in | Sign test p | Wilcoxon signed-rank p |
|---|---|---|---|---|
| n = 25 | -0.53 ± 0.75 | 8/10 | 0.109 | 0.064 |
| n = 50 | +0.11 ± 1.12 | 3/10 | 0.344 | 0.375 |
| n = 100 | -0.17 ± 0.46 | 5/10 | 1.000 | 0.557 |
| n = 200 | -0.16 ± 0.90 | 5/10 | 1.000 | 0.922 |
| n = all | -0.23 ± 0.75 | 7/10 | 0.344 | 0.375 |

None of these differences is statistically significant at the 0.05 level; the closest is n = 25.

**All features: every paired comparison (MPa).** For each seed, the first model's RMSE minus the second's, then mean ± standard deviation over the seeds; negative means the first model is better. In brackets: the number of seeds, out of 10, in which the first model had the lower RMSE, and the Wilcoxon signed-rank p-value.

| Training rows | MF-PINN minus HF-only NN | MF NN, no physics minus HF-only NN | MF-PINN minus MF NN, no physics | MF-PINN minus Linear regression |
|---|---|---|---|---|
| n = 25 | -0.53 ± 0.75 (8/10, p = 0.064) | -0.13 ± 0.80 (6/10, p = 0.557) | -0.40 ± 0.92 (8/10, p = 0.160) | -0.53 ± 0.91 (6/10, p = 0.131) |
| n = 50 | +0.11 ± 1.12 (3/10, p = 0.375) | +0.05 ± 1.27 (7/10, p = 0.432) | +0.06 ± 1.20 (2/10, p = 0.322) | +0.22 ± 0.66 (3/10, p = 0.375) |
| n = 100 | -0.17 ± 0.46 (5/10, p = 0.557) | +0.09 ± 0.61 (4/10, p = 0.695) | -0.26 ± 0.47 (7/10, p = 0.160) | -0.51 ± 0.52 (8/10, p = 0.027) |
| n = 200 | -0.16 ± 0.90 (5/10, p = 0.922) | -0.03 ± 0.72 (4/10, p = 0.922) | -0.14 ± 0.75 (7/10, p = 0.275) | -0.53 ± 0.69 (8/10, p = 0.064) |
| n = all | -0.23 ± 0.75 (7/10, p = 0.375) | -0.14 ± 0.91 (6/10, p = 0.492) | -0.10 ± 0.45 (5/10, p = 0.492) | -0.66 ± 0.90 (9/10, p = 0.037) |

**About the p-values.** The tests treat the 10 seeds as independent, but their test splits overlap, so the p-values are if anything too small. They are also not corrected for multiple comparisons: across both input sets, 6 of the 40 paired comparisons have p below 0.05, and none is below 0.00125, the Bonferroni threshold for 40 comparisons. With 10 seeds, a sign test needs 9 wins out of 10 to reach p below 0.05 (p = 0.021; 8 of 10 gives 0.109). The ratio-only comparisons are in [`results/results.md`](results/results.md), and the MAE and R² of every model at every size are in [`results/summary.csv`](results/summary.csv).

### Where the multi-fidelity models do better

No difference in this study survives a correction for the number of comparisons, so read these as tendencies, not established effects.

- **Few measurements, all features.** At n = 25 the MF-PINN has the lowest mean RMSE (9.44, against 9.97 for both the HF-only network and linear regression). It is lower than the HF-only network in 8 of 10 seeds (p = 0.064) and lower than the same network without the physics term in 8 of 10 (p = 0.160), so what advantage there is comes from the physics term rather than from the formula input alone.
- **Lowest mean RMSE at most sizes, all features.** The MF-PINN's mean RMSE is the lowest of the five models at n = 25, 100, 200 and all (9.44, 7.21, 6.91 and 6.58), but from n = 100 up it leads the next-best model by only 0.10 to 0.17 MPa.
- **Against linear regression.** With all features, the MF-PINN's RMSE is lower than linear regression's in 8 of 10 seeds at n = 100 and 200 and in 9 of 10 with all rows (p = 0.027, 0.064 and 0.037). The HF-only network also beats linear regression on average from n = 100 up, so this is an advantage of the networks, not only of the MF-PINN. With the ratio only, the MF-PINN's mean RMSE is lower than linear regression's at every size, with p = 0.010 at n = 50 and 100.
- **Ratio only, 25 to 100 rows.** The MF-PINN has the lowest mean RMSE of the trained models (10.73, 10.11 and 9.98) and is lower than the HF-only network in 8, 7 and 7 of 10 seeds (p = 0.027, 0.160 and 0.105). At n = 25 the HF-only network is erratic (12.71 ± 3.19).

### Where they don't

- **All features, against the HF-only network beyond 25 rows.** The MF-PINN's RMSE is lower in 3, 5, 5 and 7 of 10 seeds at n = 50, 100, 200 and all. The mean differences range from -0.23 to +0.11 MPa, and the smallest p is 0.375. At n = 50 linear regression has the lowest mean (8.20).
- **The physics term beyond 25 rows, all features.** Against the same network without it, the MF-PINN's RMSE is lower in 2 of 10 seeds at n = 50, 7 at n = 100, 7 at n = 200 and 5 with all rows; the mean differences range from -0.26 to +0.06 MPa, and the smallest p is 0.160.
- **The formula input without the physics term, all features.** Against the HF-only network, the MF NN's mean differences range from -0.14 to +0.09 MPa across the five sizes; it is lower in 6, 7, 4, 4 and 6 of 10 seeds, and the smallest p is 0.432.
- **Ratio only, 25 rows.** No trained model beats the formula alone on average (the best, the MF-PINN, has 10.73 against 10.58).
- **Ratio only, 200 rows and up.** The MF-PINN is no better than the HF-only network (lower in 5 and 6 of 10 seeds), and none of the networks has a lower mean RMSE with all rows than with 200 (for example 10.14 against 9.97 for the HF-only network). With w/b as the only input, no model gets R² above 0.560 with all rows.
- **Size of the gains.** Every gain over the HF-only network with all features is under 0.6 MPa on average, with a standard deviation across seeds larger than the gain itself. The amount of measured data and the choice of inputs matter far more: compare any model's n = 25 and n = all columns, or its n = all value in the two tables.

### What the tuning chose

With the ratio as the only input, tuning chose the weakest physics weight, λ = 0.01, in 9 of 10 seeds at n = 200 and in all 10 with all rows. With all features, λ = 0.01 was also the most common choice at every size (4 to 9 of 10 seeds), though each of the other three weights was chosen at some sizes. The published rate of decline seems to be only a loose fit to this data, which is not surprising: it describes 28-day portland-cement concrete, while this data also includes slag, fly ash, superplasticizer and ages up to 365 days. The counts for every size, and the weight decays chosen, are in [`results/results.md`](results/results.md).

### The other two figures

![Predicted against measured strength on the test split of seed 0](results/fig_pred_vs_measured.png)

*Predicted against measured strength on the test split of seed 0, for models trained on all training rows. The formula (left) underpredicts the strongest mixes. The ratio-only models (bottom row) form horizontal bands, because every row with the same ratio gets the same prediction. With all features in seed 0, linear regression beats the MF-PINN at this size, the only one of the 10 seeds where it does, so the ranking in this panel differs from the 10-seed averages.*

![Ratio-only models against the water-to-binder ratio, seed 0](results/fig_curves_ratio_only.png)

*Ratio-only models against w/b for seed 0, trained on 25 rows (left) and on all training rows (right). The shaded band is the PCA table's range, where the physics term applies. With 25 rows, the HF-only network levels off at high ratios, while the MF models keep a curved decline like the formula's. With all rows, the networks without the physics term bend toward a cluster of measurements at w/b = 0.6, mostly mixes tested at several ages up to 365 days, while the MF-PINN stays smooth.*

## 6. What changed from the original

1. **The low-fidelity data was on the wrong scale.** The notebook's low-fidelity values, 1000 / (3.5 × ratio), ran from 317.46 to 1215.43 on this data, against measured strengths of 8.54 to 82.60 MPa. Now the low-fidelity model is a published relation in MPa that gives 11.43 to 65.86 on the same ratios.
2. **It wasn't multi-fidelity.** The low- and high-fidelity sets both had 706 points at the same inputs, and the 20,000 extra low-fidelity points were only plotted. Now the formula is evaluated wherever it is needed (at every training and test input, and at 256 physics points per run), and the sample-size experiment trains on as few as 25 measured rows.
3. **The physics term rewarded a larger correction.** It was mean(formula) minus mean(correction network), signed rather than squared, so making the correction larger lowered the loss. Now it is the squared residual of Abrams' law, which is zero only when the model follows the relation's rate of change.
4. **There was no held-out evaluation.** The notebook trained on all 706 rows and reported only the training loss. Now every model is scored on test mixes it never saw, over 10 seeds, with RMSE, MAE and R².
5. **The physics relation was in the wrong units.** In 984 / 4^(w/c), 984 is 14,000 psi, the value usually cited for Abrams' constant, expressed in kgf/cm² (14,000 psi is 96.53 MPa, or 984.3 kgf/cm²). Read as MPa it was about ten times too large (282.58 to 710.34 on this data's ratios), and no source could be found for B = 4. Now one published relation in MPa supplies both the low-fidelity input and the physics term.

Smaller changes: the ratio column is labeled as the water-to-binder ratio it is; the network is smaller (two hidden layers of 32 tanh units with a linear path, instead of five hidden layers of 32 LeakyReLU units with 40% dropout) because some runs have only 25 training rows, and tanh gives the smooth derivatives the physics term needs; and seeds and library versions are fixed.

## 7. Limitations

- **One small dataset.** 706 rows from 421 mixes. The 10 seeds re-split the same rows, so they show how sensitive the results are to the split and to initialization, not how they would carry over to new data. Their test splits overlap, so the seeds are not independent trials and the p-values are if anything too small.
- **Small, non-significant gains.** Where the multi-fidelity models beat the HF-only network with all features, the average gain is under 0.6 MPa, smaller than its standard deviation across seeds, and no difference survives a correction for the number of comparisons.
- **A tuning change made with test results in view.** The switch to cross-validation at every size came after the first run's test results had been seen ([see the note](#why-cross-validation-at-every-size)). It rests on validation data and on consistency, and it changed only the networks' n = 200 and all results, but it was not a blind decision.
- **A rough low-fidelity source.** The formula describes 28-day portland-cement concrete. Here it is fed w/b, which treats slag and fly ash as if they were cement, and applied to ages up to 365 days. Its constants come from reproductions of the PCA table, not the book itself, and ACI 211.1 was not checked directly.
- **A narrow physics term.** It encodes only how strength falls as w/b rises, only between 0.38 and 0.79, and says nothing about age, slag, fly ash or superplasticizer.
- **Not the classic multi-fidelity setting.** Because the formula is free to evaluate, this study doesn't test the case where low-fidelity data is a finite set of simulator runs that a network has to learn first.
- **A small search.** One architecture, one learning rate, three weight decays, four physics weights and at most 6,000 epochs, which cross-validation chose in 6 of the 300 network runs (the `epochs` column of `results/runs.csv`), so the cap may have limited those. The MF-PINN chooses among 12 settings and the other networks among 3, which can help or hurt it when the tuning data is small.
- **Point predictions only.** The models give no uncertainty estimates.

## 8. How to run

```bash
git clone https://github.com/Alexm-picard/Multi-Fidelity-Physics-Informed-Neural-Network.git
cd Multi-Fidelity-Physics-Informed-Neural-Network
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_experiments
```

This regenerates every table and figure in `results/` except the tuning check's two files (see below) and the archived first run, overwriting the committed copies. The run in `results/` took 67.5 minutes with 10 worker processes on an Apple Silicon Mac. `--workers N` sets the number of processes (default: one per CPU core) and `--out DIR` writes somewhere else.

Each training job seeds its own random number generators, and PyTorch runs single-threaded in deterministic mode, so the numbers don't depend on how many workers run or in what order. A rerun of both scripts from a fresh clone, in an environment newly installed from `requirements.txt` with a different Python 3.11 patch release, reproduced `runs.csv`, `summary.csv`, all three figures and `tuning_check.csv` byte for byte; `results.md` differed only in the recorded run time and Python version, and `tuning_check.md` only in the run time. Other hardware or library builds may give slightly different numbers.

For a quick check, `python -m src.run_experiments --seeds 1 --out quick_check` runs seed 0 only, in 7.1 minutes on the same machine. Its `runs.csv` rows match the seed-0 rows of `results/runs.csv`; its ± values print as nan, because one seed has no spread.

`python -m src.check_tuning` runs the validation-only comparison of the two tuning procedures quoted in the method, in 4.5 minutes with 10 workers, and writes `results/tuning_check.md` and `results/tuning_check.csv`. It doesn't depend on the main run's output.

`results/first_run_results.md` is the first full run's `results.md` with an archive note added at the top; that run's code and per-seed rows are at commit 810c77a.

To run the original class notebook, install Jupyter (`pip install jupyter`) and open `original/ECE_491_Final_Project_Max_Ernenwein_Alex_Picard.ipynb`. It reads the CSV from its own folder.

### Repository layout

```
original/   the ECE 491 notebook, its CSV and its result plot, unchanged
src/
  data.py            load the CSV, derive the inputs, split by mix design
  low_fidelity.py    Abrams' law fitted to the PCA table
  models.py          the network and the physics residual
  train.py           training loop, tuning, linear baseline
  report.py          metrics, tables and figures
  run_experiments.py the entry point
  check_tuning.py    the validation-only comparison of the two tuning procedures
results/    written by the entry point, except the last two entries
  results.md         every test-set table the README quotes, plus the run's software versions
  runs.csv           one row per input set, seed, training size and model
  summary.csv        mean and standard deviation of each metric
  fig_*.png          the three figures
  tuning_check.*     written by check_tuning.py
  first_run_results.md  the first full run's results, archived
```

## References

- I-C. Yeh, "Modeling of strength of high-performance concrete using artificial neural networks," *Cement and Concrete Research* 28(12), 1797-1808, 1998. [doi:10.1016/S0008-8846(98)00165-3](https://doi.org/10.1016/S0008-8846(98)00165-3)
- I-C. Yeh, *Concrete Compressive Strength* [dataset], UCI Machine Learning Repository, 1998. [doi:10.24432/C5PK67](https://doi.org/10.24432/C5PK67)
- S. H. Kosmatka, B. Kerkhoff and W. C. Panarese, *Design and Control of Concrete Mixtures*, 14th ed., Portland Cement Association, 2002, Table 9-3.
- D. A. Abrams, *Design of Concrete Mixtures*, Bulletin 1, Structural Materials Research Laboratory, Lewis Institute, Chicago, 1918.
- X. Meng and G. E. Karniadakis, "A composite neural network that learns from multi-fidelity data: Application to function approximation and inverse PDE problems," *Journal of Computational Physics* 401, 109020, 2020. [doi:10.1016/j.jcp.2019.109020](https://doi.org/10.1016/j.jcp.2019.109020)

## Credits

The original ECE 491 project was built with Max Ernenwein. The revision is my follow-up.
