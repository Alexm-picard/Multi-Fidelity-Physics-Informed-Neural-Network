"""Low-fidelity model: Abrams' law, f = A / B**(w/b), with A and B from a published table.

Source: Portland Cement Association, Design and Control of Concrete Mixtures, 14th ed.
(Kosmatka, Kerkhoff and Panarese, 2002), Table 9-3 (metric): 28-day compressive strength
of non-air-entrained concrete against water-to-cementitious-materials ratio by mass. The
same relationship is attributed to ACI 211.1, which was not checked directly. A and B come
from a least-squares fit of ln f = ln A - (w/b) ln B to the table's rows, so no project
data is used and the formula is the same for every split.
"""
import math

import numpy as np

# (28-day compressive strength in MPa, water-to-cementitious-materials ratio by mass)
PCA_TABLE = ((45, 0.38), (40, 0.42), (35, 0.47), (30, 0.54), (25, 0.61), (20, 0.69), (15, 0.79))


def fit_abrams(table=PCA_TABLE):
    """Fit Abrams' law to (strength, ratio) rows in log space and return (A in MPa, B)."""
    strength, ratio = np.array(table, dtype=float).T
    slope, intercept = np.polyfit(ratio, np.log(strength), 1)
    return math.exp(intercept), math.exp(-slope)


A, B = fit_abrams()
LN_B = math.log(B)
# The ratios the table covers, where the published relation is supported.
TABLE_RANGE = (min(r for _, r in PCA_TABLE), max(r for _, r in PCA_TABLE))


def f_lf(wb):
    """Abrams' law in MPa. Accepts floats, NumPy arrays and PyTorch tensors."""
    return A * B ** (-wb)
