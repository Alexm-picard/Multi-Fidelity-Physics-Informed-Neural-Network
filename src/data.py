"""Load the concrete data, build the model inputs and split the rows by mix design.

The CSV in original/ holds the 706 rows of the UCI Concrete Compressive Strength data
(Yeh, 1998) aged 28 days or more, plus a column the class project called
"Water/Cement Ratio". That column is water / (cement + blast furnace slag + fly ash), so
it is the water-to-binder ratio. This module renames it and recomputes it from the raw
columns; the CSV itself is never modified.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CSV_PATH = Path(__file__).resolve().parent.parent / "original" / "Concrete Compressive Strength.csv"

WB = "Water-to-binder ratio"
TARGET = "Compressive strength (MPa)"
MIX = ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
       "Coarse Aggregate", "Fine Aggregate"]

# Model inputs for each variant. The water-to-binder ratio comes first because the physics
# term differentiates the prediction with respect to column 0. The all-feature set is an
# invertible rewrite of the eight raw UCI inputs, chosen so that the ratio can change while
# the rest of the mix (binder content and makeup, admixture, aggregates, age) stays fixed.
FEATURES = {
    "all_features": [WB, "Binder", "Slag share of binder", "Fly ash share of binder",
                     "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "log Age"],
    "ratio_only": [WB],
}


def load_data(path=CSV_PATH):
    """Return the rows with the renamed ratio column, the derived inputs and a mix id."""
    df = pd.read_csv(path).rename(columns={"Water/Cement Ratio": WB,
                                           "Concrete compressive strength": TARGET})
    binder = df["Cement"] + df["Blast Furnace Slag"] + df["Fly Ash"]
    ratio = df["Water"] / binder
    if not np.allclose(ratio, df[WB], rtol=0.0, atol=1e-8):
        raise ValueError(f"'{WB}' is not water / (cement + slag + fly ash)")
    df[WB] = ratio
    df["Binder"] = binder
    df["Slag share of binder"] = df["Blast Furnace Slag"] / binder
    df["Fly ash share of binder"] = df["Fly Ash"] / binder
    df["log Age"] = np.log(df["Age (day)"])
    # Rows with identical proportions are one mix design, often tested at several ages.
    df["mix_id"] = df.groupby(MIX, sort=True).ngroup()
    return df


def split_by_mix(mix_id, seed, test_frac=0.15, val_frac=0.15):
    """Split row indices into train, validation and test, keeping each mix in one split.

    The training indices come back in a seeded random order, so train[:n] is a random
    n-row training set and smaller training sets are nested inside larger ones.
    """
    rng = np.random.default_rng(seed)
    mixes = rng.permutation(np.unique(mix_id))
    n_test, n_val = round(test_frac * len(mixes)), round(val_frac * len(mixes))
    test = np.flatnonzero(np.isin(mix_id, mixes[:n_test]))
    val = np.flatnonzero(np.isin(mix_id, mixes[n_test:n_test + n_val]))
    train = np.flatnonzero(np.isin(mix_id, mixes[n_test + n_val:]))
    return rng.permutation(train), val, test
