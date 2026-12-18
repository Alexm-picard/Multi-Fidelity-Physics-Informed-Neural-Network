"""Training loop, hyperparameter selection and the linear baseline."""
import copy
import math

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from .low_fidelity import TABLE_RANGE
from .models import StrengthNet, physics_residual

LEARNING_RATE = 1e-3
MAX_EPOCHS = 6000
EVAL_EVERY = 10            # epochs between held-out checks
N_COLLOCATION = 256        # physics points per training run
WEIGHT_DECAYS = (1e-4, 1e-3, 1e-2)
LAMBDAS = (0.01, 0.1, 1.0, 10.0)
CV_MAX_N = 100             # training sets this small are tuned by k-fold CV inside them
CV_FOLDS = 5

# Neural models and whether they use the low-fidelity formula.
NEURAL_MODELS = {"mf_pinn": True, "mf": True, "hf_only": False}


def search_space(name):
    """(weight decay, physics weight) pairs to try. Only the PINN has a physics term."""
    lambdas = LAMBDAS if name == "mf_pinn" else (0.0,)
    return [(wd, lam) for wd in WEIGHT_DECAYS for lam in lambdas]


def collocation_points(x_train, seed):
    """Training inputs with the ratio redrawn uniformly over the table's range."""
    g = torch.Generator().manual_seed(seed)
    x = x_train[torch.randint(len(x_train), (N_COLLOCATION,), generator=g)].clone()
    lo, hi = TABLE_RANGE
    x[:, 0] = lo + (hi - lo) * torch.rand(N_COLLOCATION, generator=g)
    return x


def train(x, y, use_lf, weight_decay, lam, seed, epochs=MAX_EPOCHS, x_val=None, y_val=None):
    """Full-batch Adam on squared error, plus the weight penalty and the physics term.

    With held-out data it also records the held-out MSE every EVAL_EVERY epochs and
    returns the checkpoint where that MSE was lowest. Without, it returns the final model.
    """
    torch.manual_seed(seed)
    model = StrengthNet(x, y, use_lf)
    scale = y.std()
    x_phys = collocation_points(x, seed) if lam > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    curve, best_mse, best_state = [], math.inf, None
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss = (((model(x) - y) / scale) ** 2).mean() + weight_decay * model.weight_penalty()
        if lam > 0:
            loss = loss + lam * (physics_residual(model, x_phys, scale) ** 2).mean()
        loss.backward()
        opt.step()
        if x_val is not None and epoch % EVAL_EVERY == 0:
            with torch.no_grad():
                curve.append(((model(x_val) - y_val) ** 2).mean().item())
            if curve[-1] < best_mse:
                best_mse, best_state = curve[-1], copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, np.array(curve)


def fit_tuned(name, x, y, groups, x_val, y_val, seed, cv=None):
    """Choose weight decay (and the physics weight) on held-out data, return the model.

    n <= CV_MAX_N: grouped k-fold CV inside the n training rows picks the setting and the
    number of epochs, then the model is retrained on all n rows. The validation split is
    not used. Larger n: each setting is trained on the n rows with early stopping on the
    fixed validation split. Either way the test split is never seen. cv=True or False
    forces one of the two (check_tuning.py uses this); the default picks by size.
    """
    use_lf = NEURAL_MODELS[name]
    best, model = None, None
    if (len(x) <= CV_MAX_N) if cv is None else cv:
        folds = list(GroupKFold(n_splits=CV_FOLDS).split(groups, groups=groups))
        for wd, lam in search_space(name):
            pooled = 0.0
            for k, (fit_rows, held_rows) in enumerate(folds):
                _, curve = train(x[fit_rows], y[fit_rows], use_lf, wd, lam, seed + 1 + k,
                                 x_val=x[held_rows], y_val=y[held_rows])
                pooled = pooled + curve * len(held_rows)
            pooled = pooled / len(x)                      # CV MSE at each checkpoint
            i = int(np.argmin(pooled))
            if best is None or pooled[i] < best["held_out_mse"]:
                best = {"weight_decay": wd, "lam": lam, "epochs": (i + 1) * EVAL_EVERY,
                        "held_out_mse": float(pooled[i]), "tuning": "cv"}
        model, _ = train(x, y, use_lf, best["weight_decay"], best["lam"], seed,
                         epochs=best["epochs"])
    else:
        for wd, lam in search_space(name):
            candidate, curve = train(x, y, use_lf, wd, lam, seed, x_val=x_val, y_val=y_val)
            i = int(np.argmin(curve))
            if best is None or curve[i] < best["held_out_mse"]:
                best = {"weight_decay": wd, "lam": lam, "epochs": (i + 1) * EVAL_EVERY,
                        "held_out_mse": float(curve[i]), "tuning": "validation"}
                model = candidate
    return model, best


def fit_linear(x, y):
    """Ordinary least squares on the same inputs. Returns a predict function."""
    return LinearRegression().fit(x, y).predict
