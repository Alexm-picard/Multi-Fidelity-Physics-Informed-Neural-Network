"""The neural network and the physics residual."""
import torch
from torch import nn

from .low_fidelity import LN_B, f_lf


class StrengthNet(nn.Module):
    """A linear layer plus a two-layer tanh MLP on standardized inputs.

    use_lf=False gives the high-fidelity-only network:
        strength = mean + std * net(x)
    use_lf=True feeds the closed-form formula in twice, as an extra input and as the
    baseline that the network corrects:
        strength = f_LF(w/b) + mean_r + std_r * net([x, f_LF(w/b)])
    where mean_r and std_r describe the training residuals y - f_LF. The linear layer lets
    the correction rescale the formula; the MLP adds the nonlinear part.

    The model takes raw inputs (water-to-binder ratio in column 0) and standardizes them
    with statistics of its own training rows, so nothing is fitted on other data.
    """

    def __init__(self, x_train, y_train, use_lf, hidden=32):
        super().__init__()
        self.use_lf = use_lf
        z = self._inputs(x_train)
        target = y_train - f_lf(x_train[:, 0]) if use_lf else y_train
        self.register_buffer("in_mean", z.mean(0))
        self.register_buffer("in_std", z.std(0).clamp_min(1e-6))
        self.register_buffer("out_mean", target.mean())
        self.register_buffer("out_std", target.std())
        d = z.shape[1]
        self.linear = nn.Linear(d, 1)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def _inputs(self, x):
        return torch.cat([x, f_lf(x[:, :1])], dim=1) if self.use_lf else x

    def forward(self, x):
        z = (self._inputs(x) - self.in_mean) / self.in_std
        out = self.out_mean + self.out_std * (self.linear(z) + self.mlp(z)).squeeze(-1)
        return out + f_lf(x[:, 0]) if self.use_lf else out

    def weight_penalty(self):
        """Sum of squared MLP weights (biases and the linear layer are not penalized)."""
        return sum((layer.weight ** 2).sum() for layer in self.mlp if isinstance(layer, nn.Linear))


def physics_residual(model, x, scale):
    """Residual of Abrams' law, df/d(w/b) + ln(B) * f, divided by scale, at inputs x.

    Every curve C / B**(w/b) makes it zero, whatever C is, so the penalty constrains how
    fast strength falls as the ratio rises and leaves the level to the data. The derivative
    is taken with the other inputs held fixed.
    """
    x = x.detach().requires_grad_(True)
    f = model(x)
    (grad,) = torch.autograd.grad(f.sum(), x, create_graph=True)
    return (grad[:, 0] + LN_B * f) / scale
