"""The Model 1 network: a small heteroscedastic MLP, used as a 5-member ensemble.

    18 inputs -> Dense 64 + SiLU -> dropout 0.1 -> Dense 64 + SiLU -> dropout 0.1
              -> [mean of y, log variance of y]

y = ln(F_measured / F_fea). About 5,500 weights per network (blueprint section 8).
"""

from __future__ import annotations

import torch
from torch import nn

from .features import N_FEATURES

HIDDEN = 64
DROPOUT = 0.1
LOGVAR_MIN, LOGVAR_MAX = -9.0, 3.0   # sd between 0.011 and 4.5 in log space


class KnockdownNet(nn.Module):
    def __init__(self, n_in: int = N_FEATURES, hidden: int = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_in, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.body(x))
        mean = out[:, 0]
        log_var = out[:, 1].clamp(LOGVAR_MIN, LOGVAR_MAX)
        return mean, log_var


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """0.5 * (log_var + (y - mean)^2 / exp(log_var)), averaged over the batch."""
    return (0.5 * (log_var + (y - mean) ** 2 / log_var.exp())).mean()


def n_weights(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def ensemble_predict(nets: list[KnockdownNet], x: torch.Tensor):
    """Combine the members: mean of means; epistemic variance = variance of the
    means; aleatoric variance = mean of the predicted variances. Returns numpy
    arrays (mean, epistemic_sd, aleatoric_sd)."""
    means, variances = [], []
    for net in nets:
        net.eval()
        m, lv = net(x)
        means.append(m)
        variances.append(lv.exp())
    M = torch.stack(means)
    mean = M.mean(0)
    epi = M.var(0, unbiased=False) if len(nets) > 1 else torch.zeros_like(mean)
    ale = torch.stack(variances).mean(0)
    return mean.numpy(), epi.sqrt().numpy(), ale.sqrt().numpy()
