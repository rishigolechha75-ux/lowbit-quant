"""AWQ-style activation-aware per-channel scaling.

Reference: Lin et al., 2024, "AWQ: Activation-aware Weight Quantization for
LLM Compression and Acceleration" (arXiv:2306.00978).

Observation: a small fraction of input channels carry much larger
activations, and errors on the weights that multiply them dominate the output
error. Multiplying those weight columns by ``s_j > 1`` before quantization
(and dividing the activation by ``s_j``) gives them relatively finer
resolution inside their group. Mathematically ``W x = (W diag(s)) (x / s)``,
so the transform is exact before rounding.

The scale is ``s = mean|x|^alpha`` (normalised), and ``alpha`` in ``[0, 1]`` is
grid-searched per layer to minimise the layer's output error on calibration
activations. ``alpha = 0`` is plain round-to-nearest, so the search can never
pick something worse than RTN on the calibration data.

Simplification versus the paper: the paper folds ``1/s`` into the preceding
LayerNorm / linear layer so it costs nothing at inference, and searches
scales jointly for layers that share an input. Here each layer is searched
on its own and keeps ``1/s`` as a per-input-channel fp16 vector
(``QuantizedWeight.in_scale``), which is counted in the reported memory.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .quantizer import QuantConfig, QuantizedWeight, quantize_rtn


@dataclass
class ActivationStats:
    """Per-input-channel mean |x| plus a row sample used to score candidates."""

    in_features: int
    max_rows: int = 4096

    def __post_init__(self):
        self.abs_sum = torch.zeros(self.in_features, dtype=torch.float64)
        self.n = 0
        self.sample = []
        self._kept = 0

    def add(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        self.abs_sum += x.abs().sum(0).double()
        self.n += x.shape[0]
        room = self.max_rows - self._kept
        if room > 0:
            # Take evenly spaced rows so the sample covers all positions.
            idx = torch.linspace(0, x.shape[0] - 1, min(room, x.shape[0])).long()
            self.sample.append(x[idx])
            self._kept += len(idx)

    def mean_abs(self) -> torch.Tensor:
        return (self.abs_sum / max(1, self.n)).float()

    def rows(self) -> torch.Tensor:
        return torch.cat(self.sample, 0)


def awq_quantize(
    w: torch.Tensor,
    stats: ActivationStats,
    cfg: QuantConfig,
    n_grid: int = 20,
) -> tuple[QuantizedWeight, float]:
    """Search the activation-aware scale exponent and quantize ``w``.

    Returns the quantized weight and the chosen ``alpha``.
    """
    w = w.detach().float()
    X = stats.rows()
    ref = X @ w.T
    act = stats.mean_abs().clamp_min(1e-8)

    # Search alpha with plain min/max ranges (cheap); clipping, if requested,
    # is applied once to the final scaled weight, as in the paper.
    search_cfg = replace(cfg, clip_search=False)
    best = (float("inf"), None, 0.0)
    for i in range(n_grid + 1):
        alpha = i / n_grid
        s = act.pow(alpha)
        s = s / (s.max() * s.min()).sqrt()  # keep scales centred around 1
        s = s.half().float()  # stored in fp16, so search with that value
        qw = quantize_rtn(w * s.unsqueeze(0), search_cfg)
        qw.in_scale = s
        err = (X @ qw.dequantize().T - ref).pow(2).mean().item()
        if err < best[0]:
            best = (err, s, alpha)
    _, s, alpha = best
    if alpha == 0.0:
        return quantize_rtn(w, cfg), alpha  # no scaling: store no in_scale
    qw = quantize_rtn(w * s.unsqueeze(0), cfg)
    qw.in_scale = s
    return qw, alpha
