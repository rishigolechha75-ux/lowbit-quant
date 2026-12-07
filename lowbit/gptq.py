"""GPTQ: second-order, error-compensating weight quantization.

Reference: Frantar et al., 2023, "GPTQ: Accurate Post-Training Quantization
for Generative Pre-trained Transformers" (arXiv:2210.17323).

For a linear layer ``y = W x`` and calibration inputs ``X`` (``[n, in]``),
GPTQ minimises the layer-output error ``||W X^T - Q X^T||^2`` one column at
a time. The objective's Hessian with respect to each row of ``W`` is
``H = 2 X^T X``; it is the same for every row, so all rows are processed in
parallel. After quantizing column ``j``, the error it introduced is spread
over the not-yet-quantized columns ``j+1..`` using row ``j`` of the upper
Cholesky factor of ``H^-1`` (the Optimal Brain Surgeon update). Columns are
processed in blocks so that most of the work is one matrix multiply per block
("lazy batch" updates).
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from .quantizer import GroupQuantizer, QuantConfig, QuantizedWeight, _store_scale, _store_zero


class HessianAccumulator:
    """Running estimate of ``H = 2/n * sum_i x_i x_i^T`` over calibration rows."""

    def __init__(self, in_features: int):
        self.H = torch.zeros(in_features, in_features, dtype=torch.float64)
        self.n = 0

    def add(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).double()
        m = x.shape[0]
        self.H *= self.n / (self.n + m)
        self.n += m
        x = math.sqrt(2.0 / self.n) * x
        self.H += x.T @ x

    def get(self) -> torch.Tensor:
        return self.H.float()


def gptq_quantize(
    w: torch.Tensor,
    H: torch.Tensor,
    cfg: QuantConfig,
    blocksize: int = 128,
    percdamp: float = 0.01,
    act_order: bool = False,
) -> QuantizedWeight:
    """Quantize ``w`` (``[out, in]``) with GPTQ using Hessian ``H`` (``[in, in]``).

    Args:
        blocksize: columns per lazy-update block (does not change the result
            beyond float rounding, only speed).
        percdamp: dampening added to the diagonal, as a fraction of its mean,
            so that the Cholesky factorisation is stable.
        act_order: process columns in order of decreasing ``H_jj`` (largest
            input energy first). With grouping this uses "static groups":
            group parameters are fixed from the original weights up front, so
            stored groups stay contiguous in the original column order.
    """
    W = w.detach().clone().float()
    H = H.detach().clone().float()
    rows, cols = W.shape
    if H.shape != (cols, cols):
        raise ValueError(f"Hessian shape {tuple(H.shape)} does not match weight {tuple(W.shape)}")
    q = GroupQuantizer(cfg)
    g = cols if cfg.group_size <= 0 else cfg.group_size
    n_groups = math.ceil(cols / g)

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    scales = torch.zeros(rows, n_groups)
    zeros = torch.zeros(rows, n_groups) if q.asymmetric else None

    def set_group(j: int, block: torch.Tensor) -> None:
        s, z = q.find_params(block)
        scales[:, j] = s
        if zeros is not None:
            zeros[:, j] = z

    static = act_order or cfg.group_size <= 0
    if static:
        for j in range(n_groups):
            set_group(j, W[:, j * g:(j + 1) * g])

    perm = torch.arange(cols)
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]

    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(cols)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    codes = torch.zeros(rows, cols, dtype=torch.uint8)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            orig = int(perm[col])
            gi = orig // g
            if not static and orig % g == 0:
                # Parameters come from the *updated* weights of this group,
                # so they reflect the error compensation applied so far.
                set_group(gi, torch.cat([W1[:, i:], W[:, i2:]], dim=1)[:, :g])
            w_col = W1[:, i]
            z = None if zeros is None else zeros[:, gi]
            c, deq = q.quantize(w_col, scales[:, gi], z)
            codes[:, orig] = c
            d = Hinv1[i, i]
            err = (w_col - deq) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    # codes/scales were written at original column indices, so no unpermute.
    return QuantizedWeight(codes, _store_scale(scales, q), _store_zero(zeros), cfg)


def layer_output_error(w: torch.Tensor, w_hat: torch.Tensor, H: torch.Tensor) -> float:
    """Proxy loss GPTQ minimises: ``tr((W - W_hat) H (W - W_hat)^T)``."""
    d = (w - w_hat).float()
    return float(torch.einsum("ij,jk,ik->", d, H.float(), d))
