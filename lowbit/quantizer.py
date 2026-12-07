"""Group-wise weight quantization on top of the codebook formats.

A weight matrix ``W`` has shape ``[out_features, in_features]``. Columns
(input features) are split into groups of ``group_size``; every
(row, group) pair gets its own scale, and for asymmetric integer formats
its own zero point. Dequantization is

    w_hat = (grid[code] - zero) * scale        (asymmetric integer)
    w_hat = grid[code] * scale                 (everything else)

``GroupQuantizer`` exposes the two primitives every algorithm needs:
``find_params`` (choose scale/zero for a block of columns) and
``quantize`` (snap values to the grid with given params). Round-to-nearest,
GPTQ and the AWQ-style method all reuse it, so they differ only in *which*
weights they hand to the quantizer, never in how numbers are encoded.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import torch

from .formats import NumberFormat, get_format


@dataclass(frozen=True)
class QuantConfig:
    """How to quantize one weight matrix.

    Attributes:
        fmt: number format name, e.g. ``"int4"``, ``"nf4"``, ``"mxfp4"``.
        group_size: columns per scale group; ``<= 0`` means one group per
            row (per-output-channel quantization).
        symmetric: for integer formats, use a signed grid with no zero
            point. When False (default), ``intB`` is stored as ``uintB``
            plus a per-group zero point, which uses the full range for
            skewed groups. Non-integer formats are always symmetric.
        clip_search: shrink the group range to minimise the group's
            squared quantization error instead of using the raw min/max.
        clip_grid: number of shrink ratios tried by ``clip_search``.
        clip_min: smallest shrink ratio tried.
    """

    fmt: str = "int4"
    group_size: int = 128
    symmetric: bool = False
    clip_search: bool = False
    clip_grid: int = 20
    clip_min: float = 0.5

    @property
    def bits(self) -> int:
        return get_format(self.fmt).bits

    def to_dict(self) -> dict:
        return asdict(self)


class GroupQuantizer:
    """Computes per-group scales and snaps values to a format's grid."""

    def __init__(self, cfg: QuantConfig):
        self.cfg = cfg
        base = get_format(cfg.fmt)
        self.asymmetric = base.is_integer and not cfg.symmetric
        if self.asymmetric:
            # int4 asymmetric == uint4 codes + zero point.
            self.fmt: NumberFormat = get_format(f"uint{base.bits}")
        elif base.name.startswith("uint"):
            raise ValueError("unsigned formats need symmetric=False")
        else:
            self.fmt = base
        self.qmax_pos = float(self.fmt.grid.max())  # largest positive value

    # ------------------------------------------------------------------ params
    def find_params(self, w: torch.Tensor):
        """Choose ``(scale, zero)`` for each row of ``w`` (shape ``[rows, g]``).

        Returns tensors of shape ``[rows]``. ``zero`` is ``None`` for
        symmetric formats.
        """
        w = w.float()
        if not self.cfg.clip_search:
            return self._params_from_range(w.min(dim=1).values, w.max(dim=1).values)

        best_err = torch.full((w.shape[0],), float("inf"), device=w.device)
        best_scale = torch.zeros(w.shape[0], device=w.device)
        best_zero = torch.zeros(w.shape[0], device=w.device) if self.asymmetric else None
        lo, hi = w.min(dim=1).values, w.max(dim=1).values
        for i in range(self.cfg.clip_grid):
            ratio = 1.0 - (1.0 - self.cfg.clip_min) * i / max(1, self.cfg.clip_grid - 1)
            scale, zero = self._params_from_range(lo * ratio, hi * ratio)
            _, deq = self.quantize(w, scale.unsqueeze(1), None if zero is None else zero.unsqueeze(1))
            err = (deq - w).pow(2).sum(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, scale, best_scale)
            if self.asymmetric:
                best_zero = torch.where(better, zero, best_zero)
        return best_scale, best_zero

    def _params_from_range(self, lo: torch.Tensor, hi: torch.Tensor):
        if self.asymmetric:
            lo = torch.minimum(lo, torch.zeros_like(lo))
            hi = torch.maximum(hi, torch.zeros_like(hi))
            span = hi - lo
            levels = 2 ** self.fmt.bits - 1
            scale = torch.where(span > 0, span / levels, torch.ones_like(span))
            scale = scale.half().float()  # stored in fp16, so quantize with that value
            zero = torch.round(-lo / scale).clamp(0, levels)
            return scale, zero
        amax = torch.maximum(lo.abs(), hi.abs())
        if self.fmt.power_of_two_scale:
            # OCP MX: shared exponent = floor(log2(amax)) - emax_elem, where
            # emax_elem is the exponent of the element format's largest normal
            # (6 = 1.5 * 2^2 for FP4 E2M1, so emax_elem = 2).
            emax_elem = math.floor(math.log2(self.qmax_pos))
            exp = torch.floor(torch.log2(amax.clamp_min(1e-30))) - emax_elem
            scale = torch.where(amax > 0, torch.pow(2.0, exp), torch.ones_like(amax))
            return scale, None
        scale = torch.where(amax > 0, amax / self.qmax_pos, torch.ones_like(amax))
        return scale.half().float(), None

    # ---------------------------------------------------------------- quantize
    def quantize(self, w: torch.Tensor, scale: torch.Tensor, zero: Optional[torch.Tensor]):
        """Snap ``w`` to the grid. ``scale``/``zero`` must broadcast to ``w``.

        Returns ``(codes, dequantized)`` where codes are grid indices.
        """
        x = w.float() / scale
        if zero is not None:
            x = x + zero
        codes = self.fmt.encode(x)
        vals = self.fmt.decode(codes, torch.float32)
        if zero is not None:
            vals = vals - zero
        return codes.to(torch.uint8), vals * scale


@dataclass
class QuantizedWeight:
    """A quantized ``[out, in]`` matrix in unpacked form.

    ``codes`` holds one grid index per weight (uint8, not yet bit-packed);
    ``scales``/``zeros`` have shape ``[out, n_groups]``. ``in_scale`` is an
    optional per-input-channel divisor (used by the AWQ-style method):
    the effective weight is ``dequantize() / in_scale``.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    zeros: Optional[torch.Tensor]
    cfg: QuantConfig
    in_scale: Optional[torch.Tensor] = None

    @property
    def shape(self):
        return tuple(self.codes.shape)

    def group_size(self) -> int:
        g = self.cfg.group_size
        return self.codes.shape[1] if g <= 0 else g

    def dequantize(self) -> torch.Tensor:
        """Reconstruct the float32 weight matrix."""
        q = GroupQuantizer(self.cfg)
        g = self.group_size()
        vals = q.fmt.decode(self.codes, torch.float32)
        scale = self.scales.float().repeat_interleave(g, dim=1)[:, : vals.shape[1]]
        if self.zeros is not None:
            zero = self.zeros.float().repeat_interleave(g, dim=1)[:, : vals.shape[1]]
            vals = vals - zero
        w = vals * scale
        if self.in_scale is not None:
            w = w / self.in_scale.float().unsqueeze(0)
        return w


def quantize_rtn(w: torch.Tensor, cfg: QuantConfig) -> QuantizedWeight:
    """Round-to-nearest: quantize every group independently (the baseline)."""
    if w.dim() != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(w.shape)}")
    q = GroupQuantizer(cfg)
    rows, cols = w.shape
    g = cols if cfg.group_size <= 0 else cfg.group_size
    codes = torch.empty(rows, cols, dtype=torch.uint8)
    n_groups = math.ceil(cols / g)
    scales = torch.empty(rows, n_groups)
    zeros = torch.empty(rows, n_groups) if q.asymmetric else None
    for j in range(n_groups):
        blk = w[:, j * g:(j + 1) * g].float()
        scale, zero = q.find_params(blk)
        c, _ = q.quantize(blk, scale.unsqueeze(1), None if zero is None else zero.unsqueeze(1))
        codes[:, j * g:(j + 1) * g] = c
        scales[:, j] = scale
        if zeros is not None:
            zeros[:, j] = zero
    return QuantizedWeight(codes, _store_scale(scales, q), _store_zero(zeros), cfg)


def _store_zero(zeros: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Zero points are integers in ``[0, 2^b - 1]``."""
    return None if zeros is None else zeros.round().to(torch.uint8)


def _store_scale(scales: torch.Tensor, q: GroupQuantizer) -> torch.Tensor:
    """Scales are stored in fp16 (power-of-two MX scales are exact in fp32
    and would be stored as an 8-bit exponent; keep them in fp32 here)."""
    if q.fmt.power_of_two_scale:
        return scales.float()
    return scales.half()
