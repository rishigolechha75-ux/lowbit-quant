"""Number formats used for low-bit weight quantization.

Every format here is a finite *codebook*: a sorted tensor of representable
values. Quantizing a (scaled) number means snapping it to the nearest
codebook entry, and the stored code is the entry's index. This uniform view
lets integer, minifloat (FP8/FP4) and lookup-table (NF4) formats share one
quantizer, one GPTQ implementation and one bit-packing routine.

Formats implemented:

* ``int{b}``  - two's-complement signed integers, e.g. int4 = [-8, 7]
* ``uint{b}`` - unsigned integers used for asymmetric (zero-point) quant
* ``fp8_e4m3`` - OCP FP8 E4M3 (max 448, no infinities, single NaN encoding)
* ``fp8_e5m2`` - OCP FP8 E5M2 (max 57344, IEEE-style inf/NaN excluded)
* ``fp4_e2m1`` - OCP MX FP4 element format: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
* ``nf4``      - 4-bit NormalFloat from the QLoRA paper (quantiles of N(0,1))
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import torch

# NF4 table copied from the QLoRA reference implementation (bitsandbytes).
# Values are quantiles of a standard normal, normalised to [-1, 1], with an
# exact zero. Source: Dettmers et al., 2023, "QLoRA", Appendix E.
_NF4 = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
    0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
]


@dataclass(frozen=True)
class NumberFormat:
    """A finite set of representable values.

    Attributes:
        name: canonical identifier, e.g. ``"int4"``.
        bits: storage bits per element.
        grid: sorted 1-D float64 tensor of representable values.
        signed: whether negative values are representable. Unsigned formats
            are used together with a zero point.
        power_of_two_scale: if True the per-group scale is restricted to a
            power of two (the shared E8M0 exponent of the OCP MX formats).
    """

    name: str
    bits: int
    grid: torch.Tensor = field(repr=False, compare=False)
    signed: bool = True
    power_of_two_scale: bool = False

    @property
    def max(self) -> float:
        """Largest representable magnitude."""
        return float(self.grid.abs().max())

    @property
    def min(self) -> float:
        return float(self.grid.min())

    @property
    def is_integer(self) -> bool:
        return self.name.startswith(("int", "uint"))

    def round(self, x: torch.Tensor) -> torch.Tensor:
        """Snap ``x`` to the nearest grid value (values are clamped first).

        Ties are broken toward the grid point whose distance (in grid steps)
        from zero is even. For minifloat grids that is IEEE round-half-to-even,
        because a value's step count from zero has the parity of its mantissa;
        for integer grids it is ordinary round-half-to-even. (Using the raw
        index parity would be wrong when the grid has an odd number of
        negative entries, e.g. FP4 E2M1 with zero at index 7.)
        """
        return self.grid.to(x.device, x.dtype)[self.encode(x)]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the int64 grid index of the nearest value for each element."""
        grid = self.grid.to(x.device, torch.float64)
        xd = x.to(torch.float64).contiguous().clamp(grid[0], grid[-1])
        hi = torch.searchsorted(grid, xd).clamp(1, len(grid) - 1)
        lo = hi - 1
        d_lo = xd - grid[lo]
        d_hi = grid[hi] - xd
        zero_idx = int(torch.argmin(grid.abs()))
        pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi - zero_idx) % 2 == 0))
        return torch.where(pick_hi, hi, lo)

    def decode(self, codes: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        """Map grid indices back to values."""
        return self.grid.to(codes.device, dtype)[codes.long()]


def _minifloat_grid(exp_bits: int, man_bits: int, bias: int, max_value: float) -> torch.Tensor:
    """Enumerate all finite values of a sign-magnitude minifloat.

    Subnormals (exponent field 0) are included. Values above ``max_value``
    (which covers the inf/NaN encodings of each OCP format) are dropped.
    """
    pos = set()
    for e in range(2 ** exp_bits):
        for m in range(2 ** man_bits):
            if e == 0:
                v = (m / 2 ** man_bits) * 2.0 ** (1 - bias)
            else:
                v = (1 + m / 2 ** man_bits) * 2.0 ** (e - bias)
            if v <= max_value:
                pos.add(v)
    pos = sorted(pos)
    vals = [-v for v in reversed(pos) if v != 0.0] + pos
    return torch.tensor(vals, dtype=torch.float64)


@lru_cache(maxsize=None)
def get_format(name: str) -> NumberFormat:
    """Look up a format by name (``int2``-``int8``, ``uint2``-``uint8``,
    ``fp8_e4m3``, ``fp8_e5m2``, ``fp4_e2m1``, ``mxfp4``, ``nf4``)."""
    if name.startswith("uint"):
        b = int(name[4:])
        _check_bits(b)
        return NumberFormat(name, b, torch.arange(0, 2 ** b, dtype=torch.float64), signed=False)
    if name.startswith("int"):
        b = int(name[3:])
        _check_bits(b)
        return NumberFormat(name, b, torch.arange(-(2 ** (b - 1)), 2 ** (b - 1), dtype=torch.float64))
    if name == "fp8_e4m3":
        # E4M3 (OCP): bias 7, S.1111.111 is NaN, so max = 1.75 * 2^8 = 448.
        return NumberFormat(name, 8, _minifloat_grid(4, 3, 7, 448.0))
    if name == "fp8_e5m2":
        # E5M2: bias 15, exponent 31 reserved for inf/NaN, max = 1.75 * 2^15.
        return NumberFormat(name, 8, _minifloat_grid(5, 2, 15, 57344.0))
    if name in ("fp4_e2m1", "mxfp4"):
        # E2M1: bias 1, no inf/NaN, max = 1.5 * 2^2 = 6.
        return NumberFormat(name, 4, _minifloat_grid(2, 1, 1, 6.0),
                            power_of_two_scale=(name == "mxfp4"))
    if name == "nf4":
        return NumberFormat(name, 4, torch.tensor(_NF4, dtype=torch.float64))
    raise ValueError(f"unknown number format: {name!r}")


def _check_bits(b: int) -> None:
    if not 2 <= b <= 8:
        raise ValueError(f"integer formats support 2..8 bits, got {b}")


AVAILABLE_FORMATS = (
    "int2", "int3", "int4", "int8", "uint2", "uint3", "uint4", "uint8",
    "fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "mxfp4", "nf4",
)
