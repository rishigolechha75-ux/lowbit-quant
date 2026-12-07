"""Bit-packing of quantized codes and exact storage accounting.

Codes are b-bit unsigned integers (grid indices). ``pack_bits`` writes them
as a little-endian bit stream into a ``uint8`` tensor, so N codes of b bits
take exactly ``ceil(N * b / 8)`` bytes for any b (including 3). This is the
storage format; inference kernels would use a layout tuned for their hardware,
but the byte count is the same.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .quantizer import QuantizedWeight, QuantConfig


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack non-negative integer ``codes`` (any shape) into a flat uint8 tensor."""
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be in 1..8, got {bits}")
    c = codes.reshape(-1).to(torch.int64).numpy()
    if c.size and (c.min() < 0 or c.max() >= 2 ** bits):
        raise ValueError(f"codes do not fit in {bits} bits")
    if bits == 8:
        return torch.from_numpy(c.astype(np.uint8))
    bit_matrix = ((c[:, None] >> np.arange(bits)) & 1).astype(np.uint8)
    packed = np.packbits(bit_matrix.reshape(-1), bitorder="little")
    return torch.from_numpy(packed)


def unpack_bits(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """Inverse of :func:`pack_bits`; returns ``n`` codes as uint8."""
    p = packed.numpy()
    if bits == 8:
        return torch.from_numpy(p[:n].copy())
    flat = np.unpackbits(p, bitorder="little")[: n * bits].reshape(n, bits)
    codes = (flat.astype(np.int64) << np.arange(bits)).sum(axis=1)
    return torch.from_numpy(codes.astype(np.uint8))


def packed_nbytes(n: int, bits: int) -> int:
    return math.ceil(n * bits / 8)


def pack_weight(qw: QuantizedWeight) -> dict:
    """Serialise a :class:`QuantizedWeight` into packed tensors."""
    bits = qw.cfg.bits
    out = {
        "codes": pack_bits(qw.codes, bits),
        "scales": qw.scales,
        "shape": torch.tensor(qw.shape),
    }
    if qw.zeros is not None:
        out["zeros"] = pack_bits(qw.zeros, bits)
    if qw.in_scale is not None:
        out["in_scale"] = qw.in_scale.half()
    return out


def unpack_weight(d: dict, cfg: QuantConfig) -> QuantizedWeight:
    rows, cols = (int(v) for v in d["shape"])
    codes = unpack_bits(d["codes"], cfg.bits, rows * cols).reshape(rows, cols)
    zeros = None
    if "zeros" in d:
        zeros = unpack_bits(d["zeros"], cfg.bits, d["scales"].numel()).reshape(d["scales"].shape)
    return QuantizedWeight(codes, d["scales"], zeros, cfg, d.get("in_scale"))


def weight_nbytes(qw: QuantizedWeight) -> int:
    """Exact bytes needed to store ``qw`` (packed codes + scales + zeros +
    optional per-channel input scale), excluding the small shape header."""
    bits = qw.cfg.bits
    n = packed_nbytes(qw.codes.numel(), bits)
    n += qw.scales.numel() * qw.scales.element_size()
    if qw.zeros is not None:
        n += packed_nbytes(qw.zeros.numel(), bits)
    if qw.in_scale is not None:
        n += qw.in_scale.numel() * 2
    return n
