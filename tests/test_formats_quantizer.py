import math

import pytest
import torch

from lowbit.formats import AVAILABLE_FORMATS, get_format
from lowbit.packing import pack_bits, packed_nbytes, pack_weight, unpack_bits, unpack_weight, weight_nbytes
from lowbit.quantizer import GroupQuantizer, QuantConfig, quantize_rtn


# ----------------------------------------------------------------- formats
def test_int_grids():
    assert get_format("int4").grid.tolist() == list(range(-8, 8))
    assert get_format("uint3").grid.tolist() == list(range(8))
    assert get_format("int2").grid.tolist() == [-2, -1, 0, 1]


def test_fp4_e2m1_grid_matches_ocp_spec():
    pos = [v for v in get_format("fp4_e2m1").grid.tolist() if v >= 0]
    assert pos == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    assert len(get_format("fp4_e2m1").grid) == 15  # +-0 collapse to one zero


def test_fp8_maxima_and_counts():
    e4m3 = get_format("fp8_e4m3")
    e5m2 = get_format("fp8_e5m2")
    assert e4m3.max == 448.0
    assert e5m2.max == 57344.0
    # 256 encodings: E4M3 drops 2 NaNs and merges +-0 -> 253 values
    assert len(e4m3.grid) == 253
    # E5M2 drops exponent 31 (2*4 codes) and merges +-0 -> 247
    assert len(e5m2.grid) == 247
    assert 2.0 ** -9 in e4m3.grid.tolist()  # smallest subnormal


def test_nf4_has_exact_zero_and_unit_range():
    g = get_format("nf4").grid
    assert len(g) == 16 and 0.0 in g.tolist()
    assert g.min() == -1 and g.max() == 1


@pytest.mark.parametrize("name", AVAILABLE_FORMATS)
def test_grid_sorted_and_fits_bits(name):
    f = get_format(name)
    assert torch.all(f.grid[1:] > f.grid[:-1])
    assert len(f.grid) <= 2 ** f.bits


def test_round_nearest_and_ties_to_even():
    f = get_format("fp4_e2m1")
    x = torch.tensor([0.24, 0.26, 2.5, 3.5, 5.0, 100.0, -100.0, 0.75])
    # 2.5 ties between 2 (even mantissa) and 3; 5.0 between 4 and 6 -> 4;
    # 0.75 ties between 0.5 and 1.0 -> 1.0 (mantissa 0)
    assert f.round(x).tolist() == [0.0, 0.5, 2.0, 4.0, 4.0, 6.0, -6.0, 1.0]


def test_encode_decode_roundtrip():
    f = get_format("fp8_e4m3")
    codes = torch.arange(len(f.grid))
    assert torch.equal(f.encode(f.decode(codes, torch.float64)), codes)


def test_unknown_format_and_bad_bits():
    with pytest.raises(ValueError):
        get_format("int9")
    with pytest.raises(ValueError):
        get_format("bf3")


# --------------------------------------------------------------- quantizer
@pytest.mark.parametrize("fmt", ["int4", "int3", "int2", "nf4", "fp4_e2m1", "mxfp4", "int8"])
def test_rtn_error_is_bounded(fmt):
    torch.manual_seed(0)
    w = torch.randn(16, 256)
    qw = quantize_rtn(w, QuantConfig(fmt=fmt, group_size=64))
    rel = ((qw.dequantize() - w).norm() / w.norm()).item()
    bits = get_format(fmt).bits
    assert rel < 2.0 ** (-bits + 2.2)  # error shrinks roughly 2x per extra bit


def test_more_bits_less_error():
    torch.manual_seed(0)
    w = torch.randn(32, 128)
    errs = [(quantize_rtn(w, QuantConfig(f"int{b}", 32)).dequantize() - w).norm() for b in (2, 3, 4, 8)]
    assert errs[0] > errs[1] > errs[2] > errs[3]


def test_smaller_groups_less_error():
    torch.manual_seed(1)
    w = torch.randn(32, 512) * torch.linspace(0.1, 5, 512)
    e = [(quantize_rtn(w, QuantConfig("int3", g)).dequantize() - w).norm() for g in (-1, 128, 32)]
    assert e[0] > e[1] > e[2]


def test_asymmetric_int_uses_zero_point_and_represents_zero():
    w = torch.tensor([[0.0, 0.3, 0.9, 1.0]])
    qw = quantize_rtn(w, QuantConfig("int2", group_size=-1))
    assert qw.zeros is not None
    assert qw.dequantize()[0, 0].item() == 0.0  # zero point keeps 0 exact


def test_symmetric_int_has_no_zero_point():
    qw = quantize_rtn(torch.randn(4, 8), QuantConfig("int4", group_size=-1, symmetric=True))
    assert qw.zeros is None
    assert qw.codes.max() <= 15


def test_constant_and_zero_groups():
    w = torch.zeros(3, 8)
    w[1] = 3.0
    for fmt in ("int4", "nf4", "mxfp4"):
        out = quantize_rtn(w, QuantConfig(fmt, 4)).dequantize()
        assert torch.allclose(out, w, atol=1e-3), fmt


def test_clip_search_never_worse():
    torch.manual_seed(2)
    w = torch.randn(64, 128)
    w[:, 0] *= 20  # outlier column
    base = (quantize_rtn(w, QuantConfig("int3", 128)).dequantize() - w).pow(2).sum()
    clip = (quantize_rtn(w, QuantConfig("int3", 128, clip_search=True)).dequantize() - w).pow(2).sum()
    assert clip <= base


def test_mxfp4_scale_is_power_of_two():
    torch.manual_seed(3)
    qw = quantize_rtn(torch.randn(8, 64), QuantConfig("mxfp4", 32))
    log = torch.log2(qw.scales)
    assert torch.equal(log, log.round())


def test_ragged_last_group():
    torch.manual_seed(4)
    w = torch.randn(5, 100)
    qw = quantize_rtn(w, QuantConfig("int4", 32))
    assert qw.scales.shape == (5, 4)
    assert qw.dequantize().shape == w.shape


def test_rejects_non_2d():
    with pytest.raises(ValueError):
        quantize_rtn(torch.randn(4), QuantConfig())


# ----------------------------------------------------------------- packing
@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 7, 8])
def test_pack_unpack_roundtrip(bits):
    torch.manual_seed(bits)
    n = 1001
    codes = torch.randint(0, 2 ** bits, (n,), dtype=torch.uint8)
    packed = pack_bits(codes, bits)
    assert packed.numel() == packed_nbytes(n, bits) == math.ceil(n * bits / 8)
    assert torch.equal(unpack_bits(packed, bits, n), codes)


def test_pack_rejects_overflow():
    with pytest.raises(ValueError):
        pack_bits(torch.tensor([8]), 3)


def test_pack_weight_roundtrip_and_size():
    torch.manual_seed(5)
    cfg = QuantConfig("int3", 64)
    qw = quantize_rtn(torch.randn(48, 256), cfg)
    d = pack_weight(qw)
    back = unpack_weight(d, cfg)
    assert torch.equal(back.dequantize(), qw.dequantize())
    stored = d["codes"].numel() + d["scales"].numel() * 2 + d["zeros"].numel()
    assert weight_nbytes(qw) == stored
    # 48*256 3-bit codes + 48*4 fp16 scales + 48*4 3-bit zeros
    assert weight_nbytes(qw) == 4608 + 384 + 72


def test_mx_scales_stored_as_one_byte_exponent():
    torch.manual_seed(6)
    cfg = QuantConfig("mxfp4", 32)
    qw = quantize_rtn(torch.randn(8, 64), cfg)
    d = pack_weight(qw)
    assert d["scales"].dtype == torch.int8
    assert torch.equal(unpack_weight(d, cfg).dequantize(), qw.dequantize())
    # 4-bit codes + one E8M0 byte per 32 values = 4.25 bits per weight
    assert weight_nbytes(qw) * 8 / qw.codes.numel() == 4.25
