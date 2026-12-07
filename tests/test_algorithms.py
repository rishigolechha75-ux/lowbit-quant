import pytest
import torch

from lowbit.awq import ActivationStats, awq_quantize
from lowbit.gptq import HessianAccumulator, gptq_quantize, layer_output_error
from lowbit.quantizer import QuantConfig, quantize_rtn


def correlated_inputs(n=2048, d=128, seed=0):
    """Inputs with strongly correlated features and a few outlier channels,
    which is the regime where GPTQ and AWQ beat round-to-nearest."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, d // 8, generator=g)
    mix = torch.randn(d // 8, d, generator=g)
    x = base @ mix + 0.1 * torch.randn(n, d, generator=g)
    x[:, :4] *= 15.0  # salient channels
    return x


def setup(seed=0, out=64, d=128):
    x = correlated_inputs(d=d, seed=seed)
    w = torch.randn(out, d, generator=torch.Generator().manual_seed(seed + 1))
    acc = HessianAccumulator(d)
    for chunk in x.split(256):
        acc.add(chunk)
    return x, w, acc.get()


def test_hessian_accumulator_matches_direct_formula():
    x = torch.randn(500, 16)
    acc = HessianAccumulator(16)
    for c in x.split(77):  # uneven chunks
        acc.add(c)
    assert torch.allclose(acc.get(), 2 * x.T @ x / 500, atol=1e-4)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_gptq_beats_rtn_on_layer_output(bits):
    x, w, H = setup()
    cfg = QuantConfig(f"int{bits}", group_size=32)
    e_rtn = layer_output_error(w, quantize_rtn(w, cfg).dequantize(), H)
    e_gptq = layer_output_error(w, gptq_quantize(w, H, cfg).dequantize(), H)
    assert e_gptq < 0.8 * e_rtn


def test_gptq_with_act_order_and_per_channel():
    x, w, H = setup(seed=3)
    for cfg, ao in [(QuantConfig("int3", -1), False), (QuantConfig("int3", 32), True),
                    (QuantConfig("nf4", 64), False)]:
        e_rtn = layer_output_error(w, quantize_rtn(w, cfg).dequantize(), H)
        qw = gptq_quantize(w, H, cfg, act_order=ao)
        assert qw.codes.shape == w.shape
        assert layer_output_error(w, qw.dequantize(), H) < e_rtn


def test_gptq_codes_consistent_with_dequantize():
    """The stored codes/scales alone must reproduce the weights GPTQ chose."""
    x, w, H = setup(seed=4)
    cfg = QuantConfig("int4", 32)
    qw = gptq_quantize(w, H, cfg, blocksize=48)  # block not a multiple of group
    deq = qw.dequantize()
    # every dequantized value lies on its group's grid
    s = qw.scales.float().repeat_interleave(32, 1)
    z = qw.zeros.float().repeat_interleave(32, 1)
    k = deq / s + z
    assert torch.allclose(k, k.round(), atol=1e-3)


def test_gptq_handles_dead_inputs():
    x, w, H = setup(seed=5)
    H[:, 7] = 0
    H[7, :] = 0
    qw = gptq_quantize(w, H, QuantConfig("int4", 32))
    assert torch.isfinite(qw.dequantize()).all()


def test_gptq_shape_mismatch():
    with pytest.raises(ValueError):
        gptq_quantize(torch.randn(4, 8), torch.eye(9), QuantConfig())


def test_awq_never_worse_than_rtn_on_calibration():
    x, w, _ = setup(seed=6)
    stats = ActivationStats(x.shape[1])
    stats.add(x)
    cfg = QuantConfig("int3", 64)
    qw, alpha = awq_quantize(w, stats, cfg)
    X = stats.rows()
    e_awq = (X @ qw.dequantize().T - X @ w.T).pow(2).mean()
    e_rtn = (X @ quantize_rtn(w, cfg).dequantize().T - X @ w.T).pow(2).mean()
    assert e_awq <= e_rtn
    assert 0.0 < alpha <= 1.0  # outlier channels make scaling worthwhile here
    assert qw.in_scale is not None and qw.in_scale.shape == (x.shape[1],)


def test_activation_stats_sampling_cap():
    st = ActivationStats(8, max_rows=100)
    for _ in range(5):
        st.add(torch.randn(3, 40, 8))
    assert st.rows().shape == (100, 8)
    assert st.n == 600
