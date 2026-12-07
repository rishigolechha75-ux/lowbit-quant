"""Integration tests on a tiny randomly initialised GPT-2 (no downloads)."""
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from lowbit.evaluate import calibration_batch, model_memory, perplexity
from lowbit.model import find_blocks, get_weight, quantize_model
from lowbit.packing import pack_weight, unpack_weight
from lowbit.quantizer import QuantConfig


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=97, n_positions=64, n_embd=64, n_layer=2, n_head=4)
    return GPT2LMHeadModel(cfg).eval()


def tokens(n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    # A repetitive sequence so the random model's ppl is well defined.
    return torch.randint(0, 97, (n,), generator=g)


def test_find_blocks_and_linear_count():
    m = tiny_model()
    blocks = find_blocks(m)
    assert len(blocks) == 2
    qw, rep = quantize_model(m, "rtn", QuantConfig("int8", 32))
    assert len(qw) == 8  # 4 linears per GPT-2 block
    assert all(name.startswith("transformer.h.") for name in qw)


@pytest.mark.parametrize("method", ["rtn", "awq", "gptq"])
def test_quantize_model_runs_and_writes_weights(method):
    m = tiny_model()
    ref = {n: get_weight(mod).clone() for n, mod in m.named_modules() if type(mod).__name__ == "Conv1D"}
    calib = calibration_batch(tokens(), 8, 32)
    qw, rep = quantize_model(m, method, QuantConfig("int4", 32), calib=calib, batch_size=4)
    for name, q in qw.items():
        mod = dict(m.named_modules())[name]
        assert torch.allclose(get_weight(mod), q.dequantize(), atol=1e-6)
        assert not torch.equal(get_weight(mod), ref[name])
    assert rep.seconds >= 0 and len(rep.layers) == 8


def test_int8_barely_changes_perplexity():
    ids = tokens()
    base = perplexity(tiny_model(), ids, seq_len=64)["ppl"]
    m = tiny_model()
    quantize_model(m, "rtn", QuantConfig("int8", 32))
    assert abs(perplexity(m, ids, seq_len=64)["ppl"] - base) / base < 0.01


def test_calibration_required():
    with pytest.raises(ValueError):
        quantize_model(tiny_model(), "gptq", QuantConfig())
    with pytest.raises(ValueError):
        quantize_model(tiny_model(), "bogus", QuantConfig())


def test_perplexity_window_count_and_errors():
    m = tiny_model()
    r = perplexity(m, tokens(1000), seq_len=64, max_windows=5)
    assert r["windows"] == 5 and r["tokens"] == 5 * 63
    with pytest.raises(ValueError):
        perplexity(m, tokens(10), seq_len=64)


def test_memory_accounting_counts_tied_embeddings_once():
    m = tiny_model()
    n_params = sum(p.numel() for p in m.parameters())  # parameters() dedups ties
    mem0 = model_memory(m, {})
    assert mem0["total_mb"] == pytest.approx(n_params * 2 / 2 ** 20)
    qw, _ = quantize_model(m, "rtn", QuantConfig("int4", 32))
    mem = model_memory(m, qw)
    assert mem["total_mb"] < mem0["total_mb"]
    # int4 + fp16 scale + 4-bit zero per 32 weights = 4 + 20/32 bits
    assert mem["bits_per_quantized_weight"] == pytest.approx(4 + 20 / 32)


def test_packed_roundtrip_reproduces_model_outputs():
    m = tiny_model()
    cfg = QuantConfig("int3", 32)
    calib = calibration_batch(tokens(), 8, 32)
    qw, _ = quantize_model(m, "gptq", cfg, calib=calib)
    x = tokens(64, seed=9).unsqueeze(0)
    out_q = m(x).logits
    m2 = tiny_model()
    from lowbit.model import set_weight
    mods = dict(m2.named_modules())
    for name, q in qw.items():
        set_weight(mods[name], unpack_weight(pack_weight(q), cfg).dequantize())
    assert torch.allclose(m2(x).logits, out_q, atol=1e-5)
