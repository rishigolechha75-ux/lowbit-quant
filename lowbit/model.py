"""Apply a quantization method to every linear layer of a causal LM.

The pipeline is block-sequential, as in the GPTQ reference code:

1. Find the transformer blocks (``model.transformer.h`` for GPT-2,
   ``model.model.layers`` for Llama/Qwen/SmolLM-style models).
2. For block ``k``: run the calibration batches through the model, with
   blocks ``0..k-1`` already quantized, and record the inputs to every linear
   layer in block ``k`` with forward hooks. The forward pass is aborted right
   after block ``k`` to save time.
3. Quantize those linear layers from their recorded inputs, write the
   dequantized weights back, and move on to block ``k+1``.

Because block ``k`` sees the outputs of already-quantized blocks, later layers
learn to compensate for earlier errors. Embeddings, LayerNorms and the LM head
stay in full precision (standard practice for weight-only quantization).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from .awq import ActivationStats, awq_quantize
from .gptq import HessianAccumulator, gptq_quantize
from .quantizer import QuantConfig, QuantizedWeight, quantize_rtn

METHODS = ("rtn", "awq", "gptq")


# ------------------------------------------------------------- layer access
def is_linear(m: nn.Module) -> bool:
    """nn.Linear or the GPT-2 style ``Conv1D`` (weight stored as [in, out])."""
    return isinstance(m, nn.Linear) or type(m).__name__ == "Conv1D"


def get_weight(m: nn.Module) -> torch.Tensor:
    """Return the weight as ``[out_features, in_features]``."""
    return m.weight.data.T if type(m).__name__ == "Conv1D" else m.weight.data


def set_weight(m: nn.Module, w: torch.Tensor) -> None:
    w = w.to(m.weight.dtype)
    m.weight.data.copy_(w.T if type(m).__name__ == "Conv1D" else w)


def find_blocks(model: nn.Module) -> nn.ModuleList:
    """Locate the list of transformer blocks."""
    for path in ("transformer.h", "model.layers", "model.decoder.layers", "gpt_neox.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    # Fallback: the longest ModuleList whose children contain linear layers.
    cands = [m for m in model.modules() if isinstance(m, nn.ModuleList)
             and any(is_linear(x) for c in m for x in c.modules())]
    if not cands:
        raise ValueError("could not find transformer blocks")
    return max(cands, key=len)


def block_linears(block: nn.Module) -> Dict[str, nn.Module]:
    return {n: m for n, m in block.named_modules() if is_linear(m)}


# --------------------------------------------------------------- pipeline
@dataclass
class QuantReport:
    """What happened while quantizing a model."""

    method: str
    cfg: dict
    seconds: float = 0.0
    layers: Dict[str, dict] = field(default_factory=dict)


class _StopForward(Exception):
    pass


@torch.no_grad()
def quantize_model(
    model: nn.Module,
    method: str,
    cfg: QuantConfig,
    calib: Optional[torch.Tensor] = None,
    batch_size: int = 8,
    act_order: bool = False,
    log: Callable[[str], None] = lambda s: None,
) -> tuple[Dict[str, QuantizedWeight], QuantReport]:
    """Quantize all linear layers inside the transformer blocks in place.

    Args:
        model: a Hugging Face causal LM (or any module with a block list).
        method: ``"rtn"``, ``"awq"`` or ``"gptq"``.
        cfg: format / group size / clipping options.
        calib: ``[n_samples, seq_len]`` token ids; required unless ``rtn``.

    Returns:
        ``(qweights, report)`` where ``qweights`` maps the full module name
        to its :class:`QuantizedWeight` (for packing / size accounting).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method != "rtn" and calib is None:
        raise ValueError(f"{method} needs calibration data")
    model.eval()
    blocks = find_blocks(model)
    prefix = {id(b): n for n, b in model.named_modules()}
    report = QuantReport(method, cfg.to_dict())
    qweights: Dict[str, QuantizedWeight] = {}
    t0 = time.time()

    for bi, block in enumerate(blocks):
        lins = block_linears(block)
        collectors = {}
        if method != "rtn":
            hooks = []
            for name, m in lins.items():
                in_f = get_weight(m).shape[1]
                col = HessianAccumulator(in_f) if method == "gptq" else ActivationStats(in_f)
                collectors[name] = col
                hooks.append(m.register_forward_hook(
                    lambda mod, inp, out, c=col: c.add(inp[0].detach())))

            def stop(mod, inp, out):
                raise _StopForward

            hooks.append(block.register_forward_hook(stop))
            for s in range(0, calib.shape[0], batch_size):
                try:
                    model(calib[s:s + batch_size])
                except _StopForward:
                    pass
            for h in hooks:
                h.remove()

        for name, m in lins.items():
            full = f"{prefix[id(block)]}.{name}"
            w = get_weight(m).float()
            info = {"shape": list(w.shape)}
            if method == "rtn":
                qw = quantize_rtn(w, cfg)
            elif method == "gptq":
                H = collectors[name].get()
                qw = gptq_quantize(w, H, cfg, act_order=act_order)
            else:
                qw, alpha = awq_quantize(w, collectors[name], cfg)
                info["alpha"] = alpha
            w_hat = qw.dequantize()
            info["rel_weight_err"] = float((w_hat - w).norm() / w.norm())
            set_weight(m, w_hat)
            qweights[full] = qw
            report.layers[full] = info
        log(f"block {bi + 1}/{len(blocks)} done ({time.time() - t0:.1f}s)")

    report.seconds = time.time() - t0
    return qweights, report
