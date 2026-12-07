"""Perplexity and memory measurement.

Perplexity follows the GPTQ/AWQ papers' protocol: concatenate the WikiText-2
test split with ``"\\n\\n"``, tokenize once, cut into non-overlapping windows
of ``seq_len`` tokens, and report ``exp(mean token NLL)``. ``max_windows``
evaluates only the first N windows (a prefix of the test set) to fit a CPU
time budget.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .packing import weight_nbytes
from .quantizer import QuantizedWeight

WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1")


def load_wikitext_ids(tokenizer, split: str) -> torch.Tensor:
    """Token ids of a whole WikiText-2 (raw) split as a 1-D tensor."""
    from datasets import load_dataset

    ds = load_dataset(*WIKITEXT, split=split)
    text = "\n\n".join(ds["text"])
    return tokenizer(text, return_tensors="pt").input_ids[0]


def calibration_batch(ids: torch.Tensor, n_samples: int, seq_len: int, seed: int = 0) -> torch.Tensor:
    """``n_samples`` random windows of ``seq_len`` tokens (``[n, seq_len]``)."""
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seq_len - 1, (n_samples,), generator=g)
    return torch.stack([ids[s:s + seq_len] for s in starts.tolist()])


@torch.no_grad()
def perplexity(model: nn.Module, ids: torch.Tensor, seq_len: int = 1024,
               max_windows: Optional[int] = None, batch_size: int = 4) -> Dict[str, float]:
    """Non-overlapping-window perplexity of ``model`` on 1-D ``ids``."""
    model.eval()
    n_win = len(ids) // seq_len
    if max_windows is not None:
        n_win = min(n_win, max_windows)
    if n_win == 0:
        raise ValueError("not enough tokens for one window")
    windows = ids[: n_win * seq_len].view(n_win, seq_len)
    nll, count = 0.0, 0
    for s in range(0, n_win, batch_size):
        x = windows[s:s + batch_size]
        logits = model(x).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
        nll += loss.item()
        count += x[:, 1:].numel()
    return {"ppl": math.exp(nll / count), "tokens": count, "windows": n_win}


def model_memory(model: nn.Module, qweights: Dict[str, QuantizedWeight],
                 dense_bytes_per_param: int = 2) -> Dict[str, float]:
    """Storage bytes of the model: quantized linears at their packed size,
    every other parameter at ``dense_bytes_per_param`` (fp16 = 2).

    Tied parameters (GPT-2's LM head shares the embedding) count once.
    """
    quantized_ids = set()
    q_bytes, q_params = 0, 0
    modules = dict(model.named_modules())
    for name, qw in qweights.items():
        quantized_ids.add(id(modules[name].weight))
        q_bytes += weight_nbytes(qw)
        q_params += qw.codes.numel()
    seen, dense_params = set(), 0
    for p in model.parameters():
        if id(p) in seen or id(p) in quantized_ids:
            continue
        seen.add(id(p))
        dense_params += p.numel()
    dense_bytes = dense_params * dense_bytes_per_param
    return {
        "total_mb": (q_bytes + dense_bytes) / 2 ** 20,
        "quantized_linear_mb": q_bytes / 2 ** 20,
        "dense_mb": dense_bytes / 2 ** 20,
        "bits_per_quantized_weight": (8 * q_bytes / q_params) if q_params else None,
    }
