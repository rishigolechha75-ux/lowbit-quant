"""Command-line interface.

Examples::

    python -m lowbit formats
    python -m lowbit quantize --model openai-community/gpt2 --method gptq \\
        --fmt int4 --group-size 128 --eval-windows 40 --save gpt2-int4.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from .formats import AVAILABLE_FORMATS, get_format
from .model import METHODS, quantize_model
from .packing import pack_weight
from .quantizer import QuantConfig


def load_model(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    return model.eval(), tok


def run_one(model_name: str, method: str, cfg: QuantConfig | None, *, eval_ids, calib,
            eval_windows: int, seq_len: int, act_order: bool = False, log=print,
            model_and_tok=None) -> dict:
    """Load a fresh model, quantize it (unless ``method == 'dense'``), and
    measure perplexity and storage. Returns a JSON-serialisable record."""
    from .evaluate import model_memory, perplexity

    model, _ = model_and_tok or load_model(model_name)
    rec = {"model": model_name, "method": method,
           "config": cfg.to_dict() if cfg else None, "act_order": act_order}
    qweights = {}
    if method != "dense":
        qweights, rep = quantize_model(model, method, cfg, calib=calib, act_order=act_order, log=log)
        rec["quant_seconds"] = round(rep.seconds, 1)
        rec["mean_rel_weight_err"] = sum(l["rel_weight_err"] for l in rep.layers.values()) / len(rep.layers)
        alphas = [l["alpha"] for l in rep.layers.values() if "alpha" in l]
        if alphas:
            rec["mean_awq_alpha"] = sum(alphas) / len(alphas)
    t = time.time()
    rec.update(perplexity(model, eval_ids, seq_len=seq_len, max_windows=eval_windows))
    rec["eval_seconds"] = round(time.time() - t, 1)
    rec["memory"] = model_memory(model, qweights)
    rec["_qweights"] = qweights
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="lowbit", description="Low-bit LLM weight quantization")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("formats", help="list number formats and their grids")
    f.add_argument("--show", default=None, help="print the full grid of one format")

    q = sub.add_parser("quantize", help="quantize a model and evaluate it")
    q.add_argument("--model", default="openai-community/gpt2")
    q.add_argument("--method", choices=("dense",) + METHODS, default="gptq")
    q.add_argument("--fmt", default="int4", choices=AVAILABLE_FORMATS)
    q.add_argument("--group-size", type=int, default=128)
    q.add_argument("--symmetric", action="store_true")
    q.add_argument("--clip", action="store_true", help="MSE clipping search per group")
    q.add_argument("--act-order", action="store_true")
    q.add_argument("--calib-samples", type=int, default=64)
    q.add_argument("--calib-len", type=int, default=512)
    q.add_argument("--seq-len", type=int, default=1024)
    q.add_argument("--eval-windows", type=int, default=40, help="0 = whole test split")
    q.add_argument("--save", default=None, help="write packed weights to this .pt file")
    args = ap.parse_args(argv)

    if args.cmd == "formats":
        if args.show:
            print(get_format(args.show).grid.tolist())
            return 0
        for name in AVAILABLE_FORMATS:
            fm = get_format(name)
            print(f"{name:10s} bits={fm.bits} values={len(fm.grid):4d} max={fm.max:g}")
        return 0

    from .evaluate import calibration_batch, load_wikitext_ids

    model, tok = load_model(args.model)
    eval_ids = load_wikitext_ids(tok, "test")
    calib = None
    if args.method in ("gptq", "awq"):
        calib = calibration_batch(load_wikitext_ids(tok, "train"), args.calib_samples, args.calib_len)
    cfg = None if args.method == "dense" else QuantConfig(
        args.fmt, args.group_size, symmetric=args.symmetric, clip_search=args.clip)
    rec = run_one(args.model, args.method, cfg, eval_ids=eval_ids, calib=calib,
                  eval_windows=args.eval_windows or None, seq_len=args.seq_len,
                  act_order=args.act_order, model_and_tok=(model, tok),
                  log=lambda s: print(s, file=sys.stderr))
    qweights = rec.pop("_qweights")
    if args.save and qweights:
        torch.save({"config": cfg.to_dict(),
                    "layers": {k: pack_weight(v) for k, v in qweights.items()}}, args.save)
        rec["saved"] = args.save
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
