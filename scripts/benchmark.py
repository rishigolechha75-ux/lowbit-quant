"""Run the full comparison and write reports/.

Every configuration starts from a freshly loaded model, is quantized, and is
evaluated on the same WikiText-2 test windows. Results are appended to
``reports/results.json`` after each configuration, so an interrupted run can
be resumed (finished configurations are skipped).

    python scripts/benchmark.py                      # laptop-sized default
    python scripts/benchmark.py --eval-windows 0     # whole test split
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lowbit.cli import load_model, run_one  # noqa: E402
from lowbit.evaluate import calibration_batch, load_wikitext_ids  # noqa: E402
from lowbit.quantizer import QuantConfig  # noqa: E402

# (label, method, fmt, group_size, clip_search)
MAIN = [
    ("RTN", "rtn", False),
    ("RTN + clip", "rtn", True),
    ("AWQ-style", "awq", True),
    ("GPTQ", "gptq", False),
]


def configs(group: int):
    yield ("fp16 baseline", "dense", None)
    for bits in (4, 3, 2):
        for label, method, clip in MAIN:
            yield (f"{label}", method, QuantConfig(f"int{bits}", group, clip_search=clip))
    # 4-bit number formats at the small group size used by MX formats.
    for fmt in ("int4", "nf4", "fp4_e2m1", "mxfp4"):
        yield ("RTN", "rtn", QuantConfig(fmt, 32))
    for fmt in ("int4", "nf4"):
        yield ("GPTQ", "gptq", QuantConfig(fmt, 32))


def key(label, method, cfg):
    return f"{label}|{method}|{json.dumps(cfg.to_dict(), sort_keys=True) if cfg else ''}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai-community/gpt2")
    ap.add_argument("--eval-windows", type=int, default=100, help="0 = whole test split")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--calib-samples", type=int, default=64)
    ap.add_argument("--calib-len", type=int, default=512)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "results.json")

    data = {"runs": []}
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
    done = {r["key"] for r in data["runs"]}

    torch.manual_seed(0)
    _, tok = load_model(args.model)
    eval_ids = load_wikitext_ids(tok, "test")
    train_ids = load_wikitext_ids(tok, "train")
    calib = calibration_batch(train_ids, args.calib_samples, args.calib_len, seed=0)
    data["setup"] = {
        "model": args.model,
        "eval": f"WikiText-2 raw test, first {args.eval_windows or 'all'} non-overlapping windows of {args.seq_len} tokens",
        "eval_test_tokens_total": len(eval_ids),
        "calibration": f"{args.calib_samples} random windows of {args.calib_len} tokens from WikiText-2 train (seed 0)",
        "dense_dtype_for_memory": "fp16",
        "torch": torch.__version__,
        "machine": f"{platform.system()} {platform.machine()}, CPU, {torch.get_num_threads()} threads",
    }

    for label, method, cfg in configs(args.group_size):
        k = key(label, method, cfg)
        if k in done:
            continue
        desc = f"{label} {cfg.fmt} g{cfg.group_size}" if cfg else label
        print(f"=== {desc}", flush=True)
        t = time.time()
        rec = run_one(args.model, method, cfg, eval_ids=eval_ids, calib=calib,
                      eval_windows=args.eval_windows or None, seq_len=args.seq_len,
                      log=lambda s: None)
        rec.pop("_qweights")
        rec.update(key=k, label=label, bits=cfg.bits if cfg else 16,
                   fmt=cfg.fmt if cfg else "fp16", group_size=cfg.group_size if cfg else None,
                   wall_seconds=round(time.time() - t, 1))
        print(f"    ppl={rec['ppl']:.3f} size={rec['memory']['total_mb']:.2f} MB "
              f"({rec['wall_seconds']}s)", flush=True)
        data["runs"].append(rec)
        with open(path, "w") as fh:
            json.dump(data, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
