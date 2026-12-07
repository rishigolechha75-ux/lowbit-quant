"""Turn reports/results.json into reports/results.md and reports/ppl_vs_size.png.

Numbers are printed straight from the JSON (fixed decimal places, no other
rounding) so the README tables can be copied from results.md verbatim.
"""
from __future__ import annotations

import json
import os
import sys

REPORTS = sys.argv[1] if len(sys.argv) > 1 else "reports"


def fmt_ppl(x: float) -> str:
    return f"{x:,.2f}" if x < 1e4 else f"{x:,.0f}"


def main() -> int:
    with open(os.path.join(REPORTS, "results.json")) as fh:
        data = json.load(fh)
    runs = data["runs"]
    base = next(r for r in runs if r["method"] == "dense")
    s = data["setup"]
    lines = [
        "# Results",
        "",
        f"- Model: `{s['model']}`",
        f"- Eval: {s['eval']} ({base['tokens']:,} predicted tokens; the full test split has {s['eval_test_tokens_total']:,} tokens)",
        f"- Calibration (GPTQ, AWQ-style): {s['calibration']}",
        f"- Size: quantized linear layers at packed size; embeddings, LayerNorms, biases in {s['dense_dtype_for_memory']}",
        f"- Machine: {s['machine']}, torch {s['torch']}",
        "",
        f"## Main comparison (asymmetric integer, group size {runs[1]['group_size']})",
        "",
        "| Bits | Method | WikiText-2 ppl | vs fp16 | Model size (MB) | Bits/weight (linears) | Quant time (s) |",
        "|---:|---|---:|---:|---:|---:|---:|",
        f"| 16 | fp16 baseline | {fmt_ppl(base['ppl'])} | - | {base['memory']['total_mb']:.2f} | 16 | - |",
    ]
    main_runs = [r for r in runs if r["method"] != "dense" and r["group_size"] == runs[1]["group_size"]
                 and r["fmt"].startswith("int")]
    for r in sorted(main_runs, key=lambda r: -r["bits"]):
        lines.append(
            f"| {r['bits']} | {r['label']} | {fmt_ppl(r['ppl'])} | {r['ppl'] / base['ppl']:.2f}x | "
            f"{r['memory']['total_mb']:.2f} | {r['memory']['bits_per_quantized_weight']:.3f} | {r['quant_seconds']} |")

    fmt_runs = [r for r in runs if r.get("group_size") == 32]
    if fmt_runs:
        lines += [
            "",
            "## 4-bit number formats (group size 32)",
            "",
            "| Format | Method | WikiText-2 ppl | vs fp16 | Model size (MB) | Bits/weight (linears) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in fmt_runs:
            lines.append(
                f"| {r['fmt']} | {r['label']} | {fmt_ppl(r['ppl'])} | {r['ppl'] / base['ppl']:.2f}x | "
                f"{r['memory']['total_mb']:.2f} | {r['memory']['bits_per_quantized_weight']:.3f} |")

    awq = [r for r in runs if "mean_awq_alpha" in r]
    if awq:
        lines += ["", "Mean AWQ-style scale exponent chosen per layer: "
                  + ", ".join(f"int{r['bits']}: {r['mean_awq_alpha']:.3f}" for r in awq)]
    with open(os.path.join(REPORTS, "results.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = {"RTN": "#8c8c8c", "RTN + clip": "#c98a2b", "AWQ-style": "#2b7a78", "GPTQ": "#b23a48"}
    for label, col in colors.items():
        rs = sorted([r for r in main_runs if r["label"] == label], key=lambda r: r["bits"])
        ax.plot([r["memory"]["total_mb"] for r in rs], [r["ppl"] for r in rs], "o-", color=col, label=label)
        for r in rs:
            if label == "GPTQ":
                ax.annotate(f"{r['bits']}-bit", (r["memory"]["total_mb"], r["ppl"]),
                            textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.axhline(base["ppl"], color="black", ls="--", lw=1, label=f"fp16 ({base['memory']['total_mb']:.0f} MB)")
    ax.set_yscale("log")
    ax.set_xlabel("model size (MB)")
    ax.set_ylabel("WikiText-2 perplexity (log scale)")
    ax.set_title(f"{s['model'].split('/')[-1]}: perplexity vs size")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "ppl_vs_size.png"), dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
