# lowbit-quant

Post-training 2-4 bit weight quantization for causal language models, built
from scratch in PyTorch: round-to-nearest, an AWQ-style activation-aware
method and GPTQ, over integer, NF4, FP4, MXFP4 and FP8 number formats, with
exact bit-packed storage accounting and a reproducible WikiText-2 perplexity
benchmark.

## Key results

GPT-2 small (124M), WikiText-2 raw test, first 100 non-overlapping windows of
1024 tokens (102,300 predicted tokens). Calibration: 64 random 512-token
windows from WikiText-2 *train*. Size counts quantized linear layers at their
packed size and embeddings, LayerNorms and biases in fp16. All numbers are
copied from [reports/results.md](reports/results.md), which is generated from
[reports/results.json](reports/results.json).

Asymmetric integer, group size 128:

| Bits | Method | WikiText-2 ppl | vs fp16 | Model size (MB) | Bits/weight (linears) | Quant time (s) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | fp16 baseline | 30.54 | - | 237.35 | 16 | - |
| 4 | RTN | 33.88 | 1.11x | 117.43 | 4.156 | 0.9 |
| 4 | RTN + clip | 33.40 | 1.09x | 117.43 | 4.156 | 15.9 |
| 4 | AWQ-style | 32.57 | 1.07x | 117.55 | 4.168 | 89.5 |
| 4 | GPTQ | 31.97 | 1.05x | 117.43 | 4.156 | 58.8 |
| 3 | RTN | 66.10 | 2.16x | 107.23 | 3.148 | 0.8 |
| 3 | RTN + clip | 53.50 | 1.75x | 107.23 | 3.148 | 11.7 |
| 3 | AWQ-style | 55.51 | 1.82x | 107.35 | 3.161 | 70.9 |
| 3 | GPTQ | 44.37 | 1.45x | 107.23 | 3.148 | 58.6 |
| 2 | RTN | 3,052.01 | 99.93x | 97.02 | 2.141 | 0.8 |
| 2 | RTN + clip | 4,283.41 | 140.24x | 97.02 | 2.141 | 11.9 |
| 2 | AWQ-style | 3,758.15 | 123.04x | 97.15 | 2.153 | 71.9 |
| 2 | GPTQ | 709.11 | 23.22x | 97.02 | 2.141 | 58.6 |

4-bit number formats, group size 32:

| Format | Method | WikiText-2 ppl | vs fp16 | Model size (MB) | Bits/weight (linears) |
|---|---|---:|---:|---:|---:|
| int4 | RTN | 32.18 | 1.05x | 122.18 | 4.625 |
| nf4 | RTN | 32.64 | 1.07x | 120.91 | 4.500 |
| fp4_e2m1 | RTN | 33.31 | 1.09x | 120.91 | 4.500 |
| mxfp4 | RTN | 35.40 | 1.16x | 118.38 | 4.250 |
| int4 | GPTQ | 31.35 | 1.03x | 122.18 | 4.625 |
| nf4 | GPTQ | 31.39 | 1.03x | 120.91 | 4.500 |

![perplexity vs size](reports/ppl_vs_size.png)

What the numbers say:

- **GPTQ is the best method at every bit width.** At 4 bits it cuts the
  perplexity gap to fp16 from 3.34 (RTN) to 1.43. At 3 bits it reaches 44.37
  against 66.10 for RTN.
- **2 bits is not usable for GPT-2 small with any of these methods.** GPTQ
  reduces perplexity from 3,052.01 to 709.11, but that is still 23x the
  baseline.
- **The AWQ-style method helps at 4 bits** (32.57 vs 33.88). At 3 bits it is
  slightly behind plain clipping (55.51 vs 53.50), and at 2 bits it is worse
  than RTN. The scale search optimises layer-output error on calibration data
  one layer at a time, and the clipping step minimises *weight* error. At
  2 bits neither proxy tracks the end-to-end loss, so both RTN + clip and
  AWQ-style end up worse than plain RTN.
- **Group size matters as much as the method.** Plain RTN int4 at group 32
  (32.18) beats AWQ-style at group 128 (32.57), at a cost of 0.47 extra bits
  per weight.
- **Among 4-bit formats at equal group size,** int4 with a zero point is best
  under RTN. NF4 matches int4 under GPTQ while using 0.125 fewer bits per
  weight (no zero point). MXFP4's power-of-two scales are the cheapest
  (4.25 bits) and the least accurate.
- **The whole model shrinks only about 2x at 4 bits,** because GPT-2's
  embedding matrix (about a third of its parameters) stays in fp16. The linear
  layers alone shrink 3.8x.

## How it works

```mermaid
flowchart LR
    T[WikiText-2 train] --> C[calibration windows]
    M[HF causal LM] --> B[transformer blocks]
    C --> B
    B -->|hooks: inputs of each linear| S[per-layer statistics<br/>GPTQ: H = 2XᵀX<br/>AWQ: mean abs x]
    S --> Q[quantizer<br/>format codebook + group scales/zeros]
    Q --> W[QuantizedWeight<br/>codes, scales, zeros]
    W -->|dequantize, write back| B
    W --> P[bit packing<br/>exact bytes]
    B --> E[perplexity on WikiText-2 test]
    E --> R[reports/results.json]
    P --> R
```

1. **Formats as codebooks** (`lowbit/formats.py`). Every format is a sorted
   list of representable values, and quantizing means snapping to the nearest
   entry with round-half-to-even. Integer, FP8, FP4, MXFP4 and NF4 all share
   one code path.
2. **Group-wise quantizer** (`lowbit/quantizer.py`). Each group of
   `group_size` input weights in a row gets an fp16 scale, and asymmetric
   integer formats also get an integer zero point. Optional clipping searches
   a shrink ratio per group.
3. **Methods.**
   - **RTN** quantizes each group independently.
   - **AWQ-style** (`lowbit/awq.py`) scales input channels by
     `mean|x|^alpha` before quantizing and grid-searches `alpha` per layer.
   - **GPTQ** (`lowbit/gptq.py`) quantizes column by column and spreads each
     column's error over the remaining columns using the Cholesky factor of
     the inverse Hessian.
4. **Block-sequential pipeline** (`lowbit/model.py`). Calibration data runs
   through blocks that are already quantized, so each block is quantized from
   realistic inputs. The forward pass stops early after the current block.
5. **Packing and size** (`lowbit/packing.py`). b-bit codes are packed into a
   bit stream (3-bit included), and MX scales are stored as one-byte E8M0
   exponents. Sizes in the tables are byte counts of this packed format.

[WALKTHROUGH.md](WALKTHROUGH.md) explains the methods, design decisions and
evaluation in depth.

## Setup and usage

Requires Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For CPU-only torch (smaller download), install it first:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

List the number formats:

```bash
python -m lowbit formats
```

Quantize GPT-2 with GPTQ at 4 bits, evaluate it, and save the packed weights:

```bash
python -m lowbit quantize --model openai-community/gpt2 --method gptq --fmt int4 --group-size 128 --eval-windows 40 --save gpt2-int4.pt
```

Other options: `--method rtn|awq|gptq|dense`, `--fmt nf4|fp4_e2m1|mxfp4|int3|...`,
`--clip`, `--symmetric`, `--act-order`. Any Hugging Face causal LM with
GPT-2 or Llama-style blocks should work (e.g. `HuggingFaceTB/SmolLM2-135M`),
but only GPT-2 was benchmarked here.

Reproduce the benchmark (the 19 configurations took about 18 minutes of compute on a 4-thread laptop CPU, plus data loading), then
rebuild the tables and chart:

```bash
python scripts/benchmark.py
```

```bash
python scripts/make_report.py
```

**Full-size evaluation:** the default evaluates the first 100 of the 280 test
windows to fit a laptop time budget. Add `--eval-windows 0` for the whole
WikiText-2 test split. GPTQ papers use 128 calibration samples of 2048
tokens; for GPT-2 (context 1024) use `--calib-samples 128 --calib-len 1024`.
Delete `reports/results.json` first, or the finished configurations are
skipped.

Run the tests (65 tests; they use a tiny random GPT-2, so no downloads):

```bash
python -m pytest -q
```

## Project structure

```
lowbit/
  formats.py     number formats as codebooks (int, uint, FP8, FP4, MXFP4, NF4)
  quantizer.py   QuantConfig, GroupQuantizer, QuantizedWeight, round-to-nearest
  gptq.py        Hessian accumulation and GPTQ
  awq.py         activation statistics and AWQ-style scale search
  packing.py     bit packing and exact storage size
  model.py       block discovery and block-sequential quantization pipeline
  evaluate.py    WikiText-2 loading, perplexity, model size
  cli.py         command-line interface
scripts/
  benchmark.py   runs all configurations, writes reports/results.json
  make_report.py writes reports/results.md and reports/ppl_vs_size.png
tests/           unit and integration tests
reports/         saved results
```

## Tech stack

Python 3.11, PyTorch, Hugging Face Transformers and Datasets, NumPy,
Matplotlib, pytest, GitHub Actions (CPU-only torch).

## Limitations

- **Simulated quantization.** The evaluated model runs on dequantized fp32
  weights. That reproduces the outputs of real low-bit inference, but there
  are no low-bit matmul kernels, so this project does not measure speed.
- **One small model on part of the test set.** Only GPT-2 small was
  benchmarked, on 100 of 280 test windows. Larger models are known to
  quantize much more gracefully, so the 3-bit and 2-bit results should not be
  extrapolated to them.
- **Simplified AWQ.** The AWQ-style method searches scales per layer and keeps
  `1/s` as a stored fp16 vector (counted in the size). The paper's version
  folds `1/s` into the previous layer and searches jointly for layers that
  share an input.
- **Weight-MSE clipping.** Clipping minimises weight error, not output error.
  At 2 bits that makes results worse than no clipping.
- **No downstream tasks.** Perplexity is the only quality metric (no
  zero-shot task accuracy).
- **Calibration and evaluation come from the same corpus** (different splits),
  which slightly favours the calibrated methods.

## Data and references

- WikiText-2 (raw), Merity et al., 2016, via the Hugging Face dataset
  `Salesforce/wikitext`, CC BY-SA 3.0. It is downloaded at runtime and not
  committed.
- GPT-2 weights: `openai-community/gpt2` (MIT license).
- Frantar et al., GPTQ (arXiv:2210.17323); Lin et al., AWQ (arXiv:2306.00978);
  Dettmers et al., QLoRA / NF4 (arXiv:2305.14314); OCP Microscaling Formats
  (MX) v1.0 specification.

## License

MIT, see [LICENSE](LICENSE).
