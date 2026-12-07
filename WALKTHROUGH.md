# Walkthrough

This document explains the project from first principles: what problem it
solves, how the code is organised, why it is built this way, and how to read
the results. The measured numbers live in [reports/results.md](reports/results.md).

## 1. The problem

A language model's weights are stored as 16-bit floats. GPT-2 small has
124M parameters, so about 237 MB in fp16; a 7B model needs about 13 GB, more
than most laptops' free memory. During token-by-token generation the
bottleneck is not arithmetic but reading every weight from memory once per
token, so a model that is 4x smaller is also close to 4x faster to decode on
memory-bound hardware.

Weight-only post-training quantization (PTQ) stores each weight in 2-4 bits
plus a little metadata, with no retraining. The question is how to choose the
low-bit values so that the model's *outputs* change as little as possible.
That is what this project measures:

- **Round-to-nearest (RTN)**: the naive baseline. Each group of weights gets
  a scale, and each weight is rounded to the nearest representable value.
- **RTN + clip**: same, but each group's range is shrunk if that lowers the
  group's squared error (a single outlier no longer wastes the whole range).
- **AWQ-style**: activation-aware scaling. Weight columns that multiply large
  activations are scaled up before rounding so they get finer resolution.
- **GPTQ**: uses second-order information from calibration activations to
  quantize one column at a time and push each column's rounding error onto
  the columns that are not yet quantized.

## 2. Architecture and data flow

```
WikiText-2 train ──► calibration windows (64 x 512 tokens)
                               │
HF model (fp32) ──► find transformer blocks ──► for each block k:
                               │      run calibration through blocks 0..k
                               │      (earlier blocks already quantized),
                               │      hooks record inputs of every linear
                               ▼
                    per-linear statistic
                    GPTQ: Hessian H = 2/n Σ x xᵀ
                    AWQ : mean |x| per channel + row sample
                               ▼
            quantizer (format grid + group scales/zeros) ──► QuantizedWeight
                               │                          (codes, scales, zeros)
                   dequantize & write back                     │
                               ▼                          pack_bits ──► exact bytes
WikiText-2 test ──► perplexity over 1024-token windows ──► reports/results.json
```

## 3. File-by-file tour

| File | What it does |
|---|---|
| `lowbit/formats.py` | Every number format is a sorted *codebook* of representable values: int2-int8, uint (for zero points), FP8 E4M3/E5M2, FP4 E2M1, MXFP4 (FP4 with power-of-two scales), NF4. `encode` snaps a value to the nearest entry with round-half-to-even. Treating formats as codebooks lets one quantizer, one GPTQ and one packer serve all of them. |
| `lowbit/quantizer.py` | `QuantConfig` (format, group size, symmetric, clipping), `GroupQuantizer` (`find_params` picks scale/zero for a group, `quantize` snaps values), `QuantizedWeight` (codes + fp16 scales + integer zeros, `dequantize()`), and `quantize_rtn`, the baseline. |
| `lowbit/gptq.py` | `HessianAccumulator` (running `2/n Σ xxᵀ`) and `gptq_quantize`: Cholesky of the damped inverse Hessian, column-by-column quantization with error feedback, lazy block updates, optional act-order with static groups. |
| `lowbit/awq.py` | `ActivationStats` and `awq_quantize`: grid-search the exponent `alpha` in `s = mean|x|^alpha`, scored by layer-output error on sampled calibration rows; `alpha = 0` is RTN, so it cannot do worse than RTN on calibration data. |
| `lowbit/packing.py` | Packs b-bit codes into a little-endian bit stream (works for 3 bits too), stores MX scales as one-byte E8M0 exponents, and computes exact storage bytes. |
| `lowbit/model.py` | Finds blocks in GPT-2 / Llama-style models, handles GPT-2's `Conv1D` (weights stored transposed), runs the block-sequential calibration with hooks and an early stop after the current block. |
| `lowbit/evaluate.py` | WikiText-2 loading, calibration sampling, non-overlapping-window perplexity, model size accounting (tied embeddings counted once). |
| `lowbit/cli.py` | `python -m lowbit formats` and `python -m lowbit quantize ...`. |
| `scripts/benchmark.py` | Runs all configurations from a fresh model each time, resumable, writes `reports/results.json`. |
| `scripts/make_report.py` | Writes `reports/results.md` and `reports/ppl_vs_size.png` from the JSON. |
| `tests/` | Unit tests for formats, rounding, packing, GPTQ and AWQ on synthetic data, and integration tests on a tiny random GPT-2 (no downloads). |

## 4. Key ideas, explained

### Group-wise scales and zero points

One scale for a whole 768x3072 matrix would let one outlier ruin the
resolution of every other weight. Instead each run of `g` consecutive input
weights in a row (a *group*, g = 128 here) gets its own fp16 scale. For
asymmetric integer quantization each group also gets a zero point:
`w ≈ (q - z) * s` with `q` in `[0, 2^b - 1]`. Metadata cost per weight is
`(16 + b) / g` bits, so int4 at g = 128 costs 4.156 bits per weight and at
g = 32 costs 4.625.

### Why GPTQ works

For a layer `y = W x`, what matters is the output error `‖(W − Ŵ) X‖²`, not
the weight error. Its Hessian with respect to one row of `W` is `H = 2XᵀX`,
the same for every row. Optimal Brain Surgeon says: after fixing weight `j`
to its quantized value, the remaining weights should move by
`−(w_j − q_j) / [H⁻¹]_jj · [H⁻¹]_{j,:}` to compensate. GPTQ's insight is
that processing columns in a fixed order lets every row share the same
sequence of inverse Hessians, which is just the rows of the Cholesky factor of
`H⁻¹`. That makes it `O(d_in³)` per layer instead of per row, cheap enough
for 175B models. Correlated inputs (the normal case in transformers) are where
compensation helps most: a rounding error on one feature can be cancelled by
nudging a correlated feature.

### Why AWQ works

If `|x_j|` is large, any error on column `j` of `W` is amplified in the
output. Scaling that column by `s_j > 1` before quantization means the
absolute rounding error on the *original* weight is divided by `s_j` (the
grid step is shared within the group, so other columns in the group get
slightly coarser). `alpha` trades these off; it is searched per layer.

### Number formats at 4 bits

`int4` is uniform. `nf4` places its 16 values at quantiles of a normal
distribution, which matches the bell-shaped weight distribution. `fp4_e2m1`
has more resolution near zero and less near the edges. `mxfp4` is FP4 with a
power-of-two scale shared by 32 values (the OCP Microscaling standard used by
recent accelerators); the power-of-two restriction makes hardware simple but
wastes up to half of the range.

## 5. How the evaluation works

- **Perplexity**: exp of the average next-token negative log-likelihood on
  WikiText-2 test, in non-overlapping 1024-token windows. Lower is better.
  The same windows are used for every configuration.
- **Calibration** comes from the *train* split, so test text is never seen
  during quantization.
- **Model size** counts quantized linears at their exact packed size (codes,
  fp16 scales, packed zeros, and the AWQ-style per-channel vector), and
  everything else (embeddings, LayerNorms, biases) at fp16. GPT-2's embedding
  matrix is 38.6M of its 124M parameters and is not quantized here, so the
  total model shrinks much less than the linear layers do. The
  "bits/weight" column shows the linear layers alone.
- Each configuration starts from a freshly loaded model.

## 6. Design decisions and trade-offs

- **Codebook formats instead of bit tricks.** Simpler and uniform, at the
  cost of speed (`searchsorted` instead of `round`). Speed of quantization is
  not the point here; inference kernels are out of scope.
- **Dequantize-and-evaluate (fake quantization).** The model runs with
  dequantized fp32 weights, which gives exactly the same outputs as a real
  low-bit kernel would (up to float rounding), without writing kernels.
  The packed format is still produced and its byte count is exact, and a test
  checks that pack -> unpack -> dequantize reproduces the same logits.
- **Block-sequential calibration** (as in the GPTQ code) rather than quantizing
  all layers from fp16 activations: later layers see the errors of earlier
  ones and can compensate.
- **AWQ simplification.** The real method folds `1/s` into the preceding
  LayerNorm or linear layer and searches scales jointly for layers that share
  an input. Here `1/s` is stored per layer (an fp16 vector, counted in the
  size), and each layer is searched alone. That is simpler and equally exact,
  but not free at inference.
- **GPT-2 small on CPU.** It fits the laptop time budget. GPT-2 is known to
  have large activation outliers, which makes it a hard (and therefore
  informative) case for low-bit quantization.

## 7. Likely interview questions

1. **Why is weight-only quantization useful for LLM inference?**
   Decoding is memory-bandwidth bound: each token reads every weight once.
   Fewer bytes per weight means proportionally faster decoding and a model
   that fits on smaller devices; compute stays in fp16 after dequantization.

2. **What does group size control?** The trade-off between metadata overhead
   (`(16+b)/g` bits per weight) and accuracy: smaller groups adapt the scale
   to local ranges, so outliers affect fewer weights.

3. **Symmetric vs asymmetric quantization?** Symmetric uses `q·s` around
   zero, no zero point; asymmetric uses `(q − z)·s` and covers skewed ranges
   with all `2^b` levels. At 2-3 bits, losing one level to symmetry hurts.

4. **What does GPTQ minimise and how?** The layer output error
   `‖WX − ŴX‖²`. It quantizes columns one at a time and updates the rest with
   the OBS formula using the Cholesky factor of the inverse Hessian `(2XᵀX)⁻¹`.

5. **Why does GPTQ need dampening?** `XᵀX` can be singular (dead or
   collinear features); adding 1% of the mean diagonal keeps the Cholesky
   decomposition stable.

6. **What is act-order?** Quantizing columns with the largest Hessian
   diagonal (largest input energy) first, so their error is compensated by more
   remaining columns. With groups it needs "static groups" to keep the group
   layout contiguous.

7. **How is AWQ different from GPTQ?** AWQ does not update weights; it
   rescales salient input channels before rounding and searches one exponent
   per layer. It is cheaper, needs only activation magnitudes, and is less
   prone to overfitting the calibration set.

8. **Why not quantize the embeddings and LM head?** They are a lookup table
   and the final projection to the vocabulary; errors there directly change
   token probabilities. Most PTQ methods leave them in fp16. For GPT-2 small
   that is about a third of the parameters, which limits total compression.

9. **Why perplexity on WikiText-2?** It is the standard PTQ benchmark (GPTQ,
   AWQ, QuIP papers), cheap to compute, and sensitive to small degradations.
   It does not measure downstream task quality, so it is a proxy.

10. **Why does 2-bit RTN collapse?** Four levels per group cannot represent a
    bell-shaped distribution; nearly every weight gets a large error and the
    errors compound through 12 blocks.

11. **What is NF4 and when is it better than int4?** A 4-bit codebook at
    normal quantiles, so each code is used about equally often for normally
    distributed weights. It suits weights that look Gaussian within a group.

12. **What is MXFP4?** The OCP Microscaling format: blocks of 32 FP4 (E2M1)
    values sharing an 8-bit power-of-two exponent. Hardware friendly; less
    accurate than a free fp16 scale.

13. **How do you know the packed size is real?** `pack_bits` writes a bit
    stream of exactly `ceil(n·b/8)` bytes; tests check that size and that
    unpack reproduces the codes and the model's logits.

14. **What would you do next?** Real low-bit matmul kernels (e.g. via
    Triton) to measure speed, joint scale search and folding for AWQ, larger
    models, and downstream tasks in addition to perplexity.

15. **How would you avoid overfitting calibration data?** Use a different
    split or corpus for calibration than for evaluation (done here: train vs
    test), enough samples, and dampening; check on a second dataset.

## 8. Further reading

- GPTQ: Frantar et al., 2023 — https://arxiv.org/abs/2210.17323
- Optimal Brain Compression / OBS background: Frantar & Alistarh, 2022 — https://arxiv.org/abs/2208.11580
- AWQ: Lin et al., 2024 — https://arxiv.org/abs/2306.00978
- QLoRA (NF4): Dettmers et al., 2023 — https://arxiv.org/abs/2305.14314
- OCP Microscaling (MX) Formats specification v1.0 — https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
- FP8 formats for deep learning: Micikevicius et al., 2022 — https://arxiv.org/abs/2209.05433
- A survey of quantization methods: Gholami et al., 2021 — https://arxiv.org/abs/2103.13630
