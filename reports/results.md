# Results

- Model: `openai-community/gpt2`
- Eval: WikiText-2 raw test, first 100 non-overlapping windows of 1024 tokens (102,300 predicted tokens; the full test split has 287,644 tokens)
- Calibration (GPTQ, AWQ-style): 64 random windows of 512 tokens from WikiText-2 train (seed 0)
- Size: quantized linear layers at packed size; embeddings, LayerNorms, biases in fp16
- Machine: Darwin arm64, CPU, 4 threads, torch 2.15.0

## Main comparison (asymmetric integer, group size 128)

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

## 4-bit number formats (group size 32)

| Format | Method | WikiText-2 ppl | vs fp16 | Model size (MB) | Bits/weight (linears) |
|---|---|---:|---:|---:|---:|
| int4 | RTN | 32.18 | 1.05x | 122.18 | 4.625 |
| nf4 | RTN | 32.64 | 1.07x | 120.91 | 4.500 |
| fp4_e2m1 | RTN | 33.31 | 1.09x | 120.91 | 4.500 |
| mxfp4 | RTN | 35.40 | 1.16x | 118.38 | 4.250 |
| int4 | GPTQ | 31.35 | 1.03x | 122.18 | 4.625 |
| nf4 | GPTQ | 31.39 | 1.03x | 120.91 | 4.500 |

Mean AWQ-style scale exponent chosen per layer: int4: 0.317, int3: 0.301, int2: 0.317
