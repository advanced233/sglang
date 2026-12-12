# M10 Q-int8 error: qwen3-8b

- Model `~/codex-work/myproject/CommitKV/models/Qwen3-8B`; NVIDIA A100-PCIE-40GB; torch 2.14.1+cu130, transformers 5.19.0
- Corpus: 203 files, 1183723 tokens; last 128 positions scored per window
- Every layer reads quantize-dequantize Q/K/V (whole window, chunk_q-like); KL is KL(bf16 || scheme) of the next-token distribution.

## Prefix 4096 (8 windows)

| scheme | KL mean | KL max | top-1 agree | dNLL |
|---|---:|---:|---:|---:|
| q8 | 0.000525 | 0.0166 | 99.71% | -0.0005 |
| int8kv | 0.00114 | 0.106 | 99.32% | +0.0001 |
| int8kv_q8 | 0.00149 | 0.26 | 99.61% | +0.0049 |
| int4kv | 0.0158 | 0.49 | 97.36% | -0.0093 |
| int4kv_q8 | 0.0153 | 0.559 | 96.78% | -0.0018 |
| int4kv_q8_norot | 0.0184 | 0.831 | 96.39% | +0.0060 |

- `int8kv_q8` / `int8kv` KL = 1.31x; `int4kv_q8` / `int4kv` KL = 0.96x

## Prefix 16384 (4 windows)

| scheme | KL mean | KL max | top-1 agree | dNLL |
|---|---:|---:|---:|---:|
| q8 | 0.000801 | 0.0242 | 98.83% | -0.0009 |
| int8kv | 0.00511 | 1.38 | 98.44% | +0.0015 |
| int8kv_q8 | 0.00229 | 0.09 | 98.63% | -0.0004 |
| int4kv | 0.0544 | 9.32 | 94.34% | +0.0081 |
| int4kv_q8 | 0.0541 | 8.84 | 92.58% | +0.0027 |
| int4kv_q8_norot | 0.0564 | 9.2 | 92.38% | +0.0140 |

- `int8kv_q8` / `int8kv` KL = 0.45x; `int4kv_q8` / `int4kv` KL = 0.99x
