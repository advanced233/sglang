# M10 Q-int8 error: llama31-8b

- Model `$KVQ_WORK/models/Llama-3.1-8B-Instruct`; NVIDIA A100-PCIE-40GB; torch 2.14.1+cu130, transformers 5.19.0
- Corpus: 203 files, 1084952 tokens; last 128 positions scored per window
- Every layer reads quantize-dequantize Q/K/V (whole window, chunk_q-like); KL is KL(bf16 || scheme) of the next-token distribution.

## Prefix 4096 (8 windows)

| scheme | KL mean | KL max | top-1 agree | dNLL |
|---|---:|---:|---:|---:|
| q8 | 0.000415 | 0.0163 | 99.22% | -0.0015 |
| int8kv | 0.000389 | 0.00801 | 99.22% | -0.0005 |
| int8kv_q8 | 0.000583 | 0.052 | 99.32% | -0.0007 |
| int4kv | 0.00849 | 0.345 | 97.17% | +0.0095 |
| int4kv_q8 | 0.0102 | 0.512 | 97.27% | +0.0098 |
| int4kv_q8_norot | 0.00929 | 1.26 | 96.58% | +0.0093 |

- `int8kv_q8` / `int8kv` KL = 1.50x; `int4kv_q8` / `int4kv` KL = 1.21x

## Prefix 16384 (4 windows)

| scheme | KL mean | KL max | top-1 agree | dNLL |
|---|---:|---:|---:|---:|
| q8 | 0.000691 | 0.0111 | 99.41% | +0.0026 |
| int8kv | 0.000641 | 0.013 | 98.83% | -0.0009 |
| int8kv_q8 | 0.000891 | 0.0166 | 99.22% | -0.0015 |
| int4kv | 0.014 | 0.659 | 94.53% | +0.0323 |
| int4kv_q8 | 0.0165 | 0.723 | 94.73% | +0.0239 |
| int4kv_q8_norot | 0.0135 | 0.314 | 95.70% | +0.0388 |

- `int8kv_q8` / `int8kv` KL = 1.39x; `int4kv_q8` / `int4kv` KL = 1.18x
