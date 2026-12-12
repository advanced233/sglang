# M0 serving baselines

- GPU NVIDIA A100-PCIE-40GB (driver 550.127.05, power limit 250.00 W, max SM 1410 MHz); CUDA forward compat: True
- SGLang `c190683f7084`, torch 2.14.1 (CUDA 13.0), triton 3.8.0, flashinfer 0.7.2, sglang-kernel 0.4.10
- vLLM env: 0.32.0 2.13.0+cu129 12.9

## Servers

| server | ready | load s | KV dtype | KV tokens | backend | mem fraction / util | decode graph max bs |
|---|---|---:|---|---:|---|---:|---:|
| sglang-bf16-triton | yes | 110 | auto | 121,578 | triton | 0.823 | 32 |
| sglang-int4-triton | yes | 50 | int4_per_token_head | 457,705 | triton | 0.823 | 32 |

## M4: BF16 vs fused INT4+RHT decode (Triton)

| config | input | conc | prompts | out tok/s | median ITL ms | median TPOT ms | median TTFT ms | max temp C | min SM MHz | thermal | power cap | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sglang-bf16-triton | 16384 | 6 | 12 | 167.2 | 23.87 | 30.42 | 5597 | 65 | 1080 | 0% | 81% |  |
| sglang-int4-triton | 16384 | 6 | 12 | 186.6 | 18.15 | 24.51 | 7825 | 69 | 1065 | 0% | 84% |  |
| sglang-int4-triton | 16384 | 26 | 52 | 257.2 | 35.15 | 66.21 | 35771 | 78 | 1020 | 0% | 93% |  |

## Decode probe vs pool size (input 1024, concurrency 1)

| config | pool tokens | median TPOT ms | out tok/s | max temp C | min SM MHz | thermal | power cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| sglang-bf16-triton | 121,578 | 13.26 | 75.0 | 72 | 1035 | 0% | 88% |
| sglang-int4-triton | 457,705 | 13.38 | 74.3 | 75 | 1245 | 0% | 88% |

