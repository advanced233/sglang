# M10 serving breakdown: decode vs prefill

- decode-only (ITL) = concurrency / median ITL; decode-only (log) = median server `gen throughput` over clean steady-state Decode log lines.
- prefill share is an upper-bound estimate: 1 - (prompts / concurrency) x output_len x ITL / duration.

| config | in/out | conc | e2e out tok/s | decode-only tok/s (ITL) | decode-only tok/s (log, n) | median ITL ms | median TPOT ms | median TTFT ms | prefill share (est.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sglang-bf16-triton | 16384/1024 | 6 | 167.2 | 251 | 251 (50) | 23.87 | 30.42 | 5597 | 34% |
| sglang-bf16-triton | 1024/1024 | 1 | 75.0 | 75 | 75 (194) | 13.25 | 13.26 | 93 | 1% |
| sglang-int4-triton | 16384/1024 | 6 | 186.6 | 331 | 331 (50) | 18.15 | 24.51 | 7825 | 44% |
| sglang-int4-triton | 16384/1024 | 26 | 257.2 | 740 | 739 (50) | 35.15 | 66.21 | 35771 | 65% |
| sglang-int4-triton | 1024/1024 | 1 | 74.3 | 75 | 75 (193) | 13.38 | 13.38 | 96 | 1% |

## Ratios against sglang-bf16-triton

| pair | e2e out tok/s | decode-only (ITL) | decode-only (log) | KV capacity |
|---|---:|---:|---:|---:|
| sglang-int4-triton @ 1 vs sglang-bf16-triton @ 1 | 0.99x | 0.99x | 0.99x | 3.76x |
| sglang-int4-triton @ 6 vs sglang-bf16-triton @ 6 | 1.12x | 1.31x | 1.32x | 3.76x |
