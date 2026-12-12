# M10 pre-check: INT4 decode dequantization oracle

- GPU NVIDIA A100-PCIE-40GB; torch 2.14.1+cu130, triton 3.8.0; SGLang `c190683f7084`
- Shape: m3_kernel_diag default (6 seqs x 16384 tokens, 32/8 heads, head_dim 128), 8 KV splits; CUDA graph replay, cold L2 (do_bench flush).
- `production` calls decode_attention_fwd_int4; `base` is the trimmed copy and must show max |diff| = 0 against it.
- `*_raw` variants are numerically meaningless time floors.

## All runs

| variant | K | V | tile | us (median) | GB/s | % of peak | vs base@256x2 | cos vs fp32 | rel err | max abs diff vs production | status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| production | - | - | 256x2 | 140.3 | 762 | 49% | 1.00x | 0.989388 | 0.14680 | - | ok |
| base | fp16 | fp16 | 256x2 | 140.3 | 762 | 49% | 1.00x | 0.989388 | 0.14680 | 0 | ok |
| base | fp16 | fp16 | 128x2 | 153.6 | 696 | 45% | 0.91x | 0.989387 | 0.14681 | 0.000244 | ok |
| base | fp16 | fp16 | 128x3 | 146.4 | 730 | 47% | 0.96x | 0.989387 | 0.14681 | 0.000244 | ok |
| k_i8 | i8 | fp16 | 256x2 | 135.2 | 791 | 51% | 1.04x | 0.989367 | 0.14695 | 0.000488 | ok |
| k_i8 | i8 | fp16 | 128x2 | 150.5 | 711 | 46% | 0.93x | 0.989364 | 0.14697 | 0.000488 | ok |
| k_i8 | i8 | fp16 | 128x3 | 142.3 | 751 | 48% | 0.99x | 0.989364 | 0.14697 | 0.000488 | ok |
| k_i8_cast | i8_cast | fp16 | 256x2 | 156.7 | 683 | 44% | 0.90x | 0.989367 | 0.14695 | 0.000488 | ok |
| k_i8_cast | i8_cast | fp16 | 128x2 | 169.0 | 633 | 41% | 0.83x | 0.989364 | 0.14697 | 0.000488 | ok |
| k_i8_cast | i8_cast | fp16 | 128x3 | 158.7 | 674 | 43% | 0.88x | 0.989364 | 0.14697 | 0.000488 | ok |
| k_i8_raw | i8_raw | fp16 | 256x2 | 134.1 | 797 | 51% | 1.05x | 0.011479 | 72.16998 | 4.64 | ok |
| k_i8_raw | i8_raw | fp16 | 128x2 | 148.5 | 720 | 46% | 0.94x | 0.011478 | 72.16763 | 4.64 | ok |
| k_i8_raw | i8_raw | fp16 | 128x3 | 139.3 | 768 | 49% | 1.01x | 0.011478 | 72.16763 | 4.64 | ok |
| v_i8 | fp16 | i8 | 256x2 | 144.4 | 741 | 48% | 0.97x | 0.988754 | 0.15122 | 0.00317 | ok |
| v_i8 | fp16 | i8 | 128x2 | 154.6 | 692 | 44% | 0.91x | 0.988807 | 0.15086 | 0.00287 | ok |
| v_i8 | fp16 | i8 | 128x3 | 148.5 | 720 | 46% | 0.94x | 0.988807 | 0.15086 | 0.00287 | ok |
| kv_i8 | i8 | i8 | 256x2 | 138.2 | 774 | 50% | 1.01x | 0.988694 | 0.15165 | 0.00311 | ok |
| kv_i8 | i8 | i8 | 128x2 | 149.5 | 715 | 46% | 0.94x | 0.988777 | 0.15108 | 0.00269 | ok |
| kv_i8 | i8 | i8 | 128x3 | 140.3 | 762 | 49% | 1.00x | 0.988777 | 0.15108 | 0.00269 | ok |
| kv_i8_raw | i8_raw | i8_raw | 256x2 | 131.1 | 816 | 52% | 1.07x | -0.000530 | 2321.47949 | 272 | ok |
| kv_i8_raw | i8_raw | i8_raw | 128x2 | 126.0 | 849 | 55% | 1.11x | -0.000535 | 2321.60840 | 272 | ok |
| kv_i8_raw | i8_raw | i8_raw | 128x3 | 126.0 | 849 | 55% | 1.11x | -0.000535 | 2321.60840 | 272 | ok |

## Best tile per variant

| variant | tile | us | vs base (best tile) |
|---|---|---:|---:|
| production | 256x2 | 140.3 | 1.00x |
| base | 256x2 | 140.3 | 1.00x |
| k_i8 | 256x2 | 135.2 | 1.04x |
| k_i8_cast | 256x2 | 156.7 | 0.90x |
| k_i8_raw | 256x2 | 134.1 | 1.05x |
| v_i8 | 256x2 | 144.4 | 0.97x |
| kv_i8 | 256x2 | 138.2 | 1.01x |
| kv_i8_raw | 128x2 | 126.0 | 1.11x |

## Headroom (best tiles, share of base time removed)

- K side, proposed method (`k_i8`): 4%; PTX-free unpack (`k_i8_cast`): -12%
- K side, floor (`k_i8_raw`): 4%
- V side (`v_i8`): -3%; both (`kv_i8`): 1%
- All dequantization removed (`kv_i8_raw`): 10%

## Nsight Compute (one call, --set full, clocks locked to base)

| variant | kernel | us | DRAM % | SM % | occupancy % | regs | top stalls (cycles per issue) |
|---|---|---:|---:|---:|---:|---:|---|
| base | _oracle_stage1_int4 | 197.2 | 36 | 43 | 11 | 255 | selected 1.0, wait 0.8, long_scoreboard 0.6, not_selected 0.3 |
| base | _fwd_kernel_stage2_int4_rht | 17.8 | 3 | 1 | 6 | 72 | long_scoreboard 3.5, wait 1.4, selected 1.0, barrier 0.6 |
| k_i8 | _oracle_stage1_int4 | 183.7 | 39 | 41 | 11 | 255 | selected 1.0, wait 0.8, long_scoreboard 0.8, short_scoreboard 0.3 |
| k_i8 | _fwd_kernel_stage2_int4_rht | 17.7 | 3 | 1 | 6 | 72 | long_scoreboard 3.6, wait 1.4, selected 1.0, barrier 0.5 |
| kv_i8_raw | _oracle_stage1_int4 | 155.8 | 46 | 41 | 20 | 128 | wait 1.5, long_scoreboard 1.3, mio_throttle 1.2, selected 1.0 |
| kv_i8_raw | _fwd_kernel_stage2_int4_rht | 17.9 | 3 | 1 | 6 | 72 | long_scoreboard 3.8, wait 1.4, selected 1.0, barrier 0.6 |
| production | _fwd_grouped_kernel_stage1_int4 | 196.7 | 37 | 43 | 11 | 255 | selected 1.0, wait 0.8, long_scoreboard 0.6, not_selected 0.3 |
| production | _fwd_kernel_stage2_int4_rht | 18.0 | 3 | 1 | 6 | 72 | long_scoreboard 3.7, wait 1.4, selected 1.0, barrier 0.5 |

| variant | Stage 1 warp instructions | top opcodes (share of executed) |
|---|---:|---|
| base | 28,061,952 | PRMT 15%, LOP3.LUT 8%, IMAD.MOV.U32 8%, FMUL 7%, LDS.U8 6%, HADD2 6%, HMMA.16816.F32 6%, HFMA2 6%, FADD 4%, IADD3 3%, LDS.64 3%, FFMA 2% |
| k_i8 | 24,731,904 | PRMT 11%, FMUL 10%, LOP3.LUT 9%, LDS.U8 6%, IMAD.MOV.U32 6%, FADD 5%, IADD3 4%, HADD2 3%, HFMA2 3%, HMMA.16816.F32 3%, LDS.64 3%, FFMA 2% |
| kv_i8_raw | 19,265,280 | FMUL 12%, LDS.U8 8%, PRMT 7%, FFMA 7%, FADD 5%, LOP3.LUT 5%, IADD3 5%, SEL 3%, ISETP.GE.AND 3%, FSEL 2%, FMNMX 2%, FSETP.GE.AND 2% |
| production | 28,061,952 | PRMT 15%, LOP3.LUT 8%, IMAD.MOV.U32 8%, FMUL 7%, LDS.U8 6%, HADD2 6%, HMMA.16816.F32 6%, HFMA2 6%, FADD 4%, IADD3 3%, LDS.64 3%, FFMA 2% |
