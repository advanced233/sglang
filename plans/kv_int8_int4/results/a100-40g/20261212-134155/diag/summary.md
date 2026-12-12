# M3.0 decode-attention kernel diagnosis

- GPU NVIDIA A100-PCIE-40GB, driver 550.127.05, power limit 250.00 W; peak used for %: 1555 GB/s
- SGLang `c190683f7084`; ncu Version 2024.1.0.0 (build 33681293) (public-release)
- sglang env: torch 2.14.1 (CUDA 13.0), triton 3.8.0, vllm None, sglang 0.0.0.dev0
- Shape: 6 seqs x 16384 tokens, Q/KV heads 32/8, head_dim 128
- Timing: CUDA graph replay of the whole op (all kernels), triton do_bench with a cold L2; GB/s counts the KV bytes as stored (data plus scales).

## Timing

| config | KV MB | op us (median) | GB/s | % of peak | % of ref-sum | speed vs sglang-bf16 | cos vs fp32 | SM MHz | power cap | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sglang-bf16 | 403 | 315.4 | 1277 | 82% | - | 1.00x | 0.999998 | 1410 | 40% | kv_splits=[8] |
| sglang-int8 | 208 | 191.5 | 1084 | 70% | - | 1.65x | 0.999955 | 1410 | 17% | kv_splits=[8], convert=magic, block_n=128, num_warps=4, num_stages=3 |
| sglang-int4 | 107 | 141.3 | 757 | 49% | - | 2.23x | 0.989388 | 1410 | 0% | kv_splits=[8], convert=magic, block_n=256, num_warps=4, num_stages=2 |

## Nsight Compute (one call, --set full, clocks locked to base)

| config | kernel | grid | us | DRAM % | DRAM read MB | L2 hit % | SM % | occupancy % | regs | sectors/ld req | top stalls (cycles per issue) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sglang-bf16 | _fwd_grouped_kernel_stage1 | 384 | 322.3 | 81 | 404 | 25 | 25 | 22 | 72 | 8.5 | long_scoreboard 6.4, short_scoreboard 2.5, wait 2.3, selected 1.0 |
| sglang-bf16 | _fwd_kernel_stage2 | 192 | 12.3 | 4 | 1 | 19 | 7 | 11 | 27 | 2.3 | long_scoreboard 11.0, imc_miss 2.2, wait 2.1, selected 1.0 |
| sglang-int8 | _fwd_grouped_kernel_stage1_int8 | 384 | 257.5 | 53 | 209 | 32 | 41 | 11 | 255 | 12.1 | long_scoreboard 1.0, selected 1.0, wait 0.8, not_selected 0.3 |
| sglang-int8 | _fwd_kernel_stage2 | 192 | 12.3 | 4 | 1 | 19 | 7 | 11 | 27 | 2.3 | long_scoreboard 10.9, imc_miss 2.2, wait 2.1, selected 1.0 |
| sglang-int4 | _fwd_grouped_kernel_stage1_int4 | 384 | 196.0 | 37 | 109 | 42 | 43 | 11 | 255 | 13.4 | selected 1.0, wait 0.8, long_scoreboard 0.6, not_selected 0.3 |
| sglang-int4 | _fwd_kernel_stage2_int4_rht | 12 | 18.1 | 3 | 1 | 31 | 1 | 6 | 72 | 12.4 | long_scoreboard 3.8, wait 1.4, selected 1.0, barrier 0.5 |

## Main-kernel instruction mix (SASS)

| config | kernel | warp instructions | global loads by opcode | top opcodes (share of executed) |
|---|---|---:|---|---|
| sglang-bf16 | _fwd_grouped_kernel_stage1 | 26,559,744 | LDG.E 4,608, LDG.E.128 1,536, LDG.E.64 798,720, LDGDEPBAR 199,680, LDGSTS.E.BYPASS.128 798,720 | FMUL 13%, IMAD 6%, HMMA.16816.F32.BF16 6%, FADD 6%, LDSM.16.M88.4 5%, SHFL.BFLY 5%, IADD3 4%, NOP 4%, FMNMX 3%, LEA 3% |
| sglang-int8 | _fwd_grouped_kernel_stage1_int8 | 34,749,696 | LDG.E 4,608, LDG.E.128 1,536, LDGDEPBAR 132,096, LDGSTS.E 52,224, LDGSTS.E.64 445,440, LDGSTS.E.BYPASS.128 208,896 | PRMT 16%, LDS.U8 9%, HADD2 9%, IMAD.MOV.U32 8%, FMUL 6%, LOP3.LUT 6%, LDS.64 5%, HMMA.16816.F32 5%, IMAD 4%, SEL 4% |
| sglang-int4 | _fwd_grouped_kernel_stage1_int4 | 28,061,952 | LDG.E 4,608, LDG.E.128 26,112, LDG.E.64 27,648, LDGDEPBAR 55,296, LDGSTS.E 55,296, LDGSTS.E.64 221,184, LDGSTS.E.BYPASS.128 110,592 | PRMT 15%, LOP3.LUT 8%, IMAD.MOV.U32 8%, FMUL 7%, LDS.U8 6%, HADD2 6%, HMMA.16816.F32 6%, HFMA2 6%, FADD 4%, IADD3 3% |

