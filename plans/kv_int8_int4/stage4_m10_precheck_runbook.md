# 阶段 4 预检：INT4 decode 的剩余瓶颈与 INT8 Tensor Core 方案（M10）

对应 [`plan.md`](plan.md) M10。在写 INT8 Tensor Core（IMMA）版 decode kernel 之前，用四组实验回答四个问题：

1. INT4 decode kernel 是不是受 SM 指令限制（锁频 + ncu，第 2 节）；
2. 逐元素反量化（K 侧 / V 侧）占 kernel 时间多少，IMMA 方案的收益上限和实际收益（oracle 消融，第 3 节）；
3. 把 Q 量化成 int8 会额外增加多少精度损失（真实文本，第 4 节）；
4. 同一轮服务压测里，"容量 3.76×、吞吐 1.54×" 的差距中 prefill 和 decode 各占多少（第 5 节）。

共享服务器规则、脱敏和推送沿用 [`env_setup.md`](env_setup.md) 第 0 节和步骤 10，**分支用 `kv-int8-int4-gemini`**。**不要修改代码**：报错就记录完整 Traceback，继续下一项。本轮不改生产代码，第 1 节单测失败也继续执行后面各节，在回报里注明。

第 5 节要起 Qwen3-8B 服务。按仓库规则（`.claude/rules/cookbook-first.md`）先读 `docs/cookbook/autoregressive/Qwen/Qwen3.mdx`；本实验沿用 plan.md 第 6 节的固定协议（单卡 A100-40G、`--attention-backend triton`、BF16 权重），回报里写一句与 cookbook 推荐配置的差异即可。

## 0. 准备

```bash
source "$KVQ_WORK/env.sh" && kvq_env sglang
cd "$KVQ_WORK/src/sglang"
git fetch origin kv-int8-int4-gemini
git checkout -B kv-int8-int4-gemini origin/kv-int8-int4-gemini
git log --oneline -1
export HF_HUB_OFFLINE=1
GPU=0   # 先用 nvidia-smi 选一张空闲卡（env_setup.md 第 0 节）
TS=$(date +%Y%m%d-%H%M%S)
OUT="$KVQ_WORK/outputs/m10/$TS"
mkdir -p "$OUT" "$KVQ_WORK/logs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

## 1. 回归单测（约 1 分钟）

```bash
CUDA_VISIBLE_DEVICES=$GPU python -m pytest -q \
  test/registered/kernels/ops/attention/test_decode_attention_int4.py \
  2>&1 | tee "$KVQ_WORK/logs/m10_gpu_tests_$TS.log"
```

## 2. 锁频 + ncu：kernel 受访存还是受指令限制（约 10 分钟）

```bash
python benchmark/kv_lowbit/m3_kernel_diag.py run --gpu $GPU \
  --configs sglang-bf16,sglang-int8,sglang-int4 \
  --out "$OUT/diag" 2>&1 | tee "$KVQ_WORK/logs/m10_diag_$TS.log"
```

不加 `--skip-ncu`：Timing 表是正常时钟（最高 1410 MHz）下的耗时，ncu 表是 ncu 把时钟锁在 base（765 MHz）下的耗时。

关注：每个 config 的"ncu 耗时 / Timing 耗时"。接近 1 说明受访存限制（BF16 的预期）；接近 1410 / 765 ≈ 1.84 说明受 SM 指令限制。另外记下 INT4 主 kernel 的 DRAM %、occupancy、寄存器数和 SASS 指令占比前十。

## 3. oracle 消融：反量化占多少（约 10 分钟）

```bash
CUDA_VISIBLE_DEVICES=$GPU python benchmark/kv_lowbit/m10_decode_oracle.py run \
  --out "$OUT/oracle" 2>&1 | tee "$KVQ_WORK/logs/m10_oracle_$TS.log"
```

脚本对同一形状（6 × 16k，32 / 8 head，head_dim 128）计时 7 个 Stage 1 变体 × 3 种 tile，再对 `production,base,k_i8,kv_i8_raw` 各做一次 ncu。变体含义见脚本开头的说明。

关注：
- **`base` 对 `production` 的 max abs diff 必须是 0**。不是 0 说明 kernel 副本和生产代码不一致，oracle 的结论不可信，回报里第一句写明；
- `summary.md` 的 Headroom 一节：`k_i8`（实际方案）、`k_i8_raw`（K 侧下限）、`kv_i8_raw`（反量化全部去掉）各自省下的时间比例；
- 状态为 failed 的变体，把 error 原文贴进回报（多半是 Triton 编译报错）。

## 4. Q 量化成 int8 的精度代价（约 15 分钟）

```bash
CUDA_VISIBLE_DEVICES=$GPU python benchmark/kv_lowbit/m10_q_int8_error.py \
  --model "$QWEN3_8B" --label qwen3-8b --out "$OUT/qerr" \
  2>&1 | tee "$KVQ_WORK/logs/m10_qerr_qwen3_$TS.log"

# Llama 没有 QK-norm，Q 的 outlier 更多；权重不可用就跳过并记录
CUDA_VISIBLE_DEVICES=$GPU python benchmark/kv_lowbit/m10_q_int8_error.py \
  --model "$LLAMA31_8B" --label llama31-8b --out "$OUT/qerr" \
  2>&1 | tee "$KVQ_WORK/logs/m10_qerr_llama_$TS.log"
```

关注：每个前缀长度下 `int4kv_q8` / `int4kv` 和 `int8kv_q8` / `int8kv` 的 KL 比值（表格下方已算好），以及 `int4kv_q8_norot` 对比 `int4kv_q8`（RHT 对 Q 量化有没有帮助）。如果脚本报 "attention wrapper ran 0 times"，说明这个 transformers 版本的 sdpa 钩子没生效，记录版本号后跳过。

## 5. 同一轮 BF16 / INT4 服务压测与拆解（约 25 分钟）

```bash
python benchmark/kv_lowbit/m0_bench.py --model "$QWEN3_8B" --gpu $GPU --groups m4 \
  --configs sglang-bf16-triton,sglang-int4-triton --input-lens 16384 --output-len 1024 \
  --concurrency 6,max --no-profile --out "$OUT/serve" \
  2>&1 | tee "$KVQ_WORK/logs/m10_serve_$TS.log"

python benchmark/kv_lowbit/m10_serve_breakdown.py --serve-dir "$OUT/serve" \
  2>&1 | tee "$KVQ_WORK/logs/m10_breakdown_$TS.log"
```

关注 `serve/breakdown.md`：
- 每个运行的端到端吞吐、纯 decode 吞吐（ITL 与服务日志两种算法，应基本一致）和 prefill 占比估计；
- 比值表中 INT4 最大并发对 BF16 最大并发的三个比值：端到端、纯 decode、KV 容量。

## 6. 推送与回报

```bash
DEST="plans/kv_int8_int4/results/a100-40g/$TS"
mkdir -p "$DEST/logs"
cp -r "$OUT/." "$DEST/"
find "$DEST" \( -name '*.ncu-rep' -o -name '*.nsys-rep' \) -delete
cp "$KVQ_WORK"/logs/m10_*_"$TS".log "$DEST/logs/"
find "$DEST" -type f -size +5M   # 有输出的话，按步骤 10 截断成首尾各 2000 行
```

然后按 env_setup.md 步骤 10.2 脱敏、检查，按 10.3 提交并推送，只是分支换成 `kv-int8-int4-gemini`：

```bash
git add "$DEST"
git diff --cached --name-only | grep -v "^$DEST/" && echo "STOP: 暂存区里有结果目录以外的文件"
git commit -m "results: A100-40G M10 pre-check $TS"
git pull --rebase origin kv-int8-int4-gemini
git push origin HEAD:kv-int8-int4-gemini
```

回报（直接贴表格，不要转述）：
1. 单测通过数；
2. `diag/summary.md` 的 Timing 表和 ncu 表，以及 bf16 / int8 / int4 各自的"ncu 耗时 / Timing 耗时"；
3. `oracle/summary.md` 全文，第一句说明 `base` 对 `production` 的 diff 是否为 0；
4. `qerr/qerr_*.md`；
5. `serve/breakdown.md`；
6. 失败项和对应的 Traceback；
7. 与 cookbook 推荐配置的差异（一句话）。
