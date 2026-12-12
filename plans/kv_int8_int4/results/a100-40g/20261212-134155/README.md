# M10 预检运行记录

- 测试代码提交 `c190683`。
- 服务测速使用仓库外 PID 封装，避免向进程组发信号；基准源码未修改。
- Qwen3 cookbook 的 8B 长提示优化建议针对 H200；本实验按计划使用 A100-40G 单卡、Triton attention 和 BF16 权重。

```text
start=2026-12-12T13:42:01+08:00 commit=c190683f70841fa96176963f6d0c305fdef5b4c3
gpu_tests_exit=0
diag_exit=0
oracle_exit=0
qwen_exit=0
llama_exit=0
serve_exit=0
breakdown_exit=0
experiments_end=2026-12-12T14:09:28+08:00

```

