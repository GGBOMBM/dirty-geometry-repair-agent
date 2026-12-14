# 基准评测

`benchmarks.run` 把一批网格交给修复 CLI，逐例记录一行 JSON，并在结束时汇总。它的目的不是替代单元测试，而是让“11/20”“60/60”这类结论可以被重新算出来。

## 运行

```powershell
# 一个目录里放 68250.stl、42291.stl …
.\.venv\Scripts\python.exe -m benchmarks.run `
  --picks benchmarks\thingi10k\picks.txt `
  --meshes D:\data\thingi10k\meshes `
  --config config.local.toml `
  --out benchmarks\out\thingi10k-20261215 `
  --tag fixed --budget 24 --shards 5
```

- `--picks`：每行一个网格路径，或一个文件 id（用 `--meshes` 目录解析 `.stl/.obj/.ply/.off`）。以 `#` 开头的行忽略。
- `--shards N`：父进程按索引取模启动 N 个子进程；每个分片有自己的 snapshot store 和 SQLite 库，避免写冲突。
- `--out`：结果、运行日志、store 与导出的 OBJ 都放在这里。`results-<shard>.jsonl` 追加写入，重跑会跳过已记录的索引（可按分片续跑）。
- `--timeout`：单个网格的超时，默认 900 秒。

产物：

| 文件 | 内容 |
| --- | --- |
| `<out>/<tag>-results-<shard>.jsonl` | 每例一行：status、tier、工具/模型调用数、token、耗时、退出码、错误 |
| `<out>/<tag>-summary.json` | 状态计数、accepted 列表、token 合计 |
| `<out>/<tag>-runs-<shard>/` | 每次 CLI 的简短日志 |
| `<out>/<tag>-store-<shard>/` | 各分片的审计库与快照 |
| `<out>/repaired/` | 导出的 OBJ |

## 口径

- 模型与预算由 `--config` 和 `--budget` 决定，结果里会记录这两个值；同一组 picks 的比较必须用同一份配置。
- `status` 为 `accepted` 表示当次达到目标档并导出复验通过；`needs_review` 表示保留最佳快照但未达标。
- Thingi10K 的“11/20”是**历次运行成功记录的并集**（不同配置、不同预算、中途续跑），不是一次盲测。见 [thingi10k/RESULTS.md](thingi10k/RESULTS.md)。
- 每次运行还会把 `--log-dir`、`--store` 写进报告；不要用被忽略的 `logs/` 里的临时脚本作为唯一证据来源。

## 测试

`benchmarks/run.py` 的解析函数（picks、报告提取、汇总）有单元测试 `tests/test_benchmark_runner.py`。
