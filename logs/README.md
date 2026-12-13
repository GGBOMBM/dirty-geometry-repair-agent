# 网格修复日志

- `runs/` 保存按运行 ID 命名的 JSON 审计日志，包括成功、未达标、失败和中断记录。
- `workers/` 保存各次运行的 MCP 工具标准错误流，便于追查工具诊断。
- `repair.sqlite3` 是默认的在线审计和修复案例库。网格快照仍放在 `.mesh-repair/objects/`。
- `archive/` 保存历史批跑的日志、报表和 SQLite 备份。历史日志中的原始路径仍指向之前的存储位置。

`--log-dir` 可指定独立的日志目录。`--store` 可指定独立的 SQLite 库和网格快照目录。可用 `python -m storage.cost_report` 查看默认库的用量汇总。
