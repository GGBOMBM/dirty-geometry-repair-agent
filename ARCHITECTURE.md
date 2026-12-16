# 架构

这份文档是 `README.md` 的精简索引，面向想改代码的人：先看结构，再看具体规则。

## 一次修复

```
输入网格 ──► 根快照（内容寻址 + SQLite 节点） ──► 诊断 / 局部证据
   ├─ economy：本地规则（绕向修正、平面补片重剖分）──► 独立验收
   └─ 双模型（LangGraph）：Planner ⇄ 观察 / 扩展试跑 / Executor ──► MCP 工具 ──► 新快照
                                      └──────────────────────────────────────────► 独立验收
验收通过 ──► 导出 → 重读文件复验；否则继续搜索或保留最佳快照（needs_review）
```

图见 [diagrams/01-repair-flow.svg](diagrams/01-repair-flow.svg) 与 [diagrams/02-langgraph-routes.svg](diagrams/02-langgraph-routes.svg)。

## 关键模块

| 目录 | 职责 |
| --- | --- |
| `agents/` | LangGraph 工作流（`workflow.py`）、双角色模型（`planner.py`、`executor.py`）、扩展试跑与准入（`extensions.py`）、只读观察（`observations.py`）、用量（`usage.py`） |
| `geometry/` | 读入与三角化、验收指标（`Diagnostics`：退化 / 重复 / 开边 / 反向 / 非流形边 / 顶点 / 自交）、局部定位、保真度、TetGen |
| `mcp_servers/` | MCP worker：内置工具、CGAL / Geogram / OCCT 原生工具、扩展 worker、源码沙箱 |
| `storage/` | 快照、SQLite 审计、案例检索（BGE-M3）、工具目录与发布、保留策略、成本汇总 |
| `benchmarks/` | 可复现批量评测入口与 Thingi10K picks / 结果 |
| `diagrams/` | README 架构图的 Mermaid 源与预渲染 SVG |

## 不变式

- **每个候选都有快照与父节点**；验收只看保存下来的几何，不看模型的自述。
- **验收标准固定写在代码里**：目前验收版本 `surface-v3-libigl`。二档要求水密、无自交、无反向边、无开边、无非流形边，且每个顶点的邻接面片扇区连通。修改验收语义必须同时提升 `VALIDATOR` 版本，旧案例需重新验收。
- **工具执行走隔离 MCP**；Planner 只能给出名字，Executor 只能选计划内动作，结果由独立验收回传。任何试跑（带或不带 `local_scope`）都允许把尚未变好的结果作为 `intermediate` 候选快照继续探索，最终导出仍按二档与保真度验收。
- **模型上下文只带当前快照可用的工具**；源码工具以 `candidate_id` 复用，不重复携带源码。
- **模型预算**用尽时，按“最佳快照自上次续批以来是否按 `priority` 严格变好”决定是否续批 `extra_calls × extra_grants`。
- **提前结束与观测**：`stall_calls > 0` 时，某角色连续这么多轮调用没有让最佳快照变好就结束（`stall` 事件）；每个模型请求的上下文字段大小记为 `context_size`，用于找压缩目标。
- **续跑**：`--resume RUN_ID` 自动选择该运行保存的最佳快照作为起点并恢复动作轨迹；`--from-node N` 指定节点。两者都跳过原运行已尝试的 `(快照, 动作)`，不计入新运行的工具预算（模型与工具预算按新运行配置重新开始）。

## 预算与优先级

`priority(node) = (-tier, self_intersections, nonmanifold_edges, nonmanifold_vertices, open_edges, reversed_edges, degenerate+duplicate, len(trace))`，越小越好。前沿队列、最佳快照与续批判定都使用它。

## 数据

SQLite 里 `runs → nodes → plans / analyses` 是运行审计；`cases / case_profiles / case_embeddings` 是可检索案例；`tool_*` 是工具候选、留出网格、评估、发布与回滚。图见 [diagrams/07-audit-data-model.svg](diagrams/07-audit-data-model.svg)。

## 基准

批量运行与口径见 [benchmarks/README.md](benchmarks/README.md)，Thingi10K 的已确认结果与 caveat 见 [benchmarks/thingi10k/RESULTS.md](benchmarks/thingi10k/RESULTS.md)。长报告与简历在本地 `docs/`（未入库）；设计记录的精简版在 README 与本文档。
