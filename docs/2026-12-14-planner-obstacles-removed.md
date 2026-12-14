# 2026-12-14 修改记录：Planner 阻碍排查、移除与自行完成 39370 修复

- 项目：`D:\coding\python\proj\dirty-geometry-repair-agent`
- 起点提交：`d7bd4abc9`（读取 `docs/recent-improvements-2026-12-14.md` 与仓库现状后开始）
- 结束提交：`04aedc2df`
- 本记录覆盖的提交：

| 提交 | 主题 |
|---|---|
| `583f39fee` | 补齐源码镜像 `make` 依赖，并记录近期改动与实验（接续上一段工作的待提交项） |
| `8d5b064a6` | 为相交区域补充相交线段与接触类型证据 |
| `146d333e0` | 相交区域补充顶点级证据（顶点关联与最近顶点对） |
| `d882b0002` | 移除阻碍 Planner 自我迭代的观察请求机制 |
| `04aedc2df` | 归档阻碍排查结果与两轮续修 |

主线是最后一项任务：**排查 Planner 为什么不能自行完成修复，移除阻碍，让它自己完成任务**。

---

## 0. 结论摘要

- 起点：历史难例 `39370` 在 `needs_review` 停在 **12 对自交**；源码工具环境与原生工具都可用，Planner 也一直在写工具、提方案。
- 排查发现阻碍不在几何能力，而在**交互与预算信息**：观察请求校验过严且拒绝无语义（每轮浪费 2 次模型调用）、预算不可见、观察覆盖被截断（12 个区域最多只能看到 8 个）。
- 修掉这些阻碍（提交 `d882b0002`）后，**Planner 用同样的 8 次调用预算**就自己完成了 12 → 6（自写工具 `ext_2429bc53a4fb9d53fbbe`）；在放宽预算的续跑中，**2 次模型调用**就把自交 6 → 0，最终 `accepted`、二档、水密，保真度 `agreement_max ≈ 3.9e-8`。
- 未触碰任何验收门槛：自交、非流形、保真度规则全部保持原样。

---

## 1. 第一阶段：相交证据（为第二阶段做铺垫）

### 1.1 背景

上一段工作结束时，`39370` 的续修卡在 12 对自交（原 143）。Planner 在运行日志里写明：现有观察“无法判断是哪一侧折叠、是否有受保护边参与相交”，并要求“定位实际相交线段相对于两侧、补片边界和保护边的位置”。只读观察 `inspect_regions` 对交叉区域只有 `face_ids / bounds_normalized / exact_coincidence / face_components / cross_component`。

### 1.2 提交 `8d5b064a6`：线段与接触类型

- `geometry/localize.py` 新增 `intersection_segment(points, first, second)`：用两平面交线 + 三条边半平面裁剪求相交线段，并返回每个面三个顶点到另一面的有符号距离。
- 交叉区域新增字段：
  - `intersection_kind`：`crossing`（线段相交）/ `point`（仅在一点接触，线段长度 ≤ `1e-6` 归一化单位）/ `coplanar`（共面重叠）；
  - `segment_normalized`、`segment_length_normalized`；
  - `a_vertices_to_b_plane`、`b_vertices_to_a_plane`；
  - `shared_vertex_count`（随后并入 `shared_vertex_ids`）。
- `agents/planner.py` 提示词说明这些字段的含义：点接触不是靠切开曲面消除的，应结合偏移与共享顶点判断焊接或局部吸附。
- 新增 `tests/test_intersection_evidence.py` 5 条：线段端点与长度、共面无线段、crossing 区域、point 接触区域、coplanar 区域。

实测（`39370` 节点 18 快照）：12 对中 **7 对是点接触**（线段长度 ≤ 7e-9，多对是两个顶点相距约 1e-8、索引不同），**5 对是真实短线段相交**（7.7e-4 – 1.1e-2）。

过程中修掉两个自己的错误（均记入归档 §15.4）：
- 第一版线段公式漏了 `|na × nb|` 系数；随机 4000 对三角形与独立边-面求解比对发现 **475 个不一致**，修正后 0 个。
- 两侧偏移在返回值里写反，测试断言暴露后修正。

### 1.3 提交 `146d333e0`：顶点级证据

运行 1 的 Planner 反馈说“取整后的偏移不足以确定”，要求“基于全精度坐标与顶点关联”判断。据此补充：

- `a_vertex_ids` / `b_vertex_ids`、`shared_vertex_ids`；
- `nearest_vertex_pair`：最近顶点对的 id、归一化距离、两侧全精度坐标；
- 提示词补充用法。

### 1.4 证据阶段的三轮运行（都未降到二档）

| 运行 | 证据 | 源码环境 | 模型调用 | 结果 |
|---|---|---|---|---|
| `08aaec99…` | 线段 + 接触类型 | 不可用 | 6 | `needs_review`，仍 12；1 次工具调用；47,297 token |
| `b0921dd3…` | 再加顶点级证据 | 不可用 | 2 | `needs_review`；Planner 指出 R1/R2/R4 是共享顶点 505/507/506 的点接触、R3 的两顶点相距 1.00e-8；10,337 token |
| `3f290b38…` | 顶点级证据 | 可用 | 8 | `needs_review`；4 个源码工具全部被拒（3 个因自身检查抛 `ValueError`），另有 2 次无效观察请求；74,820 token |

三轮都停在 12；但 Planner 的判断在收敛（“缺相交几何证据”→“要求全精度坐标与顶点关联”→“需要特征约束的局部点接触修复”）。随后按用户要求转入**阻碍排查**。

---

## 2. 第二阶段：阻碍排查

### 2.1 方法

- 逐个读 `logs/runs/<run_id>.json` 的 `summary`、`nodes`、`agent_events`，按时间顺序还原每轮：模型调用去向、观察请求、扩展提议与拒绝原因、最终状态。
- 对照 `agents/planner.py`（请求校验、`PlanReply`/`InspectionReply`）与 `agents/workflow.py`（上下文构造、预算计数、观察上限、`MAX_PROPOSALS`）。
- 对照仓库常量与实验配置（`agents/extensions.py`、`.mesh-repair/source-runtime/*.toml`）。

### 2.2 找到的阻碍（附证据）

| # | 阻碍 | 证据 |
|---|---|---|
| 1 | **观察请求校验过严**：`InspectionReply` 要求整条回复**恰好**是 `{"inspect": ...}`（多一个 reason 也非法）；`kind` 与 `region_ids` 同时出现（哪怕 `region_ids` 为空）即判非法 | 运行 `08aaec99…` 6 次调用中 **2 次**、`3f290b38…` 8 次中 **2 次**是 `model returned an invalid inspection request` |
| 2 | **拒绝不给原因**：错误一律同一句话，写入 `previous_request_error` 的也只有这句话，Planner 无法据此修改请求 | 同一错误在连续两轮重复出现 |
| 3 | **预算不透明**：上下文只给 `remaining_tool_calls`；没有剩余模型调用、剩余观察次数；剩余提议次数只在未耗尽时才出现 | `plan_with_feedback` 的 context 构造；`3f290b38…` 最终显示 `Planner model call budget exhausted` |
| 4 | **观察覆盖被截断**：`local_analysis.regions` 只列前 6 个；单次观察最多返回 4 个、每个快照最多 2 次观察 → 12 个区域最多看到 8 个，Planner 只能猜 R7/R8；**R9–R12（其中 4 对是真实短线段相交）从未被看到** | 运行日志的 `planner_observation`；`compact` 里的 `regions[:6]`；`InspectRegions.region_ids max_length=4` |
| 5 | **修完 1–4 后的下一道墙：预算**。8 次模型调用与 4 个提议用尽，Planner 自己说 "No source environment or extension budget is available on this snapshot." | 运行 `d5d7b037…` 的最终 `reason` |

注意第 5 条不是"模型不会"，而是**资源到顶**：在耗尽前它已经自己写出并采用了把 12 降到 6 的工具。

---

## 3. 第二阶段：修改内容（提交 `d882b0002`）

### 3.1 `agents/planner.py`

- 新增常量 `MAX_INSPECTED_REGIONS = 8`，`InspectRegions.region_ids` 的 `max_length` 由 4 改为 8。
- 删除不再使用的 `InspectionReply`。
- `_plan` 的观察请求校验重写：
  - 只校验 `plan["inspect"]` 子对象，允许同一条回复里带 `reason`/`diagnosis`/`actions`；
  - 不再把 `kind` + `region_ids` 并用视为非法（空 `region_ids` 自然也不冲突）；
  - 拒绝理由具体化并进入下一轮 `previous_request_error`：
    - 形状不对：给出期望结构（`{"inspect":{"kind":"..."}}` 或 `{"inspect":{"region_ids":[...]}}`，最多 8 个，成员来自 `local_analysis.regions`）；
    - `kind` 不在可用类型：列出可用类型；
    - `inspection_available` 缺失时区分：观察预算已用尽 / 模型调用预算没有余地留到下一轮 / 该快照没有可观察对象；
    - 超过 8 个 id。
- 提示词：
  - “up to four IDs” → “up to eight IDs from `local_analysis.regions`”；
  - 说明上下文里的 `observations_left`、`remaining_model_calls`，以及 `observations_left` 为 0 时不要再请求观察；
  - 说明 `previous_request_error` 指出了上一次回复的问题，应据此修正。

### 3.2 `agents/observations.py`

- `inspect_regions` 返回上限从 `selected[:4]` 改为 `selected[:MAX_INSPECTED_REGIONS]`（8）；从 `agents.planner` 引入常量，文档串同步。

### 3.3 `agents/workflow.py`

- `local_analysis.regions` 从只列前 6 个改为列出全部区域（`localize` 自身上限 24）。
- 上下文新增（始终提供）：
  - `remaining_model_calls`；
  - `observations_left`（`max(0, 2 - len(observations))`）；
  - `extension_proposals_left`（原先只在未耗尽时提供，挪出 `if self.extension_proposals < MAX_PROPOSALS` 块）。

### 3.4 `tests/test_inspection_requests.py`（新增 11 条）

**InspectionRequestTests**
1. `test_an_inspection_may_accompany_reason_and_diagnosis` — 带 reason/diagnosis 的观察请求被接受。
2. `test_kind_and_region_ids_may_be_combined` — kind 与 ids 并用。
3. `test_kind_with_an_empty_id_list_is_not_a_conflict` — 空 ids 不算冲突。
4. `test_an_unknown_kind_lists_the_available_ones` — 未知 kind 的错误列出可用类型。
5. `test_a_used_up_observation_budget_is_named` — 观察预算用尽的提示。
6. `test_the_last_model_call_cannot_request_an_observation` — 最后一次模型调用时说明原因。
7. `test_too_many_region_ids_say_the_limit` — 超过 8 个 id 的错误含数字上限。
8. `test_a_malformed_inspection_is_rejected_with_the_expected_shape` — 非法形态给出期望结构。

**ObservationToolTests**
9. `test_an_observation_returns_every_requested_region_up_to_the_cap` — 10 个区域时返回 8 个。
10. `test_region_ids_select_the_requested_subset` — 按 id 取子集。

**PlannerContextTests**
11. `test_the_planner_sees_every_region_and_its_remaining_budgets` — 24 个区域全部进入 `local_analysis`，上下文含三项剩余预算。

（运行完全量 134 项测试通过，Ruff 全绿。）

---

## 4. 验证：让 Planner 自己跑

### 4.1 第 4 轮：只修机制，预算不变（Planner 8 次、提议上限 4）

运行 `d5d7b0372a464fd8b9a62608d12c6f4f`（从节点 18，源码环境可用）：

- 观察：第一次 `kind=intersection` 拿到 **8 个区域**；第二次请求到 R7–R12 共 6 个 → **12 个区域全部看到**；整轮没有无效观察请求。
- 扩展：Planner 自己写出并注册 `ext_2429bc53a4fb9d53fbbe`（Python，5,790 字符，目的：在命中对角线上做窄范围、保持顶点位置的翻转），试跑通过，自交 **12 → 6**（节点 28）。
- 之后又写了 2 个源码工具（均未改善，被拒）、1 个格式不正确的源码提议，然后是 8 次调用与 4 个提议全部用尽 → `needs_review`。
- 用量：8 次模型调用、4 个提议、89,976 token、313.8 秒。

Planner 最后的诊断原文提到：
"Independent validation confirmed the previous repair reduced the count from 12 to 6 without introducing other defects... No source environment or extension budget is available on this snapshot."

### 4.2 第 5 轮：放宽预算，从节点 28 继续（Planner 24 次、Executor 24 次、提议上限 8）

运行 `77274644f77d4c3e945bc5bbcc268c43`：

- **2 次模型调用**：观察 6 个区域 → 写出 `ext_a9b5387f1cc7cdc2f210`（Python，3,657 字符，"Probe a bounded local separation of two near-coincident edge endpoints without changing connectivity"）→ 试跑通过 → 注册并采用。
- 自交 **6 → 0**；结果 **`accepted`、二档**：水密、开边/反向边/非流形边均为 0、自交 0。
- 保真度：`agreement_max = 3.87e-8`、`symmetric_max = 4.00e-8`（阈值 1e-4）。
- 用量：17,794 token、68.3 秒；导出文件重读复验通过。
- 输出：`logs/full-evolution-20261214/39370-continuation-budget/repaired-candidate.obj`（132,557 字节）。

### 4.3 各轮对比

| 运行 | 预算 | 观察 | 模型调用 | 结果 |
|---|---|---|---|---|
| `08aaec99…` | 8 / 4 | 有无效请求 | 6 | 12，needs_review |
| `b0921dd3…` | 8 / 4 | — | 2 | 12，needs_review |
| `3f290b38…` | 8 / 4 | 有无效请求 | 8 | 12，needs_review；4 提议被拒 |
| `d5d7b037…` | 8 / 4 | 全 12 看到 | 8 | **12→6**，needs_review（预算耗尽） |
| `77274644…` | 24 / 8 | 6 区域 | 2 | **6→0，accepted，二档** |

---

## 5. 环境记录（本轮踩到的坑）

- **源码沙箱需要 Docker 启动器在 PATH**：`.mesh-repair/source-runtime/bin/docker.exe`（转发到 WSL 内的 dockerd）不在 PATH 时，运行摘要记 `source_tools: unavailable` / `Local Docker CLI is unavailable`。
- **PowerShell 拼路径**：`"$(Resolve-Path ...).Path"` 会得到 `...\bin.Path` 这种错误路径；应先 `$bin = (Resolve-Path ...).Path` 再拼接。
- **PowerShell 写配置默认带 BOM**：`Set-Content -Encoding UTF8` 写的 BOM 会让 `tomllib` 报 `Invalid statement (at line 1, column 1)`；生成配置需 `[System.Text.UTF8Encoding]::new($false)`。
- WSL 启动器打印的 localhost 代理与 cgroup swap 警告是噪声，不影响容器执行。
- 续跑脚本与较高预算配置放在被忽略的 `.mesh-repair/source-runtime/`：
  - `continue-full-evolution.py`（8 次调用 + 提议 4，用于第 4 轮）；
  - `continue-from-28.py`（提议 8，附从“12→6”续跑的事实性说明）；
  - `continuation-budget-config.toml`（Planner/Executor 各 24 次）。

---

## 6. 未做 / 仍待决定

- **仓库默认值未改**：`config.example.toml` 中 Planner 默认 `max_calls = 12`，`agents/extensions.py` 中 `MAX_PROPOSALS = 3`。成功那轮用的是实验配置（24 次调用 / 提议 8）。是否把默认值提高，或仅在难例实验里放宽，需要产品层面的决定。
- **只验证了 39370**：其他历史难例（68250、112852 等）尚未在“修好观察机制 + 提高预算”的条件下复跑，泛化性未知。
- **一次源码提议格式错误**：Planner 偶尔产出缺字段的 `source_tool`，该事件只记录了原因文本（"Source extension needs a language, bounded code and a short purpose"），没有记录原始提议内容；若要进一步诊断建议把被拒提议的摘要写入事件。
- 预算/成本：最后一轮 17,794 token，第 4 轮 89,976 token；是否长期接受该量级的续修开销需要定策略。

---

## 7. 文件与提交

本轮（第二阶段）改动的仓库文件：

| 文件 | 变更 |
|---|---|
| `agents/planner.py` | 观察请求校验放宽与具体化、字段上限、提示词、删除 `InspectionReply` |
| `agents/observations.py` | 单次观察返回最多 8 个区域 |
| `agents/workflow.py` | `local_analysis` 全量区域、三项剩余预算 |
| `tests/test_inspection_requests.py` | 新增 11 条测试 |
| `docs/2026-12-13-findings-archive.md` | §15.7/§15.8 阻碍与续修结果；测试计数 134 |
| `docs/resume-project-mesh-repair-agent.md` | 测试计数 134 |

提交：

- `d882b0002` 移除阻碍 Planner 自我迭代的观察请求机制（代码 + 测试）
- `04aedc2df` 记录阻碍排查结果与 Planner 自行完成修复的两轮续修（文档）

同一会话更早的提交（证据阶段）：`583f39fee`、`8d5b064a6`、`146d333e0`。

---

## 8. 复现命令

```powershell
# 1) 运行测试
.\.venv\Scripts\python.exe -m unittest discover -s tests
uvx ruff check main.py mesh_repair.py agents geometry mcp_servers storage tests

# 2) 让源码沙箱可用（WSL Docker 启动器）
$bin = (Resolve-Path '.mesh-repair\source-runtime\bin').Path
$env:PATH = "$bin;$env:PATH"
$env:PYTHONPATH = (Get-Location).Path

# 3) 从节点 18 续跑（同预算 8，验证修复后的自迭代）
.\.venv\Scripts\python.exe .mesh-repair\source-runtime\continue-full-evolution.py `
  --from-node 18 --store 'logs\full-evolution-20261214\39370\store' `
  --out 'logs\full-evolution-20261214\39370-continuation-unblocked\candidate.obj' `
  --config '.mesh-repair\source-runtime\continuation-retry-config.toml'

# 4) 从节点 28 续跑（Planner/Executor 各 24 次、提议 8）
.\.venv\Scripts\python.exe .mesh-repair\source-runtime\continue-from-28.py `
  --from-node 28 --store 'logs\full-evolution-20261214\39370\store' `
  --out 'logs\full-evolution-20261214\39370-continuation-budget\repaired-candidate.obj' `
  --config '.mesh-repair\source-runtime\continuation-budget-config.toml'
```

运行日志：`logs/runs/<run_id>.json`；审计：`logs/full-evolution-20261214/39370/store/repair.sqlite3`。
