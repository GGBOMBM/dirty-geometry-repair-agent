# 2026-12-14 难例复跑记录：9 个未达二档的 Thingi10K 模型

- 时间：2026-12-14 晚，约 16.5 分钟，5 个分片并行
- 目的：在移除 Planner 观察请求阻碍、补充相交证据、加入动态预算续批与源码工具之后，检验这些修复对**更广复杂案例**的泛化能力
- 相关提交：`d882b0002`（观察请求）、`146d333e0` / `8d5b064a6`（相交证据）、`166b532f0`（预算续批）、`89589e635`（文档）

## 0. 一句话结论

**0/9 新增二档，累计仍 11/20。** 但 8/9 的最佳缺陷有下降（3 例采用了自己写的工具），动态续批按预期触发 9 次；8 例模型调用接近或达到 24+4 上限，5 例停在 `Planner model call budget exhausted`。这批未解案例比 `39370` 更难：存在超大自交数、非流形数量很大，或需要焊接/闭合前置条件。

## 1. 实验设置

### 1.1 输入（此前 20 个难例中未达二档的 9 个）

`39150`、`42291`、`42327`、`52310`、`68250`、`85797`、`94737`、`112852`、`138056`

### 1.2 配置 `config.fixed24.toml`

| 段 | 设置 |
|---|---|
| `[repair_agent]` | `gpt-6.2-sol`，`max_calls = 24`，`extra_calls = 4`，`extra_grants = 2`，`timeout_seconds = 90` |
| `[execution_agent]` | `provider = repair_agent`，`gpt-5.6-sol`，`max_calls = 24`，`extra_calls = 4`，`extra_grants = 2`，`timeout_seconds = 45` |
| `[rag]` | `enabled = true`，BGE-M3，`device = cuda` |
| `[source_tools]` | `image = "mesh-repair-source:full-evolution"`（WSL Docker 启动器已在 `PATH`） |

工具预算 `--budget 24`，目标二档。每分片独立 store 与日志目录：`fixed-store-<n>`、`fixed-runs-<n>`、`fixed-results-<n>.jsonl`。

### 1.3 运行命令

```powershell
$env:PYTHONPATH = (Get-Location).Path
$bin = (Resolve-Path '.mesh-repair\source-runtime\bin').Path
$env:PATH = "$bin;$env:PATH"
.\.venv\Scripts\python.exe logs\archive\thingi10k-20261214\drive.py --tag fixed `
  --picks picks-fixed.txt --config config.fixed24.toml --budget 24 --shards 5
```

## 2. 结果总览

### 2.1 缺陷变化（起始 → 最佳节点；O=开边 N=非流形 S=自交 R=反向 D=退化 U=重复）

| 模型 | 起始 O/N/S/R/D/U | 最佳 O/N/S/R/D/U | 档 | 最佳节点（动作） |
|---|---|---|---|---|
| 39150 | 0/27/299/0/0/1 | 1/30/**9**/0/0/0 | 0 | 11（`cleanup`） |
| 42291 | 4/11/6/0/1/0 | 1/11/**0**/0/0/0 | 0 | 3（`cleanup`） |
| 42327 | 12/0/80724/0/4/2 | 0/0/**60636**/0/0/0 | 0 | 21（`cgal_remove_self_intersections`） |
| 52310 | 1334/0/4814/296/0/4 | 1346/0/4761/290/0/0 | 0 | 11（`cleanup`） |
| 68250 | 0/12/139/0/0/0 | 0/12/139/0/0/0 | 0 | 1（无） |
| 85797 | 64/2/132/12/46/2 | 64/2/132/12/0/0 | 0 | 2（`cleanup`） |
| 94737 | 11/57/22/9/0/18 | 4/**8**/22/0/0/0 | 0 | 14（`orient`） |
| 112852 | 49/4/56/22/17/0 | 20/4/**31**/0/0/0 | 0 | 8（`fill_small_holes`） |
| 138056 | 0/4464/684/0/66/5984 | 0/**48**/**0**/0/0/0 | **1** | 22（`ext_b657…`，配方 `cleanup → align_t_junction_seams`） |

### 2.2 用量与续批

| 模型 | Planner 调用 | Executor 调用 | 工具调用 | 扩展提议 | 采用工具 | 续批 p/e | token | 秒 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| 39150 | 28 | 24 | 12 | 2 | 0 | 1/0 | 366,510 | 548.7 |
| 42291 | 28 | 14 | 7 | 3 | 0 | 1/0 | 283,402 | 391.0 |
| 42327 | 28 | 26 | 13 | 3 | 1 | 1/1 | 402,979 | 508.1 |
| 52310 | 23 | 28 | 14 | 3 | 0 | 0/1 | 314,840 | 470.4 |
| 68250 | 24 | 14 | 7 | 3 | 0 | 0/0 | 257,420 | 475.3 |
| 85797 | 28 | 28 | 14 | 3 | 0 | 1/1 | 343,751 | 478.6 |
| 94737 | 28 | 17 | 8 | 3 | 1 | 1/0 | 310,972 | 414.1 |
| 112852 | 28 | 24 | 12 | 3 | 0 | 1/0 | 350,804 | 477.4 |
| 138056 | 22 | 14 | 7 | 2 | 1 | 0/0 | 250,917 | 330.3 |

合计：**2,881,595 token**、**426 次模型请求**（Planner + Executor + assess）、9 次 `budget_grant` 事件。源码沙箱 9/9 可用；7 例带“源网格属性未保留”的警告（不影响几何）。

## 3. 逐例观察

**39150**（起始 S299/N27）：Planner 用 `cleanup` 把自交降到 9、重复面清零，但非流形边由 27 升到 30、开边 0→1；28 次 Planner 调用、2 个扩展提议均被拒，1 次续批，0 采用，预算耗尽。

**42291**（S6/N11/O4/D1）：`cleanup` 后自交 **6→0**、退化面清零、开边 4→1；剩 11 条非流形边。28 次调用，3 个提议均被拒，1 次续批。距离二档只差“非流形边 11 条 + 开边 1 条”。

**42327**（S80724/O12/D4/U2）：采用了自己写的源码工具 `ext_07555c6e3f599f64251a`（“Remove the two verified edge-isolated triangles that bound R1 and R2”），并多次调用 `cgal_remove_self_intersections`，最佳 S 从 **80724 → 60636**；开边/退化/重复清零。Planner 与 Executor 各续批一次，预算耗尽。

**52310**（S4814/N0/O1334/R296）：`cleanup` 把自交 4814→4761、反向 296→290、重复清零；开边 1334→1346 略增。Executor 续批 1 次；Planner 最后一条计划转向“近顶点焊接/局部拓扑修复的前置条件验证”，未采用工具，第 23 次调用后给出空计划结束。

**68250**（S139/N12）：**没有任何改进**——最佳仍为初始节点；3 个扩展提议均被拒，无续批（没有“变好”的进步可触发），24 次调用后预算耗尽。

**85797**（S132/N2/O64/R12/D46/U2）：`cleanup` 清掉 46 个退化面和 2 个重复面（其余缺陷不变），按优先级算改善并触发续批；28 次调用、3 个提议被拒；最后停在“缝合重合边界”的诊断计划。

**94737**（S22/N57/O11/U18）：采用源码工具 `ext_6fadd5da41770f9ad511`（“Probe for and remove unambiguous one-open-edge triangles attached to two degree-three edges…”），再 `orient`，最佳为 **N57→8、O11→4、U18→0**；1 次续批，预算耗尽。

**112852**（S56/O49/R22/D17）：`fill_small_holes` + `orient`/`cleanup` 后 **S56→31、O49→20、R22→0、D17→0**；28 次调用，3 个提议被拒，1 次续批，预算耗尽。

**138056**（S684/N4464/D66/U5984）：采用配方 `ext_b657149520eb1a42dfcf = cleanup → align_t_junction_seams`，**N4464→48、S684→0、退化/重复清零**，首次达到 **tier 1**；之后 Planner 判断需要焊接/缝合前置条件、给出空计划结束。7 次工具调用、22 次 Planner 调用。

## 4. 机制实测

- **动态续批**：9 次 `budget_grant`（Planner 6 次、Executor 3 次）。达到 `24+4=28` 的 6 例全部用满；`68250`/`138056` 没有获得 Planner 续批（前者无进步，后者最后没有触发），`52310` 只有 Executor 续批。判定规则（最佳快照自上次续批以来按优先级严格变好）按设计工作；`85797` 的续批说明该规则不只识别自交下降，退化/重复面的清除同样算改善。
- **观察请求**：出现 3 次 `model returned an invalid inspection request: kind 'intersection' is not available here; available kinds: boundary, nonmanifold, …`，均 `retrying=True` 并在下一轮继续；错误信息给出了可用类型，没有卡住。
- **源码工具**：3 例采用 Planner 自己生成/组合的工具（2 个 Python 源码工具 + 1 个两步配方）；9 例共 22 次扩展被拒。

## 5. 解释与下一步

- 这批案例的能力缺口更偏向：
  - **非流形边多且叠加**（`138056` N4464→48 已接近；`68250` N12+S139 无进展）；
  - **超大自交数**（`42327`、`52310` 仍数万/数千）；
  - **焊接/闭合的前置条件**（`52310`、`85797`、`138056`）。
- 8/9 的最佳结果已经比起点好（自交/开边/反向/退化/重复至少一项下降），但**离二档只差一步的只有 3 个**：`138056`（只剩 48 条非流形边）、`42291`（只剩 11 条非流形边 + 1 条开边）、`94737`（剩 N8/O4/S22）。
- 预算：6 例以 `Planner model call budget exhausted` 结束；动态续批只批到 1 次（第二组需要“再次进步”才触发）。建议下一步：
  1. 对 `138056`、`42291`、`94737` 单独用更长预算（如 `max_calls = 48`、`extra_calls = 8`）复跑，确认是能力还是预算；
  2. 针对“非流形边 + 开边/接缝”组合补一个可组合的局部原语（或在 Planner 侧开放更多 `occ_shape_fix`/焊接组合的正确性前置条件）；
  3. 保留 `68250`、`52310` 作为下一轮能力缺口样本。

## 6. 产物与复现

本次实验产物都在 `logs/archive/thingi10k-20261214/`（`logs/` 已忽略）：

- `picks-fixed.txt`（9 个输入路径）
- `config.fixed24.toml`（含动态续批与 `[source_tools]` 的配置）
- `fixed-results-0..4.jsonl`（每例一行摘要，含 status/tier/tokens/耗时）
- `fixed-runs-0..4/<run_id>.json`（完整运行日志：nodes、plans、agent_events、model_usage）
- `fixed-summary.json`（9 例的汇总结构，含最佳节点、采用工具、续批次数）
- `fixed-store-0..4/`（各分片的 SQLite 审计与快照）

单独复现某一例（例如 138056）：

```powershell
$env:PYTHONPATH = (Get-Location).Path
$bin = (Resolve-Path '.mesh-repair\source-runtime\bin').Path
$env:PATH = "$bin;$env:PATH"
.\.venv\Scripts\python.exe -m mesh_repair `
  logs\archive\thingi10k-20261214\meshes\138056.stl `
  --out logs\archive\thingi10k-20261214\out\138056-rerun.obj `
  --target 2 `
  --config logs\archive\thingi10k-20261214\config.fixed24.toml `
  --budget 24 --store logs\archive\thingi10k-20261214\fixed-store-0 `
  --log-dir logs\archive\thingi10k-20261214\fixed-runs-0
```

## 7. 口径说明

- “最佳”按代码里的 `PlanningAgent.priority` 顺序取：档位优先，其次自交、非流形、开边、反向、退化+重复、轨迹长度；与运行日志的 `best_node` 一致。
- “采用工具”指节点动作名为 `ext_*` 且状态为 `candidate`/`accepted`（试跑通过并注册，随后由 Executor 使用）。
- 起始缺陷取自 `screened.json`；每个节点几何取自运行日志 `nodes[].report.geometry`。
- 运行耗时来自 `fixed-results-*.jsonl` 的 `elapsed_s`（含子进程启动）；token 来自 `summary.model_usage.total_tokens`。
