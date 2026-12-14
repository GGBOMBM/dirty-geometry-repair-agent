# 本次对话工作整理

- 时间范围：2026-12-13 21:44 — 2026-12-14 14:31（Asia/Shanghai）
- 项目：`D:\coding\python\proj\dirty-geometry-repair-agent`
- 说明：本文是**会话级总结**；逐条问题的根因、实测数据与修复细节已归档在
  [`docs/2026-12-13-findings-archive.md`](2026-12-13-findings-archive.md)（§1–§13）。

---

## 0. 一句话现状

修复 Agent 的**基础设施**（环境、性能、CI、存储、原生后端、保真度门槛）已经稳固，
测试从 31 条涨到 99 条并全绿；**几何能力**上补了两个此前完全不存在的原语（非流形拆分、
非共面自交消解），真实脏数据集的达标率从 5/20 提到 9/20 量级。
**剩余问题集中在能力边界**，不在工程实现；下一步的关键是把原语交给 Planner **组合**
（代码已就绪，但端到端验证被网络故障打断，见 §3.1）。

---

## 1. 本会话完成了什么

### 1.1 环境与配置（起步即被阻断）

| 问题 | 处理 |
|---|---|
| 工作区 Windows 文件权限缺失（`Win32 5`），所有命令无法执行 | 用自带脚本修复（补 `WRITE_OWNER`），恢复文件在仓库外 `D:\coding\python\proj\acl-recovery-dirty-geometry\` |
| `NO_PROXY` 含 `[::1]` 导致 `httpx.InvalidURL`，9 个测试失败、所有模型路径崩溃 | `httpx.Client(trust_env=False)`。顺带查明 langchain 本就替换了 transport，环境代理从未生效 |
| `main.py` 的 `--demo` / `--build-city` / `--build-terrain` 指向已删除模块 | 收敛为只转发 `repair` |
| `config.example.toml` 不自洽（只填 `model` 会报配置错误）且含私有端点 | 重写为可照抄运行的模板 |
| 残留 `mesh_repair/`（只有 `.pyc`，靠遮蔽侥幸可用） | 删除 |
| 约 2.9 GB 数据目录未忽略 | 根锚定 `dirty_mesh/`、`models/`，另加 `.vscode/`、`.ruff_cache/`、`.pytest_cache/` |
| 明文 API key | 核实从未进 git 历史与被跟踪文件；轮换属账号侧 |

### 1.2 性能与工具链

- **工具进程复用**：MCP worker 从"每个动作起一个进程"改为"每次运行一个"，
  实测第二次起 `1.97 s → 0.01–0.06 s`。踩到 anyio 任务组亲和性（会话必须由打开它的任务退出），
  改为专用任务持有会话 + 请求队列。
- **网格热路径**：新增向量化 `edge_groups`，`inspect` 20k 面 `61.5 → 37.6 ms`；
  去掉 `localize` 里重复的点去重 `56 ms`，`localize 237 → 128 ms`。
- **静态检查**：新增 `pyproject.toml`（Ruff，行宽 120），按它修正 40 处机械问题。
- **CI**：`.github/workflows/ci.yml`（Python 3.11/3.12，lint + 忽略规则自检 + 全量测试），
  配套最小依赖 `requirements-ci.txt`。
- **CI 当场抓到的真缺陷**：`fill_small_holes` 依赖 trimesh 的可选 extra `networkx`，
  仓库从未声明（主环境只因 `torch` 顺带装上）。轻量安装会**静默失去补洞能力**。

### 1.3 存储与运维

- 新增 `python -m storage.retention`：`--keep-runs` / `--keep-days` / `--max-bytes`、
  `--scan` 批量、`--allow-unaudited` 显式开关；默认只出报告，`--apply` 才删；
  审计库无运行时拒绝执行。
- `runs` 表新增 `started_at` 并原地迁移；启动时间未知的历史行按"年龄未知"保护。
- 实测 28 个历史 store，9 个有可删项（约 3.5 MB）——真正的空间占用是
  `native-cache` 241 MB 与 `rag-deps` 110 MB，工具故意不碰。

### 1.4 真机验证

- **TetGen**：vcpkg 无 port，改用 conda-forge 的 win-64 包（自带 `tetgen.exe`），
  装到独立环境 `envs\tetgen`。第三档此前从未真正执行，现补上并有 `TETGEN` 门控的 4 条测试。
- **原生后端**：WSL 后来整个不可用（`Wsl/Service/E_UNEXPECTED`），改为**用 vcpkg 编 Windows 原生 exe**
  （CGAL 6.1 / OCCT 7.9.2 / Geogram），`discover_native` 现在全部解析到 `.exe`，不再依赖 WSL。
  构建脚本 `mcp_servers/native/build-windows.bat` 已入库（vswhere 解析 vcvars、复制后校验返回码）。

### 1.5 脏几何数据集实验（关键结论）

- **内部语料大多已干净**：随机 6000 栋里 5983 栋本就是 tier 2；脏数据集中在
  `1-newyork-b`（抽样 250/250 全脏）与 `all_buildings`。
- **省钱模式完胜规则同质样本**：300 栋里省钱臂 **300/300 达标、0 token**；
  planner 臂在同一批 53 栋上做出**完全相同**的 73 次工具调用，却烧掉 487,964 token。
- **RAG 修好后仍无增量**：20 栋实测决策 20/20 完全一致；原因是案例去重使库只剩 4 条代表案例。
- **Thingi10K（真脏）**：20 个缺陷类型各异的模型，初测 **5/20** 达标；
  失败样本 **14/14 全卡在非共面自交**——这是缺口所在。

### 1.6 能力建设

1. **表面保真度门槛**（`geometry/fidelity.py`）
   - 用 libigl 精确点到三角形距离（最近采样点距离有 `sqrt(面积/点数)` 的假偏差）。
   - 判据取**两个方向的较小值**：补洞只增表面、并集只删内部表面，单看任一方向都会误伤。
   - 阈值 `1e-4`（实测合法修复 ≤1e-12，量化到 1/20 是 5.5e-4）；改写类动作放宽到 `5e-2`。
   - 接入 `acceptable()` 与 `publish()`（导出后对重新读入的文件再验一次）。
2. **补洞上限 64 → 4096**（Python 与 C++ **两处**都有；只改一处会静默无变化）。
3. **两个新原生工具**：`cgal_duplicate_nonmanifold`、`cgal_remove_self_intersections`
   （后者迭代预算 7 → 20）。实测：`138039`、`76897` 转档2，`90439` 自交 124 → 0。
4. **把工具选择交还 Planner**：候选集去掉控制器写死的组合门，只保留每个算子自身前置条件；
   工具失败原文（`error_detail`）回传给它；提示词补一句"按失败信息选前置动作"。
   自主运行：12 个失败样本里 **2/12 转达标**，其中 `102309`（自交 927）是新突破。
5. **加预算无效的结论**：`max_calls` 12 → 24、工具预算 10 → 16 重跑剩余 10 个，
   **0/10**，模型调用平均 21.7 —— 证明瓶颈是能力而非轮次。
6. **预算耗尽优雅收尾**：原先 `Executor model call budget exhausted` 直接抛异常把整次运行判
   `failed`（10 个样本里 4 个因此失败），改为 `halt` → 保留最佳快照返回 `needs_review`。
7. **原生算子可组合**（本次最后一段工作）：
   - `MeshStep` 的算子表加入 6 个原生工具；
   - `Recipe.parse/apply` 接受 native registry，版本哈希包含原生版本；
   - `extension_worker` 增加 `--native-dir/--native-wsl/--native-timeout`；
   - `OPERATORS`（进 Planner 提示词）补上原生工具描述。

### 1.7 文档

- `docs/2026-12-13-findings-archive.md`：§1–§13，逐条记录根因、实测数据、修复与验证，
  并保留"已识别但未处理"清单与方法学教训。
- 本文：会话级总结与后续路线。

---

## 2. 当前代码状态

- 最近提交：`130417cc9`（预算耗尽优雅收尾）
  之前依次为 `0ef6d2036`、`f7e9048de`、`65ce7e74e`、`785be1dd5`、`0a23e7df6` …
- **未提交（已验证 99/99 测试通过、ruff 全绿）**：
  `agents/executor.py`、`mcp_servers/extensions.py`、`mcp_servers/extension_worker.py`、
  `tests/test_native_backends.py`
  —— 即"原生算子可组合"这一组改动。
- 期间修复的自身回归：worker 里对表面程序误传了第二个参数
  （`SurfaceProgram.apply` 只接受 mesh），已改为按配方类型分派。

---

## 3. 仍存在的问题

### 3.1 阻断性 / 高优先级

1. **原生算子组合的端到端验证无效（必须重做）**
   为验证"Planner 会不会自己组合原生算子"跑的 3 个硬样本，
   全部失败于 `PlannerError: Planner model unavailable: model connection failed`，
   且 **0 次扩展提案**、`extensions=0`。这是**网络瞬断导致的无效实验**，
   不能据此认为 Planner 不会组合。当前结论为"未验证"。

2. **模型连接失败会中止整次修复**
   同一批实验里多次出现。README 将该行为定义为约定（API 失败即停止并记录），
   但对批量场景意味着一次网络抖动就丢一栋楼。是否加"有限重试"是策略选择，尚未改。

3. **10 个 Thingi10K 硬样本仍不达标**（能力边界）
   - 非流形拆分后产生的开口边界**合不上**（`fill_holes` 要求一致绕向、无重合缝）；
   - 深重叠自交不收敛（`42327` 有 80,724 个自交，一轮只降到 60,918）；
   - 部分样本拆分后自交数反而上升（面片被拆开，重叠暴露）。

### 3.2 设计上需要明确取舍

4. **保真度门槛无法区分"深重叠的合法去自交"与"粗劣重采样"**
   实测去自交偏差 2.5e-6（浅）到 2.3e-2（深），而整体重采样 2.8e-2、量化 5.5e-4。
   目前用"按动作放宽到 5e-2"处理，是策略而非度量，存在被钻空子的空间。
5. **`preserve_genus` 保拓扑但面数会大幅下降**（`90439`: 1302 → 96），
   去自交语义上等于取缠结几何外轮廓，是否符合业务预期需要确认。

### 3.3 已知但未做（前次归档已记录）

6. mypy 类型检查（代码库几乎无标注）。
7. 日志与 SQLite 无保留策略（`logs/archive` 27 MB 且随运行增长）。
8. 构建缓存 277 MB（`native-cache` + `native-win`）无清理命令。
9. `rag-deps` 110 MB 放在 `.mesh-repair/` 下，语义别扭。
10. 模型返回**非法输出**（非 API 失败）仍会中止整次运行（归档 §7）。
11. `edges()` 剩余调用点、测试薄点（`find_seam_splits` 仅间接覆盖等）。
12. WSL 当前不可用；`native/bin` 里保留的 Linux 二进制已是陈旧回退。

---

## 4. 下一步建议

按"先证明，再扩能力"的顺序，且**避免由控制器替 Planner 指定流水线**。

### 第 1 步：验证组合能力（最高优先级）

- 端点稳定时，用 3–5 个硬样本（如 `68250`、`39370`、`112852`）重跑；
- 验收标准：日志里出现 `extension_registered`，且其 `steps` 含原生算子
  （例如 `[cgal_duplicate_nonmanifold, occ_sew_faces, cgal_remove_self_intersections]`）；
- 若 Planner **不提议**：先查 `extension_evidence`。目前它只提供平面帽/水平补片/表面程序三类证据，
  对"非流形 + 自交"没有对应证据项，Planner 缺少提议的理由。**优先补证据，而不是补流水线**。

### 第 2 步：若组合生效，扩大解空间

- `MAX_STEPS` 3 → 4（当前链长刚好卡在 3 步）；
- `MAX_PROPOSALS` 3 → 5，让它在同一快照上多试几种配方；
- 用同一批硬样本复核达标率变化。

### 第 3 步：补能力（加原语，不加流水线）

- `occt_shapefix`：`ShapeFix_Shape` + `ShapeFix_Edge/Wire/Face` + `UnifySameDomain` + `BRepCheck_Analyzer`，
  直接针对"拆分后边界合不上"——这是当前所有工具都无解的那一类；
- 把它同时加入 `NATIVE_OPERATORS`，使 Planner 能与其他原语**组合**，而不是又一个固定工具；
- 若仍不收敛，再考虑体素/绕数重建，但必须先把保真度判据的量纲问题（§3.2-4）解决。

### 第 4 步：健壮性

- 连接失败的有界重试（建议 1 次，带退避），并记录重试事件；
- 模型输出非法时降级为规则计划继续（归档 §7 的遗留项）。

### 第 5 步：收尾

- 把"原生算子可组合"这一组改动提交，并在归档文档补 §14；
- 为扩展路径补一条"含原生算子的配方"端到端测试（已有单测，缺 planner 提议链路）；
- 再处理 §3.3 的工程项（mypy、日志保留、构建缓存清理）。

---

## 附录 A 本次会话的验证基线

| 项目 | 数值 |
|---|---|
| 测试用例 | **99**（含 4 条 TetGen 门控、13 条原生后端，后者在本机实际执行） |
| 静态检查 | Ruff 全绿 |
| 原生后端 | 6 个工具（4 原有 + 2 新增），全部 Windows 原生 `.exe` |
| 第三档验收 | TetGen 1.6.0（conda-forge），`TETGEN` 门控测试通过 |
| 脏数据集 | Thingi10K 20 个模型（20 种缺陷画像），当前达标 9/20 量级 |
| 内部语料 | 300 栋实测：省钱臂 300/300、0 token |

## 附录 B 关键提交

| 提交 | 内容 |
|---|---|
| `0a23e7df6` | 保真度门槛 + 补洞上限放宽 + Windows 原生 worker |
| `65ce7e74e` | 非流形拆分与非共面自交消解两个原生工具 |
| `f7e9048de` | 去自交迭代预算 7→20；修正导出阶段保真度误判 |
| `0ef6d2036` | 工具选择交还 Planner：候选集只保留前置条件、失败原因回传 |
| `130417cc9` | 预算耗尽优雅收尾 + "加预算无效"的实验结论 |
| （未提交） | 原生算子可组合：`MeshStep`/`Recipe`/`extension_worker`/测试 |
