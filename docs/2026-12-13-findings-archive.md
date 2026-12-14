# 脏几何修复 Agent —— 问题、隐患与处理归档

| 项 | 内容 |
|---|---|
| 归档日期 | 2026-12-13 |
| 范围 | `dirty-geometry-repair-agent` 全仓库 + 本机运行环境 |
| 方法 | 逐模块通读、实测基准、原型验证、全量回归；每条都给出定位、根因、影响、处理与验证 |
| 结果 | 5 次提交（`030582d92` … `221ccdcd8`），测试 31 → 58，静态检查从无到全绿 |

本文档记录本次会话中发现的问题。**已处理**的条目包含根因与验证方式，**未处理**的条目在第 7 节说明理由，避免后人误以为遗漏。

---

## 0. 总览

| # | 类别 | 问题 | 影响 | 状态 |
|---|---|---|---|---|
| 1.1 | 环境 | 工作区 Windows 文件权限缺失 | 所有命令无法执行 | 已修复（仓库外） |
| 1.2 | 环境/代码 | 畸形 `NO_PROXY` 击穿全部模型路径 | 9 个测试失败；配模型的分支必崩 | 已修复 |
| 1.3 | 环境 | 进程环境块存在重复键 | 无法用 `$env:` 临时覆盖 | 已规避，未改代码 |
| 2.1 | 代码 | `main.py` 的 demo/city 分支指向已删模块 | `--demo` 等直接崩溃 | 已修复 |
| 2.2 | 配置 | `config.example.toml` 不自洽且含私有端点 | 照抄即报配置错误 | 已修复 |
| 2.3 | 配置 | 明文 API key | 泄露风险 | 已核实未入库，需账号侧轮换 |
| 2.4 | 仓库 | 残留无源码的 `mesh_repair/` 目录 | `python -m mesh_repair` 靠遮蔽侥幸可用 | 已修复 |
| 2.5 | 仓库 | 约 2.9 GB 数据目录未忽略 | `git add -A` 会提交 2.9 GB | 已修复 |
| 3.1 | 性能 | 每次工具调用重建 Python 解释器 | 每个动作固定 ~1.97 s | 已修复（~30×） |
| 3.2 | 性能 | `edges()` 逐面 Python 循环 | 80k 面 189 ms，超线性 | 已修复（热路径向量化） |
| 3.3 | 性能 | `localize()` 重复计算点去重 | 单次浪费 56 ms（占 24%） | 已修复 |
| 3.4 | 正确性陷阱 | MCP 的 anyio 任务组有任务亲和性 | 直接复用会话必崩 | 已修复（专用任务） |
| 4.1 | Agent | Planner 上下文无体积预算 | 长跑提示词无限膨胀 | 已修复 |
| 4.2 | Agent | 扩展预算耗尽伪装成配方失败 | 污染 Planner 反馈 | 已修复 |
| 4.3 | Agent | `manifold_merge` 无条件入列 | 注定失败的尝试占用预算 | 已修复 |
| 5.1 | 运维 | 内容寻址快照只增不减 | 批量跑后存储无上限增长 | 已修复（新增工具） |
| 6.1 | 工具链 | 无 `pyproject.toml` / 无静态检查 | 全靠人工发现错误 | 已修复 |
| 7.1 | 验证 | 第三档（TetGen）从未真正执行 | 三档验收中有一档未验证 | 已修复（见第 9 节） |
| 5.2 | 运维 | 快照只能按运行窗口清理，无法按天 | 无法表达"保留 30 天" | 已修复（见第 10 节） |
| 5.3 | 运维 | 历史 `--store` 目录需逐个手动清；无审计库目录无法清 | 40 MB 历史快照无法批量回收 | 已修复（见第 10 节） |
| 6.2 | 工具链 | 无 CI，改动只靠手工验证 | 无回归防线 | 已修复（见第 10 节） |
| 7.2 | 依赖 | `fill_small_holes` 依赖 `networkx` 却未声明 | 轻量安装会静默失去补洞能力 | 已修复（CI 发现，见第 10 节） |
| 3.6 | 正确性 | worker 会话跨事件循环复用是否泄漏进程 | 曾怀疑泄漏 | 确认为非问题（见第 10 节） |
| 11.2 | 正确性 | 档位只判拓扑，重采样/体素化也能"达标" | 新增强工具后会产出刷分修复 | 已修复（表面保真度门槛） |
| 11.3 | 缺陷 | 补洞的 64 条边上限限制在 Python 与 C++ 两处 | 真实模型的大洞被静默跳过 | 已修复（改为 4096 兜底） |
| 11.4 | 环境 | 四个原生工具全部依赖 WSL | WSL 不可用时静默降级 | 已修复（Windows 原生 exe） |
| 12.1 | 能力 | 没有工具能消解非共面自交或拆分非流形边 | 14/14 硬样本卡死 | 已补（两个 CGAL action，见 12.1） |
| 12.9 | 缺陷 | 导出复验用全局保真度上限，放宽只在搜索阶段生效 | 合法修复在导出阶段被判失败 | 已修复（见 12.9） |
| 13.1 | 设计 | 控制器替 Planner 写死了工具组合门 | Planner 无法自主组合前置动作 | 已修复（见 13.1） |
| 13.4 | 缺陷 | 模型调用预算耗尽会抛异常终止整次运行 | 能力不足被误报为程序失败 | 已修复（优雅收尾，见 13.4） |

---

## 1. 运行环境

### 1.1 工作区 Windows 文件权限缺失，命令完全无法执行

**现象.** 任何 `pwsh` 调用都在启动阶段失败，命令根本没跑：

```
sandbox-local: windows-acl workspace grant failed: Win32Error:
SetNamedSecurityInfoW failed (Win32 5): grantWrite(D:\...\dirty-geometry-repair-agent)
```

**定位.** `Win32 5` 是拒绝访问。检查显示工作区目录上当前登录用户有 `WRITE_DAC` 但**没有 `WRITE_OWNER`**，DSH 在准备沙箱工作区授权时需要这两个权限。

**影响.** 不能跑测试、不能跑 CLI、不能提交——整个会话的第一步就被卡住。

**处理.** 用 DSH 自带的 `diagnose-windows-sandbox-acl` 脚本一次性诊断并修复：只对缺失权限的对象补当前用户完全控制，备份原始权限后写入并复验。

**验证.** 复验记录 `before:{writeDac:true,writeOwner:false} after:{writeDac:true,writeOwner:true}`，随后命令正常执行。

**注意.** 恢复脚本与备份在仓库**外部**：`D:\coding\python\proj\acl-recovery-dirty-geometry\`（含 `*.json` 与可执行的 `*.json.ps1`）。该目录不属于本工程，未提交。

### 1.2 畸形 `NO_PROXY` 击穿所有模型调用路径

**现象.** 31 个测试中 9 个失败，全部是同一处：

```
httpx.InvalidURL: Invalid port: ':1]'
  File "agents/planner.py", line 175, in __init__
    http_client=httpx.Client(follow_redirects=False, timeout=config.timeout_seconds),
```

**定位.** 进程环境里 `NO_PROXY` 的值是 `localhost,127.0.0.1,::1,[::1]`。httpx 把每个 no-proxy 条目当成 URL 模式解析，`[::1]` 这种带方括号的字面量在构造 `URLPattern` 时被解析成端口 `:1]`，于是**在创建客户端时**就抛异常——还没有发出任何请求。

**影响.** 不只是测试：任何配置了 `[repair_agent]` 的 CLI 运行都会在 `ChatPlanner(config)` 构造处崩溃，`mesh_repair.py` 直接退出码 1。这是"配了模型就完全不能用"级别的故障。

**根因的两层.** 环境值畸形是外因；内因是代码让一个**显式配置了 endpoint** 的客户端去继承整个进程的代理环境。而且实测构造时 langchain-openai 自己会打印：

> langchain-openai injected a custom httpx transport to apply `http_socket_options`, which disables httpx's proxy auto-detection

也就是说环境代理**本来就作用不到真实请求**，继承环境只剩风险、没有任何收益。

**处理.**

```python
# agents/planner.py
http_client=httpx.Client(follow_redirects=False, timeout=config.timeout_seconds,
                         trust_env=False),
```

**验证.** 在**故意保留**畸形 `NO_PROXY` 的环境下跑完整测试套件：`Ran 31 tests ... OK`（修复前 9 个失败）。同时确认 `ChatPlanner` 在全畸形环境下可正常构造。

### 1.3 进程环境块存在重复键（排障知识，未改代码）

**现象.** 用 `$env:NO_PROXY = '...'` 临时改值后，PowerShell 读到的是新值，但 Python 子进程读到的仍是旧值。`Get-ChildItem Env:` 直接报"已添加了具有相同键的项"，`Start-Process` 报"字典中的关键字 NO_PROXY 所添加的关键字 no_proxy"。

**根因.** 该进程的环境块里同时存在 `NO_PROXY` 和 `no_proxy` 两条（Windows 环境块允许大小写不同的重复项），PowerShell 的 `$env:` 提供程序大小写不敏感，只更新了其中一条；Python 的 `os.environ` 取到了另一条。

**规避.** 需要干净环境时用 `ProcessStartInfo.Environment` 重建环境块（大小写不敏感字典会合并重复键），而不是改 `$env:`。

**为什么没修.** 这是执行环境（上层注入）的问题，不在本仓库控制范围内；记录在此以免下次重复排查。

---

## 2. 代码与配置缺陷

### 2.1 `main.py` 的 demo / city 分支指向已删除的模块

**现象.**

```
python main.py --demo
  File "main.py", line 35, in main
    from demo import build_demo
ModuleNotFoundError: No module named 'demo'
```

`--build-city` / `--build-terrain` 依赖的 `city/` 同样不存在（`demo.py`、`city/` 均不在仓库中）。

**影响.** 三个入口全部不可用，且报错发生在运行时而非启动时——用户以为功能存在。README 也没记录这几个模式，属于遗留死代码。

**处理.** `main.py` 收敛为单一职责：只把 `repair` 转发给 `mesh_repair.py`，其余参数打印用法后退出。

**验证.**

| 命令 | 结果 |
|---|---|
| `python main.py` | 打印用法，退出码 1，无 traceback |
| `python main.py repair --help` | 正常显示修复器参数 |
| 回归测试 | 无测试引用 `main.py`，未受影响 |

### 2.2 `config.example.toml` 不自洽且含私有端点

**两个独立问题.**

1. **工作区版本写入了私有端点**：`base_url = "https://api.ikuncode.cc/v1"`、`model = "gpt-6.2-sol"`，与文件自身注释"三项留空即用本地规则"矛盾。
2. **提交版本本身就是坏的**：`[execution_agent]` 只填了 `model`，`base_url`/`api_key` 为空。`PlannerConfig.from_config` 对这种情况抛 `Set all of [execution_agent].base_url, model and api_key`——也就是**照抄示例文件就会启动失败**。

第三个较小的问题：`[rag].python_executable = 'D:/coding/python/anaconda/envs/agents/python.exe'` 是作者机器专属路径。

**处理.** 重写为自洽模板：`[repair_agent]` 三项全空 → 规则模式可用；`[execution_agent]` 与 `provider` 的两种用法改为注释示例；`rag.python_executable` 置空（空 = 进程内编码）。

**验证.** 用 `tomllib` 加载示例文件，确认 `repair_agent=None`、`execution_agent=None`、`RagConfig` 正常解析，即"照抄即可运行"。

### 2.3 明文 API key

**核实结论（未改代码）.**

| 检查 | 结果 |
|---|---|
| 是否在 `.gitignore` | 是（`/config.local.toml`） |
| 是否进过 git 历史 | 否（`git log --all -S` 无命中） |
| 是否在任何被跟踪文件中 | 否（`git grep --cached` 无命中） |
| 工作区出现位置 | 仅 `config.local.toml` |

**为什么不改.** 该文件是本地实际运行配置，删除会打断本机环境；仓库侧已是安全的。

**遗留动作.** 如果这把 key 有敏感性，剩下的只有到服务商侧**轮换**，本会话无法代办。本归档**不转载** key 内容。

### 2.4 残留的 `mesh_repair/` 目录

**现象.** 目录里只剩 7 个 `.pyc`，没有任何源文件，git 跟踪数为 0；但 `python -m mesh_repair --help` **竟然能用**。

**根因.** 同名 `mesh_repair.py` 与 `mesh_repair/` 目录并存。`mesh_repair/` 没有 `__init__.py`，只能作为命名空间包，而导入器优先匹配同名源文件，所以恰好被 `mesh_repair.py` 遮蔽。属于**巧合式可用**，一旦有人补了 `__init__.py` 就会改变入口。

**处理.** 删除该目录（先在删除前验证绝对路径、文件清单与跟踪状态）。

**验证.** `python -m mesh_repair --help` 仍正常，现在语义唯一。

### 2.5 约 2.9 GB 数据目录未纳入忽略

**现象.** `git status` 显示三个未跟踪目录：

| 目录 | 规模 | 性质 |
|---|---|---|
| `dirty_mesh/` | 87,679 文件 / 457.3 MB | 样例脏网格（.obj 为主） |
| `models/` | 51 文件 / 2,431.1 MB | BGE-M3 权重 |
| `.vscode/` | `settings.json` | 含机器专属解释器与 cmake 路径 |

**影响.** 任何人误执行 `git add -A` 就会把 2.9 GB 二进制塞进仓库历史，几乎不可逆。

**处理.** 根锚定的忽略规则：

```gitignore
/.pytest_cache/
/.ruff_cache/
# Local geometry samples and BGE-M3 weights. Neither belongs in version control.
/dirty_mesh/
/models/
# Editor state, including machine-specific interpreter and cmake paths.
/.vscode/
```

**验证.**

| 检查 | 结果 |
|---|---|
| `git check-ignore -v` 命中 | 三个目录均命中对应行 |
| `git ls-files -i -c --exclude-standard` | 空（无已跟踪文件被误伤） |
| `git status` | 上述三个目录不再出现 |

顺带确认 `logs/` 无需处理：它自带 `logs/.gitignore`（内容 `/*`），只保留 `.gitignore` 与 `README.md` 受控。

---

## 3. 性能热点

基准网格：`dirty_mesh/merged_boolean.obj`（142,891 点 / 280,820 面），截取前 N 面做规模扫描。

### 3.1 每次工具调用重建一个 Python 解释器（最大头）

**现象.** `ExecutionAgent.execute()` 每执行**一个动作**就通过 MCP stdio 起一个 `python -m mcp_servers.worker`，调用一次工具就退出。

| 场景 | 实测耗时 |
|---|---|
| 裸解释器启动 | 0.04 s |
| worker 导入链（numpy/trimesh/scipy/shapely/pydantic/mcp…） | **1.95 s** |
| 真实一次 `cleanup` 走 MCP | **2038 ms** |
| 同一个 `cleanup` 直接函数调用 | 65 ms |

**结论.** 约 97% 的时间是进程启动，与工具本身无关。

**影响.** 预算 24 时单栋楼最坏 ~47 s 纯等待；`logs/archive` 中 300 栋批跑意味着数小时空转。

**处理.** 改为"每次运行一个 worker"，并在测试中固定住两条语义：工具自身报错**不**重建进程，只有传输失败才重建。

**改造后的实测.**

| 调用序 | 耗时 |
|---|---|
| 第 1 次（含启动） | 1.85 s |
| 第 2 次 | 0.01 s |
| 第 3 次 | 0.06 s |
| 第 4 次 | 0.05 s |

### 3.2 实现 3.1 时踩到的正确性陷阱：anyio 任务组亲和性

**现象.** 第一版把 MCP 会话直接存在 agent 上、在 `RepairRun.search()` 的 `finally` 里关闭，结果 9 个测试报：

```
RuntimeError: Attempted to exit cancel scope in a different task than it was entered in
```

**根因.** MCP 的 `stdio_client` / `ClientSession` 内部使用 anyio task group，**只能由打开它的那个 asyncio 任务退出**；而 LangGraph 在不同任务里调度图节点——进入发生在节点任务，退出发生在搜索任务。

**处理.** 让一个**专用任务**持有会话并负责进入/退出，调用方通过队列递交请求、等待 future：

- `_serve(requests)`：唯一持有 `AsyncExitStack` 的任务，进入会话后循环取请求；
- `_start_worker()`：懒启动 + 就绪事件 + 启动异常回传；
- `execute()`：投递请求、等待结果、超时兜底；
- `aclose()`：投 `None` 哨兵让专用任务自己收尾。

**验证.** 新增测试覆盖：同一进程内两次调用仍是同一个 task 对象、工具报错后进程存活、未开会话时 `aclose()` 无副作用。

### 3.3 `edges()` 是逐面 Python 循环

**现象.** `geometry/mesh.py` 的 `edges()` 对每个面做 Python 级循环并构造元组字典。

| 面数 | 耗时 | 每面成本 |
|---|---|---|
| 5,000 | 5.0 ms | 1.00 µs |
| 20,000 | 40.6 ms | 2.03 µs |
| 80,000 | 188.9 ms | 2.36 µs |

**结论.** 每面成本随规模上升（字典扩容与缓存不友好），**超线性**。而它在一次快照周期内至少被调用 2 次（`inspect` 一次、`localize` → `surface_incidence` 一次），另有 `seams`、`boundary_regions` 与各工具调用。

**处理.** 新增向量化原语 `edge_groups()`：把每条半边编码成 `min*stride + max` 的整数键，一次稳定排序后按组切分，返回 `(组键, 组起点, 组计数, 所属面, 方向, 步长)`。同样输入的键计算只要 **4.9 ms（80k 面）**，约 38 倍。

**落地范围（谨慎取舍）.** 只把**热路径**切到新原语：`inspect()` 改为纯向量化计数，`surface_incidence()` 改为由 `edge_groups` 构建。`edges()` 保持原样不动——它仍被 `planar_caps` / `surface_patches` / `extensions` / 各工具使用，改接口的风险大于收益。

### 3.4 `localize()` 把同一份点去重算了两遍

**现象.** `localize()` 与它调用的 `boundary_regions()` **都对同一个 `mesh.points`** 执行 `np.unique(points, axis=0, return_inverse=True)`（三列 lexsort，代价与点数强相关）。

**实测.** 20k 面时单次 **56.2 ms**，而 `localize` 整体 237 ms —— **白算掉 24%**。

**处理.** `boundary_regions(incidence, points, vertex_keys=None)` 增加可选参数，`localize` 传入自己已算好的结果；其它调用方（`tools.fill_small_holes`、`native_backend`）不传，行为不变。

### 3.5 汇总

| 指标（20k 面） | 改造前 | 改造后 |
|---|---|---|
| `inspect` | 61.5 ms | 37.6 ms |
| `localize` | 237 ms | 127.6 ms |
| 快照周期（两者合计） | 299 ms | **165 ms** |
| 一次工具动作 | ~1.97 s | 0.01–0.06 s（首次 1.85 s） |

补充：50k 面时 `inspect` 从 273 ms 降到 75 ms。

---

## 4. Agent 策略问题

### 4.1 Planner 上下文没有体积预算

**现象.** `plan_with_feedback` 组装上下文时，`feedback` 只按条数截断（`[-8:]`），每条含 before/after 统计再加最多 1000 字符的执行反馈；`case_hints` 则完全不截断。运行越久、动作越多，提示词越大，而响应侧却硬顶 `max_tokens=1024`。

**处理.** 新增 `bounded_entries(entries, limit, max_items)`，按**序列化字节数**保留最新条目：feedback 上限 24,000 字节（仍限 8 条），case_hints 上限 8,000 字节。单条超限时也会保留最后一条，避免上下文变空。

### 4.2 扩展预算耗尽被伪装成配方失败

**现象.** `stage_extension` 用 `raise ValueError("Extension proposal budget exhausted")` 表达"没预算了"，该异常被同一函数的 `except` 捕获后记为 `extension_rejected`，并追加进 `self.feedback`。于是 Planner 会收到一条并不存在的"配方失败"。

**处理.** 预算检查前移到 `try` 之前，改为记录 `extension_skipped`（`status: budget_exhausted`）并直接返回，不再进入反馈。

**验证.** 测试断言：预算耗尽时 `feedback` 为空，`agent_events` 有 `extension_skipped` 且没有 `extension_rejected`。

### 4.3 `manifold_merge` 无条件进入候选

**现象.** `PlanningAgent.actions()` 结尾无条件 `actions.append("manifold_merge")`。

**分析.** Manifold 转换需要闭合且朝向一致的曲面。对"闭合、无开边/反向边/非流形边、只有单壳自交"的网格，它注定被拒，却占掉一次预算与一条失败记录；而这类快照本来应尽快走到扩展提议（`retriangulate_planar_base` / 表面程序）路径。

**处理.** 改为 `if d.open_edges or d.nonmanifold_edges or not actions:` —— 保留它是唯一候选的情形（例如只有非流形边、规则列表为空），去掉注定失败的追加。

---

## 5. 存储与运维

### 5.1 内容寻址快照只增不减

**现象.** `Snapshots.save()` 把每个中间快照写成 `<sha256>.npz`，从不删除，也没有任何回收路径。

**实测的存储构成（修正早期错误归因）.** 最初把 427 MB 记作"快照历史"，这是错的。`.mesh-repair/` 合计 427 MB，但其中**没有一张快照**：

| 目录 | 规模 | 性质 |
|---|---|---|
| `native-cache/` | 241.0 MB / 14,379 文件 | vendored geogram 源码与 Debian 包，纯构建缓存 |
| `rag-deps/` | 109.6 MB / 30 文件 | 下载的 Python 依赖包 |
| `native/` | 31.3 MB / 417 文件 | CMake 构建产物 |
| 若干实验目录 | 各 0.1–36 MB | 历次运行留下的 `--store` / 日志目录 |

默认 store 的 `.mesh-repair/objects/` **根本不存在**——默认布局从未产生过快照。真正的历史快照散落在各次 `--store` 目录中，例如 `seam-verified-20261213-010832/objects` 有 38 个文件 / 3.3 MB。

**由此产生的实际缺口.** 保留工具一次只处理一个 store：需要逐个目录调用；而像 `batch-300-20261213-2002` 这种"有 `objects/` 但没有 `repair.sqlite3`"的目录，工具会按设计返回 `no_runs` 拒绝执行，目前没有安全清理路径。

**处理.** 新增 `python -m storage.retention`：

| 参数 | 语义 |
|---|---|
| `--keep-runs N` | 保护最近 N 次运行引用到的**全部**快照，绝不删除 |
| `--max-bytes` | 在保护集之外继续删到该字节数，达标即停 |
| `--apply` | 默认只出报告；不加就绝不删除 |
| 删除顺序 | 所属运行由旧到新；无节点引用的孤儿文件最先 |
| 文件范围 | 只处理匹配 `<sha256>.npz` 的文件 |

**三个安全性设计.**

1. 只读审计库、**不动任何行**：被清理运行的历史仍可查询，只是不能再 `--from-node` 恢复网格（这一取舍写进了 README）。
2. **空审计库拒绝执行**（`status: no_runs`）：否则所有文件都像孤儿，会把属于另一个库的快照整个删光。
3. 新旧以 `nodes.id` 自增计数器排序：schema 里没有时间戳，这是唯一可靠的顺序信号（已写在代码注释中）。

**真实集成验证.** 两次不同输入的 CLI 修复产生 3 个产物 → dry-run 报删 2、磁盘不变 → `--apply` 后剩 1（保留运行的那份）。

**实测发现（值得记录）.** 先用**同样的输入跑了两次**，两个运行完全共享快照，磁盘只有 2 个文件、一个都删不掉——内容寻址去重让实际删除量远小于"按运行计账"的直觉预期。这是正确行为：批量跑同样几何不会按运行数线性膨胀。

---

## 6. 工具链缺失

**现象.** 无 `pyproject.toml`、无 ruff/mypy 配置、无 CI；3,477 行源码仅靠 31 个 unittest 保障。

**处理.** 新增根目录 `pyproject.toml`，固定规则集而非继承机器上的临时配置：

```toml
[tool.ruff]
target-version = "py311"
line-length = 120

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F", "I", "B", "UP", "SIM"]
```

**取舍说明.** 不启用 E501（行宽）：模块中最长行 152 字符，强制 120 会引入 13 处纯格式改动，而现有长表达式（验收链、程序校验）不折行反而更易读。

**落地.** 按该配置修正 40 处机械问题（导入排序、`zip` 显式 `strict`、`datetime.UTC` 别名、yoda 条件、未使用循环变量），现在 `ruff check` 全绿。

**验证.** 用 `uvx ruff`（不污染项目 venv）执行；`ruff check` all passed；`compileall` 通过。

---

## 7. 已识别但未处理的事项及理由

| 事项 | 为什么没做 |
|---|---|
| **mypy 类型检查** | 代码库几乎没有类型标注，直接接入会产生数百条噪音；要做得先补标注，属独立课题，不宜混在性能提交里。 |
| **`edges()` 本身提速** | 剩余调用方（工具、平面帽、表面程序）不在快照周期热路径上；改接口的回归风险大于收益。 |
| **API key 轮换** | 只能由账号侧完成。 |
| **构建缓存约 277 MB**（`native-cache` 241 MB + `native-win` 36 MB） | 属于可重建的编译产物，清理后需重新运行 `build-windows.bat`（或 WSL 构建）；没有删除命令，避免误删后长时间无法恢复。`native/bin` 里同时保留了 Linux 与 Windows 两套二进制，`.exe` 优先，Linux 那套现在只是回退。 |
| **`rag-deps` 109.6 MB 放在 `.mesh-repair/` 下** | 这是依赖而非运行产物，位置与 `.venv` 语义冲突；移动会影响既有 `[rag].python_executable` 配置，未动。 |
| **日志与 SQLite 无保留策略** | `logs/archive` 已 654 文件 / 27.1 MB；`nodes`/`analyses`/`agent_events` 随运行增长，没有裁剪或 VACUUM。保留工具只覆盖 `objects/`。 |
| **模型返回非法输出会中止整次修复** | Thingi10K 实测发现：`39150.stl` 因 `PlannerError: Planner model unavailable: model returned an invalid inspection request` 直接 `failed`，同批其余样本都能正常结束。该错误会重试一次，之后仍抛出并终止运行，提示语还把"输出不合法"写成"模型不可用"。更稳的做法是降级为本地规则计划继续，或至少保留最佳快照返回 `needs_review`。未修，属于行为策略选择。 |
| **测试覆盖缺口（范围比初判小得多）** | 复核后修正：`_admit_case` 由 `test_case_admission_skips_similar_runs_but_preserves_new_solutions` 直接覆盖；`surface_program` 经 `test_tool_extensions` 的 program 提案走到；`publish()` 由所有 CLI 测试端到端覆盖。真正的薄点只剩：`find_seam_splits` 仅由 CLI 端到端间接覆盖；`_admit_case` 的 legacy 分支（`case_profiles` 缺行时回退读 `analyses`）无用例；`ExecutionAgent` 的传输失败重建路径难以单测，未覆盖。 |

---

## 8. 排查方法学（本次的有效做法，建议沿用）

1. **先量化再改。** `edges()` 的收益不是靠读代码猜的——规模扫描发现每面成本从 1.0 µs 涨到 2.36 µs（超线性），才确认是字典扩容导致，而不是常数开销。
2. **把旧实现留作 oracle。** 向量化重构没有"看起来对"这一步：新增测试直接以旧的字典实现为参照，逐项断言 `open/reversed/nonmanifold` 计数与 `surface_incidence` 整个字典完全相等，否则重构无从证明等价。
3. **原型里我也会写错。** 第一版 `edge_groups` 用**全部半边**当组键、`ends` 哨兵用了**组数**而不是半边数，两处都是靠断言在原型阶段立刻暴露的——如果直接进代码库再靠人眼审查，很可能带着错误通过测试。
4. **环境问题与代码问题必须分开验证。** 最初 9 个失败看起来像代码回归，重建干净环境块后确认 31/31 全过，才定论"全是环境"。修复后再回到**原始畸形环境**下复跑，才证明代码真的自愈了。
5. **不要顺序读取两个管道。** `ReadToEnd()` 先后读 stdout 和 stderr 会死锁（stderr 写满缓冲区后子进程阻塞），应重定向到文件或并发读取。
6. **小收益不值得引入风险。** `surface_incidence` 向量化后只有 1.2–1.6×（字典构造本质上受 Python 限制），仍接受是因为改动能与 `inspect` 共用同一原语；若只有 1.1× 就该放弃。

---

## 9. 补充：TetGen 与第三档验收（已关闭 7.1）

**vcpkg 装不了.** 本地 `D:\dev\vcpkg`（2731 个 port，2025-12-05 快照）没有 `ports/tetgen`，`vcpkg search tetgen` 无结果，上游 `microsoft/vcpkg/ports/tetgen` 返回 404。vcpkg 里只有二维的 `triangle`，不是同一个东西。

**conda-forge 可以.** `tetgen` 1.6.0 有 win-64 构建，feedstock 的测试段明确要求 `%LIBRARY_BIN%\tetgen.exe` 存在，即安装后自带 CLI——这正是本项目需要的形态（`geometry/tetgen.py` 通过 `subprocess` 调 `tetgen -p`，读 `*.1.ele`）。

```powershell
conda create -n tetgen -c conda-forge tetgen -y
.\.venv\Scripts\python -m mesh_repair input.obj --out out.obj --target 3 `
  --tetgen "D:\coding\python\anaconda\envs\tetgen\Library\bin\tetgen.exe"
```

不需要激活环境或改 PATH：`run_tetgen` 走 `shutil.which`，绝对路径可直接命中。

**实测记录（Windows，conda 24.11.3）.**

| 项 | 值 |
|---|---|
| 包 | `tetgen 1.6.0 hac47afa_2`（conda-forge） |
| 路径 | `D:\coding\python\anaconda\envs\tetgen\Library\bin\tetgen.exe` |
| 大小 / SHA-256 | 520,704 B / `982f93c1cfa282076cccecadce01b0428dbc4f873344ec865e8f50ba112cdc9d` |
| 闭合四面体 | `status=passed`，`tetrahedra=1`，`returncode=0` |
| 缺一面的曲面 | `status=rejected`，`tetrahedra=0`（tetgen 返回 0 但不产 `.ele`，由非空四面体检查拦下） |
| 缺一面 + `--target 3` | `accepted`，`achieved_tier=3`，2 次工具调用后判定通过 |
| 缺两面 + `--target 3` | `needs_review`，退出码 2，**未导出文件** |

**沉淀为测试.** 新增 `tests/test_tetgen_tier3.py`（4 条），由 `TETGEN` 环境变量门控：未设置时整体跳过，设置后覆盖成功、拒绝、CLI 达标、未达标不导出四种情况。这样第三档不再依赖"某次恰好手工跑通"。

**许可提示.** TetGen 为 AGPL-3.0-or-later。仅作为外部验收二进制调用通常无碍，但若项目要分发或商用，需自行确认传染性影响。

## 10. 第二轮：CI、时间窗口、批量清理与一个真实依赖缺陷

### 10.1 CI（关闭 6.2）

原先判断"CI 被原生依赖阻塞"，核实后不成立：`test_native_backends` 在缺二进制时 `skipTest`，`test_tetgen_tier3` 在无 `TETGEN` 时整体跳过，没有任何测试依赖被忽略的 `dirty_mesh`/`models`，也没有 Windows 专属路径。

新增 `.github/workflows/ci.yml`：Python 3.11 与 3.12 矩阵，步骤为 lint → 忽略规则自检 → 全量测试。忽略规则自检用 `test -z "$(git ls-files -i -c --exclude-standard)"`，防止根锚定规则误伤已跟踪文件。

依赖用新增的 `requirements-ci.txt`（不含 torch / Sentence Transformers / PySide6 / rasterio 等），在干净 Python 3.11 环境实测：**71 个测试通过，4 个条件跳过**。

### 10.2 一个真实的依赖缺陷（7.2，由 CI 暴露）

用最小依赖集第一次跑测试时有 5 个失败。根因不在测试，而在依赖声明：

```
fill_small_holes: No module named 'networkx'
```

`mcp_servers/tools.py` 的 `fill_small_holes` 调用 `trimesh.repair.fill_holes`，而 trimesh 把 `networkx` 声明为**可选**依赖（`networkx; extra == "easy"`）。仓库从未声明它——主环境之所以能用，是因为 `torch` 依赖 `networkx`，**顺带装上了**。

影响：任何跳过 torch 的安装（README 里"RAG 可选"的路径、精简环境、CI）都会静默失去补洞能力，表现为工具报错后回退到 `needs_review`，而报告里只有一句工具错误。

处理：在 `requirements.txt` 与 `requirements-ci.txt` 中显式声明 `networkx>=2.5` 并注明原因。

### 10.3 按天保留（关闭"快照时间戳"）

- `runs` 表新增 `started_at TEXT`；`Journal.__init__` 在 `PRAGMA table_info` 上检测缺失并 `ALTER TABLE ADD COLUMN`，旧库原地升级，已有行保留。
- `RepairRun.search` 用命名列写入 UTC ISO 时间戳。
- `storage.retention` 新增 `--keep-days D`：与 `--keep-runs` 取并集保护。
- **原则**：启动时间未知的运行（迁移前的旧行）按"年龄未知"处理并**一并保护**——无法证明它旧，就不删。报告里的 `undated_runs` 说明为什么没有可删项，必要时改用 `--keep-runs`。

### 10.4 批量清理历史 store（关闭 5.3）

- `--scan DIR` 递归发现 `DIR` 下所有 `objects/` 目录，逐个规划并汇总报告。
- `--allow-unaudited` 显式允许清理没有审计库的目录（如 `batch-300` 的 809 个无主快照）。默认仍拒绝，避免把属于另一个库的数据当孤儿删掉。

### 10.5 native 后端不再静默降级

`mesh_repair.py` 的报告新增 `native_tools_missing`，并在 `warnings` 中给出 `No native repair worker found in <dir>; repairs fall back to the built-in tools`。批量跑时能区分"这批不需要原生工具"和"原生工具没装上"。

### 10.6 worker 跨事件循环：确认不是问题（关闭 3.6）

原怀疑：`_start_worker` 在检测到"另一个事件循环持有会话"时丢弃句柄，会泄漏一个子进程。

实测：`asyncio.run` 关闭时会取消 `_serve` 任务，其 `finally` 正常执行 `AsyncExitStack.aclose()`。脚本验证——会话打开期间 2 个 worker 进程，循环关闭后 **0 个**。

因此不做"修复"，改为把约束显式化并加测试：

- 已完成（被取消）的任务直接丢弃，不再 `await`（`await` 一个已取消任务只会重新抛 `CancelledError`）；
- 会话仍存活却跨循环使用时抛出明确错误，而不是静默留下孤儿进程。

新增测试覆盖"同一 agent 跨两个事件循环复用"与"`aclose` 在已结束任务上无副作用"。

### 10.7 顺带修正

`aclose()` 原先对已完成任务调用 `await asyncio.wait_for(task, ...)`，而 await 一个已取消任务会重抛 `CancelledError`，被误判为"调用方被取消"并向外传播。改为 `if task is None or task.done(): return`。这个缺陷是新测试发现的。

### 10.8 RAG 静默退化（13 日实验暴露）

批跑 300 栋时报告里一直是 `rag: fallback`，原因是**模型目录相对配置文件解析**：把 `config.local.toml` 复制到批跑目录后，`./models/bge-m3` 指向了不存在的路径，RAG 静默退回几何检索。

两条改进：

1. **运行前就报出权重缺失**：新增 `storage.embedding.weights_missing(path)`，`mesh_repair` 在开始搜索前调用它，写入报告的 `rag_weights_missing` 与 `warnings`。此前只能等第一次编码失败后才在 `rag.error` 里看到。
2. **实测了两种编码模式的代价**，决定保留 worker 模式：

   | 模式 | 首次 | 后续 | 说明 |
   |---|---|---|---|
   | 进程内（无 `python_executable`） | 16.9 s | 复用已加载模型 | `.venv` 只有 CPU 版 torch |
   | worker（配置的 anaconda 环境） | 10.4 s | 9.2 s（每次重载） | 该环境是 CUDA 版 torch |

   worker 模式每次编码都要重启并加载 2.4 GB 权重，但与进程内模式的首次加载相当，且能用 GPU，因此配置本身是合理的，需要修的是路径。

修复后单栋验证：`rag.status=active`、`device=cuda`、`encoded=1/indexed=1`，`case_embeddings` 有 1 行。8 栋连续跑：全部 `active`，第 2 栋起 `rerank=1–2`，说明语义重排确实参与了检索；每个 run 约 1 次编码（~10 s）。

**修复后重跑的结论：RAG 生效，但没有改变任何决策。** 同一批 20 栋、单一 store 顺序执行：

| | 无 RAG（失效） | 有 RAG（修复后） |
|---|---|---|
| 达标 | 20/20 | 20/20 |
| 工具调用完全相同 | — | 20/20 |
| 模型调用次数相同 | — | 20/20 |
| 语义重排次数 | 0 | 21（15 栋 ×1，3 栋 ×2） |
| 案例回放 | 0 | 0 |
| 案例库规模 | — | 仅 4 条（16 栋被判为相似案例去重） |

原因有两条：这批建筑的缺陷画像高度同质（全是绕向/共面重叠），而案例去重要求轨迹、签名与几何指纹近乎相同，20 栋最终只有 4 个代表案例；在 4 个几乎一样的候选里做语义重排，给出的建议与 Planner 本来要选的动作一致。因此**几何检索与语义重排都无法在这套语料上体现增量**，需要缺陷类型多样的样本才可能观察到差异。注意耗时不可直接对比：无 RAG 臂是 8 分片并行（含 CPU 争用），RAG 臂是单 store 顺序执行。

## 11. 第三轮：保真度门槛、补洞上限与 Windows 原生 worker

### 11.1 环境：WSL 服务不可用，原生后端被迫改造

Thingi10K 实验时原生工具还能通过 WSL 调用，半小时后全部失败：

```
wsl: 检测到 localhost 代理配置，但未镜像到 WSL
Wsl/Service/E_UNEXPECTED
```

`wsl --exec` 无论从 PowerShell 还是 Python 调用都返回 `0xFFFFFFFF`，`bash -c` 同样失败。既跑不了原生 worker，也无法在 WSL 里重新编译。**这暴露了原方案的脆弱面**：四个原生工具全部依赖一个与本工程无关的外部服务。后续改为直接编译 Windows 原生 `.exe`（见 11.4）。

### 11.2 保真度门槛：先度量，再定阈值

**动因.** 档位只判定拓扑。任何把表面重采样或体素化的"修复"都能拿到第二档，于是新增越强的几何工具，就越可能得到"100% 达标但模型被糊掉"的结果。在加 `remove_self_intersections` 之前必须先有这条门槛。

**踩坑：最近采样点距离有噪声底.** 第一版用两侧各两万采样点之间的最近邻距离，测得合法修复也有 `1.2e-2` 的"偏差"——那其实是采样密度决定的最近邻间距（`sqrt(面积/点数) ≈ 7e-3`）。改用 `igl.point_mesh_squared_distance`（精确点到三角形距离）后，合法修复降到 **1e-12 ~ 1e-14**。

**判据：取两个方向的较小值.** 单看一个方向必然误伤正常操作：

| 操作 | 输入→修复 max | 修复→输入 max | 性质 |
|---|---|---|---|
| 清理重复面 | 3e-16 | 3e-16 | 不动表面 |
| 定向 | 3e-16 | 3e-16 | 不动表面 |
| 补洞（补一个面） | **3e-16** | 2.6e-1 | 只增加表面 |
| 相交壳并集 | **1.7e-1** | 4e-16 | 只删除内部表面 |
| 实测 5 个 Thingi10K 合法修复 | ~1e-12 | ~1e-12 | — |

补洞让"修复→输入"变大，并集让"输入→修复"变大；只有**整体替换**才让两者同时变大。因此 `agreement = min(输入→修复, 修复→输入)` 才是可用的信号。

**阈值标定（1e-4）.**

| 样本 | agreement | 判定 |
|---|---|---|
| 全顶点抖动 2% | 1.5e-2 | 拒绝 |
| 整体放大 5% | 2.8e-2 | 拒绝 |
| 顶点量化到 1/20（体素近似） | 5.5e-4 | 拒绝 |
| 合法修复（重连/定向/补洞/并集） | ≤1e-12 | 放行 |

1e-4 容得下 OCCT 缝合的 `2e-6`、Geogram 的 `1e-7` 吸附，又挡得住 `5.5e-4` 的重采样。

**接入.** `RepairRun.acceptable()` 同时要求档位达标与偏差在限内；每个节点在报告里记录 `fidelity`；`publish()` 对**重新读入的导出文件**再查一次，超限拒绝发布。配置项 `[repair_policy].max_deviation`，设为 `None` 可关闭（此时不再拦截）。

### 11.3 补洞的 64 条边上限在两处，不是一处

只改 Python 侧的 `is_cgal_hole` 后，128 条边的大洞依然"补不上"：`cgal.cpp` 里同样有 `if (size < 3 || size > 64) continue;`，worker 静默跳过并以原样返回——**失败表现为"没有变化"，而不是报错**，很容易被误认为工具无效。

两处同时改为 4096 条边的兜底上限后，128 条边的洞被真正补上：

| | 面数 | 开边 | 自交 | 档位 |
|---|---|---|---|---|
| 切掉顶盖 | 16,000 | 128 | 0 | 0 |
| 补洞后 | 16,126 | 0 | 0 | 2 |

### 11.4 Windows 原生 worker（vcpkg，摆脱 WSL）

vcpkg 提供了 CGAL 6.1、OpenCASCADE 7.9.2、Geogram，以及 Boost 1.89 / Eigen / GMP / MPFR / TBB。`discover_native` 在 Windows 上优先找 `.exe`，因此编出原生二进制即可完全不用 WSL。

CMake 的 Visual Studio 生成器认不出非标准安装路径下的 MSVC（`No CMAKE_CXX_COMPILER could be found`，而 `cl.exe` 实际存在于 `VC\Tools\MSVC\14.44.35207`），改用 `vcvars64` + NMake 解决。

```
BUILD_OK
mesh_repair_cgal.exe  mesh_repair_geogram.exe  mesh_repair_occt.exe
```

发现结果（全部为原生 exe，无 WSL）：

```
cgal_repair_soup  ...\mesh_repair_cgal.exe
cgal_fill_holes   ...\mesh_repair_cgal.exe
geogram_repair    ...\mesh_repair_geogram.exe
occ_sew_faces     ...\mesh_repair_occt.exe
```

构建脚本纳入版本库：`mcp_servers/native/build-windows.bat`（可用 `VCPKG_ROOT` 覆盖 vcpkg 位置）。这一步同时消除了此前记录的"无 WSL 时静默降级"隐患。

### 11.5 能力边界没有改变

以上都是**基础设施**改进，没有新增几何算法。Thingi10K 那 20 个模型的结论依然成立：14 个失败样本全部卡在**非共面自交**，而现有工具集里没有任何一个能消解它。`CGAL 6.1` 的 `PMP::experimental::remove_self_intersections` 已确认存在且编译环境就绪，是下一步的核心工作。

## 12. 第四轮：自交与非流形的原生工具（计划步骤 3、4）

### 12.1 新增两个 CGAL 操作

Thingi10K 的实测结论是 14/14 失败样本都卡在非共面自交，因此在 `cgal.cpp` 里加入两个 action：

| action | CGAL API | 作用 |
|---|---|---|
| `cgal_duplicate_nonmanifold` | `PMP::duplicate_non_manifold_edges_in_polygon_soup` + `PMP::duplicate_non_manifold_vertices` | 拆分被 3 个以上面共享的边与顶点，得到多张流形片 |
| `cgal_remove_self_intersections` | `PMP::experimental::remove_self_intersections` | 沿自交曲线切开并重建，唯一能消解非共面自交的工具 |

两者都先用 `repair_polygon_soup` + `orient_polygon_soup` 把面片汤整理成合法网格。soup 校验失败时的报错现在会带上 `faces / duplicates / degenerate / non_manifold_edges` 计数——否则只能看到"CGAL requires a consistently oriented polygon mesh"，无法判断是哪种脏。

### 12.2 两个"沉默失败"的坑

**坑一：DLL 缺失被当成工具失败.** 新的 corefinement 路径引入了 MPFR 依赖，而 `mpfr-6.dll` 没被复制到 `native/bin`。表现是所有新 action 都以退出码 `3221225781`（`0xC0000135`，DLL 未找到）失败。构建脚本原先用 `copy ... >nul` 且不检查返回码，因此**复制失败也是静默的**——连上一次的正常构建产物都没更新到 `native/bin`，我因此一度以为是代码没生效。现在脚本对每次复制检查 `errorlevel`，并在失败时以 `COPY_EXE_FAILED` / `COPY_DLL_FAILED` 退出。

**坑二：跨分量自交不该用去自交工具.** 两个相交的封闭壳是**两个连通分量**，CGAL 的 `remove_self_intersections` 默认只处理单个分量，对交叉双壳完全无效（实测 3 个自交原样保留）。这类输入的正确工具是布尔并集（`manifold_union_components`）。同理，把一个立方体顶点拽穿对面所形成的"缠结"网格，该函数也原样返回。

### 12.3 实测效果（20 个 Thingi10K 脏模型）

链式流程：非流形 → 复制拆分；有开边 → 补洞；有反向边 → 定向；仍有自交 → 去自交。

| 模型 | 初始 | 结果 | 说明 |
|---|---|---|---|
| `138039` | N432 / 重复 576 | **档2** | 复制拆分后流形化 |
| `76897` | 自交 63 | **档2**（一轮） | 新能力；偏差 2.5e-6 |
| `90439` | 自交 124 | 自交 7（6 轮） | 未清零，CGAL 收敛不彻底 |
| `102309` | 反向 24 / 自交 927 | 自交 746 | 同上 |
| `68250` | 非流形 12 / 自交 139 | 非流形 0 / 自交 305 | 拆分后重叠暴露成更多自交 |

结论：**新工具确实打开了此前完全没有的两条路**（非流形拆分、非共面自交），但 CGAL 的 experimental 去自交**不保证清零**，深度重叠的模型需要多轮迭代且可能收敛到残差。

### 12.4 Planner 端到端确实用上了新工具

用双 Agent 模式跑 3 个硬样本：

```
76897: cleanup → cgal_remove_self_intersections → accepted (tier 2)
138039: cleanup → accepted (tier 2)
68250: cgal_duplicate_nonmanifold → occ_sew_faces → orient → ... → needs_review
       （非流形 12→0，但把重叠拆成 305 个自交后撞上 12 次模型调用上限）
```

### 12.5 保真度门槛与新工具的冲突

去自交**必然**改动表面（那正是它的工作），实测偏差在 `2.5e-6`（浅重叠）到 `4.2e-2`（深重叠）之间。若沿用统一的 `1e-4`，合法的去自交会被自家门槛拦下。因此引入按动作区分的上限：`RESHAPING_ACTIONS` 内的动作（当前只有 `cgal_remove_self_intersections`）放宽到 `5e-2`，其余仍为 `1e-4`。这不是放宽整体标准——整体重采样（`2.8e-2`）与体素近似（`5.5e-4`）在非改写类动作下仍会被拒。

### 12.6 测试边界

单元测试无法构造一个"CGAL 一定会修好"的自交夹具：交叉双壳属于并集场景，缠结立方体原样返回。因此自交工具的用例只断言**管线可用且不劣化**（`self_intersections` 不增加、输出非空），效果证据来自上面的语料实测。非流形工具则可以确定断言（3 面共享一条边 → 非流形边归零）。

### 12.7 提高 CGAL 的迭代预算（单次调用够了）

CGAL 的 `remove_self_intersections` 默认 `default_max_step = 7`，深重叠模型一轮走不完——此前 90439 需要连调 6 次才从 124 降到 7。CGAL 6.1 把步数暴露为 `number_of_iterations`（`internal_np::number_of_iterations`），因此在 worker 里直接传 `CGAL::parameters::number_of_iterations(20)`：

| 模型 | 默认预算（一次调用） | 20 步 |
|---|---|---|
| `90439` | 124 → 124 | **124 → 0**，档 2 |
| `76897` | 63 → 0 | 63 → 0，档 2 |
| `102309` | 927 → 746 | 927 → 746 |
| `42327` | 80724 → 60918 | 80724 → 60918 |

注意 `preserve_genus` 默认为 true，拓扑受保护；但深缠结网格的**面数会大幅下降**（90439：1302 → 96），因为去自交在语义上等于取缠结几何的外轮廓。偏差实测 2.5e-6（浅）到 2.3e-2（深），与 12.5 的 `5e-2` 改写上限相符。

### 12.8 用 Planner 重跑先前失败的 15 个样本

同一批（6 分片，双 Agent，`--budget 8`，RAG 生效）：

| 结果 | 数量 | 模型 |
|---|---|---|
| 先前失败 → 现在达标 | **4 / 15** | `110038`（开边 48+自交 78）、`71565`（非流形 2+自交 7）、`76897`（自交 63）、`90439`（自交 124）|
| 仍 `needs_review` | 10 | 多为非流形边数千、自交数万，或拆分后边界无法闭合 |
| `failed` | 1 | 见 12.9 的保真度误判（已修复）|

### 12.9 这一轮暴露的两个自身缺陷

**缺陷一：`publish()` 用错了保真度上限.** 12.5 引入的按动作放宽只接在 `acceptable()` 里，导出复验 `publish()` 仍用全局 `1e-4`。于是 `90439` 在搜索阶段被判达标（偏差 1.5e-2，动作是去自交），导出时却被自己的门槛拒绝，运行以 `failed` 结束：

```
ValueError: Exported mesh drifted by 0.0152 of the bounding-box diagonal (limit 0.0001)
```

同一处还有第二个问题：`fidelity_limit` 只看 `trace[-1]`，若去自交之后又跑了 `cleanup`，放宽就失效。已改为"链上出现过任何改写动作即放宽"，并把上限显式传进 `publish()`。修复后 `90439` 正常导出为档 2。

**缺陷二：几轮构建其实跑的是另一个脚本.** 我最初在 `.mesh-repair/` 下手写了一个临时 `build-win-native.bat`，后来把正式脚本写进仓库 `mcp_servers/native/build-windows.bat`，但继续执行的是前者——它没有复制步骤，所以每次"BUILD_OK"之后 `native/bin` 里的 exe 都没更新。这也是 12.2 中"改了代码却看不到效果"的真正原因。仓库脚本还踩了两个 cmd 陷阱：`%ProgramFiles(x86)%` 里的括号会破坏 `if (...)` 块解析；`for` 在同一个括号块里设置的变量无法被 `if defined` 读到（需改用标签跳转）。现在脚本用 vswhere 解析 vcvars、按标签跳转、并在每次复制后检查 `errorlevel`。

## 13. 第五轮：把规划权交还 Planner，并修掉预算耗尽的崩溃

### 13.1 控制器曾经替 Planner 排好了顺序

`eligible_actions` 里写死了组合门：

- 有反向边或非流形边 → 不给 `cgal_fill_holes`；
- 有开边 → 不给 `cgal_remove_self_intersections`；
- 边界环不全可补 → 直接不给 CGAL 补洞。

这等于控制器先决定了流水线，Planner 只能在剩余选项里挑，永远看不到"先 orient 再补洞"这类组合。同时工具失败只回传一个 `tool_error` 标签，Planner 拿不到"补洞需要一致绕向"的原因，也就无从推断前置动作。

改为：候选集只按**每个算子自身的前置条件**生成（缺陷存在就给对应工具），顺序偏好交还 Planner；`align_t_junction_seams` 与 `manifold_union_components` 仍按证据加入，因为那是前置事实而非顺序偏好。失败反馈新增 `error_detail`（报错原文，截断 400 字并脱敏），提示词补一句"失败信息指明了未满足的前置条件，应选择它隐含的前置操作"。

### 13.2 实测：Planner 确实在自主推理

12 个先前失败样本（双 Agent，`--budget 10`）：**2/12 转为达标**，其中 `102309`（自交 927）是新突破。运行日志里的计划理由显示它在用实测差值换分支：

> "Split the nonmanifold joins first. This keeps vertex coordinates fixed, so do not assume it clears geometric crossings."

> "duplication cleared all 12 nonmanifold edges but opened 48 edges and increased self-intersections" —— 于是改从另一个快照尝试 `geogram_repair`。

> "No listed repair has evidence-supported preconditions for the remaining defects." —— 主动结束计划，而不是反复重试。

### 13.3 加预算没有用（重要结论）

其余 10 个全部撞在 `max_calls = 12`，因此把规划预算提到 24、工具预算提到 16 再跑一遍：

| | 12 次预算 | 24 次预算 |
|---|---|---|
| 达标 | 2/12 | **0/10**（这 10 个正是上一轮剩下的） |
| 模型调用 | 均撞 12 | 平均 21.7，最多 24 |
| 结果 | 10 个 needs_review | 6 个 needs_review + **4 个 failed** |

**结论：这些失败是能力缺口，不是轮次不够。** 多给一倍预算，Planner 探索得更多（工具 7–12 个），但依然没有可用的组合能消除剩余缺陷。

### 13.4 顺带修掉：预算耗尽会把整次运行判失败

上表里 4 个 `failed` 都不是修不动，而是：

```
PlannerError: Executor model call budget exhausted
```

授权模型的调用预算用尽时，`dispatch_plan` 直接抛异常，整个运行以 `failed` 结束——把"能力不足"误报成"程序出错"，还会丢掉已经找到的最佳快照。这与 README 里"用完预算时保留最佳快照并返回 `needs_review`"的约定矛盾。

改为：预算耗尽时记录 `halted` 事件并返回 `halt: True`，图的 `dispatch_plan` 条件边直接走到 END，`search()` 返回最佳快照 → `needs_review`。API 失败（连接/鉴权）仍按原约定中止并记录错误。

## 14. 原生算子组合复验与 OCCT 接缝修复

### 14.1 Planner 自主组合

扩展配方、隔离 MCP worker 和案例复用统一使用本次运行的原生算子配置。Planner 只收到已安装算子和当前快照上的前置条件证据。运行日志记录提议的步骤、试跑后的诊断，以及失败发生的步骤和原因。控制器独立验收，Executor 审阅通过试跑的扩展。

用真实双模型重跑 Thingi10K 的 `68250`、`39370`、`112852`。三次都由 Planner 自主提出了 `cgal_duplicate_nonmanifold → cgal_fill_holes → cgal_remove_self_intersections`，三次都被试跑拒绝，无二档输出。用回归夹具验证真实 CGAL 与 OCCT worker 的两步配方能够注册、被 Executor 选中并达到二档。该回归固定模型回复以隔离模型波动。

同一近重合缝夹具另用真实双模型运行。Planner 根据测得的间隙另选了 `cleanup → weld_boundary_vertices → orient`，配方注册后由真实 Executor 授权，验证达到二档，成功轨迹进入独立案例库。

- `68250` 的非流形边由 12 降为 0，但拆分产生 48 条开边，自交从 139 增至 696。补洞需要独立、绕向一致且无重合缝的边界环，因此该配方在第二步中止。
- `39370` 的配方跑完，开边由 4 增至 23，自交从 110 增至 265，试跑验收拒绝注册。
- 限预算复跑 `112852` 时，真实 Planner 注册了 `align_t_junction_seams → cleanup → orient`，随后其原生 CGAL 配方在第二步因边界前置条件不满足而被拒绝。仍无二档输出。

### 14.2 OCCT ShapeFix

`occ_shape_fix` 对缝合后的 BRep 执行 ShapeFix、合并共面区域并重新三角化。独立验收仍检查缺陷，原生工具用两向距离限制表面变化。合并共面区域造成的面数减少仅在扩展试跑额外验证整个配方的两向偏差后放行。

回归夹具上的 T 型接缝可修到二档。旧 `occ_sew_faces` 在该夹具上报告缝合改变了三角形拓扑。对历史剩余 10 个硬样本执行单次离线对照（先清理，再调用 ShapeFix），5 个返回候选、5 个拒绝，二档新增为 0。对 `68250` 的真实模型复跑中，Planner 提出的 `occ_shape_fix → cgal_remove_self_intersections` 因开边和自交增加而被拒绝。深层非共面自交与拆分后重合缝仍是几何能力缺口。

### 14.3 调用失败与实验成本

Planner 和 Executor 的可重试错误最多退避重试一次，并计入角色预算。Planner 的输出持续不合法时继续给 Executor 提供规则候选。连接失败或无合法授权时记录停止原因，保留最佳快照并返回 `needs_review`。

真实模型的三次首轮共消耗 324,508 token。两次限预算复跑共消耗 111,675 token，仍为 0/2 达到二档。双模型接缝夹具消耗 14,308 token。配置缺少完整定价，金额未知。运行审计和离线诊断见本地 `logs/native-composition-20261214/`。

## 15. 第六轮：相交区域的线段与接触类型证据

### 15.1 触发点

`39370` 的续修停在 12 对自交。Planner 在自己的结论里写明：现有观察"无法判断是哪一侧折叠、是否有受保护边参与相交"，并要求"定位实际相交线段相对于两侧、补片边界和保护边的位置"。只读观察 `inspect_regions` 对交叉区域只给 `face_ids / bounds_normalized / exact_coincidence / face_components / cross_component`，没有线段几何。

### 15.2 新增的证据

- `intersection_segment(points, first, second)`：两个非共面三角形的相交线段（平面交线 + 三条边半平面裁剪），并返回每面三个顶点到另一面的有符号距离。
- 交叉区域新增 `intersection_kind`：`crossing`（沿线段相交）、`point`（仅在一点接触，线段长度 ≤ `1e-6` 包围盒对角线）、`coplanar`（共面重叠）；以及 `segment_normalized`、`segment_length_normalized`、`a_vertices_to_b_plane`、`b_vertices_to_a_plane`、`shared_vertex_count`。
- Planner 提示词补充这些字段的含义：点接触不是靠切开曲面消除的，应结合有符号偏移与共享顶点数判断焊接或局部吸附是否更合适。
- 顶点级证据：`a_vertex_ids` / `b_vertex_ids`、`shared_vertex_ids`，以及 `nearest_vertex_pair`（最近的顶点对、归一化距离与两侧全精度坐标）——用来区分共享顶点处的合法接触与仅仅靠得很近的非关联顶点。

### 15.3 实测：12 对到底是什么

在 `39370` 的前置快照（节点 18 的水密、边流形、自交由 143 降到 12 的那一版）上：

- **7 对是点接触**：线段长度 ≤ 7e-9；多对是两个顶点相距约 1e-8、**索引不同**的近重合顶点（例如顶点 507 与 518，归一化距 1.0e-8）。
- **5 对是真实短线段相交**：长度 7.7e-4 – 1.1e-2。
- libigl 的相交谓词**不会**对共享顶点索引的面片对报相交（立方体测试 0 对），但对坐标相同/极近、索引不同的顶点会报；这正是这 12 对里 `point` 类的来源。
- 工具对照（直接调用，非 Agent 运行）：`geogram_repair` 把 12 → 7，但引入 3 条开边；随后 `cgal_remove_self_intersections` 把 7 → 3 且开边回到 0，再迭代不再变化。`occ_sew_faces` 与 `occ_shape_fix` 在该快照上失败。

### 15.4 过程中的两个错误（值得记）

- **第一版线段公式漏了 `|na × nb|` 系数**，交线点落在两个平面上但不在两平面交线上。随机 4000 对三角形与独立的边-面求解比对，**475 个不一致**；补上系数后 0 个不一致。手算一个垂直样例不会暴露这个错——几何裁剪必须拿独立实现交叉验证。
- **两侧偏移在返回值里写反**（`a` 的偏移给了 `b`，反之亦然），测试断言暴露后修正。单测里的期望值都是手算的，不是从实现抄的。

### 15.5 测试与结论

`tests/test_intersection_evidence.py` 新增 5 条：线段端点与长度、共面无线段、crossing 区域、point 接触区域、coplanar 区域。全量 **145 项通过**，Ruff 全绿。

这轮只增加证据，不改判定：自交门槛与保真度门槛保持不变，交给 Planner 依据更准确的观察决定下一步。

### 15.6 用新证据续修的三轮验证

三轮都从节点 18 出发、用同一配置（Planner 8 次模型调用，Executor 12 次）：

| 轮次 | 证据 | 源码环境 | 结果 |
|---|---|---|---|
| 1 | 线段 / 接触类型 | 不可用 | `needs_review`；Planner 正确判定 R1–R4 为点接触，并明确要求**全精度坐标与顶点关联**；6 次模型调用、1 次工具调用（去自交 no_change）、47,297 token |
| 2 | 再加顶点级证据 | 不可用 | Planner 指出 R1/R2/R4 是共享顶点 505/507/506 的点接触，R3 的顶点 507 与 518 相距 1.00e-8；`needs_review`；2 次模型调用、10,337 token |
| 3 | 顶点级证据 | 可用 | Planner 写了 4 个 Python 源码工具，均在容器内因**自己写的拓扑/特征检查**抛 `ValueError`（例如 "Neither observed short edge passed the topology and feature checks"）被拒；`needs_review`；8 次模型调用、74,820 token |

三轮都未降到 2 档，但 Planner 的判断逐步收敛：从"缺少相交几何证据"→"要求全精度坐标与顶点关联"→"需要特征约束的局部点接触修复"，并已自行尝试实现。

### 15.7 排查阻碍：Planner 为什么没能自己完成

对照运行日志，阻碍来自交互与预算，而不是几何能力：

1. **观察请求的校验过严**：`InspectionReply` 要求整条回复恰好是 `{"inspect": ...}`，且 `kind` 与 `region_ids` 同时出现（哪怕 `region_ids` 为空）即判非法。运行 1、3 各有 **2 次**模型调用消耗在 `model returned an invalid inspection request` 上（分别占 6 次中的 2 次、8 次中的 2 次）。
2. **拒绝时没有原因**：错误一律是同一句，下一轮 `previous_request_error` 里也只有这句话，Planner 无法据此改写请求。
3. **预算不透明**：上下文只给 `remaining_tool_calls`，不给剩余模型调用、剩余观察次数、剩余提议次数（提议次数只在尚未耗尽时才出现）。
4. **观察覆盖被截断**：`local_analysis.regions` 只列前 6 个区域，一次观察最多返回 4 个、每个快照 2 次观察——12 个自交区域最多看 8 个，Planner 只能靠猜 ID 请求 R7、R8，R9–R12 从未被看到（其中 4 对是真实短线段相交）。
5. **预算用尽后 Planner 自己明确说被挡住**：第 4 轮结束时它的原话是 "No source environment or extension budget is available on this snapshot."。

对应的修改（提交 `d882b0002`）：只校验 `inspect` 子对象并接受 `kind` 与 `region_ids` 并用；拒绝理由写清是哪种（可用类型、预算、字段、上限）并进入 `previous_request_error`；上下文新增 `remaining_model_calls`、`observations_left`、`extension_proposals_left`；`local_analysis.regions` 列出全部区域；单次观察由 4 个提高到 8 个。新增 11 条测试。

### 15.8 排除阻碍后的两轮续修

第 4 轮：机制修好后，预算仍为 Planner 8 次调用 / 提议上限 4。

- 一次观察拿到 8 个区域，第二次取到 R7–R12，**12 个区域全部看到**；没有任何无效观察请求。
- Planner 自行写出 `ext_2429bc53a4fb9d53fbbe`（在命中对角线上做窄范围翻转），试跑通过，自交 **12 → 6**，注册并采用（节点 28）。
- 之后又试了 2 个源码工具（未改善）、1 个格式不合法的源码提议，然后 8 次调用耗尽，`needs_review`。

第 5 轮：从节点 28 继续，预算放宽到 Planner 24 次、Executor 24 次、提议上限 8。

- 仅用 **2 次模型调用**：观察 6 个区域 → 写出 `ext_a9b5387f1cc7cdc2f210`（对近重合边端点 506/507 做有界局部移动）→ 试跑通过、注册采用 → 自交 **6 → 0**。
- 结果 **`accepted`、二档**：水密、开边/反向边/非流形边均为 0、自交 0；保真度 `agreement_max = 3.9e-8`（远低于 `1e-4`）。
- 该轮 17,794 token、68 秒，导出文件重新读入复验通过。

两轮对比说明：此前卡住的原因是可观测性与预算信息不对等，而非模型不会规划或不会写工具。给到清晰的预算与完整的观察后，Planner 自己完成了从 12 → 6 → 0 的修复。

环境记录：

- 源码沙箱依赖 `.mesh-repair/source-runtime/bin/docker.exe` 启动器（转发到 WSL 内的 dockerd）。不在 `PATH` 时运行会记 `source_tools: unavailable` 与 `Local Docker CLI is unavailable`。
- PowerShell 里设置 `PATH` 要先把 `(Resolve-Path ...).Path` 存进变量；写成 `"$(Resolve-Path ...).Path"` 会得到 `...\bin.Path`，`shutil.which('docker')` 就找不到（第 2 轮踩了）。
- PowerShell 的 `Set-Content -Encoding UTF8` 会写 BOM，`tomllib` 拒绝解析带 BOM 的配置文件；生成配置要用 `UTF8Encoding($false)`。
- 启动器打印的 WSL localhost 代理与 cgroup swap 警告是噪声，不影响容器执行。

## 16. 动态模型调用预算：按最近的进步续批

### 16.1 评价标准

模型调用预算原本固定：`[repair_agent].max_calls` / `[execution_agent].max_calls`。现加一条**预算用尽后的评审**，标准只依赖已有的独立几何度量，不引入主观打分：

1. 某个角色的模型调用次数达到当前上限（`max_calls + 已续批次数 × extra_calls`）时触发评审。
2. 取当前最佳快照 `best`，与该角色**上一次续批时（或运行开始时）**的最佳快照比较 `PlanningAgent.priority`：`(-tier, self_intersections, nonmanifold_edges, open_edges, reversed_edges, degenerate+duplicate, 轨迹长度)`，越小越好。
3. **严格变好**（`priority(best) < 基线`）视为"最近花掉的这组调用换来了更好的结果"，批准一次续批：该角色上限增加 `extra_calls`（m）次调用，已续批次数 +1，基线更新为当前 `best`（同一进步不能重复申请）。
4. 每角色最多续批 `extra_grants`（n）次；两个角色各自计数。
5. 达到上限且未改善，或续批次数用尽，按原方式收尾：保留最佳快照、`needs_review`。
6. `extra_calls = 0` 或 `extra_grants = 0` 时关闭续批（默认），行为与之前完全一致。

续批会写入 `budget_grant` 审计事件（`role / grant / grants_allowed / extra_calls / limit / baseline_priority / best_priority`），运行摘要增加 `budget_grants = {"planner": n, "executor": n}`。

### 16.2 实现要点

- `agents/planner.py`：`PlannerConfig` 新增 `extra_calls`、`extra_grants`（默认 0）；`from_config` 校验为非负整数。
- `agents/workflow.py`：
  - `RepairRun` 新增 `planner_grants` / `executor_grants` / `budget_markers`；
  - `call_limit(role)` 返回有效上限；`grant_budget(role, state)` 按 16.1 判定并记账；
  - Planner 路径（`plan_with_feedback`、`plan_actions`）与 Executor 路径（`dispatch_plan`、`return_feedback`）里所有 `model.config.max_calls` 比较改为 `call_limit(...)`；`search()` 用 root 的优先级初始化两个基线；
  - 上下文里的 `remaining_model_calls` 改用有效上限，续批后 Planner 能看到新增的额度。
- `mesh_repair.py`：运行摘要写入 `budget_grants`。
- `config.example.toml`：新增字段与说明（默认 0 关闭；示例 `extra_calls = 4, extra_grants = 2` 表示每角色最多再批 8 次）。
- `README.md`：双模型说明补一句续批规则，并更正观察区域数为 8。

### 16.3 测试

`tests/test_budget_extension.py` 共 11 条：
- 配置默认关闭、参数读取、非法值拒绝（负数、浮点、字符串）；
- 只有更好的结果才续批、无进步不续批、未配置不续批、次数上限与"每次续批都需新的进步"、两个角色分别计数；
- 两个集成测试：Planner 在基础上限 1、`extra_calls=1` 时因首个动作变好而续批，实际调用 2 次且 `planner_grants=1`；关闭续批时停在 1 次；Executor 的 `dispatch_plan` 在预算用尽且结果更好时同样续批。

全量 **145 项测试通过**，Ruff 全绿。

## 17. 上下文里的工具描述压缩

### 17.1 问题与事实

工具数量或体积增长后，工具描述会在每次规划请求里重复。先确认链路上到底哪些工具文本进入模型：

- MCP 工具 schema 只在 Python 侧的 MCP 客户端出现（`agents/executor.py` 用 `session.call_tool` 调用，未把工具列表绑定给 LLM）——**“一次性载入全部 MCP 工具”本身不消耗模型 token**。
- 进入 LLM 上下文的只有：Planner 的 `candidate_tools`（按当前快照缺陷筛选）、`extension_operators`（已安装算子，20 条 3,095 B）、`validated_tool_versions`（最多 3 条）、本次注册扩展的描述；Executor 的 `proposed_tools`（计划内动作）。
- 最大的一项是 `validated_tool_versions` 与 case hint 的 `extension_recipes`：源码工具存的是完整 payload（含 `source_tool.code`），最多 3 条、总上限 24 KB，每个规划请求重复携带。

规模实测：全部 17 条工具描述 2,362 B（约 0.6k token，候选集通常更小）；扩展算子 20 条 3,095 B（约 0.8k token）；真实 Planner 请求输入 token 为 3,489 / 7,496 / 12,111（min/median/max）。

### 17.2 改动（提交 `e072c162d`）

- `agents/extensions.py` 新增 `compact_extension`（去掉 `source_tool.code`，保留 `language/purpose`）与 `released_entry`（`candidate_id` + `name` + `version` + 精简后的扩展）。
- `agents/workflow.py`：`validated_tool_versions` 改用 `released_entry`；案例提示的 `extension_recipes` 对源码工具改用 `{"candidate_id": id}`（按 name/version 在工具候选库查得，查不到则不给这一条，避免把缺代码的载荷交给 Planner）；`stage_extension` 先经 `resolve_reuse` 把 `{"candidate_id": id}` 解析回库中存储的完整 payload，未知 id 抛 `ValueError` 反馈给 Planner。
- `agents/planner.py` 提示词说明：源码工具在上下文中只给元数据，扩展写 `{"candidate_id": ...}` 即复用该已验证工具。

### 17.3 效果与测试

- 构造 3 个约 5.3 KB 代码的源码工具：上下文条目从 **17,190 B 降到 492 B**；元数据（language/purpose/version）保留，原存储不变。
- 新增 `tests/test_context_compaction.py` 5 条：代码剥离保留元数据、recipe/program 原样、released_entry、`candidate_id` 解析、未知 id 拒绝。全量 **150 项通过**，Ruff 全绿。

## 附录 A 提交清单

| 提交 | 时间 | 内容 |
|---|---|---|
| `030582d92` | 22:57 | 修复代理环境下的模型客户端崩溃并清理失效入口 |
| `e6723b134` | 22:59 | 将本地几何样本和模型权重加入 `.gitignore` |
| `191499c12` | 23:00 | 忽略 `.vscode/` 编辑器配置 |
| `6bdeaccd9` | 23:15 | 优化网格热路径与工具进程复用，并引入静态检查 |
| `221ccdcd8` | 23:27 | 新增快照保留策略，按运行窗口清理内容寻址存储 |

## 附录 B 复现与验证命令

```powershell
# 全量回归测试
.\.venv\Scripts\python -m unittest discover -s tests -v

# 静态检查（配置见 pyproject.toml）
uvx ruff check main.py mesh_repair.py agents geometry mcp_servers storage tests

# 字节码编译
.\.venv\Scripts\python -m compileall -q main.py mesh_repair.py agents geometry mcp_servers storage tests

# 端到端修复（规则模式，不调用模型）
.\.venv\Scripts\python -m mesh_repair input.obj --out repaired.obj --config config.example.toml

# 重建 Windows 原生 worker（需 VS C++ 工作负载与 vcpkg）
& .\mcp_servers\native\build-windows.bat

# 确认四个原生工具都解析到原生 exe（而非 WSL）
.\.venv\Scripts\python -c "from mcp_servers.native_backend import discover_native, DEFAULT_NATIVE_DIR; [print(k, v.command[0]) for k, v in discover_native(DEFAULT_NATIVE_DIR, None, 60).items()]"

# 快照清理：先看计划，确认后再删
.\.venv\Scripts\python -m storage.retention --store .mesh-repair --keep-runs 20
.\.venv\Scripts\python -m storage.retention --keep-runs 20 --apply

# 确认没有已跟踪文件被忽略规则误伤
git ls-files -i -c --exclude-standard
```

## 附录 C 当前基线

| 项目 | 数值 |
|---|---|
| 受跟踪文件 | 60 |
| 源码行数（含 main/mesh_repair 与四个包） | 3,751 |
| 测试文件 | 12 |
| 测试用例 | 150（4 条第三档需 `TETGEN`，未设置时跳过；原生测试在 Windows 上实际执行） |
| 静态检查 | ruff，全绿 |
| CI | Python 3.11 / 3.12 矩阵，lint + 忽略规则自检 + 全量测试 |
| 原生后端 | Windows 原生 `.exe`（vcpkg CGAL 6.1 / OCCT 7.9.2 / Geogram），10 个工具，WSL 回退保留 |
| 表面保真度 | `[repair_policy].max_deviation = 1e-4`（按包围盒最长边归一化） |
