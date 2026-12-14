# 自进化脏几何修复 Agent

需要 Python 3.11 或更新版本。修复、BGE-M3 和城市网格工作流的 Python 依赖统一在 `requirements.txt`，建议在独立环境中安装。自交检测使用 libigl 的 AABB 实现和精确谓词，绕向修正及小孔三角化使用 Trimesh，连通分量使用 SciPy。

```powershell
uv venv
uv pip install -r requirements.txt
.\.venv\Scripts\python -m mesh_repair input.obj --out repaired.ply
.\.venv\Scripts\python -m mesh_repair input.obj --out repaired.stl --target 3 --tetgen "C:\tools\tetgen.exe"
```

输入由 meshio 读取，支持其可读取且含线性三角形、四边形或多边形的面网格。修复和输出使用三角面。可输出 OBJ、STL、PLY、OFF、VTK、VTU 和 Gmsh MSH。输出保留几何，输入中的材质、分组和字段会报告为未转移。

默认目标为第二档。第一档要求水密、无自交、无反向边和无开边。水密按边界闭合判断。只有一个邻面的边是开边，两个邻面沿共享边方向相同时计为反向边。第二档另外要求无连接三个及以上面的边。两档都拒绝空网格、退化面和重复面。第三档在第二档基础上要求指定的 TetGen 二进制以 `-p` 返回成功并生成非空四面体网格。最终输出始终是面网格，且导出后重新读取验收。

精确自交谓词可能改变临界接触的相交对数。验收版本为 `surface-v2-libigl`，历史审计保留原版本与计数，旧验收版本的案例需要以当前验收器复验后才能进入当前案例库。

档位只判定拓扑，因此一个把表面整体重采样或体素化的"修复"也能达到第二档。所以每个快照还会与本次运行的原始输入比较表面偏差：两侧各取两万个面积加权采样点，用 libigl 的精确点到三角形距离计算，并按输入包围盒最长边归一化。只看一个方向会误伤正常操作——补洞只增加表面（修复→输入变大），相交壳并集只删除内部表面（输入→修复变大）——因此判据取两个方向的较小值，它只在表面被整体替换时才会变大。默认上限 `[repair_policy].max_deviation = 1e-4`；实测重连、定向、补洞、并集都低于 `1e-12`，而把顶点量化到 1/20 已达 `5.5e-4`。导出前会对重新读入的文件再查一次，超限即拒绝发布。

主 Agent 根据诊断选择动作，从 Agent 通过 MCP 调用隔离的本地工具进程。同一次运行复用同一个工具进程，避免每次调用都重新加载解释器和几何依赖；工具自身报错不影响该进程，只有传输失败才会重建。当前工具覆盖清理、定向、小孔填补、移除挂片、Manifold 合并和相交封闭分量并集。并集将相交的外向封闭分量视为同一个实体。自交检测使用浮点几何与按包围盒归一化的容差。复杂的单壳自交、大孔和需要保留属性的修复仍需要后续工具。

命令行入口 `main.py` 和 `mesh_repair.py` 位于仓库根目录，其他源码按职责归档。

- `agents/` 放置 LangGraph 工作流、模型规划和 MCP 执行 Agent。
- `geometry/` 放置网格表示、meshio 导入、几何验收和 TetGen 校验。
- `mcp_servers/` 放置 MCP 服务和清理、补孔、Manifold 等修复工具。
- `storage/` 放置网格快照、SQLite 运行日志、成功案例检索和快照清理。
- `tests/` 放置验收、回溯、MCP 和模型规划的回归测试。

工程根目录的 `logs/` 统一管理日志，默认 SQLite 审计和案例库为 `logs/repair.sqlite3`，网格快照仍在 `.mesh-repair/objects/`。`--log-dir` 可更改日志目录，`--store` 可为特定批次指定独立的 SQLite 库和快照目录。从历史专用库的节点恢复时，仍用 `--store` 指定原来的目录。

每次 CLI 修复结束后，`logs/runs/<run_id>.json` 保存运行摘要、快照节点、工具耗时、规划和局部分析，包括未达标、失败和中止的运行。终端报告提供 `run_log` 和 `journal` 路径。历史批跑的日志和 SQLite 备份集中在 `logs/archive/`。修复过程中，快照节点仍逐步提交到 SQLite。

```powershell
.\.venv\Scripts\python -m mesh_repair --from-node 12 --out alternative.obj
```

快照按内容寻址保存在 `.mesh-repair/objects/`，一次运行的所有中间快照都会留下，批量运行会持续增长。`python -m storage.retention` 按窗口清理：`--keep-runs N` 保护最近 N 次运行引用到的全部快照，`--keep-days D` 保护在 D 天内启动的运行；两者可同时给出，任一窗口保护即不删。记录启动时间之前建立的旧库没有该字段，这些运行按"年龄未知"处理并一并保护。其余快照（含中断运行留下的、没有节点引用的孤儿文件）成为删除候选，按所属运行由旧到新排序；`--max-bytes` 可在此基础上继续删到指定字节数，达标即停。默认只输出报告，加 `--apply` 才真正删除。审计库中的行不会改动，被清理运行的历史记录仍然可查，但不能再从这些节点恢复网格。内容寻址让多次运行共用同一份快照，只要仍有被保留的运行引用它就不会删除。

审计库里没有任何运行记录时工具拒绝执行，避免把属于另一个库的快照当作孤儿全部删掉；确实要清理这种无审计目录（例如早期批跑留下的临时 `--store`），显式加 `--allow-unaudited`。`--scan DIR` 会递归找出 DIR 下所有 `objects/` 目录逐个处理，用于一次性清理历史批跑的多个 store。

```powershell
# 单个 store。--database 缺省为 <store>/repair.sqlite3；默认布局的库在 logs/ 下。
.\.venv\Scripts\python -m storage.retention --store .mesh-repair --keep-runs 20 --max-bytes 5000000000
.\.venv\Scripts\python -m storage.retention --store .mesh-repair --database logs\repair.sqlite3 --keep-days 30

# 确认报告无误后再删除
.\.venv\Scripts\python -m storage.retention --store .mesh-repair --keep-runs 20 --apply

# 批量清理历史批跑目录
.\.venv\Scripts\python -m storage.retention --scan .mesh-repair --keep-runs 5 --apply
```

只有通过目标档并成功导出的修复轨迹才有资格入库。若同一 SQLite 案例库中已有验收档位相同或更高、修复步骤和版本相同、根因和拓扑特征相同，且几何指纹余弦相似度至少为 0.995 的案例，本次只保留审计，并在 `case_admission` 中记录代表案例。相似案例不会新增向量。检索按目标档和工具版本筛选，修复结果由当前输入重新验收。退出码 `0` 表示通过并已导出，`2` 表示搜索未达到目标，`1` 表示读写或执行错误。

`[rag].enabled = true` 会启用 BGE-M3。Agent 通过 Sentence Transformers 将诊断和根因摘要编码成 1024 维向量，并保存到 SQLite 的 `case_embeddings` 表。检索按验收版本、档位、工具版本和几何缺陷筛选，再批量读取向量并用 `semantic_weight` 混合余弦分数。兼容案例缺少当前版向量时会补算。模型目录相对于配置文件解析，权重只从本地读取；把配置复制到别处而模型仍留在原仓库时，相对路径会失效。使用 `[rag].python_executable` 时，该解释器也需要安装 Sentence Transformers。缺少依赖或模型加载失败时会退回几何检索，原因写入运行日志的 `rag` 字段；报告的 `rag_weights_missing` 与 `warnings` 会在运行前就指出权重缺失，不必等到第一次编码。

```powershell
uv pip install -r requirements.txt --torch-backend cpu
```

使用 GPU 时可安装对应 CUDA 的 PyTorch，并将 `[rag].device` 设为 `cuda` 或 `auto`。当前 CUDA 不可用时，在 CPU 上执行。

如 BGE-M3 的依赖已经安装在另一个环境，可通过 `[rag].python_executable` 指定该环境的 Python 路径。嵌入计算在独立本地进程运行。

## 架构

### 修复流程

```mermaid
flowchart TD
    I["输入网格<br/>meshio → 三角面"] --> S["内容寻址快照<br/>+ SQLite 审计"]
    S --> D["诊断 + 局部证据<br/>inspect / localize"]
    D --> Q{"economy?"}
    Q -->|是| E["本地规则<br/>绕向修正 / 底面重剖分"]
    Q -->|否| P["Planner（LLM）<br/>计划 / 观察 / 扩展"]
    E -->|达标| V["独立验收<br/>档位 + 保真度"]
    E -->|未达标| P
    P -->|inspect_regions| O["只读观察"]
    O --> P
    P -->|extension 提议| X["隔离试跑<br/>独立 MCP worker"]
    X -->|失败原因| P
    X -->|通过 → 注册 ext_*| A["Executor（LLM）<br/>审批一个动作"]
    P -->|计划内动作| A
    A --> T["MCP 工具<br/>builtin / CGAL / Geogram<br/>OCCT / ext_*"]
    T --> N["新快照<br/>实测缺陷变化"]
    N --> V
    N -->|未达标| P
    V -->|达标| Z["导出 → 重读复验"]
    V -->|未达标且无候选<br/>或预算耗尽| B["保留最佳快照<br/>needs_review"]
```

每次工具调用后都会重新诊断并写入新节点；分支搜索（LangGraph 状态机）可在旧快照上继续尝试其他候选。

### LangGraph 节点与路由

```mermaid
flowchart TD
    S((START)) --> ECO{"economy?"}
    ECO -->|是| TE["try_economy"]
    ECO -->|否| RC["replay_cases"]
    TE -->|胜出| E((END))
    TE -->|未胜出| ER["enter_react"]
    ER -->|economy_route 为 react| RC
    ER -->|否则| E
    RC -->|胜出| E
    RC -->|未胜出| SS["select_snapshot"]
    SS -->|frontier 为空| E
    SS -->|选到快照| LD["locate_defects"]
    LD --> AD["analyze_defects"]
    AD --> PS["plan_snapshot"]
    PS -->|halt| E
    PS -->|inspection_request| OP["observe_plan"]
    OP --> PS
    PS -->|有待执行动作| DP["dispatch_plan"]
    DP -->|halt| E
    DP --> ED["execute_dispatch"]
    ED --> RF["return_feedback"]
    RF -->|winner| E
    RF -->|继续| SS
    PS -->|无动作| SS
```

双模型模式经过 `dispatch_plan → execute_dispatch → return_feedback`；规则模式或只配置 Planner 时，`plan_snapshot` 产出有序动作，由 `execute_action` 逐个执行。`select_snapshot` 按优先级从前沿队列取快照，没有可用分支或预算耗尽即结束并保留最佳快照。

### 一轮修复的协作时序

```mermaid
sequenceDiagram
    participant P as Planner LLM
    participant C as 控制器 LangGraph
    participant E as Executor LLM
    participant M as MCP worker
    participant V as 独立验收
    P->>C: 计划：动作列表 / inspect / extension
    opt 需要区域证据
        C->>C: inspect_regions 只读观察（最多 8 个区域）
        C-->>P: 区域观察
    end
    opt 提议扩展
        C->>M: 隔离试跑（独立 MCP worker）
        M-->>C: 输出快照或失败原因
        C->>V: 诊断 + 保真度
        V-->>C: 通过则注册 ext_*
    end
    C->>E: 计划 + proposed_tools
    E-->>C: 选用一个动作，或退回计划
    C->>M: call_tool(action, artifact)
    M-->>C: 新快照 artifact
    C->>V: 验收：档位 + 保真度
    V-->>C: 新节点与实测缺陷差值
    C-->>P: 反馈 + 剩余预算 + 当前最佳快照
```

### 验收与发布门槛

```mermaid
flowchart TD
    N["候选快照"] --> D["inspect：拓扑缺陷计数"]
    D --> T["档位<br/>0 有缺陷<br/>1 水密、<br/>无自交/反向/开边<br/>2 + 无非流形边<br/>3 + TetGen 校验"]
    T -->|未达目标档| C["继续搜索"]
    T -->|达到目标档| F{"保真度 agreement_max<br/>≤ 阈值<br/>（改写动作放宽到 5e-2）"}
    F -->|超限| C
    F -->|通过| W["胜出 → 导出"]
    W --> R["重新读入文件 + 复验"]
    R -->|超限| X["拒绝发布"]
    R -->|通过| O["accepted"]
```

### 进程与工具执行

```mermaid
flowchart LR
    subgraph PROC["本机修复进程（Python）"]
        RUN["RepairRun 控制器"]
        EXEA["ExecutionAgent<br/>MCP 客户端"]
        RUN --> EXEA
    end
    EXEA -->|"同一次运行复用<br/>一个 stdio 会话"| W["mcp_servers.worker<br/>内置工具 +<br/>discover_native 的算子"]
    W -->|"subprocess / WSL"| NAT["CGAL · Geogram · OCCT<br/>可执行文件"]
    EXEA -->|"每次试跑新起<br/>隔离 worker"| EW["mcp_servers.<br/>extension_worker<br/>配方 / 表面程序 / 源码"]
    EW -->|"配方内的原生步骤"| NAT
    EW -->|"源码工具：隔离容器"| SB["Docker 容器<br/>无网络 · 只读<br/>· 非 root · 限额"]
```

MCP 客户端只通过 stdio 与 worker 通信；正式执行复用同一次运行启动的 worker，传输失败才重建会话。扩展试跑每次新起 `extension_worker`，源码工具的容器在其中启动。

### 快照与分支搜索

```mermaid
flowchart TD
    R["root 快照<br/>缺陷计数 · 轨迹为空"] --> N1["节点 2 · 动作 A<br/>新快照 · 实测差值"]
    R --> N2["节点 3 · 动作 B<br/>新快照 · 实测差值"]
    N1 --> N3["节点 4 · 动作 C<br/>新快照 · 实测差值"]
    N2 -->|"同一（快照, 动作）<br/>已尝试或被拒"| SK["跳过，不重复执行"]
    N1 -->|"未达标"| FR["前沿队列<br/>按 priority 排序"]
    N2 --> FR
    N3 --> FR
    FR -->|"select_snapshot<br/>取最优"| N2
    N1 -->|"达标"| WIN["winner → 导出"]
    R -.-> STORE["objects/ 内容寻址快照<br/>文件名 = SHA-256"]
    N1 -.-> STORE
```

每个候选保存快照、父节点、动作、轨迹与验收结果；`priority` 依次比较档位、自交、非流形、开边、反向、退化+重复与轨迹长度。相同 `(快照, 动作)` 不重复执行；`--from-node` 可基于历史节点的快照另起一个运行（`runs.source_run/source_node`）。

### 审计与数据模型

```mermaid
erDiagram
    runs ||--o{ nodes : "run_id"
    runs ||--o{ plans : "run_id"
    runs ||--o{ agent_events : "run_id"
    runs ||--o| cases : "run_id"
    runs ||--o| case_profiles : "run_id"
    runs ||--o{ case_embeddings : "run_id"
    runs ||--o| run_model_usage : "run_id"
    nodes ||--o{ plans : "node_id"
    nodes ||--o| analyses : "node_id"
    tool_candidates ||--o{ tool_origins : "candidate"
    tool_candidates ||--o{ tool_evaluations : "candidate"
    tool_candidates ||--o{ tool_releases : "candidate"
    tool_evaluations ||--o{ tool_holdouts : "evaluation"
    tool_heads ||--|| tool_releases : "release"

    runs {
        TEXT id PK
        TEXT status
        INTEGER target
        INTEGER winner
    }
    nodes {
        INTEGER id PK
        TEXT run_id
        INTEGER parent
        TEXT artifact
        TEXT action
        TEXT status
    }
    cases {
        TEXT run_id PK
        INTEGER tier
        TEXT trace
        TEXT validator
    }
    tool_candidates {
        TEXT id PK
        TEXT name
        TEXT version
        TEXT extension
    }
    tool_releases {
        INTEGER id PK
        TEXT candidate
        INTEGER previous
        INTEGER evaluation
    }
    tool_heads {
        TEXT family PK
        INTEGER release
    }
```

`nodes.artifact` 指向 `.mesh-repair/objects/` 下按 SHA-256 命名的 NPZ 快照；`plans`/`analyses`/`agent_events` 按节点和运行记录审计；`cases`/`case_profiles`/`case_embeddings` 保存可检索的成功案例；`tool_*` 表管理候选工具、留出网格、评估、发布版本与回滚。

## 模型规划

在本地的 `config.local.toml` 中添加示例配置里的 `[repair_agent]` 表，也可以用 `--config` 指定文件。填写 `base_url`、`model`、`api_key` 后启用兼容 Chat Completions 的模型。配置模板中的三项均留空，默认使用本地规则。模型接收诊断指标、候选工具和近期执行摘要，用于排序修复动作；工具上下文只带当前快照可用的候选工具，已发布工具与案例配方中的源码工具用 `candidate_id` 引用、不重复携带源码。模型超时或返回无效计划时回退到本地规则。SQLite 的 `plans` 表记录动作顺序、来源和理由。

同时配置 `[repair_agent]` 和 `[execution_agent]` 会启用双模型模式。两个角色都通过 LangChain 的 `ChatOpenAI` 接入兼容 Chat Completions 的服务。两者可以分别设置 `provider = "deepseek"`，也可以让从 Agent 设置 `provider = "repair_agent"` 复用 Planner 的连接和令牌，并按需覆盖模型。Planner 基于当前快照的诊断证据给出原因和修复计划。从 Agent 审阅并选择一个计划内工具，通过 MCP 执行后，把实际结果和剩余问题反馈给 Planner。未达标时继续规划，直到通过验收、无适用工具或用完预算。预算用尽时，如果该角色的最佳快照自上次续批（或运行开始）以来按优先级严格变好（档位提高或同档缺陷数下降），可按 `extra_calls` 再批一组调用、最多 `extra_grants` 次；两个角色各自计数。历史案例在此模式下只作为建议提供给 Planner。模型连接错误和其他可重试错误会在角色预算内退避重试一次。Planner 输出持续不合法时，使用现有规则列出候选工具，仍由 Executor 授权。若 API 持续不可用，或 Executor 无法给出合法授权，运行保留最佳快照并返回 `needs_review`。运行日志的 `agent_events` 记录诊断、计划、执行决策与反馈，模型调用计数和有效回复计数分别显示，续批记为 `budget_grant` 事件。

Planner 可用内置几何算子和当前安装的原生算子编写最多五步的 MCP 扩展配方。可组合的内置算子包括小孔填补、挂片移除、Manifold 转换和相交封闭分量并集。边界环、可填边界环、同壳和跨壳的相交样本数以及拓扑前置条件会随当前快照提供。分量并集会在它实际接收的中间网格上检查跨壳相交证据，仍要求各分量闭合、绕向一致且朝外。隔离 worker 试跑整个配方，任一步出错时把算子名称和错误返回给 Planner。只有独立验收显示缺陷有改善且没有新增缺陷，配方才注册到当前快照的工具列表，供 Executor 审阅。

双模型模式下，Planner 发现能力缺口时可在计划中添加 `extension`，例如 `{"steps":[{"op":"weld_boundary_vertices","tolerance":0.000001}]}`。每次运行最多提议三次，配方内的算子须互不相同。距离容差按网格包围盒最长边归一化。系统给配方分配带版本的 `ext_*` 工具名，在独立 MCP 进程中试跑。面片数量检查会记录各步骤的减面量，经验证的挂片移除可计入允许的减面量。布尔并集的减面还要求输出拓扑达到二档，且新外表面与输入表面符合距离限制。执行 Agent 授权后，搜索图使用已验证的输出继续修复和验收。`extension_registered` 和 `extension_rejected` 事件记录配方校验过程和失败原因。MCP 注册绑定本次试跑所用的快照。跨运行推荐由工具晋升流程控制。

对于绕向一致、边界环唯一的重叠水平底面，Planner 可依据 `planar_base_caps` 提议 `retriangulate_planar_base`。该算子保留边界边、顶点坐标及面片总数，候选仍按原验收标准检查。规划时以工具运行前后的几何计数为准。Planner 遇到无效 JSON、模型连接失败或临时 HTTP 错误时，在调用预算内重试一次，并记录异常和重试决定。

对于底面以上的重叠水平补片，ReAct Planner 会收到 `horizontal_overlap_patches` 中的面索引、高度和面片数量，可自行生成带 `retriangulate_horizontal_patch` 的工具配方。该算子有同样的几何保留约束，需要通过独立试跑才能进入候选工具列表。若当前快照已有匹配证据且 Planner 返回空计划，在预算允许时会收到一次重新评估提示。省钱模式仍只自动修复底面。

当现有平面工具没有匹配、当前快照仍有自交时，Planner 可依据 `surface_program_patches` 生成 `extension.program`。程序由 4–10 条有类型的几何指令组成，可以选择受影响的共面补片、提取定向边界、重新三角化、合并互不重叠的补片修改，再写回相应面。补片可处于水平、竖直或倾斜平面。程序只处理匹配条件的快照，沿用扩展的隔离试跑、缺陷计数门槛和 Executor 授权。成功程序随案例入库，后续快照上需重新验证。

程序试跑会区分未选到补片、无法提取边界、重剖分未通过局部验证及多分支编辑冲突。Planner 可根据具体失败原因修改程序并在同一快照上重试，重试共用模型与扩展提议预算。

### 可用工具如何下发给模型

MCP 服务器（`mcp_servers/worker.py`）注册的工具不会把 schema 直接交给 LLM：它们只由 Python 侧的 MCP 客户端通过 `session.call_tool` 调用。每次请求里，控制器按当前快照把可用工具写进上下文：

- Planner 的 `candidate_tools`：按当前缺陷和局部证据、工具自身前置条件、本机已安装且声明的原生算子、本次已注册扩展筛出，并去掉本快照上已尝试或被拒绝的动作。例如有开边才给 `fill_small_holes`、`cgal_fill_holes`、`occ_sew_faces`；有自交才给 `cgal_remove_self_intersections` 与 `cgal_rebuild_intersection_patch`（后者要求同壳相交证据）；有非流形边才给 `cgal_duplicate_nonmanifold`；有 T 型接缝才给 `align_t_junction_seams`。
- Executor 的 `proposed_tools`：只包含计划里列出的动作。
- 来源包括内置工具的 `TOOL_DESCRIPTIONS`、`NATIVE_SPECS` 中声明并在本机发现的算子（部分算子还要求 worker 在 `--capabilities` 中声明）、本次试跑通过注册的扩展，以及工具库中已发布的 `validated_tool_versions`（最多 3 条；源码工具只给元数据，用 `candidate_id` 复用）。
- `extension_operators` 列出可写进配方的已安装算子；模型仍可自由提议新扩展。

上下文还带有剩余工具调用、剩余模型调用、剩余观察次数和剩余扩展提议次数。`inspect` 观察请求接受 `kind` 与 `region_ids` 并用，拒绝时会说明具体原因（例如未知 kind 列出可用类型、观察预算已用尽），并进入下一轮的 `previous_request_error`。

```mermaid
flowchart LR
    DEF["当前快照：<br/>缺陷 + 局部证据"] --> FIL["eligible_actions<br/>缺陷 / 前置条件<br/>已安装 / 未尝试"]
    NAT["NATIVE_SPECS<br/>discover_native：<br/>二进制 +<br/>--capabilities"] --> FIL
    EXT["本次注册的 ext_*"] --> FIL
    FIL --> CTX["Planner 上下文<br/>candidate_tools /<br/>extension_operators"]
    CTX --> P["Planner（LLM）"]
    P --> ECTX["Executor 上下文<br/>proposed_tools"]
    ECTX --> C["MCP 客户端<br/>session.call_tool"]
    C --> W["MCP worker<br/>工具 schema<br/>只在 Python 侧"]
    W --> NR["新快照 + 实测反馈"]
    NR --> DEF
```

### 生成工具的评估和发布

「生成 → 试跑 → 留出评估 → 晋升/回滚」构成项目的工具自进化机制。

Planner 生成的配方、补片程序和源码工具通过当前快照试跑后，自动进入 SQLite 工具候选库。`extension_registered` 日志带有 `tool_candidate_id`，SQLite 同时保存开发输入、试跑快照的几何指纹和工具版本。包含 `seed_face` 的配方绑定当前面索引，仅用于该快照。

从未用于开发或评估同系列工具的网格中选至少三个。每个网格都要匹配候选的缺陷与根因特征。以下命令默认使用 `logs/repair.sqlite3`，修复使用 `--store` 时给试验命令加 `--db <store目录>/repair.sqlite3`。

```powershell
python -m storage.tool_trials list
python -m storage.tool_trials evaluate <候选ID> holdout-a.obj holdout-b.obj holdout-c.obj
python -m storage.tool_trials history <候选ID>
python -m storage.tool_trials rollback <已发布候选ID>
```

`evaluate` 对每个输入使用同样的工具预算，分别跑候选优先与对照路线。对照优先使用同系列的已发布版本，无版本时使用规则搜索。两组都走真实 MCP、二档验收、表面保真度检查和导出复检，模型调用量为零。自动晋升要求候选工具参与并修复至少一个对照组未达标的网格，同时对照组已达标的网格全部继续达标。复验当前版本时，对照为上一发布版本或规则搜索，测出退化就自动回退。手动回滚同样保留审计记录。出现 MCP 执行异常时，本轮评估中止。历史会保存逐网格的结果、实际工具调用数、耗时、模型用量和验收指标。源码评估读取同样的 `[source_tools].image` 配置。

后续 Planner 仅收到对当前快照匹配且依赖版本兼容的已发布配方，跨运行案例提示也遵循这道门槛。Planner 重新提议配方时，仍会在新快照上通过 MCP 试跑，再交由 Executor 审阅。

```mermaid
flowchart LR
    P["Planner 提议<br/>配方 / 表面程序 / 源码"] --> T["隔离试跑<br/>独立 MCP worker"]
    T -->|缺陷改善且无新增| R["注册 ext_*<br/>绑定当前快照"]
    T -->|失败原因| P
    R --> CAT["SQLite 工具候选库<br/>版本 · 缺陷范围 · 指纹"]
    CAT -->|至少 3 个独立留出网格| EV["配对评估<br/>候选 vs 基线 · 0 token"]
    EV -->|有新达标且无退化| PRO["晋升为发布版本"]
    EV -->|退化| RB["自动回滚"]
    PRO --> CTX["跨运行上下文<br/>validated_tool_versions<br/>源码工具用 candidate_id"]
    CTX --> P
```

### 批量节省调用与费用统计

有大量同类建筑时，可加 `--economy`，也可在批跑配置中设置 `[repair_policy] economy = true`。该模式先试几何证据明确的绕向修正，以及单壳重叠底面的重剖分。候选通过原验收后可直接输出。若未达到目标，唯一的后续修复路线是 ReAct。Planner 会收到本地尝试记录和几何检测结果，历史案例作为提示，Executor 继续审阅工具调用。仅配置 `[repair_agent]` 时，Executor 复用 Planner 的模型连接。没有配置 Planner 或已用完修复工具预算时，保留最佳快照并返回 `needs_review`，原因记录在 `economy_fallback`。省钱模式的模型分支用实测缺陷差值反馈，省去专门复述验收结果的模型调用。

双模型 Planner 采用 LangGraph 的 ReAct 循环。先发送精简诊断。需要明细时，LangGraph `ToolNode` 执行只读 `inspect_regions`，一次取回当前快照至多八个局部区域，再由 Planner 规划。每次快照规划最多两次观察，并计入同一 Planner 模型调用预算。修复动作由 Executor 审阅，执行后由几何验收器检查。

运行 JSON 的 `model_usage` 和 SQLite 的 `run_model_usage` 表记录按角色、模型及单次请求统计的输入、缓存命中、输出和推理 token。按实际套餐填写 `[repair_agent.pricing]` 和 `[execution_agent.pricing]`，单位为每百万 token 的美元价格。`cost_usd` 是按配置估算的总额。定价或服务端用量缺失时，该字段为 `null`，`known_cost_usd` 保留有依据的部分。历史日志无法补出当时未记录的 token。使用 `python -m storage.cost_report` 逐行汇总默认库，或用 `--store <批跑目录>` 汇总指定库。

规划前，LangGraph 先定位当前快照中的边界、非流形边、面朝向冲突、重复或退化面，以及有代表性的自交面片对，再分析各区域的证据与可能原因。`analyses` 表按节点记录面索引、边端点、归一化包围盒和推断依据。自交区域还附带相交线段端点与长度、两个面顶点到对侧平面的有符号距离、共享顶点、最近顶点对，以及接触类别 `crossing` / `point` / `coplanar`；一次只读观察最多返回 8 个区域，每个快照最多 2 次。历史路线重放也会在执行前重新检查局部证据。完全重合的开边优先考虑焊接，补小孔只处理没有重合开边、方向一致的三角或四边闭环。

## CGAL、Geogram 和 OCCT

原生工具属于可选依赖。默认从仓库下的 `.mesh-repair/native/bin` 发现已经构建的 worker，也可以用 `--native-dir` 指定目录。Windows 优先使用同名 `.exe`，也支持在 WSL 的标准 `/mnt/<盘符>` 挂载下启动 Linux worker。可用 `--native-wsl` 指定发行版。运行报告中的 `native_tools` 列出已发现的工具。每个 worker 通过独立进程调用，候选结果仍由原验收器检查。

在 Windows 上可以直接用 vcpkg 安装的 CGAL、Geogram 和 OCCT 编译出 `.exe`，不需要 WSL：

```powershell
# 需要已安装 Visual Studio 的 C++ 工作负载；默认 vcpkg 在 D:\dev\vcpkg
& .\mcp_servers\native\build-windows.bat
```

脚本调用 `vcvars64`，以 vcpkg 工具链配置 CMake，编译三个 worker 并把 `.exe` 与运行期 DLL 复制到 `.mesh-repair/native/bin`。已验证的组合是 vcpkg `cgal 6.1`、`opencascade 7.9.2`、`geogram`（Boost 1.89 / Eigen / GMP / MPFR / TBB 由其带入）。

| 工具 | 适用场景 |
|---|---|
| `cgal_repair_soup` | 清理面片汤、统一朝向和缝合重合边界。 |
| `cgal_orient_soup` | 单独调用 CGAL 统一面片汤绕向。保留三角面数量，非流形连接处可能复制顶点。可作为后续缝合的前置步骤。 |
| `cgal_stitch_borders` | 单独调用 CGAL 缝合几何位置完全重合、方向相反的边界。输入须能构成绕向一致的多边形网格，输出保留三角面数量。 |
| `cgal_fill_holes` | 对方向一致且没有重合接缝的独立闭环补面。`PMP::triangulate_hole` 本身不限环长，代码只保留 4096 条边的兜底上限——此前 64 条边的限制是本项目自己加的，会把真实模型的洞全部跳过。 |
| `cgal_duplicate_nonmanifold` | 复制被两个以上面共享的边与顶点，让每片面各自的拓扑独立，从而把非流形曲面拆成多张流形片。保留原始顶点坐标，拆分处会出现边界边。 |
| `cgal_remove_self_intersections` | 沿自交曲线切开曲面并重建受影响的面片，包括非共面自交。优先用于闭合、边流形且朝向一致的网格。CGAL 将其标为 experimental，可能改变曲面几何并留下自交。 |
| `cgal_rebuild_intersection_patch` | 由独立 C++ worker 按检测到的相交面对局部选区，用 CGAL 重建选区内的交叠。要求输入能构成绕向一致的边流形网格。逐项校验原开边、补片边界、锐边和选区之外的面。与已测相交面相邻的近 180° 折返可作为缺陷处理。 |
| `geogram_repair` | 近重合点焊接、移除重复面和修复局部拓扑。合并容差为包围盒最大跨度的 `1e-7`。 |
| `occ_sew_faces` | 将三角面构造成平面 BRep 面并缝合近重合边。缝合容差为包围盒最大跨度的 `2e-6`。 |
| `occ_shape_fix` | 修复缝合后的 BRep、合并共面区域并重新三角化，允许边界缝合改变原有三角形分割。验证 BRep 和两向表面偏差，可在扩展配方中使用。 |

### 逐步接入新的 C++ 算子

1. 在相应的 C++ worker 实现单一几何操作，沿用 `protocol.hpp` 的网格读写，定义几何前置条件、可预期的修改和失败信息。在 worker 的 `--capabilities` 输出中列出新操作。
2. 在 `mcp_servers/native_backend.py` 的 `NATIVE_SPECS` 添加操作名、后端和说明，新项使用 `requires_advertisement=True`。模型只会收到当前已安装 worker 支持的选项，旧二进制继续提供其已有工具。
3. MCP 服务为发现的算子注册同名工具，配方 schema 从描述表接收这些操作。需要作为独立候选直接推荐给 Planner 时，在工作流中提供对应的几何证据。每一步使用相同的快照接口，也可以把多步组合为一次隔离试跑。
4. 重新编译后检查 `--capabilities`，测试单步的几何变化、失败前置条件、配方注册和二档复验。旧 worker 也应继续通过兼容性测试。

例如面对同时有绕向冲突和精确重合缝的输入，Planner 可以分别选择 `cgal_orient_soup` 和 `cgal_stitch_borders`，观察中间结果后继续规划，或提出同样的两步 MCP 配方。部署的新 C++ 实现通过构建流程接入，Planner 在运行时选择和组合已接入的操作。

对已定位的局部相交，Planner 可提议 `{"steps":[{"op":"cgal_rebuild_intersection_patch","rings":2,"sharp_angle":60}]}`，也可在同一配方前面先加入修复拓扑的算子。邻域按中间网格的实测相交面自动选择。`rings` 的取值为 0–3，`sharp_angle` 为 20–80 度。选区过大、局部重建未减少自交或输出改变受保护的区域时，worker 会将具体原因反馈给 Planner。注册后仍走原有的 Executor 授权与独立验收。

当原生 worker 支持种子选区时，Planner 还可从当前快照的相交证据选择 `seed_face`，只尝试与该面相交的邻域。带种子的算子须是配方第一步，且面编号必须出现在当前快照的实测相交对中。拓扑改变后需要重新定位种子。

### 让 Planner 直接调用依赖库函数

本地 Linux 容器镜像可用时，双模型 Planner 可以提交 `extension.source_tool`，包含 `language`、`code` 和 `purpose`。Python 实现 `repair(points, faces)` 并返回两个 NumPy 数组。C++ 实现 `MeshData repair(const MeshData& mesh)`，使用 `protocol.hpp` 的三角网格类型。可调用镜像内安装的几何库提供的函数，新函数无需逐项登记为算子。编译和运行只在容器内发生。函数和版本取决于镜像实际安装的依赖。

```powershell
docker build -f mcp_servers/source_sandbox/Dockerfile -t mesh-repair-source:local .
```

```toml
[source_tools]
image = "mesh-repair-source:local"
```

Windows 已编译的原生 worker 继续用 MSVC 和 vcpkg。源码扩展使用本地 Docker 默认 context 和带版本协议标签的 Linux 镜像。扩展 worker 沿用 MCP 注册流程，以 `ext_*` 名称对外提供绑定当前快照的工具，并在收到 MCP 调用后把源码和快照交给容器。容器使用断网、只读根文件系统、非特权用户及临时工作目录，并限制时间、内存、进程数和输出量。生成工具的版本绑定源码和镜像 ID，成功的源码与原配方一并记录。候选还要通过缺陷计数和表面保真度检查，Executor 授权后才被采用。运行摘要中的 `source_tools` 会记录可用状态。容器不可用时，Planner 仍可使用已注册的几何算子。 [Docker 容器参数](https://docs.docker.com/reference/cli/docker/container/run/)

TetGen 用于第三档验收，是独立的可选可执行文件，不在上表中。conda-forge 的 win-64 包自带 `Library\bin\tetgen.exe`，`libtet.a` 和 `tet.lib` 只在需要链接时才有用。

```powershell
conda create -n tetgen -c conda-forge tetgen -y
.\.venv\Scripts\python -m mesh_repair input.obj --out repaired.obj --target 3 `
  --tetgen "D:\coding\python\anaconda\envs\tetgen\Library\bin\tetgen.exe"
```

`--tetgen` 接受 PATH 上的名字或绝对路径，缺省为 `tetgen`。未安装时第三档只报告 `unavailable`，第一、二档不受影响。把 `TETGEN` 环境变量指向该二进制可以让第三档的回归测试一并运行，否则对应测试自动跳过。TetGen 采用 AGPL-3.0-or-later，分发前需自行确认许可影响。

局部诊断发现一条长开边与两条方向相反、近乎共线的短开边匹配时，优先尝试内置的 `align_t_junction_seams`。它使用已有的中间顶点拆分长边相邻面，保留所有顶点坐标，并由第二档检查复验结果。

在 Linux / WSL 安装 CGAL、OCCT 的开发库，并准备带依赖的 Geogram 源码包后，从仓库目录运行。

```bash
cmake -S mcp_servers/native -B .mesh-repair/native -DCMAKE_BUILD_TYPE=Release \
  -DGEOGRAM_SOURCE=/absolute/path/to/geogram
cmake --build .mesh-repair/native --parallel 2
```

如已安装 Geogram 开发库，可以省略 `GEOGRAM_SOURCE`。如仅构建部分后端，使用 `-DBUILD_CGAL=OFF`、`-DBUILD_GEOGRAM=OFF` 或 `-DBUILD_OCCT=OFF`。补孔要求闭环，缝合要求存在可配对的边界。单壳自交和无对应边的分叉边界仍需其他修复算法。

运行回归测试。

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

需要独立可执行文件的用例会自行跳过：原生后端缺少 CGAL/Geogram/OCCT 二进制、第三档缺少 TetGen 时不会失败。CI 用 `requirements-ci.txt` 安装运行测试所需的最小依赖（不含 torch、Sentence Transformers 和城市地形相关包），在 Python 3.11 与 3.12 上跑静态检查与全量测试。

静态检查使用根目录 `pyproject.toml` 中的 Ruff 配置。

```powershell
uvx ruff check main.py mesh_repair.py agents geometry mcp_servers storage tests
```
