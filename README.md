# 网格修复 Agent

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

## 模型规划

在本地的 `config.local.toml` 中添加示例配置里的 `[repair_agent]` 表，也可以用 `--config` 指定文件。填写 `base_url`、`model`、`api_key` 后启用兼容 Chat Completions 的模型。配置模板中的三项均留空，默认使用本地规则。模型接收诊断指标、候选工具和近期执行摘要，用于排序修复动作。模型超时或返回无效计划时回退到本地规则。SQLite 的 `plans` 表记录动作顺序、来源和理由。

同时配置 `[repair_agent]` 和 `[execution_agent]` 会启用双模型模式。两个角色都通过 LangChain 的 `ChatOpenAI` 接入兼容 Chat Completions 的服务。两者可以分别设置 `provider = "deepseek"`，也可以让从 Agent 设置 `provider = "repair_agent"` 复用 Planner 的连接和令牌，并按需覆盖模型。Planner 基于当前快照的诊断证据给出原因和修复计划。从 Agent 审阅并选择一个计划内工具，通过 MCP 执行后，把实际结果和剩余问题反馈给 Planner。未达标时继续规划，直到通过验收、无适用工具或用完预算。历史案例在此模式下只作为建议提供给 Planner。模型连接错误和其他可重试错误会在角色预算内退避重试一次。Planner 输出持续不合法时，使用现有规则列出候选工具，仍由 Executor 授权。若 API 持续不可用，或 Executor 无法给出合法授权，运行保留最佳快照并返回 `needs_review`。运行日志的 `agent_events` 记录诊断、计划、执行决策与反馈，模型调用计数和有效回复计数分别显示。

Planner 可用当前安装的原生算子编写最多三步的 MCP 扩展配方。边界环、可填边界环、同壳和跨壳的相交样本数以及拓扑前置条件会随当前快照提供。隔离 worker 试跑整个配方，任一步出错时把算子名称和错误返回给 Planner。只有独立验收显示缺陷有改善且没有新增缺陷，配方才注册到当前快照的工具列表，供 Executor 审阅。

双模型模式下，Planner 发现能力缺口时可在计划中添加 `extension`，例如 `{"steps":[{"op":"weld_boundary_vertices","tolerance":0.000001}]}`。每次运行最多提议三次，每个配方最多包含三个预定义几何算子。距离容差按网格包围盒最长边归一化。系统给配方分配带版本的 `ext_*` 工具名，在独立 MCP 进程中试跑。只有至少一项缺陷数减少、其余缺陷数均未增加并通过面片数量检查时，才将工具加入该快照的候选列表。执行 Agent 授权后，搜索图使用已验证的输出继续修复和验收。试跑失败的原因会反馈给 Planner。`extension_registered` 和 `extension_rejected` 事件记录配方校验过程。扩展仅在当前运行的原输入快照上可用。成功用过的配方随案例保存，版本兼容时可作为历史提示供 Planner 重新提议，并在新快照上重新验证。

对于绕向一致、边界环唯一的重叠水平底面，Planner 可依据 `planar_base_caps` 提议 `retriangulate_planar_base`。该算子保留边界边、顶点坐标及面片总数，候选仍按原验收标准检查。规划时以工具运行前后的几何计数为准。Planner 遇到无效 JSON、模型连接失败或临时 HTTP 错误时，在调用预算内重试一次，并记录异常和重试决定。

对于底面以上的重叠水平补片，ReAct Planner 会收到 `horizontal_overlap_patches` 中的面索引、高度和面片数量，可自行生成带 `retriangulate_horizontal_patch` 的工具配方。该算子有同样的几何保留约束，需要通过独立试跑才能进入候选工具列表。若当前快照已有匹配证据且 Planner 返回空计划，在预算允许时会收到一次重新评估提示。省钱模式仍只自动修复底面。

当现有平面工具没有匹配、当前快照仍有自交时，Planner 可依据 `surface_program_patches` 生成 `extension.program`。程序由 4–10 条有类型的几何指令组成，可以选择受影响的共面补片、提取定向边界、重新三角化、合并互不重叠的补片修改，再写回相应面。补片可处于水平、竖直或倾斜平面。程序只处理匹配条件的快照，沿用扩展的隔离试跑、缺陷计数门槛和 Executor 授权。成功程序随案例入库，后续快照上需重新验证。

程序试跑会区分未选到补片、无法提取边界、重剖分未通过局部验证及多分支编辑冲突。Planner 可根据具体失败原因修改程序并在同一快照上重试，重试共用模型与扩展提议预算。

### 批量节省调用与费用统计

有大量同类建筑时，可加 `--economy`，也可在批跑配置中设置 `[repair_policy] economy = true`。该模式先试几何证据明确的绕向修正，以及单壳重叠底面的重剖分。候选通过原验收后可直接输出。若未达到目标，唯一的后续修复路线是 ReAct。Planner 会收到本地尝试记录和几何检测结果，历史案例作为提示，Executor 继续审阅工具调用。仅配置 `[repair_agent]` 时，Executor 复用 Planner 的模型连接。没有配置 Planner 或已用完修复工具预算时，保留最佳快照并返回 `needs_review`，原因记录在 `economy_fallback`。省钱模式的模型分支用实测缺陷差值反馈，省去专门复述验收结果的模型调用。

双模型 Planner 采用 LangGraph 的 ReAct 循环。先发送精简诊断。需要明细时，LangGraph `ToolNode` 执行只读 `inspect_regions`，一次取回当前快照至多四个局部区域，再由 Planner 规划。每次快照规划最多两次观察，并计入同一 Planner 模型调用预算。修复动作由 Executor 审阅，执行后由几何验收器检查。

运行 JSON 的 `model_usage` 和 SQLite 的 `run_model_usage` 表记录按角色、模型及单次请求统计的输入、缓存命中、输出和推理 token。按实际套餐填写 `[repair_agent.pricing]` 和 `[execution_agent.pricing]`，单位为每百万 token 的美元价格。`cost_usd` 是按配置估算的总额。定价或服务端用量缺失时，该字段为 `null`，`known_cost_usd` 保留有依据的部分。历史日志无法补出当时未记录的 token。使用 `python -m storage.cost_report` 逐行汇总默认库，或用 `--store <批跑目录>` 汇总指定库。

规划前，LangGraph 先定位当前快照中的边界、非流形边、面朝向冲突、重复或退化面，以及有代表性的自交面片对，再分析各区域的证据与可能原因。`analyses` 表按节点记录面索引、边端点、归一化包围盒和推断依据。历史路线重放也会在执行前重新检查局部证据。完全重合的开边优先考虑焊接，补小孔只处理没有重合开边、方向一致的三角或四边闭环。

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
| `cgal_fill_holes` | 对方向一致且没有重合接缝的独立闭环补面。`PMP::triangulate_hole` 本身不限环长，代码只保留 4096 条边的兜底上限——此前 64 条边的限制是本项目自己加的，会把真实模型的洞全部跳过。 |
| `cgal_duplicate_nonmanifold` | 复制被两个以上面共享的边与顶点，让每片面各自的拓扑独立，从而把非流形曲面拆成多张流形片。保留原始顶点坐标，拆分处会出现边界边。 |
| `cgal_remove_self_intersections` | 沿自交曲线切开曲面并重建受影响的面片，是唯一能消解非共面自交的工具。要求闭合、边流形且朝向一致；CGAL 将其标为 experimental，可能改变亏格，且不保证完全清零。 |
| `geogram_repair` | 近重合点焊接、移除重复面和修复局部拓扑。合并容差为包围盒最大跨度的 `1e-7`。 |
| `occ_sew_faces` | 将三角面构造成平面 BRep 面并缝合近重合边。缝合容差为包围盒最大跨度的 `2e-6`。 |
| `occ_shape_fix` | 修复缝合后的 BRep、合并共面区域并重新三角化，允许边界缝合改变原有三角形分割。验证 BRep 和两向表面偏差，可在扩展配方中使用。 |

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
