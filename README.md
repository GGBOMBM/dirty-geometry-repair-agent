# 网格修复 Agent

需要 Python 3.11 或更新版本。用独立环境安装 `requirements-repair.txt` 后运行。

```powershell
uv venv
uv pip install -r requirements-repair.txt
.\.venv\Scripts\python -m mesh_repair input.obj --out repaired.ply
.\.venv\Scripts\python -m mesh_repair input.obj --out repaired.stl --target 3 --tetgen "C:\tools\tetgen.exe"
```

输入由 meshio 读取，支持其可读取且含线性三角形、四边形或多边形的面网格。修复和输出使用三角面。可输出 OBJ、STL、PLY、OFF、VTK、VTU 和 Gmsh MSH。输出保留几何，输入中的材质、分组和字段会报告为未转移。

默认目标为第二档。第一档要求水密、无自交、无反向边和无开边。水密按边界闭合判断。只有一个邻面的边是开边，两个邻面沿共享边方向相同时计为反向边。第二档另外要求无连接三个及以上面的边。两档都拒绝空网格、退化面和重复面。第三档在第二档基础上要求指定的 TetGen 二进制以 `-p` 返回成功并生成非空四面体网格。最终输出始终是面网格，且导出后重新读取验收。

主 Agent 根据诊断选择动作，从 Agent 通过 MCP 调用隔离的本地工具进程。当前工具覆盖清理、定向、小孔填补、移除挂片、Manifold 合并和相交封闭分量并集。并集将相交的外向封闭分量视为同一个实体。自交检测使用浮点几何与按包围盒归一化的容差。复杂的单壳自交、大孔和需要保留属性的修复仍需要后续工具。

命令行入口 `main.py` 和 `mesh_repair.py` 位于仓库根目录，其他源码按职责归档。

- `agents/` 放置 LangGraph 工作流、模型规划和 MCP 执行 Agent。
- `geometry/` 放置网格表示、meshio 导入、几何验收和 TetGen 校验。
- `mcp_servers/` 放置 MCP 服务和清理、补孔、Manifold 等修复工具。
- `storage/` 放置网格快照、SQLite 运行日志和成功案例检索。
- `tests/` 放置验收、回溯、MCP 和模型规划的回归测试。

`--store` 指定快照与 SQLite 日志位置，默认是 `.mesh-repair`。日志保存节点、父节点、动作、工具版本和验收诊断。一次失败后可继续搜索其他分支。也可从任意有快照的历史节点启动关联任务。

每次 CLI 修复结束后，`runs/<run_id>.json` 保存该次运行摘要、快照节点、工具耗时、规划和局部分析。日志也记录未达标、执行失败或手动中止的运行，终端报告会给出 `run_log` 路径。修复过程中，每一步仍写入 SQLite。

```powershell
.\.venv\Scripts\python -m mesh_repair --from-node 12 --out alternative.obj
```

只有通过目标档并成功导出的修复轨迹才进入案例库。检索使用本地结构化缺陷向量和余弦相似度，并匹配目标档与工具版本。在新规划前尝试匹配路线，按当前输入重新验收。退出码 `0` 表示通过并已导出，`2` 表示搜索未达到目标，`1` 表示读写或执行错误。

`[rag].enabled = true` 会启用 BGE-M3。安装可选依赖并配置本地权重目录后，Agent 将诊断、边界拓扑和根因摘要编码成 1024 维向量，在现有 SQLite 的 `case_embeddings` 表中持久化。检索先用验收档、工具版本和几何缺陷筛选案例，再按 `semantic_weight` 混合余弦分数。旧案例会在进入候选列表时补算向量。模型目录相对于配置文件，权重只从本地读取。缺少依赖或模型加载失败时会退回几何检索，原因写入运行日志的 `rag` 字段。

```powershell
uv pip install -r requirements-rag.txt --torch-backend cpu
```

使用 GPU 时可安装对应 CUDA 的 PyTorch，并将 `[rag].device` 设为 `cuda` 或 `auto`。当前 CUDA 不可用时，在 CPU 上执行。

如 BGE-M3 的依赖已经安装在另一个环境，可通过 `[rag].python_executable` 指定该环境的 Python 路径。嵌入计算在独立本地进程运行。

## 模型规划

在本地的 `config.local.toml` 中添加示例配置里的 `[repair_agent]` 表，也可以用 `--config` 指定文件。填写 `base_url`、`model`、`api_key` 后启用兼容 Chat Completions 的模型。配置模板中的三项均留空，默认使用本地规则。模型接收诊断指标、候选工具和近期执行摘要，用于排序修复动作。模型超时或返回无效计划时回退到本地规则。SQLite 的 `plans` 表记录动作顺序、来源和理由。

同时配置 `[repair_agent]` 和 `[execution_agent]` 会启用双模型模式。两个角色都通过 LangChain 的 `ChatOpenAI` 接入兼容 Chat Completions 的服务。两者可以分别设置 `provider = "deepseek"`，也可以让从 Agent 设置 `provider = "repair_agent"` 复用 Planner 的连接和令牌，并按需覆盖模型。Planner 基于当前快照的诊断证据给出原因和修复计划。从 Agent 审阅并选择一个计划内工具，通过 MCP 执行后，把实际结果和剩余问题反馈给 Planner。未达标时继续规划，直到通过验收、无适用工具或用完预算。历史案例在此模式下只作为建议提供给 Planner。规划或执行授权 API 失败时会停止运行并留下错误日志。运行日志的 `agent_events` 记录诊断、计划、执行决策与反馈，模型调用计数和有效回复计数分别显示。

规划前，LangGraph 先定位当前快照中的边界、非流形边、面朝向冲突、重复或退化面，以及有代表性的自交面片对，再分析各区域的证据与可能原因。`analyses` 表按节点记录面索引、边端点、归一化包围盒和推断依据。历史路线重放也会在执行前重新检查局部证据。完全重合的开边优先考虑焊接，补小孔只处理没有重合开边、方向一致的三角或四边闭环。

## CGAL、Geogram 和 OCCT

原生工具属于可选依赖。默认从仓库下的 `.mesh-repair/native/bin` 发现已经构建的 worker，也可以用 `--native-dir` 指定目录。Windows 优先使用同名 `.exe`，也支持在 WSL 的标准 `/mnt/<盘符>` 挂载下启动 Linux worker。可用 `--native-wsl` 指定发行版。运行报告中的 `native_tools` 列出已发现的工具。每个 worker 通过独立进程调用，候选结果仍由原验收器检查。

| 工具 | 适用场景 |
|---|---|
| `cgal_repair_soup` | 清理面片汤、统一朝向和缝合重合边界。 |
| `cgal_fill_holes` | 对 3–64 条边组成、方向一致且没有重合接缝的独立闭环补面。 |
| `geogram_repair` | 近重合点焊接、移除重复面和修复局部拓扑。合并容差为包围盒最大跨度的 `1e-7`。 |
| `occ_sew_faces` | 将三角面构造成平面 BRep 面并缝合近重合边。缝合容差为包围盒最大跨度的 `2e-6`。 |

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
