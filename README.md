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

`--store` 指定快照与 SQLite 日志位置，默认是 `.mesh-repair`。日志保存节点、父节点、动作、工具版本和验收诊断。一次失败后可继续搜索其他分支。也可从任意有快照的历史节点启动关联任务。

```powershell
.\.venv\Scripts\python -m mesh_repair --from-node 12 --out alternative.obj
```

只有通过目标档并成功导出的修复轨迹才进入案例库。检索使用本地结构化缺陷向量和余弦相似度，并匹配目标档与工具版本。在新规划前尝试匹配路线，按当前输入重新验收。退出码 `0` 表示通过并已导出，`2` 表示搜索未达到目标，`1` 表示读写或执行错误。

运行回归测试。

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```
