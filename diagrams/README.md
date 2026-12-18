# README 架构图

`src/*.mmd` 是 Mermaid 源文件，`*.svg` 是预渲染结果；README 引用 SVG。预渲染是为了避免 GitHub 等渲染器在宽/高图上的缩放与裁切差异。

| 文件 | 对应章节 |
| --- | --- |
| `01-repair-flow` | 修复流程 |
| `02-langgraph-routes` | LangGraph 节点与路由 |
| `03-repair-sequence` | 一轮修复的协作时序 |
| `04-acceptance-gates` | 验收与发布门槛 |
| `05-processes` | 进程与工具执行 |
| `06-snapshot-search` | 快照与分支搜索 |
| `07-audit-data-model` | 审计与数据模型 |
| `08-tool-dispatch` | 可用工具如何下发给模型 |
| `09-tool-evolution` | 生成工具的评估和发布 |
| `10-resume-run` | 续跑与恢复（`--resume`） |
| `11-budget-gates` | 调用预算与停止条件 |
| `12-root-cause-first` | 根因优先与批量处理 |

修改 `src/*.mmd` 后在仓库根目录重新生成：

```powershell
npm install --prefix .mesh-repair/mermaid-check @mermaid-js/mermaid-cli@11
$mmdc = ".mesh-repair\mermaid-check\node_modules\.bin\mmdc.cmd"
Get-ChildItem diagrams\src\*.mmd | ForEach-Object {
  & $mmdc -i $_.FullName -o "diagrams\$($_.BaseName).svg" -c "diagrams\mermaid.json"
}
```

`mermaid.json` 关闭了 HTML 标签（`htmlLabels: false`），SVG 里的文字是纯 `<text>`/`<tspan>`，放进 `<img>` 和普通 Markdown 图片都能稳定显示。若把 SVG 换成 PNG，可在命令里加 `-w 2200 -b white` 并改 README 的引用。
