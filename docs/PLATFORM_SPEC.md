# DM-KP 平台契约

公开路由由 server/app.py 装配。请求字段以 FastAPI 的 /openapi.json 和 server/routers 下的 Pydantic 定义为准。Web 客户端在 web/src/api。本文记录跨层语义，不重复维护全量字段副本。

## 会话和回合

| 入口 | 语义 |
|---|---|
| GET、POST /api/sessions | 列表和创建。选择模组、规则、角色、备团方式与 Wiki |
| GET、PATCH /api/sessions/{id} | 读取公开状态与历史，或更新允许的设置 |
| POST /api/sessions/{id}/turn | 单轮操作，SSE 流式返回 |
| POST /api/sessions/{id}/undo | 回退最近快照，编号分配上界保持不变 |
| GET /api/sessions/{id}/inspector | 检查阶段、上下文、上次校验、拟人化配置与最近报告 |
| GET /api/sessions/{id}/terminal | 终端视图，包含资产和历史 |
| GET /api/sessions/humanizer/presets | 拟人化预设列表、内置反 AI 腔正则与当前模型能力画像（注册在 `/{id}` 前） |
| GET、PATCH /api/sessions/{id}/humanizer | 读取或深合并更新会话五层拟人化配置（写入撤销快照，校验自定义正则） |
| POST /api/sessions/{id}/messages/{message_id}/swipe | 切换指定消息的候选回复索引（写入撤销快照，越界 400 / 缺失 404） |
| POST /api/sessions/{id}/branch | 从指定消息（及可选 swipe 索引）分叉出独立新会话，源会话只读 |

前端以 /play/:id 打开跑团桌面。其他入口包括 /new、/cards、/characters、/settings 和 /studio/*。规则、统一角色和旧卡片路由分别见 rulesets.py、characters.py、cards.py。API 版本变动同时检查 TS 类型、客户端和实际调用页面。

## 流式协议

DM 先输出中文旁白，再单行输出 `<<<STATE>>>` 以及一个 JSON 对象。StreamMarkerFilter 在流式边界暂扣标记。`StreamReasoningExtractor` 在流式路径隔离 `<think>`/`<thought>` 与 `reasoning_delta` 并输出 `reasoning` SSE 事件。客户端消费消息开始、思考流（`reasoning`）、token、消息、校验报告、检定及状态事件，事件类型见 web/src/api/types.ts 的 SSEEvent。UI 不能以旁白推断提交成功。无效 JSON 或个别非法模型项可能在解析阶段被略过。

## 拟人化接口约定

- `CreateSessionRequest` 支持可选 `humanizer` 初始配置；`PatchSessionRequest` 支持局部深合并更新 `humanizer`。
- `PATCH /api/sessions/{id}/humanizer` 支持 `{ preset, patch, ...partial }`：先应用预设（`balanced`/`literary_cn`/`gritty_noir`/`fast_raw`），再深合并 `patch` 与顶层局部字段；参数非法或自定义正则无法编译时返回 HTTP 400。
- `capabilities` 由 `detect_model_capabilities(model_id, base_url)` 基于脱敏配置推断，绝不读取或暴露明文 `api_key`。
- `/humanizer`、`/inspector`、`/branch` 均严格剥离 `secrets`、`dm_outline`、`turn_snapshots` 与反派未公开字段。

世界字段分开提交。state_changes 管自定义变量，sheet_changes 管角色表，asset_updates 管编号资产，adversary_updates 管势力。其他字段包括 check_requests、scene、suggested_actions、wiki_notes。未完全接通的时间字段见 [技术债](TECH_DEBT.md)。

## 资产 REST

下表相对 /api/sessions/{id}。写操作持有会话锁。返回资产列表，新增和更新同时返回 asset，删除返回 deleted_asset_id。

| 方法及路径 | 请求和规则 |
|---|---|
| GET /assets | 返回 assets、asset_seq、count |
| POST /assets | name 必填。可填 category、owner、holder、location、status、equipped、aliases、applicable_skills、modifiers、effect_key、notes、reason |
| PATCH /assets/{asset_id} | 同上字段均可选。name 用于改名。省略字段保持原值，空字符串可清空归属或领用人 |
| DELETE /assets/{asset_id} | 仅删除空容器或叶子，编号不回收 |

错误处理：404 会话或资产不存在，409 会话忙或容器仍有内容，422 引用或数据无效。客户端保留错误提示，重新读取后再决定是否重试。POST 每次生成新编号，不可盲目重发。

## DM 资产命令

```json
{"asset_updates":[
  {"op":"create","name":"无人机","owner":"康陶","holder":"凯特","category":"tool","reason":"仓库签收"},
  {"op":"update","asset_id":"AST-0001","location":"@AST-0002","reason":"将既有设备收进箱子"}
]}
```

例中两个编号必须事先存在。新增不指定 ID，允许重名。更新要求已提交的 ID；提供 name 时作为身份核对，改名用 rename_to。不得用 DM 命令写 modifiers 或 effect_key。省略 op 按 update 校验，新增必须显式指定 create。失败项被拒，其他有效项可继续。只读 OOC 不提交。原因是审计说明，不能证明事件真实发生。

## 写作工坊接口

### Studio（`server/routers/studio.py`，前缀 `/api/studio`）
完整写作引擎接入（普通 JSON/表单请求）：
- 作品管理（复用 `WorkStore`）：列表 / 新建 / 激活 / 重命名 / 删除
- 主文本与设定文本：GET / PUT `document_text` 与 `setting_text`
- `.docx` 上传 / 下载（复用 `DocxIO`）
- 快照：列表 / 手动创建 / 恢复 / 删除
- 世界 wiki：生成 / 按主文本更新 / 按设定文本更新（天意干预）/ 对话维护 / 体检 / 批量修复 / Markdown 可逆编辑 + 页面 CRUD
- 上下文注入：理解对齐（`UnderstandingAgent`）、同人模式（`ReferenceAgent` / `ReferenceWork`）、二重身风格（`DistillationAgent` / `SkillStore`），自动注入全部创作工具与协作/共创流程
- 写作工具：`设定评价`（`SettingFeedbackAgent`）、`续写`（`ContinuationAgent`）、`优化`（`WritingOptimizer`）、`文生图提示词`（`ImagePromptAgent`）、`集群审议`（`EditorCouncilAgent`）
- 三智能体协作流水线（`CollaborativeWritingPipeline`）：调研 → 可选世界推演（`WorldSimulationAgent`）→ 情节编排 → 成文校验 → 红队挑刺（`RedteamAgent`）与修订循环 → 追加定稿
- 共创续写（`CoCreationSession`）：多轮对话式共创、轮次人工编辑记录、重生成最新轮、一键追加至正文

---

服务边界、写作模块维护约定见 [写作索引](STUDIO.md)。跑团改动不要改写 Studio 的数据模型或接口。
