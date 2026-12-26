# 跑团数据模型

## 权威来源

| 事实 | 权威对象 | 写入入口 |
|---|---|---|
| 属性、技能、生命 | CharacterSheet | rules 和已校验的 sheet_changes |
| 重要资产 | SessionState.assets 中的 TrackedAsset | 资产服务及手动资产接口 |
| 时间、预约、工程 | game_clock | world_clock 与时钟 API |
| 场景描述 | scene | 场景补丁 |
| 临时文本、线索及兼容分组 | variables | state_policy |
| 回忆、传闻、摘要 | memory_entries、summary | 记忆维护和检索 |
| 拟人化配置与运行态 | humanizer、humanizer_runtime、last_humanizer_report | 拟人化路由、session.py 与 humanizer/ |
| 时间轴与存储 | session.json、messages.jsonl、wiki/ | TRPGStore |

资产与会话数据位于数据根的 trpg/sessions/{id}。数据根默认 data，可用 DMKP_DATA_DIR 隔离测试。存档为多文件写入，备份整个目录。人物认知、摘要和 Wiki 均不能覆盖已确认物品的当前位置。

## 资产不变量

| 字段 | 定义 |
|---|---|
| asset_id | 单局内 AST- 数字编号。下一个编号高于现有编号与分配上界；删除、撤销不回收。跨存档引用需同时携带 session_id |
| name / aliases | 展示与查找。允许同名，写入已有资产必须指明编号 |
| owner_ref / owner | 所有者引用及兼容显示名。公司名可作外部归属 |
| holder_ref / holder | 领用人引用及显示名。空表示由所有者保管。只改领用人不转移产权 |
| location | 单一直接位置。随身、地点文本或 @ 加父资产编号 |
| equipped | 当前启用状态。装箱、转手、换领用人或失去有效归属会停用 |
| status / category | 物理状态和类别。类别可改，省略保持原值 |
| modifiers / effect_key | 人工或规则授权修正及去重键。DM 资产命令禁止写入 |
| history | 登记、属性变化记录。删除整条记录后仅由有限撤销快照恢复 |

玩家引用 pc 指当前玩家席位。同伴使用持久化 asset_actor_id，已识别姓名、别名会解析成同一引用。外部组织或未登记人物使用 external: 加标准化名称；不推断外部组织改名。重名角色无法唯一解析时拒绝写入。角色卡重新导入按原平台的同名替换语义处理。

## 位置与使用

车辆 AST-0001 位于港口，箱子 AST-0002 位置为 @AST-0001，工具 AST-0003 位置为 @AST-0002。一个对象只能有一个直接父节点。子物品可有独立所有者。有效地点取最外层位置，禁止环、断链和删除非空父节点。任意登记资产都能作为容器，不推断容积或重量。

检定先检查领用人，缺省回退所有者；只接受已启用、状态可用、在随身位置或同名场景的装备。容器中的物品先取出。最后按技能与效果键结算。地点文本按去首尾空格、忽略大小写比较，父子街区不自动等价。

## 拟人化数据与消息元数据

- `SessionState.humanizer`：五层配置（`sampling` / `framing` / `memory` / `hygiene` / `cowriting`），含 `enabled`、`preset` 与自定义正则规则列表；历史存档缺失时回落到默认值 `balanced`。
- `SessionState.humanizer_runtime`：运行时计时状态（如 Wiki 粘滞/冷却回合记录 `start_round`），随回合撤销快照自动回滚。
- `SessionState.last_humanizer_report`：最近一轮质量评估与上下文处理摘要（公开只读，经 `/humanizer` 与 `/inspector` 暴露）。
- `ChatMessage.meta` 拟人化扩展键：
  - `swipes`：候选回复文本/快照列表；`swipe_index`：当前选中索引（从 0 开始）。
  - `reasoning`：已隔离的思考链文本（不混入正文历史回注）。
  - `humanizer`：本条消息的质量评分与处理元数据（如 `quality`）。
- 历史正则清洗规则 `scope="prompt_only"` 仅作用于送往模型的上下文副本，禁止改写 `state.messages` 原文。

## 写入边界

DM 用 asset_updates 登记或更新实物。sheet_changes 不接受物品栏变更。台账不解析或同步角色卡物品文本。开局发装由调用方处理，台账没有专门的初始化路径。
