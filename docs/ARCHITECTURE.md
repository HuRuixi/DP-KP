# 跑团引擎架构

DM-KP 使用 FastAPI、React 和 Python Pydantic。LangGraph 控制回合阶段，SessionState 保存会话事实，LLM 生成叙述和候选补丁。写作工坊使用独立作品存储，详见 [边界](STUDIO.md)。

## 请求如何落盘

1. web/src/store/tabletop.ts 发送玩家动作。server/routers/sessions.py 持有会话锁，加载存档，发出 SSE。
2. src/trpg/graph.py 处理入场、检定挂起、追述、终局和同伴调度。session.py 负责回合编排。正常及检定后续都应检查校验路径。
3. pipeline/context_manager.py 组合规则、近期消息、Wiki、记忆和资产摘要。prompts.py 还有备团与角色视图。检索预算只影响模型可见范围。
4. dm_agent.py 解析候选；pipeline/validator.py 在副本上按序预演资产变化，调用资产服务的同一套解析与约束。角色表和普通变量按各自规则校验。
5. session.py 提交通过的子项，拒绝项产生报告。rules 计算数值，world_clock.py 推进世界，pipeline 中的记忆维护器记录后果。store.py 负责持久化。
6. 手动资产编辑走 HTTP 路由、会话锁、撤销快照和资产服务，直接读回会话与终端。此路径不调用模型，不推进时钟。角色卡库不因单局绑定而改变。

## 重要边界

| 模块 | 负责 | 不负责 |
|---|---|---|
| humanizer/config.py | 五层配置模型、4 套中文预设与模型能力嗅探 | LLM 网络调用 |
| humanizer/sampler.py | 采样参数构建、词项偏置、思考流剥离与不支持参数单次降级重试 | 存档写入 |
| humanizer/framing.py | 去客服腔引导、确定性宏、作者注按深度插入与角色序列规范化 | 规则数值结算 |
| humanizer/memory_effects.py | Wiki 粘滞/冷却定时效应（含撤销回滚）与近期记忆去重保护 | 资产变更 |
| humanizer/hygiene.py | 历史正则清洗、残缺停用词裁切、防越权截断、句尾修剪、Markdown 清理与质量评估 | 直接改写 `<<<STATE>>>` JSON |
| asset_identity.py | 人物标识、归属解析、显示名同步 | 规则修正 |
| assets.py | 编号、查询、命令、位置链、审计与加成 | 全局 NPC 日程 |
| state_policy.py | 模组变量及受保护键 | 资产权威写入 |
| terminal.py | 展示和只读问答所需的视图 | 改写资产 |
| AssetManager.tsx | 编辑、授权确认及刷新 | 判断引用是否合法 |
| rules | 属性、技能、投骰与结果 | 创造物品 |

## 扩展原则

实体只保存直接关系。车辆移动后从箱子沿容器引用查找外层地点，避免同步改写子物品。事实与认知分开，角色的错误判断不能当成资产事件。当前台账对玩家可见，不要存入未公开情报。

新功能先明确触发条件。施工跟随游戏分钟，装备修正跟随检定，角色行动跟随可见场景。复用 pipeline/interfaces.py 已有接口。出现跨模块重复校验时把规则移回所属服务，勿默认在回合末追加一次全量扫描。

查字段看 [数据模型](DATA_MODEL.md)，查协议看 [平台契约](PLATFORM_SPEC.md)，查已知限制看 [技术债](TECH_DEBT.md)。
