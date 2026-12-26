"""会话路由：CRUD、SSE 流式回合执行、撤销、掷骰与会话 Wiki 管理。"""

import copy
import json
import re
from typing import Any, Dict, Iterator, List, Literal, Optional, Union

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from trpg import (
    CharacterCard,
    ChatMessage,
    Persona,
    SceneInfo,
    SessionState,
    TRPGSession,
    character_from_persona,
    character_to_persona,
    character_to_wiki_page,
    import_characters_unified,
    roll,
)
from trpg.humanizer import (
    DEFAULT_ANTI_SLOP_RULES,
    HUMANIZER_PRESETS,
    HumanizerConfig,
    apply_preset,
    detect_model_capabilities,
    list_humanizer_presets,
)
from trpg.session import save_turn_snapshot
from trpg.pipeline import DefaultPhasePacerController, DefaultTrajectoryController
from trpg.rules import RULESETS
from writing_assistant import PhasePacerState, WikiPage, WorldWiki, is_global_pacer_enabled

from ..deps import (
    build_wiki_agent,
    drop_session_lock,
    get_card_store,
    get_character_library,
    get_client,
    get_llm_settings,
    get_session_lock,
    get_trpg_store,
    get_user_preset_wikis_dir,
    get_work_store,
    public_session_payload,
    require_client,
    strip_private_state,
)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])

_PRIVATE_FIELDS = ("secrets", "dm_outline", "turn_snapshots")


# -------------------- 请求模型 --------------------


class CreateSessionRequest(BaseModel):
    """创建会话请求体（快速落盘；重活在 start turn 中流式执行）。"""

    title: str = Field(..., min_length=1, description="冒险标题")
    ruleset: str = Field(default="freeform", description="规则集 ID：coc7 / dnd5e / cpred / freeform")
    module_id: str = Field(default="", description="可选模组 ID")
    scenario: str = Field(default="", description="战役背景（玩家可见）")
    secrets: str = Field(default="", description="KP/DM 私密信息（永不下发前端）")
    persona: Persona = Field(default_factory=Persona, description="玩家角色人设与角色表")
    persona_character_id: str = Field(default="", description="可选：从统一角色库选用主角的角色 ID 或名称")
    save_persona_to_library: bool = Field(default=False, description="开团时是否顺手将主角保存到统一角色库")
    companions: List[Union[str, CharacterCard]] = Field(
        default_factory=list,
        description="AI 同伴列表（角色卡库名称字符串或内联 CharacterCard 对象）",
    )
    speaker_strategy: str = Field(default="natural", description="发言调度策略")
    gate_mode: Literal["soft", "strict"] = Field(default="soft", description="门禁模式：soft（推荐）或 strict")
    prep_mode: Literal["structured", "open_world"] = Field(
        default="structured", description="备团模式：structured（结构化三幕）或 open_world（开放世界局势沙盒）"
    )
    adversary_enabled: bool = Field(default=True, description="是否启用幕后反派 / 势力耦合时钟")
    trajectory_enabled: bool = Field(default=True, description="是否启用低维可观测量延迟状态轨迹")
    pacer_enabled: Optional[bool] = Field(
        default=None, description="是否启用相变节拍器测试特性（留空跟随系统全局开关）"
    )
    auto_roll: bool = Field(default=False, description="是否自动结算玩家检定")
    seed_wiki: bool = Field(default=False, description="开团时是否生成/融合初始 wiki")
    preset_wiki_id: str = Field(default="", description="可选：开团时导入的预埋基础世界观 Wiki ID")
    import_work_id: str = Field(default="", description="可选：从写作工坊导入的作品 ID")
    humanizer: Optional[HumanizerConfig] = Field(
        default=None, description="可选：五层拟人化与反 AI 腔配置"
    )


class PatchSessionRequest(BaseModel):
    """局部更新会话配置请求体。"""

    title: Optional[str] = None
    speaker_strategy: Optional[str] = None
    gate_mode: Optional[Literal["soft", "strict"]] = None
    prep_mode: Optional[Literal["structured", "open_world"]] = None
    adversary_enabled: Optional[bool] = None
    trajectory_enabled: Optional[bool] = None
    pacer_enabled: Optional[bool] = None
    auto_roll: Optional[bool] = None
    muted: Optional[List[str]] = None
    wiki_maintain_interval: Optional[int] = Field(default=None, ge=1, le=50)
    persona: Optional[Persona] = None
    scene: Optional[SceneInfo] = None
    humanizer: Optional[Dict[str, Any]] = None


class SwitchSwipeRequest(BaseModel):
    """切换消息候选回复（Swipe）请求体。"""

    index: int = Field(..., ge=0, description="目标候选回复索引（从 0 开始）")


class BranchSessionRequest(BaseModel):
    """从指定消息创建会话分支请求体。"""

    message_id: str = Field(..., min_length=1, description="分支起点消息 ID")
    swipe_index: Optional[int] = Field(default=None, ge=0, description="可选：分支起点使用的候选回复索引")
    title: Optional[str] = Field(default=None, description="可选：新分支会话标题")


class AdversaryControlRequest(BaseModel):
    """玩家控制单条幕后态势时钟请求体。"""

    action: Literal["pause", "resume", "rewind", "advance", "resolve"]
    step: int = Field(default=1, ge=1, le=6)


class PacerControlRequest(BaseModel):
    """玩家控制相变节拍器（测试特性 Beta）请求体。"""

    action: Literal["enable", "disable", "adjust", "set", "reset"]
    delta: float = 0.0
    value: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class DiceRequest(BaseModel):
    """自由掷骰请求体。"""

    notation: str = Field(..., min_length=1, description="标准骰子记法，如 1d20+3、1d100")


class WikiPageUpdateRequest(BaseModel):
    """更新/新建 Wiki 页面请求体。"""

    title: Optional[str] = None
    category: Optional[str] = None
    infobox: Optional[Dict[str, Any]] = None
    content: Optional[str] = None
    links: Optional[List[str]] = None


class ExportWikiToWorkRequest(BaseModel):
    """将跑团 Wiki 导出到写作工坊请求体。"""

    work_id: Optional[str] = None
    title: Optional[str] = None


class ImportPresetWikiRequest(BaseModel):
    """将预埋基础世界观 Wiki 导入当前会话请求体。"""

    preset_wiki_id: str = Field(..., min_length=1, description="预埋基础世界观 Wiki ID")
    mode: str = Field(default="merge", description="导入模式：merge（合并）或 replace（替换）")


class ImportSessionCharacterRequest(BaseModel):
    """向进行中的会话导入角色（来自统一角色库或外部文本）。"""

    character_id: str = Field(default="", description="统一角色库中的角色 ID 或名称")
    content: str = Field(default="", description="可选：直接传入外部角色 JSON / .st / Markdown")
    format: str = Field(default="auto", description="外部内容格式提示")
    role: Literal["companion", "pc", "wiki_only"] = Field(
        default="companion", description="导入用途：加入同伴队伍 / 设为主角 / 仅写入会话 Wiki"
    )
    sync_wiki: bool = Field(default=True, description="是否同步将该角色页写入当前会话的世界 Wiki")


# -------------------- 资产台账 / 游戏时钟 / 个人终端 / 记忆隔离 请求模型 --------------------


class CreateAssetRequest(BaseModel):
    """登记新重要资产请求体（自动分配 AST-xxxx 编号）。"""

    name: str = Field(..., min_length=1, description="资产名称")
    category: Literal["weapon", "armor", "tool", "cyberware", "vehicle", "item", "document"] = "item"
    owner: str = ""
    location: str = "随身"
    status: str = "完好"
    equipped: bool = False
    aliases: List[str] = Field(default_factory=list)
    applicable_skills: List[str] = Field(default_factory=list)
    modifiers: Dict[str, int] = Field(default_factory=dict)
    effect_key: str = ""
    notes: str = ""
    holder: str = ""
    reason: str = "登记入册"


class UpdateAssetRequest(BaseModel):
    """更新重要资产请求体（变更字段逐条记录 reason 至 history）。"""

    name: Optional[str] = None
    category: Optional[Literal["weapon", "armor", "tool", "cyberware", "vehicle", "item", "document"]] = None
    owner: Optional[str] = None
    location: Optional[str] = None
    status: Optional[str] = None
    equipped: Optional[bool] = None
    aliases: Optional[List[str]] = None
    applicable_skills: Optional[List[str]] = None
    modifiers: Optional[Dict[str, int]] = None
    effect_key: Optional[str] = None
    notes: Optional[str] = None
    holder: Optional[str] = None
    reason: str = Field(default="手动调整", description="变更原因")


class ClockPatchRequest(BaseModel):
    """统一游戏时钟调整请求体：推进分钟数、调整默认步进、维护预约日程与长期工程。"""

    advance_minutes: Optional[int] = Field(default=None, ge=-10080, le=100800)
    reason: str = Field(default="手动推进时间")
    default_turn_minutes: Optional[int] = Field(default=None, ge=0, le=1440)
    start_date: Optional[str] = None
    total_minutes: Optional[int] = Field(default=None, ge=0)
    add_appointment: Optional[Dict[str, Any]] = None
    update_appointment: Optional[Dict[str, Any]] = None
    delete_appointment_id: Optional[str] = None
    add_project: Optional[Dict[str, Any]] = None
    update_project: Optional[Dict[str, Any]] = None
    delete_project_id: Optional[str] = None


class CreateTodoRequest(BaseModel):
    """新增个人终端待办事项请求体。"""

    title: str = Field(..., min_length=1)
    detail: str = ""
    priority: Literal["low", "normal", "high"] = "normal"
    due_minute: Optional[int] = None


class UpdateTodoRequest(BaseModel):
    """更新个人终端待办事项请求体。"""

    title: Optional[str] = None
    detail: Optional[str] = None
    priority: Optional[Literal["low", "normal", "high"]] = None
    done: Optional[bool] = None
    due_minute: Optional[int] = None


class TerminalAskRequest(BaseModel):
    """个人终端智能助理只读问答请求体。"""

    question: str = Field(..., min_length=1)


class CreateMemoryRequest(BaseModel):
    """新增记忆条目请求体（支持信息隔离维度）。"""

    content: str = Field(..., min_length=1)
    kind: Literal["summary", "fact", "event", "clue", "correction", "check"] = "fact"
    visibility: Literal["public", "witnessed", "hearsay", "private", "ooc"] = "public"
    witnesses: List[str] = Field(default_factory=list)
    known_by: List[str] = Field(default_factory=list)
    owner: str = ""
    source_note: str = ""
    entities: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    importance: float = Field(default=0.6, ge=0.0, le=1.0)


# -------------------- 内部辅助 --------------------


def _load_session_or_404(session_id: str) -> SessionState:
    store = get_trpg_store()
    state = store.load_session(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"未找到会话：{session_id}")
    return state


def _sanitize_event(event: Dict[str, Any]) -> Dict[str, Any]:
    """确保 SSE 事件永不泄露 secrets 或 turn_snapshots。"""
    if event.get("type") == "state" and "state" in event:
        raw_state = event["state"]
        if isinstance(raw_state, SessionState):
            event = {**event, "state": strip_private_state(raw_state)}
        elif isinstance(raw_state, dict):
            cleaned = {k: v for k, v in raw_state.items() if k not in _PRIVATE_FIELDS}
            event = {**event, "state": cleaned}
    return event


def _format_sse(event: Dict[str, Any]) -> str:
    safe_event = _sanitize_event(event)
    return f"data: {json.dumps(safe_event, ensure_ascii=False)}\n\n"


def _resolve_companions(items: List[Union[str, CharacterCard]]) -> List[CharacterCard]:
    """把角色 ID / 名称字符串或内联对象统一经统一角色库解析为 CharacterCard 列表。"""
    char_lib = get_character_library()
    card_store = get_card_store()
    cards: List[CharacterCard] = []
    for item in items:
        if isinstance(item, CharacterCard):
            cards.append(item)
        elif isinstance(item, str):
            name = item.strip()
            if not name:
                continue
            loaded = char_lib.get(name) or card_store.load(name)
            if loaded is None:
                raise HTTPException(status_code=404, detail=f"未找到同伴角色：{name}")
            cards.append(loaded)
    return cards


def _current_humanizer_capabilities() -> Dict[str, Any]:
    """安全探测当前 LLM 配置的采样与对话能力（绝不读取或返回 API Key）。"""
    settings = get_llm_settings()
    caps = detect_model_capabilities(
        model_id=str(settings.get("model_id") or ""),
        base_url=str(settings.get("base_url") or ""),
    )
    return caps.model_dump()


def _deep_merge_dict(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """递归深合并字典（不修改原对象）。"""
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _validate_humanizer_regex_rules(cfg: HumanizerConfig) -> None:
    """校验用户自定义正则清洗规则是否都能正确编译。"""
    for rule in cfg.hygiene.custom_regex_rules:
        flags = re.IGNORECASE if rule.case_insensitive else 0
        try:
            re.compile(rule.pattern, flags)
        except re.error as exc:
            raise HTTPException(
                status_code=400,
                detail=f"无效的正则规则「{rule.name or rule.id}」：{exc}",
            ) from exc


def _merge_humanizer_update(base: HumanizerConfig, raw_payload: Dict[str, Any]) -> HumanizerConfig:
    """合并预设切换与局部 HumanizerConfig 字段并执行校验。"""
    if not isinstance(raw_payload, dict):
        raise HTTPException(status_code=400, detail="拟人化配置请求体必须为 JSON 对象")

    working = base
    preset_raw = raw_payload.get("preset")
    if isinstance(preset_raw, str) and preset_raw.strip():
        preset_id = preset_raw.strip()
        if preset_id in HUMANIZER_PRESETS:
            working = apply_preset(preset_id, base)
        elif preset_id != "custom":
            raise HTTPException(status_code=400, detail=f"未知的拟人化预设：{preset_id}")

    overrides: Dict[str, Any] = {}
    nested_patch = raw_payload.get("patch")
    if nested_patch is not None:
        if not isinstance(nested_patch, dict):
            raise HTTPException(status_code=400, detail="patch 字段必须为 JSON 对象")
        overrides = _deep_merge_dict(overrides, nested_patch)

    top_level_extras = {
        k: v for k, v in raw_payload.items() if k not in ("preset", "patch")
    }
    if preset_raw == "custom":
        top_level_extras["preset"] = "custom"
    if top_level_extras:
        overrides = _deep_merge_dict(overrides, top_level_extras)

    merged_data = _deep_merge_dict(working.model_dump(), overrides)
    try:
        validated = HumanizerConfig.model_validate(merged_data)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=f"拟人化配置参数无效：{exc}") from exc

    _validate_humanizer_regex_rules(validated)
    return validated


# -------------------- 会话 CRUD --------------------


@router.get("/humanizer/presets")
def get_humanizer_presets() -> dict:
    """获取拟人化预设列表、内置反 AI 腔正则规则与当前模型能力画像。

    注意：必须注册在 `GET /{session_id}` 之前，避免 FastAPI 将 `humanizer` 捕获为会话 ID。
    """
    return {
        "presets": list_humanizer_presets(),
        "default_regex_rules": [r.model_dump() for r in DEFAULT_ANTI_SLOP_RULES],
        "capabilities": _current_humanizer_capabilities(),
    }


@router.get("")
def list_sessions() -> List[dict]:
    """列出全部跑团会话摘要（补充规则集、回合数、场景，绝不暴露私密字段）。"""
    store = get_trpg_store()
    entries = store.list_sessions()
    enriched: List[dict] = []
    for entry in entries:
        sid = entry.get("id", "")
        summary = dict(entry)
        state_path = store.session_dir(sid) / "session.json"
        if state_path.exists():
            try:
                raw = json.loads(state_path.read_text(encoding="utf-8"))
                summary["ruleset"] = raw.get("ruleset", "freeform")
                summary["module_id"] = raw.get("module_id", "")
                summary["round"] = raw.get("round", 0)
                summary["persona_name"] = (raw.get("persona") or {}).get("name", "")
                summary["scene"] = raw.get("scene") or {}
            except Exception:
                pass
        enriched.append(summary)
    return enriched


@router.post("")
def create_session(body: CreateSessionRequest) -> dict:
    """创建新会话并立即持久化（重活如初始 wiki 生成与开场白在 start turn 中执行）。"""
    ruleset_id = (body.ruleset or "freeform").strip().lower()
    if ruleset_id not in RULESETS:
        raise HTTPException(status_code=400, detail=f"不支持的规则集：{body.ruleset}")

    strategy = body.speaker_strategy if body.speaker_strategy in ("natural", "list", "pooled") else "natural"
    companions = _resolve_companions(body.companions)

    persona = body.persona
    if body.persona_character_id.strip():
        lib_char = get_character_library().get(body.persona_character_id.strip())
        if lib_char is None:
            raise HTTPException(status_code=404, detail=f"统一角色库中未找到主角：{body.persona_character_id}")
        persona = character_to_persona(lib_char, target_ruleset=ruleset_id)
    elif body.save_persona_to_library and persona.name.strip():
        get_character_library().save(character_from_persona(persona, kind="pc"))

    wiki: Optional[WorldWiki] = None
    preset_wiki_id = (body.preset_wiki_id or "").strip()
    if preset_wiki_id:
        from trpg.preset_wikis import build_world_wiki_from_preset

        try:
            wiki = build_world_wiki_from_preset(preset_wiki_id, extra_dir=get_user_preset_wikis_dir())
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    if body.import_work_id.strip():
        work_store = get_work_store()
        if not work_store.work_dir(body.import_work_id.strip()).is_dir():
            raise HTTPException(status_code=404, detail=f"未找到作品：{body.import_work_id}")
        _, memory = work_store.load_work(body.import_work_id.strip())
        if memory.world_wiki is not None:
            # 独立拷贝，跑团内演进不影响原作品
            if wiki is None:
                wiki = WorldWiki.from_dict(memory.world_wiki.to_dict())
            else:
                for p in memory.world_wiki.pages:
                    wiki.upsert_page(WikiPage(**p.model_dump()), touch=False)
                wiki.version += 1

    variables: Dict[str, Any] = {}
    if body.seed_wiki:
        variables["_seed_wiki"] = True

    # 若指定模组且未显式传入 secrets，由服务端自动补全 KP/DM 私密信息（不经由前端）
    secrets = body.secrets
    module_id = body.module_id.strip()
    if module_id and not secrets.strip():
        try:
            from trpg.modules import load_module

            mod = load_module(module_id)
            if mod is not None and mod.secrets:
                secrets = mod.secrets
        except ImportError:
            pass

    humanizer_cfg = body.humanizer or HumanizerConfig()
    _validate_humanizer_regex_rules(humanizer_cfg)

    state = SessionState(
        title=body.title.strip(),
        ruleset=ruleset_id,
        module_id=module_id,
        preset_wiki_id=preset_wiki_id,
        scenario=body.scenario,
        secrets=secrets,
        persona=persona,
        characters=companions,
        speaker_strategy=strategy,
        gate_mode=body.gate_mode if body.gate_mode in ("soft", "strict") else "soft",
        prep_mode=body.prep_mode if body.prep_mode in ("structured", "open_world") else "structured",
        adversary_enabled=bool(body.adversary_enabled),
        trajectory_enabled=bool(body.trajectory_enabled),
        pacer_enabled=(is_global_pacer_enabled() if body.pacer_enabled is None else bool(body.pacer_enabled)),
        auto_roll=body.auto_roll,
        humanizer=humanizer_cfg,
        variables=variables,
        wiki=wiki,
    )
    session_id = get_trpg_store().create_session(state)
    return {
        "session_id": session_id,
        "state": strip_private_state(state),
    }


@router.get("/{session_id}")
def get_session(session_id: str) -> dict:
    """读取会话公开状态与完整消息历史（剥离 secrets 与 turn_snapshots）。"""
    state = _load_session_or_404(session_id)
    return public_session_payload(state)


@router.patch("/{session_id}")
def patch_session(session_id: str, body: PatchSessionRequest) -> dict:
    """更新会话可变配置项。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再修改设置。")
    try:
        state = _load_session_or_404(session_id)
        if body.title is not None:
            clean_title = body.title.strip()
            if not clean_title:
                raise HTTPException(status_code=400, detail="会话标题不能为空")
            state.title = clean_title
        if body.speaker_strategy is not None:
            if body.speaker_strategy not in ("natural", "list", "pooled"):
                raise HTTPException(status_code=400, detail=f"不支持的调度策略：{body.speaker_strategy}")
            state.speaker_strategy = body.speaker_strategy
        if body.gate_mode is not None:
            if body.gate_mode not in ("soft", "strict"):
                raise HTTPException(status_code=400, detail=f"不支持的门禁模式：{body.gate_mode}")
            state.gate_mode = body.gate_mode
        if body.prep_mode is not None:
            if body.prep_mode not in ("structured", "open_world"):
                raise HTTPException(status_code=400, detail=f"不支持的备团模式：{body.prep_mode}")
            state.prep_mode = body.prep_mode
        if body.adversary_enabled is not None:
            state.adversary_enabled = bool(body.adversary_enabled)
        if body.trajectory_enabled is not None:
            state.trajectory_enabled = bool(body.trajectory_enabled)
        if body.pacer_enabled is not None:
            state.pacer_enabled = bool(body.pacer_enabled)
        if body.auto_roll is not None:
            state.auto_roll = body.auto_roll
        if body.muted is not None:
            state.muted = list(body.muted)
        if body.wiki_maintain_interval is not None:
            state.wiki_maintain_interval = body.wiki_maintain_interval
        if body.persona is not None:
            state.persona = body.persona
        if body.scene is not None:
            state.scene = body.scene
        if body.humanizer is not None:
            state.humanizer = _merge_humanizer_update(state.humanizer, body.humanizer)
        get_trpg_store().save_session(state)
        return public_session_payload(state)
    finally:
        lock.release()


@router.delete("/{session_id}")
def delete_session(session_id: str) -> dict:
    """删除会话及其目录。"""
    store = get_trpg_store()
    if not (store.session_dir(session_id) / "session.json").exists():
        raise HTTPException(status_code=404, detail=f"未找到会话：{session_id}")
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，无法删除。")
    try:
        store.delete_session(session_id)
    finally:
        lock.release()
        drop_session_lock(session_id)
    return {"ok": True}


# -------------------- SSE 流式回合 --------------------


@router.post("/{session_id}/turn")
def run_turn(session_id: str, action: Dict[str, Any]):
    """执行一个跑团回合，以 SSE (`text/event-stream`) 流式推送事件。

    同一会话并发请求直接返回 HTTP 409；流正常结束或异常中断时均自动保存会话并释放锁。
    """
    action_type = str(action.get("type", "")).strip()
    if action_type not in (
        "start",
        "say",
        "continue",
        "roll",
        "regenerate",
        "speak",
        "reopen",
        "correct",
        "dismiss_checks",
    ):
        raise HTTPException(status_code=400, detail=f"未知回合动作类型：{action_type!r}")

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理上一回合，请稍候。")

    try:
        store = get_trpg_store()
        state = store.load_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"未找到会话：{session_id}")
        client = get_client()
    except HTTPException:
        lock.release()
        raise
    except RuntimeError as e:
        lock.release()
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        lock.release()
        raise HTTPException(status_code=500, detail=f"回合初始化失败：{e}")

    # start 动作未显式传入 seed_wiki 时，沿用创建会话时记录的意图
    play_action = dict(action)
    if action_type == "start" and "seed_wiki" not in play_action:
        if state.variables.pop("_seed_wiki", False):
            play_action["seed_wiki"] = True

    def event_stream() -> Iterator[str]:
        sent_done = False
        saved = False
        session = TRPGSession(state, client, wiki_agent=build_wiki_agent(client))
        try:
            for event in session.play(play_action):
                if event.get("type") == "done":
                    sent_done = True
                yield _format_sse(event)
        except Exception as e:
            yield _format_sse({"type": "error", "message": f"回合执行失败：{e}"})
            # 异常后立即保存并推送最新状态与结束标记
            try:
                store.save_session(state)
                saved = True
            except Exception as save_err:
                yield _format_sse({"type": "error", "message": f"会话保存失败：{save_err}"})
            if not sent_done:
                yield _format_sse({"type": "state", "state": strip_private_state(state)})
                yield _format_sse({"type": "done"})
                sent_done = True
        else:
            try:
                store.save_session(state)
                saved = True
            except Exception as save_err:
                yield _format_sse({"type": "error", "message": f"会话保存失败：{save_err}"})
            if not sent_done:
                yield _format_sse({"type": "state", "state": strip_private_state(state)})
                yield _format_sse({"type": "done"})
        finally:
            # 兼容客户端中途断开（GeneratorExit）：不在 finally 中 yield，仅确保落盘与解锁
            if not saved:
                try:
                    store.save_session(state)
                except Exception:
                    pass
            lock.release()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{session_id}/inspector")
def get_session_inspector(session_id: str) -> dict:
    """获取会话上下文检查器报告、状态变更校验报告、暗流时钟与长期记忆摘要（严格脱敏）。"""
    state = _load_session_or_404(session_id)
    context_report = state.last_context_report
    if not context_report:
        session = TRPGSession(state, client=None)  # type: ignore[arg-type]
        context_report = session.inspect_context()
    return {
        "session_id": state.session_id,
        "gate_mode": state.gate_mode,
        "phase": state.phase,
        "graph_trace": list(state.last_graph_trace),
        "context_report": context_report,
        "validation_report": state.last_validation_report,
        "adversary_enabled": bool(state.adversary_enabled),
        "adversary_clocks": [c.to_public_dict() for c in (state.adversary_clocks or [])],
        "trajectory_enabled": bool(state.trajectory_enabled),
        "observable_trace": [s.model_dump() for s in (state.observable_trace or [])[-8:]],
        "trajectory_strip": DefaultTrajectoryController().format_dm_context(state),
        "pacer_enabled": bool(state.pacer_enabled and is_global_pacer_enabled()),
        "local_pacer_enabled": bool(state.pacer_enabled),
        "global_pacer_enabled": is_global_pacer_enabled(),
        "pacer": state.pacer_state.to_public_dict(enabled=bool(state.pacer_enabled and is_global_pacer_enabled())),
        "pacer_prompt": DefaultPhasePacerController().format_dm_context(state),
        "humanizer": state.humanizer.model_dump(),
        "last_humanizer_report": state.last_humanizer_report,
        "memory_count": len(state.memory_entries),
        "recent_memories": [m.model_dump() for m in state.memory_entries[-10:]],
    }


# -------------------- 五层拟人化 / Swipe / 分支 --------------------


@router.get("/{session_id}/humanizer")
def get_session_humanizer(session_id: str) -> dict:
    """获取指定会话的拟人化配置、最近一轮质量报告与当前模型能力画像。"""
    state = _load_session_or_404(session_id)
    return {
        "humanizer": state.humanizer.model_dump(),
        "last_report": state.last_humanizer_report,
        "capabilities": _current_humanizer_capabilities(),
        "presets": list_humanizer_presets(),
        "default_regex_rules": [r.model_dump() for r in DEFAULT_ANTI_SLOP_RULES],
    }


@router.patch("/{session_id}/humanizer")
def patch_session_humanizer(session_id: str, body: Dict[str, Any]) -> dict:
    """更新指定会话的拟人化配置（支持 preset 切换与局部深合并，写入撤销快照）。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再修改拟人化设置。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        updated_cfg = _merge_humanizer_update(state.humanizer, body)
        save_turn_snapshot(state)
        state.humanizer = updated_cfg
        store.save_session(state)
        return {
            "humanizer": state.humanizer.model_dump(),
            "state": strip_private_state(state),
            "capabilities": _current_humanizer_capabilities(),
        }
    finally:
        lock.release()


@router.post("/{session_id}/messages/{message_id}/swipe")
def switch_session_message_swipe(
    session_id: str,
    message_id: str,
    body: SwitchSwipeRequest,
) -> dict:
    """切换指定消息的候选回复（Swipe），写入撤销快照并持久化。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再切换候选回复。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        target = next((m for m in state.messages if m.id == message_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"未找到消息：{message_id}")

        swipes = (target.meta or {}).get("swipes")
        if not isinstance(swipes, list) or not swipes:
            raise HTTPException(status_code=400, detail="该消息没有可切换的候选回复")
        if body.index < 0 or body.index >= len(swipes):
            raise HTTPException(
                status_code=400,
                detail=f"候选回复索引超出范围：{body.index}（有效范围 0..{len(swipes) - 1}）",
            )

        save_turn_snapshot(state)
        session = TRPGSession(state, client=None)  # type: ignore[arg-type]
        try:
            msg = session.switch_swipe(message_id, body.index)
        except KeyError as exc:
            if state.turn_snapshots:
                state.turn_snapshots.pop()
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, IndexError) as exc:
            if state.turn_snapshots:
                state.turn_snapshots.pop()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if msg is None:
            if state.turn_snapshots:
                state.turn_snapshots.pop()
            raise HTTPException(status_code=400, detail="无法切换到指定候选回复")

        store.save_session(state)
        return {
            "message": msg.model_dump(),
            "state": strip_private_state(state),
        }
    finally:
        lock.release()


@router.post("/{session_id}/branch")
def branch_session_from_message(session_id: str, body: BranchSessionRequest) -> dict:
    """从指定消息分叉出独立新会话（源会话只读，新会话完整持久化并登记至索引）。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再创建分支。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        target = next((m for m in state.messages if m.id == body.message_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"未找到分支起点消息：{body.message_id}")

        session = TRPGSession(state, client=None)  # type: ignore[arg-type]
        try:
            new_state = session.branch_from_message(
                body.message_id,
                swipe_index=body.swipe_index,
                title=body.title,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, IndexError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # 通过 create_session 分配唯一 ID 并同时写入目录与 index.json
        store.create_session(new_state)
        return {
            "session_id": new_state.session_id,
            "state": strip_private_state(new_state),
            "messages": [m.model_dump() for m in new_state.messages],
        }
    finally:
        lock.release()


@router.patch("/{session_id}/pacer")
def control_session_pacer(session_id: str, body: PacerControlRequest) -> dict:
    """玩家实时控制相变节拍器（测试特性）：启用/关闭、升降压、指定或重置。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再调整节拍器。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        if body.action == "enable":
            state.pacer_enabled = True
        elif body.action == "disable":
            state.pacer_enabled = False
        elif body.action == "adjust":
            base = state.pacer_state.effective_s
            new_s = round(max(0.08, min(0.98, base + float(body.delta))), 2)
            state.pacer_state.pressure_s = new_s
            state.pacer_state.manual_override = new_s
            state.pacer_state.stagnant_steps = 0
            state.pacer_state.last_delta = round(float(body.delta), 3)
            state.pacer_state.sync_regime()
        elif body.action == "set":
            if body.value is None:
                state.pacer_state.manual_override = None
            else:
                state.pacer_state.manual_override = round(max(0.0, min(1.0, float(body.value))), 2)
            state.pacer_state.stagnant_steps = 0
            state.pacer_state.sync_regime()
        elif body.action == "reset":
            state.pacer_state = PhasePacerState()
        store.save_session(state)
        effective_on = bool(state.pacer_enabled and is_global_pacer_enabled())
        return {
            "pacer": state.pacer_state.to_public_dict(enabled=effective_on),
            "state": strip_private_state(state),
        }
    finally:
        lock.release()


@router.post("/{session_id}/trajectory/reset")
def reset_session_trajectory(session_id: str) -> dict:
    """一键清空会话的低维状态延迟轨迹，立即消除历史节奏惯性。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再重置轨迹。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        state.observable_trace = []
        store.save_session(state)
        return {
            "ok": True,
            "state": strip_private_state(state),
        }
    finally:
        lock.release()


@router.patch("/{session_id}/adversary/{clock_id}")
def control_session_adversary_clock(
    session_id: str,
    clock_id: str,
    body: AdversaryControlRequest,
) -> dict:
    """玩家控制单条幕后态势时钟（暂停/恢复/回退/推进/化解），返回脱敏状态。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再调整时钟。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        target = next((c for c in state.adversary_clocks if c.id == clock_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"未找到态势时钟：{clock_id}")
        if body.action == "pause":
            target.status = "paused"
        elif body.action == "resume":
            target.status = "climax" if target.progress >= target.max_segments else "active"
        elif body.action == "rewind":
            target.progress = max(0, target.progress - body.step)
            target.charge = 0.0
            if target.status == "climax" and target.progress < target.max_segments:
                target.status = "active"
        elif body.action == "advance":
            target.progress = min(target.max_segments, target.progress + body.step)
            target.charge = 0.0
            if target.progress >= target.max_segments:
                target.status = "climax"
        elif body.action == "resolve":
            target.status = "resolved"
        store.save_session(state)
        return {
            "clock": target.to_public_dict(),
            "state": strip_private_state(state),
        }
    finally:
        lock.release()


# -------------------- 撤销与自由掷骰 --------------------


@router.post("/{session_id}/undo")
def undo_turn(session_id: str) -> dict:
    """撤销上一回合，恢复到快照状态。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，无法撤销。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        # 撤销不需要真实 LLM，仅构造会话对象调用 undo_last_turn
        session = TRPGSession(state, client=None)  # type: ignore[arg-type]
        ok = session.undo_last_turn()
        if ok:
            store.save_session(state)
        return {"ok": bool(ok), **public_session_payload(state)}
    finally:
        lock.release()


@router.post("/{session_id}/dice")
def roll_dice_endpoint(session_id: str, body: DiceRequest) -> dict:
    """自由掷骰并将结果记录为系统消息。"""
    try:
        total, detail = roll(body.notation)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再掷骰。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        msg = ChatMessage(
            name="系统",
            kind="system",
            content=f"掷骰 {body.notation.strip()}：{detail}",
            meta={"dice": {"notation": body.notation.strip(), "total": total, "detail": detail}},
        )
        state.messages.append(msg)
        store.save_session(state)
        return {"total": total, "detail": detail, "message": msg.model_dump()}
    finally:
        lock.release()


# -------------------- 会话 Wiki --------------------


def _serialize_wiki(state: SessionState) -> dict:
    wiki = state.wiki
    if wiki is None:
        return {
            "title": state.title,
            "pages": [],
            "index_markdown": "",
            "version": 0,
        }
    return {
        "title": wiki.title,
        "pages": [p.model_dump() for p in wiki.pages],
        "index_markdown": wiki.index_markdown(),
        "version": wiki.version,
    }


@router.get("/{session_id}/wiki")
def get_session_wiki(session_id: str) -> dict:
    """读取会话世界 Wiki 全量页面与目录 Markdown。"""
    state = _load_session_or_404(session_id)
    return _serialize_wiki(state)


@router.put("/{session_id}/wiki/pages/{page_id}")
def update_session_wiki_page(session_id: str, page_id: str, body: WikiPageUpdateRequest) -> dict:
    """人工修订或新建会话 Wiki 指定页面。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再编辑 Wiki。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        if state.wiki is None:
            state.wiki = WorldWiki(title=state.title)

        existing = state.wiki.get_page(page_id)
        if existing is not None:
            page = WikiPage(
                page_id=existing.normalized_id(),
                title=body.title if body.title is not None else existing.title,
                category=body.category if body.category is not None else existing.category,
                infobox=body.infobox if body.infobox is not None else existing.infobox,
                content=body.content if body.content is not None else existing.content,
                links=body.links if body.links is not None else existing.links,
            )
        else:
            title = (body.title or page_id).strip()
            page = WikiPage(
                page_id=page_id,
                title=title,
                category=body.category or "概念",
                infobox=body.infobox or {},
                content=body.content or "",
                links=body.links or [],
            )
        state.wiki.upsert_page(page)
        state.wiki.log_entry(f"人工编辑页面：{page.title}")
        store.save_session(state)
        return {"page": page.model_dump(), "version": state.wiki.version}
    finally:
        lock.release()


@router.post("/{session_id}/wiki/maintain")
def maintain_session_wiki(session_id: str) -> dict:
    """触发一次会话 Wiki 增量维护。"""
    client = require_client()
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，无法维护 Wiki。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        if state.wiki is None:
            state.wiki = WorldWiki(title=state.title)
        session = TRPGSession(state, client, wiki_agent=build_wiki_agent(client))
        changed, deleted = session.maintain_wiki()
        store.save_session(state)
        return {
            "changed": changed,
            "deleted": deleted,
            "version": state.wiki.version,
        }
    finally:
        lock.release()


@router.post("/{session_id}/wiki/export-to-work")
def export_wiki_to_work(session_id: str, body: ExportWikiToWorkRequest) -> dict:
    """把会话 Wiki 沉淀到写作工坊作品库（新建或覆盖指定作品）。"""
    state = _load_session_or_404(session_id)
    if state.wiki is None:
        raise HTTPException(status_code=400, detail="当前会话暂无可导出的 Wiki 内容")

    work_store = get_work_store()
    wiki_copy = WorldWiki.from_dict(state.wiki.to_dict())

    target_id = (body.work_id or "").strip()
    if target_id:
        if not work_store.work_dir(target_id).is_dir():
            raise HTTPException(status_code=404, detail=f"未找到目标作品：{target_id}")
        _, memory = work_store.load_work(target_id)
        memory.world_wiki = wiki_copy
        work_store.save_work(target_id, memory)
        target_title = body.title or memory.metadata.get("title") or target_id
        for w in work_store.list_works():
            if w.get("id") == target_id:
                target_title = w.get("title", target_title)
                break
        return {"work_id": target_id, "title": target_title}

    target_title = (body.title or state.title or "跑团设定集").strip()
    new_work_id = work_store.create_work(target_title)
    _, memory = work_store.load_work(new_work_id)
    memory.world_wiki = wiki_copy
    work_store.save_work(new_work_id, memory)
    return {"work_id": new_work_id, "title": target_title}


@router.post("/{session_id}/wiki/import-preset")
def import_preset_wiki_to_session(session_id: str, body: ImportPresetWikiRequest) -> dict:
    """将预埋基础世界观 Wiki 导入或合并到当前会话（独立副本）。"""
    from trpg.preset_wikis import merge_preset_into_wiki

    mode = (body.mode or "merge").strip().lower()
    if mode not in ("merge", "replace"):
        raise HTTPException(status_code=400, detail=f"不支持的导入模式：{body.mode}")

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，无法导入 Wiki。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        try:
            wiki, added = merge_preset_into_wiki(
                state.wiki,
                body.preset_wiki_id.strip(),
                mode=mode,  # type: ignore[arg-type]
                extra_dir=get_user_preset_wikis_dir(),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        state.wiki = wiki
        state.preset_wiki_id = body.preset_wiki_id.strip()
        store.save_session(state)
        return {
            "preset_wiki_id": state.preset_wiki_id,
            "mode": mode,
            "added": added,
            "total_pages": len(wiki.pages),
            "version": wiki.version,
        }
    finally:
        lock.release()


@router.post("/{session_id}/characters/import")
def import_character_into_session(session_id: str, body: ImportSessionCharacterRequest) -> dict:
    """将统一角色库中的角色或外部角色数据导入正在进行的跑团会话。"""
    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再导入角色。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        lib = get_character_library()

        cards: List[CharacterCard] = []
        if body.character_id.strip():
            found = lib.get(body.character_id.strip())
            if found is None:
                raise HTTPException(status_code=404, detail=f"统一角色库中未找到角色：{body.character_id}")
            cards = [found]
        elif body.content.strip():
            try:
                res = import_characters_unified(
                    body.content,
                    format_hint=body.format,
                    ruleset_hint=state.ruleset,
                    kind_hint="pc" if body.role == "pc" else "companion",
                )
                cards = res.characters
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            raise HTTPException(status_code=400, detail="请指定 character_id 或传入角色 content")

        imported_names: List[str] = []
        for card in cards:
            imported_names.append(card.name)
            if body.role == "pc":
                state.persona = character_to_persona(card, target_ruleset=state.ruleset)
            elif body.role == "companion":
                replaced = False
                for idx, existing in enumerate(state.characters):
                    if existing.name == card.name:
                        card.asset_actor_id = existing.asset_actor_id
                        state.characters[idx] = card
                        replaced = True
                        break
                if not replaced:
                    state.characters.append(card)

            if body.sync_wiki or body.role == "wiki_only":
                if state.wiki is None:
                    state.wiki = WorldWiki(title=state.title)
                state.wiki.upsert_page(character_to_wiki_page(card))
                state.wiki.log_entry(f"导入角色：{card.name}（{body.role}）")

        store.save_session(state)
        return {
            "imported": imported_names,
            "role": body.role,
            "state": strip_private_state(state),
        }
    finally:
        lock.release()


# -------------------- 重要资产台账（ENH-001） --------------------


@router.get("/{session_id}/assets")
def list_session_assets(session_id: str) -> dict:
    """列出当前会话已登记的重要资产台账（AST-xxxx）。"""
    state = _load_session_or_404(session_id)
    return {
        "assets": [a.model_dump() for a in (state.assets or [])],
        "asset_seq": int(state.asset_seq or 0),
        "count": len(state.assets or []),
    }


@router.post("/{session_id}/assets")
def create_session_asset(session_id: str, body: CreateAssetRequest) -> dict:
    """登记新重要资产并自动分配 AST-xxxx 编号。"""
    from trpg.assets import register_asset

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再登记资产。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        save_turn_snapshot(state)
        asset = register_asset(
            state,
            name=body.name,
            category=body.category,
            owner=body.owner,
            holder=body.holder,
            location=body.location,
            status=body.status,
            equipped=body.equipped,
            aliases=body.aliases,
            applicable_skills=body.applicable_skills,
            modifiers=body.modifiers,
            effect_key=body.effect_key,
            notes=body.notes,
            current_round=int(state.round or 0),
            reason=body.reason,
        )
        store.save_session(state)
        return {
            "asset": asset.model_dump(),
            "assets": [a.model_dump() for a in state.assets],
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        lock.release()


@router.patch("/{session_id}/assets/{asset_id}")
def update_session_asset(session_id: str, asset_id: str, body: UpdateAssetRequest) -> dict:
    """更新指定重要资产并记录变更原因历史。"""
    from trpg.assets import apply_asset_updates, find_asset
    from trpg.models import AssetChangeRecord, AssetUpdate

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再更新资产。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        existing = find_asset(state, asset_id=asset_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"未找到资产：{asset_id}")

        reason = (body.reason or "").strip() or "手动调整"
        current_round = int(state.round or 0)

        save_turn_snapshot(state)
        fields = body.model_dump(exclude_none=True, exclude={"name", "notes",
                                "aliases", "applicable_skills", "reason"})
        upd = AssetUpdate(op="update", asset_id=existing.asset_id, rename_to=body.name,
                          reason=reason, **fields)
        from trpg.assets import resolve_update
        resolve_update(state, upd)
        apply_asset_updates(state, [upd], current_round=current_round)
        for field in ("aliases", "applicable_skills", "notes"):
            new = getattr(body, field)
            if new is None:
                continue
            new = new.strip() if isinstance(new, str) else [v.strip() for v in new if v.strip()]
            old = getattr(existing, field)
            if old != new:
                existing.history.append(AssetChangeRecord(round=current_round, field=field,
                    old_value=str(old), new_value=str(new), reason=reason))
                setattr(existing, field, new)

        store.save_session(state)
        return {
            "asset": existing.model_dump(),
            "assets": [a.model_dump() for a in state.assets],
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        lock.release()


@router.delete("/{session_id}/assets/{asset_id}")
def delete_session_asset(session_id: str, asset_id: str) -> dict:
    """删除指定重要资产记录。"""
    from trpg.assets import find_asset

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再删除资产。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        existing = find_asset(state, asset_id=asset_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"未找到资产：{asset_id}")
        if any(a.location.strip().casefold() == "@" + existing.asset_id.casefold() for a in state.assets):
            raise HTTPException(status_code=409, detail="请先移出容器中的资产。")
        save_turn_snapshot(state)
        state.assets = [a for a in state.assets if a.asset_id != existing.asset_id]
        store.save_session(state)
        return {
            "ok": True,
            "deleted_asset_id": existing.asset_id,
            "assets": [a.model_dump() for a in state.assets],
        }
    finally:
        lock.release()


# -------------------- 统一游戏时钟（FEAT-002） --------------------


@router.get("/{session_id}/clock")
def get_session_clock(session_id: str) -> dict:
    """返回统一游戏时钟的格式化视图与原始时钟对象。"""
    from trpg.world_clock import format_game_time

    state = _load_session_or_404(session_id)
    return {
        **format_game_time(state.game_clock),
        "clock": state.game_clock.model_dump(),
    }


@router.patch("/{session_id}/clock")
def patch_session_clock(session_id: str, body: ClockPatchRequest) -> dict:
    """推进游戏时钟、修改默认步进或增删改预约日程与长期工程。"""
    from trpg.models import LongTermProject, ScheduledAppointment
    from trpg.world_clock import advance_game_clock, format_game_time

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再调整游戏时钟。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        clock = state.game_clock
        advance_result: Optional[Dict[str, Any]] = None

        if body.start_date is not None and body.start_date.strip():
            clock.start_date = body.start_date.strip()
        if body.default_turn_minutes is not None:
            clock.default_turn_minutes = int(body.default_turn_minutes)
        if body.total_minutes is not None:
            clock.total_minutes = max(0, int(body.total_minutes))
        if body.advance_minutes is not None:
            advance_result = advance_game_clock(clock, int(body.advance_minutes), reason=body.reason)

        if body.add_appointment is not None:
            raw_appt = body.add_appointment
            title = str(raw_appt.get("title") or "").strip()
            if not title:
                raise HTTPException(status_code=400, detail="预约标题不能为空")
            appt = ScheduledAppointment(
                title=title,
                due_minute=max(0, int(raw_appt.get("due_minute", clock.total_minutes))),
                location=str(raw_appt.get("location") or "").strip(),
                counterparty=str(raw_appt.get("counterparty") or "").strip(),
                status=raw_appt.get("status") or "pending",
                notes=str(raw_appt.get("notes") or "").strip(),
            )
            clock.appointments.append(appt)

        if body.update_appointment is not None:
            raw_upd = body.update_appointment
            target_id = str(raw_upd.get("id") or "").strip()
            target = next((a for a in clock.appointments if a.id == target_id), None)
            if target is None:
                raise HTTPException(status_code=404, detail=f"未找到预约日程：{target_id}")
            for field in ("title", "location", "counterparty", "notes"):
                if field in raw_upd and raw_upd[field] is not None:
                    setattr(target, field, str(raw_upd[field]).strip())
            if "due_minute" in raw_upd and raw_upd["due_minute"] is not None:
                target.due_minute = max(0, int(raw_upd["due_minute"]))
            if raw_upd.get("status") in ("pending", "due", "completed", "missed", "cancelled"):
                target.status = raw_upd["status"]

        if body.delete_appointment_id:
            target_id = body.delete_appointment_id.strip()
            clock.appointments = [a for a in clock.appointments if a.id != target_id]

        if body.add_project is not None:
            raw_proj = body.add_project
            title = str(raw_proj.get("title") or "").strip()
            if not title:
                raise HTTPException(status_code=400, detail="长期工程标题不能为空")
            proj = LongTermProject(
                title=title,
                required_minutes=max(1, int(raw_proj.get("required_minutes", 120))),
                elapsed_minutes=max(0, int(raw_proj.get("elapsed_minutes", 0))),
                status=raw_proj.get("status") or "active",
                notes=str(raw_proj.get("notes") or "").strip(),
            )
            clock.projects.append(proj)

        if body.update_project is not None:
            raw_upd = body.update_project
            target_id = str(raw_upd.get("id") or "").strip()
            target = next((p for p in clock.projects if p.id == target_id), None)
            if target is None:
                raise HTTPException(status_code=404, detail=f"未找到长期工程：{target_id}")
            for field in ("title", "notes"):
                if field in raw_upd and raw_upd[field] is not None:
                    setattr(target, field, str(raw_upd[field]).strip())
            if "required_minutes" in raw_upd and raw_upd["required_minutes"] is not None:
                target.required_minutes = max(1, int(raw_upd["required_minutes"]))
            if "elapsed_minutes" in raw_upd and raw_upd["elapsed_minutes"] is not None:
                target.elapsed_minutes = max(0, int(raw_upd["elapsed_minutes"]))
            if raw_upd.get("status") in ("active", "paused", "completed"):
                target.status = raw_upd["status"]

        if body.delete_project_id:
            target_id = body.delete_project_id.strip()
            clock.projects = [p for p in clock.projects if p.id != target_id]

        store.save_session(state)
        payload = {
            **format_game_time(clock),
            "clock": clock.model_dump(),
        }
        if advance_result is not None:
            payload["advance_result"] = advance_result
        return payload
    finally:
        lock.release()


# -------------------- 个人终端与只读智能助理（FEAT-003） --------------------


@router.get("/{session_id}/terminal")
def get_session_terminal(session_id: str) -> dict:
    """获取玩家个人终端仪表盘（严格脱敏）。"""
    from trpg.terminal import build_terminal_dashboard

    state = _load_session_or_404(session_id)
    return build_terminal_dashboard(state)


@router.post("/{session_id}/terminal/todos")
def create_terminal_todo(session_id: str, body: CreateTodoRequest) -> dict:
    """新增个人终端待办事项。"""
    from trpg.terminal import add_todo

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再添加待办。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        try:
            todo = add_todo(
                state,
                title=body.title,
                detail=body.detail,
                priority=body.priority,
                due_minute=body.due_minute,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.save_session(state)
        return {
            "todo": todo.model_dump(),
            "todos": [t.model_dump() for t in state.terminal.todos],
        }
    finally:
        lock.release()


@router.patch("/{session_id}/terminal/todos/{todo_id}")
def update_terminal_todo(session_id: str, todo_id: str, body: UpdateTodoRequest) -> dict:
    """更新个人终端待办事项。"""
    from trpg.terminal import update_todo

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再修改待办。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        updates = body.model_dump(exclude_none=True)
        todo = update_todo(state, todo_id, **updates)
        if todo is None:
            raise HTTPException(status_code=404, detail=f"未找到待办：{todo_id}")
        store.save_session(state)
        return {
            "todo": todo.model_dump(),
            "todos": [t.model_dump() for t in state.terminal.todos],
        }
    finally:
        lock.release()


@router.delete("/{session_id}/terminal/todos/{todo_id}")
def delete_terminal_todo(session_id: str, todo_id: str) -> dict:
    """删除个人终端待办事项。"""
    from trpg.terminal import delete_todo

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再删除待办。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        ok = delete_todo(state, todo_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"未找到待办：{todo_id}")
        store.save_session(state)
        return {
            "ok": True,
            "todos": [t.model_dump() for t in state.terminal.todos],
        }
    finally:
        lock.release()


@router.post("/{session_id}/terminal/ask")
def ask_terminal_assistant_endpoint(session_id: str, body: TerminalAskRequest) -> dict:
    """只读查询随身个人终端智能助理（未配置 LLM 时自动降级本地摘要，绝不报错崩盘）。"""
    from trpg.terminal import ask_terminal_assistant

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再查询终端助理。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        try:
            client = get_client()
        except Exception:
            client = None
        try:
            turn = ask_terminal_assistant(state, client, body.question)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.save_session(state)
        return {
            "turn": turn.model_dump(),
            "assistant_history": [h.model_dump() for h in state.terminal.assistant_history],
        }
    finally:
        lock.release()


# -------------------- 角色记忆隔离（ENH-003） --------------------


@router.get("/{session_id}/characters/{char_name}/memories")
def get_character_memories(session_id: str, char_name: str) -> dict:
    """严格按角色视角过滤记忆条目，区分 witnessed（亲历）/ hearsay（听闻）/ private（私人）。"""
    state = _load_session_or_404(session_id)
    target = (char_name or "").strip()
    if not target:
        raise HTTPException(status_code=400, detail="角色名不能为空")

    witnessed: List[dict] = []
    hearsay: List[dict] = []
    private: List[dict] = []

    for entry in state.memory_entries:
        vis = entry.visibility or "public"
        if vis == "ooc":
            continue
        item = entry.model_dump()
        if vis == "private":
            if (entry.owner or "").strip() == target:
                private.append(item)
        elif vis == "witnessed":
            if target in (entry.witnesses or []):
                witnessed.append(item)
        elif vis == "hearsay":
            if target in (entry.known_by or []):
                hearsay.append(item)
        else:
            # public 记忆默认对所有角色可见，归入亲历/公开列表
            if target in (entry.witnesses or []) or not entry.witnesses:
                witnessed.append(item)
            elif target in (entry.known_by or []):
                hearsay.append(item)

    return {
        "character": target,
        "witnessed": witnessed,
        "hearsay": hearsay,
        "private": private,
    }


@router.post("/{session_id}/memories")
def create_session_memory(session_id: str, body: CreateMemoryRequest) -> dict:
    """新增一条带可见范围（public/witnessed/hearsay/private/ooc）的记忆条目。"""
    from trpg.models import MemoryEntry

    lock = get_session_lock(session_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="该会话正在处理回合，请稍后再写入记忆。")
    try:
        store = get_trpg_store()
        state = _load_session_or_404(session_id)
        cur_round = int(state.round or 0)
        entry = MemoryEntry(
            round_start=cur_round,
            round_end=cur_round,
            kind=body.kind,
            content=body.content.strip(),
            entities=[e.strip() for e in body.entities if (e or "").strip()],
            keywords=[k.strip() for k in body.keywords if (k or "").strip()],
            importance=body.importance,
            visibility=body.visibility,
            witnesses=[w.strip() for w in body.witnesses if (w or "").strip()],
            known_by=[k.strip() for k in body.known_by if (k or "").strip()],
            owner=body.owner.strip(),
            source_note=body.source_note.strip(),
        )
        state.memory_entries.append(entry)
        store.save_session(state)
        return {
            "memory": entry.model_dump(),
            "count": len(state.memory_entries),
        }
    finally:
        lock.release()
