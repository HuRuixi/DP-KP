"""prompt 组装：借鉴 SillyTavern 的分段骨架（DM 与角色两套）。

DM：主提示（含规则与 <<<STATE>>> 协议） → 世界wiki → 战役场景 → 当前场景 →
    剧情摘要 → KP/DM 私密信息 → 出场角色 → 玩家角色 → 角色表 → 游戏变量 →
    世界规则 → 历史（仅 summary_upto 之后） → 史后指令
角色：主提示 → 世界wiki → 角色卡 → 战役场景 → 其他角色 → 发言示例 →
    剧情摘要 → 历史+角色注 → 防串戏 nudge
"""

import json
import re
from typing import List, Optional

from writing_assistant import WorldWiki

from .humanizer import HumanizerConfig, expand_deterministic_macros
from .models import CharacterCard, ChatMessage, SessionState
from .pipeline.adversary import DefaultAdversaryController
from .pipeline.context_manager import (
    DM_SYSTEM_PROMPT,
    MAX_HISTORY_CHARS,
    STATE_MARKER,
    DefaultContextManager,
    DefaultWorldStateProjector,
    _compute_idle_minutes,
    _format_history_lines,
    _get_humanizer,
)
from .pipeline.interfaces import ContextManager, ParsedPlayerInput
from .pipeline.retrievers import (
    KeywordDynamicWikiRetriever,
    KeywordLongTermMemoryRetriever,
)
from .rules import get_ruleset

DEFAULT_CHARACTER_PROMPT = """你是一位入戏的角色扮演演员。严格以给定角色的身份、口吻、动机与知识说话和行动：
不跳出角色，不预知角色不知道的信息，不代替其他角色或主持人说话。"""

# 角色视角必须物理剔除的显式 OOC 前缀与内部系统校验/门禁提示（BUG-004）
_CHAR_OOC_PREFIX_RE = re.compile(
    r"^\s*(?:/(?:ooc|fix|correct|修正|纠正)|[\(\[（【]\s*(?:ooc|场外|修正|纠正)\s*[:：\]）】\)]*|\(\(|（（|(?:ooc|场外|修正|纠正)\s*[:：])",
    flags=re.IGNORECASE,
)
_INTERNAL_SYS_NOISE = ("状态校验｜", "软门禁提醒", "门禁拦截", "只读 OOC 查询保护")


def filter_messages_for_character(
    messages: List[ChatMessage],
    char_name: str,
    state: Optional[SessionState] = None,
) -> List[ChatMessage]:
    """按角色视角物理隔离历史消息（BUG-004）：剔除 OOC、内部校验提示与不在场期间的消息。"""
    filtered: List[ChatMessage] = []
    for msg in messages:
        # 1. 显式标记为 OOC 的消息
        if msg.meta.get("ooc") is True:
            continue
        # 2. 内部校验/门禁系统提示
        if msg.kind == "system":
            if any(marker in (msg.content or "") for marker in _INTERNAL_SYS_NOISE):
                continue
        else:
            # 3. 含显式 OOC/修正前缀的发言（兼容未打 meta 标记的旧会话历史）
            if _CHAR_OOC_PREFIX_RE.match(msg.content or ""):
                continue
            # 4. 明确标注了在场名单且不含本角色的消息
            present = msg.meta.get("present")
            if isinstance(present, list) and len(present) > 0 and char_name not in present:
                continue
        filtered.append(msg)
    return filtered


def build_character_memory_context(
    state: SessionState,
    char_name: str,
    max_chars: int = 700,
) -> str:
    """严格隔离构建单角色可见记忆上下文（ENH-003）：亲历 / 听闻 / 私人秘密三栏分离。

    绝不泄漏 visibility=='ooc'、其他角色的 private 记忆或该角色未在场的 witnessed 记忆。
    """
    witnessed: List[str] = []
    hearsay: List[str] = []
    private: List[str] = []

    for entry in reversed(state.memory_entries):
        text = (entry.content or "").strip()
        if not text:
            continue
        vis = getattr(entry, "visibility", "public") or "public"
        if vis == "ooc" or entry.kind == "correction":
            continue
        if vis == "public":
            witnessed.append(f"- {text}")
        elif vis == "witnessed":
            if char_name in (entry.witnesses or []):
                witnessed.append(f"- {text}")
        elif vis == "hearsay":
            if char_name in (entry.known_by or []):
                src = f"｜{entry.source_note}" if entry.source_note else ""
                hearsay.append(f"- {text}（听闻，未必亲眼所见{src}）")
        elif vis == "private":
            if (entry.owner or "").strip() == char_name:
                private.append(f"- {text}")

    # 恢复时间正序展示并控制字符预算
    sections: List[str] = []
    used = 0

    def _pack(title: str, lines: List[str]) -> None:
        nonlocal used
        if not lines or used >= max_chars:
            return
        chosen: List[str] = []
        header = f"【{title}】"
        cost = len(header) + 2
        for line in lines:  # lines 为倒序（最新优先）
            if used + cost + len(line) + 1 > max_chars and chosen:
                break
            chosen.append(line)
            cost += len(line) + 1
        if chosen:
            chosen.reverse()
            sections.append(header + "\n" + "\n".join(chosen))
            used += cost

    _pack("私人秘密/内心记忆", private)
    _pack("亲历记忆", witnessed)
    _pack("听闻/传闻", hearsay)
    return "\n\n".join(sections)


def _wiki_digest(wiki: Optional[WorldWiki], max_chars: int = 1200) -> str:
    if wiki is None:
        return ""
    return wiki.to_context(max_chars=max_chars)


def _characters_brief(state: SessionState, exclude: str = "") -> str:
    """角色速览（DM 视角全员；角色视角排除自己）。"""
    lines = []
    status_map = state.variables.get("status", {})
    for card in state.characters:
        if card.name == exclude:
            continue
        muted_tag = "（已静音）" if card.name in state.muted else ""
        personality = f"｜性格：{card.personality}" if card.personality else ""
        status = status_map.get(card.name, "")
        if not status and card.sheet and card.sheet.conditions:
            status = "、".join(card.sheet.conditions)
        status_text = f"｜当前状态：{status}" if status else ""
        lines.append(f"- {card.name}{muted_tag}{personality}{status_text}")
    return "\n".join(lines)


def _history_text(
    messages: List[ChatMessage],
    max_chars: int = MAX_HISTORY_CHARS,
    gm_title: str = "DM",
    humanizer: Optional[HumanizerConfig] = None,
    authors_note: str = "",
    authors_note_depth: int = 3,
) -> str:
    """对话历史（保新弃旧；支持只读反 AI 腔清洗与截断前作者注锚定）。"""
    text, _, _ = _format_history_lines(
        messages,
        max_chars=max_chars,
        gm_title=gm_title,
        humanizer=humanizer,
        authors_note=authors_note,
        authors_note_depth=authors_note_depth,
    )
    return text


def _substitute(text: str, char_name: str, user_name: str) -> str:
    """{{char}}/{{user}} 宏替换（SillyTavern 约定）。"""
    return text.replace("{{char}}", char_name).replace("{{user}}", user_name)


def _mes_examples(card: CharacterCard, user_name: str, max_blocks: int = 2) -> str:
    """示例对话（<START> 分隔，取前 max_blocks 块，宏替换）。"""
    raw = card.mes_example.strip()
    if not raw:
        return ""
    blocks = [b.strip() for b in raw.split("<START>") if b.strip()]
    return "\n\n".join(_substitute(b, card.name, user_name) for b in blocks[:max_blocks])


def _scene_text(state: SessionState) -> str:
    """格式化当前场景信息。"""
    items = []
    if state.scene.location:
        items.append(f"地点：{state.scene.location}")
    if state.scene.time:
        items.append(f"时间：{state.scene.time}")
    if state.scene.mood:
        items.append(f"氛围：{state.scene.mood}")
    return "｜".join(items)


def _sheets_digest(state: SessionState) -> str:
    """组装 PC 与 AI 同伴的角色表摘要。"""
    ruleset = get_ruleset(state.ruleset)
    blocks = []
    if state.mode == "扮演" and state.persona.sheet is not None:
        blocks.append("[PC] " + ruleset.sheet_summary(state.persona.sheet))
    for card in state.characters:
        if card.sheet is not None:
            blocks.append("[同伴] " + ruleset.sheet_summary(card.sheet))
    return "\n".join(blocks)


def _recent_messages(state: SessionState) -> List[ChatMessage]:
    """仅返回未折叠进摘要的消息切片。"""
    upto = max(0, min(state.summary_upto, len(state.messages)))
    return state.messages[upto:]


def _prepared_wiki_context(state: SessionState, max_chars: int = 1400) -> str:
    """提取备团阶段选定的重点 Wiki 页面正文，供 DM/KP 每轮精准参考。"""
    if state.wiki is None or not state.prepared_wiki_pages:
        return ""
    blocks: List[str] = []
    total = 0
    seen = set()
    for name in state.prepared_wiki_pages:
        page = state.wiki.get_page(name) or state.wiki.find_by_title(name)
        if page is None:
            continue
        pid = page.normalized_id()
        if pid in seen:
            continue
        seen.add(pid)
        snippet = page.content.strip()
        if len(snippet) > 360:
            snippet = snippet[:360] + "……"
        block = f"### [{page.category}] {page.title}\n{snippet}"
        if total + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)


def build_prep_messages(state: SessionState) -> List[dict]:
    """组装开团前隐式备团的 messages：支持 structured（三幕结构）与 open_world（开放世界沙盒）两种模式。"""
    ruleset = get_ruleset(state.ruleset)
    if state.prep_mode == "open_world":
        sys_prompt = (
            f"你是一位资深沙盒跑团主持人（{ruleset.gm_title}）。"
            "战役即将以【开放世界局势】模式开团，请你在幕后完成隐式备团（玩家看不到这些内容）：\n"
            "1. 结合规则集、战役背景、私密设定、出场角色与已有世界 Wiki，构思一份非线性「开放世界局势简报」（outline，300–500字），"
            "须包含：势力生态与当前动态、至少 3 条可自由承接或忽略的区域自由委托/传闻钩子、关键 NPC 日程与动机、潜在冲突触发点。"
            "严禁预设强制三幕剧本、固定高潮或唯一主线结局；保持开放沙盒弹性，让世界随玩家选择自然演化。\n"
            "2. 从下方世界 Wiki 目录中挑选 2–5 个本次战役最需要反复查阅的基础条目（key_wiki_pages，填准确页面标题）。\n"
            "3. 若战役背景/私密设定/Wiki 中存在明确敌对势力或持续逼近的危机，可登记 0–2 条幕后时钟（adversary_clocks，须含公开代称 public_alias、表面目标 goal、幕后阴谋 secret_agenda、max_segments=6）；无明确反派时留空 []，严禁硬造。\n"
            "注意：不要写开场旁白，只输出供你后续主持参考的幕后开放世界局势简报。"
        )
        user_tail = "\n\n请输出开放世界局势隐式备团结果。"
    else:
        sys_prompt = (
            f"你是一位资深桌面角色扮演主持人（{ruleset.gm_title}）。"
            "战役即将开团，请你在幕后完成隐式备团（玩家看不到这些内容）：\n"
            "1. 结合规则集、战役背景、私密设定、出场角色与已有世界 Wiki，构思一份紧凑实用的「故事大纲」（outline，300–500字），"
            "包含：核心矛盾、三幕推进节点（开端/升级/高潮与结局条件）、关键线索链、主要 NPC/反派动机及若干自由分支应对。\n"
            "2. 从下方世界 Wiki 目录中挑选 2–5 个本次战役最需要反复查阅的基础条目（key_wiki_pages，填准确页面标题）。\n"
            "3. 若战役背景/私密设定/Wiki 中存在明确敌对势力或持续逼近的危机，可登记 0–2 条幕后时钟（adversary_clocks，须含公开代称 public_alias、表面目标 goal、幕后阴谋 secret_agenda、max_segments=6）；无明确反派时留空 []，严禁硬造。\n"
            "注意：不要写开场旁白，只输出供你后续主持参考的幕后备团方案。"
        )
        user_tail = "\n\n请输出隐式备团结果。"
    parts = [f"【冒险标题】{state.title}", f"【规则集】{ruleset.name}（{ruleset.gm_title}）"]
    if state.scenario.strip():
        parts.append(f"【战役背景（玩家可见）】\n{state.scenario.strip()}")
    if state.secrets.strip():
        parts.append(f"【模组/主持人私密设定】\n{state.secrets.strip()}")
    if state.mode == "扮演" and (state.persona.description.strip() or state.persona.name):
        parts.append(f"【玩家角色 {state.persona.name}】\n{state.persona.description.strip() or '（待展开）'}")
    brief = _characters_brief(state)
    if brief:
        parts.append(f"【AI 同伴】\n{brief}")
    if state.wiki is not None and state.wiki.pages:
        parts.append(f"【可用基础世界 Wiki 目录】\n{state.wiki.index_markdown()}")
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n\n".join(parts) + user_tail},
    ]


def build_dm_messages(
    state: SessionState,
    parsed_input: Optional[ParsedPlayerInput] = None,
    context_manager: Optional[ContextManager] = None,
) -> List[dict]:
    """组装 DM/KP 本轮旁白的 messages（委托 ContextManager 汇聚五路动态上下文）。"""
    cm = context_manager
    if cm is None:
        cm = DefaultContextManager(
            world_projector=DefaultWorldStateProjector(),
            wiki_retriever=KeywordDynamicWikiRetriever(),
            memory_retriever=KeywordLongTermMemoryRetriever(),
            adversary_engine=DefaultAdversaryController(),
        )
    messages, _ = cm.build_dm_context(state, parsed_input=parsed_input)
    return messages


def build_character_messages(state: SessionState, card: CharacterCard) -> List[dict]:
    """组装单个角色的扮演 messages（防串戏：只以该角色身份发言）。"""
    system_prompt = card.system_prompt.strip() or DEFAULT_CHARACTER_PROMPT
    user_name = state.persona.name

    parts = [system_prompt]
    wiki_text = _wiki_digest(state.wiki, max_chars=900)
    if wiki_text:
        parts.append(wiki_text)
    card_block = f"【你是 {card.name}】\n{_substitute(card.description, card.name, user_name)}"
    if card.personality:
        card_block += f"\n性格：{card.personality}"
    parts.append(card_block)
    if state.scenario.strip():
        parts.append(f"【战役场景】\n{state.scenario.strip()}")
    if state.summary.strip():
        parts.append(f"【剧情摘要】\n{state.summary.strip()}")
    mem_ctx = build_character_memory_context(state, card.name, max_chars=700)
    if mem_ctx:
        parts.append(mem_ctx)
    others = _characters_brief(state, exclude=card.name)
    if others:
        parts.append(f"【其他角色（他们不是你）】\n{others}")
    examples = _mes_examples(card, user_name)
    if examples:
        parts.append(f"【发言示例】\n{examples}")

    hcfg = _get_humanizer(state)
    idle_minutes = _compute_idle_minutes(state) if hcfg.enabled else None
    use_macros = hcfg.enabled and hcfg.memory.enable_deterministic_macros

    filtered_history = filter_messages_for_character(_recent_messages(state), card.name, state=state)

    # 可选回注仅属于本角色自己的最近 1 轮思考摘要（严禁泄漏他人或 DM 思考）
    if (
        hcfg.enabled
        and hcfg.hygiene.isolate_reasoning
        and hcfg.hygiene.reinject_recent_reasoning >= 1
    ):
        for prev_msg in reversed(filtered_history):
            if prev_msg.kind == "character" and prev_msg.name == card.name:
                raw_reason = prev_msg.meta.get("reasoning")
                if isinstance(raw_reason, str) and raw_reason.strip():
                    parts.append(f"【{card.name} 上一轮内心思考参考】\n{raw_reason.strip()[:260]}")
                    break

    an_note = ""
    an_interval = max(1, int(hcfg.framing.authors_note_interval)) if hcfg.enabled else 1
    if (
        hcfg.enabled
        and hcfg.framing.authors_note.strip()
        and (an_interval == 1 or state.round % an_interval == 0)
    ):
        an_note = hcfg.framing.authors_note.strip()
        if use_macros:
            an_note = expand_deterministic_macros(
                an_note,
                session_id=state.session_id,
                reroll_seed=0,
                idle_minutes=idle_minutes,
            )

    user_content = _history_text(
        filtered_history,
        humanizer=hcfg,
        authors_note=an_note,
        authors_note_depth=hcfg.framing.authors_note_depth,
    )
    if card.depth_prompt.strip():
        depth_text = _substitute(card.depth_prompt.strip(), card.name, user_name)
        if use_macros:
            depth_text = expand_deterministic_macros(
                depth_text,
                session_id=state.session_id,
                reroll_seed=0,
                idle_minutes=idle_minutes,
            )
        user_content += f"\n\n【{card.name} 角色注】{depth_text}"
    if card.post_history_instructions.strip():
        post_text = card.post_history_instructions.strip()
        if use_macros:
            post_text = expand_deterministic_macros(
                post_text,
                session_id=state.session_id,
                reroll_seed=0,
                idle_minutes=idle_minutes,
            )
        user_content += f"\n\n【史后指令】{post_text}"
    # 防串戏 nudge（借鉴 SillyTavern 群聊 group nudge）
    user_content += (
        f"\n\n[Write the next reply only as {card.name}] "
        f"仅以「{card.name}」的身份说一段话（台词或行动描述，不超过 150 字），"
        f"不要扮演其他角色，不要写旁白。"
    )
    return [
        {"role": "system", "content": "\n\n".join(parts)},
        {"role": "user", "content": user_content},
    ]


def build_summary_messages(existing_summary: str, messages: List[ChatMessage]) -> List[dict]:
    """组装滚动剧情摘要折叠的 messages（跳过 OOC/场外修正消息）。"""
    lines = []
    for msg in messages:
        if msg.meta.get("ooc") is True:
            continue
        if msg.kind == "system":
            lines.append(f"【系统】{msg.content}")
        else:
            lines.append(f"{msg.name}：{msg.content}")
    transcript = "\n".join(lines)
    prev = existing_summary.strip() or "（无）"
    return [
        {
            "role": "system",
            "content": (
                "你是 TRPG 记录员。请把「旧剧情摘要」和「新增对话」合并为简洁的中文剧情摘要（不超过 400 字），"
                "保留关键线索、人物状态变化、重要检定结果与当前目标，忽略寒暄与重复描写。"
            ),
        },
        {
            "role": "user",
            "content": f"【旧剧情摘要】\n{prev}\n\n【新增对话】\n{transcript}\n\n请输出合并后的剧情摘要：",
        },
    ]
