"""第 2 层：提示词编排、文学技法引导、确定性宏展开、浮动作者注与角色序列规范化。"""

import hashlib
import re
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from .config import HumanizerConfig, ModelCapabilities

# -------------------- 提示词区块模型 --------------------


class PromptBlock(BaseModel):
    """结构化提示词装配块元数据。"""

    key: str = Field(..., description="区块唯一键")
    title: str = Field(..., description="区块展示标题")
    role: Literal["system", "user", "assistant"] = Field(default="system", description="消息角色")
    content: str = Field(default="", description="区块正文内容")
    priority: int = Field(default=50, description="预算裁剪优先级（数值越大越优先保留）")
    depth: Optional[int] = Field(default=None, description="可选历史插入深度（从末尾计数）")
    pin: bool = Field(default=False, description="是否锁定（裁剪时不移除）")
    redacted: bool = Field(default=False, description="是否对玩家前端脱敏")
    source: str = Field(default="", description="来源说明")


# -------------------- 去客服腔文学引导块 --------------------

_RULESET_PROSE_FLAVOR: Dict[str, str] = {
    "coc7": "保持克制、幽微而写实的调查氛围，让异常细节从日常秩序的裂隙中自然渗出。",
    "dnd5e": "画面鲜明、动势清晰，兼顾史诗感与近景触感，避免空洞形容词堆砌。",
    "cpred": "笔触冷硬利落，让霓虹、金属、噪声与阶层压迫感融进人物动作与对白。",
    "freeform": "紧贴当前战役基调，以具体场景和人物反应推动戏剧张力。",
}


def build_prose_steering_block(ruleset_id: str, config: HumanizerConfig) -> str:
    """构建中文反 AI 腔叙事技法引导块；关闭或禁用去客服腔时返回空串。"""
    if not config.enabled or not config.framing.de_assistant_prose:
        return ""
    flavor = _RULESET_PROSE_FLAVOR.get((ruleset_id or "").lower(), _RULESET_PROSE_FLAVOR["freeform"])
    return (
        "【叙事质感要求】\n"
        "- 句式长短错落：紧张瞬间用短句截断节奏，观察与铺陈时用自然长句流动，避免整齐划一的排比。\n"
        "- 感官锚定：落笔于声音、气味、光线、温度与材质触感，用具体物件替代抽象氛围词。\n"
        "- 展示而非告知：通过眼神、停顿、呼吸和小动作传递情绪，少用「他感到」「显得十分」等直接结论。\n"
        "- 拒绝机械总结：不要在段尾复盘局势、升华主题或使用「总的来说」「接下来你准备怎么办」等客服腔结语。\n"
        "- 保持人物口吻：不同 NPC 的用词习惯、句子长短和关注点必须彼此区分。\n"
        f"- 基调提示：{flavor}"
    )


# -------------------- 确定性宏展开 --------------------

_PICK_MACRO_RE = re.compile(r"\{\{pick::(.*?)\}\}")


def _format_idle_duration(idle_minutes: Optional[int]) -> str:
    """将空闲分钟数格式化为自然的中文经过时间描述。"""
    if idle_minutes is None or idle_minutes < 1:
        return "片刻"
    if idle_minutes < 60:
        return f"{idle_minutes} 分钟"
    if idle_minutes < 1440:
        hours, mins = divmod(idle_minutes, 60)
        if mins < 10:
            return f"约 {hours} 小时"
        return f"约 {hours} 小时 {mins} 分钟"
    days, rem_minutes = divmod(idle_minutes, 1440)
    rem_hours = rem_minutes // 60
    if rem_hours == 0:
        return f"{days} 天"
    return f"{days} 天 {rem_hours} 小时"


def expand_deterministic_macros(
    text: str,
    *,
    session_id: str = "",
    reroll_seed: int = 0,
    idle_minutes: Optional[int] = None,
) -> str:
    """展开 `{{pick::a::b::c}}` 与 `{{idle_duration}}` 确定性宏。

    `{{pick::...}}` 基于 SHA-256(session_id, slot_index, content, reroll_seed) 稳定抽选，
    确保同一回合内上下文可复现且可通过递增 reroll_seed 稳定重抽。
    """
    if not text or "{{" not in text:
        return text

    slot_counter = 0

    def _replace_pick(match: re.Match[str]) -> str:
        nonlocal slot_counter
        raw_inner = match.group(1)
        options = [opt for opt in raw_inner.split("::")]
        idx_slot = slot_counter
        slot_counter += 1
        if not options:
            return ""
        seed_bytes = f"{session_id}:{idx_slot}:{raw_inner}:{reroll_seed}".encode("utf-8")
        digest = hashlib.sha256(seed_bytes).digest()
        chosen = int.from_bytes(digest[:8], "big") % len(options)
        return options[chosen]

    expanded = _PICK_MACRO_RE.sub(_replace_pick, text)
    if "{{idle_duration}}" in expanded:
        expanded = expanded.replace("{{idle_duration}}", _format_idle_duration(idle_minutes))
    return expanded


# -------------------- 浮动作者注拼接 --------------------


def splice_authors_note_into_history(
    history_lines: List[str],
    note: str,
    depth: int = 3,
) -> Tuple[List[str], bool]:
    """将浮动作者注锚定插入到历史行列表距末尾 `depth` 处，返回 `(新列表, 是否已插入)`。"""
    cleaned_note = (note or "").strip()
    if not cleaned_note:
        return list(history_lines), False
    safe_depth = max(0, int(depth))
    result = list(history_lines)
    if not result:
        return [cleaned_note], True
    insert_at = max(0, len(result) - safe_depth)
    result.insert(insert_at, cleaned_note)
    return result, True


# -------------------- 角色序列规范化 --------------------

_ROLE_LABELS: Dict[str, str] = {
    "system": "系统",
    "user": "玩家",
    "assistant": "主持人",
}


def _merge_consecutive(msgs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """合并相邻同角色消息，正文间以双换行分隔。"""
    merged: List[Dict[str, str]] = []
    for msg in msgs:
        role = msg["role"]
        content = msg["content"]
        if merged and merged[-1]["role"] == role:
            if content:
                if merged[-1]["content"]:
                    merged[-1]["content"] = f"{merged[-1]['content']}\n\n{content}"
                else:
                    merged[-1]["content"] = content
        else:
            merged.append({"role": role, "content": content})
    return merged


def normalize_messages(
    messages: List[Dict[str, str]],
    mode: str = "standard",
    capabilities: Optional[ModelCapabilities] = None,
    prefill: str = "",
) -> List[Dict[str, str]]:
    """纯函数：按目标模式规范化消息角色序列，并按模型能力安全追加末尾 assistant 预填充。"""
    copied: List[Dict[str, str]] = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in (messages or [])
    ]

    normalized_mode = (mode or "standard").strip().lower()
    if normalized_mode == "standard":
        out = copied
    elif normalized_mode == "merge":
        out = _merge_consecutive(copied)
    elif normalized_mode == "semi":
        head_system: List[str] = []
        body: List[Dict[str, str]] = []
        seen_non_system = False
        for msg in copied:
            if msg["role"] == "system" and not seen_non_system:
                if msg["content"]:
                    head_system.append(msg["content"])
            elif msg["role"] == "system":
                body.append({"role": "user", "content": msg["content"]})
            else:
                seen_non_system = True
                body.append(msg)
        out = []
        if head_system:
            out.append({"role": "system", "content": "\n\n".join(head_system)})
        out.extend(_merge_consecutive(body))
    elif normalized_mode == "strict":
        all_system: List[str] = []
        body = []
        for msg in copied:
            if msg["role"] == "system":
                if msg["content"]:
                    all_system.append(msg["content"])
            else:
                body.append(msg)
        body = _merge_consecutive(body)
        # 严格交替模式下，确保首条非系统消息为 user
        if body and body[0]["role"] == "assistant":
            body.insert(0, {"role": "user", "content": "请继续。"})
        out = []
        if all_system:
            out.append({"role": "system", "content": "\n\n".join(all_system)})
        out.extend(body)
    elif normalized_mode == "single_transcript":
        lines: List[str] = []
        for msg in copied:
            if not msg["content"]:
                continue
            label = _ROLE_LABELS.get(msg["role"], msg["role"])
            lines.append(f"[{label}]\n{msg['content']}")
        out = [{"role": "user", "content": "\n\n".join(lines)}] if lines else []
    else:
        out = copied

    # 仅在能力允许且非推理模型时追加末尾 assistant 预填充
    caps = capabilities if capabilities is not None else ModelCapabilities()
    if prefill and caps.supports_prefill and not caps.is_reasoning_model:
        out.append({"role": "assistant", "content": prefill})

    return out
