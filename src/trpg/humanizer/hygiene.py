"""第 4/5 层：反 AI 腔正则清洗、防越权截断、半句裁剪、Markdown 修复与质量评估。"""

import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

from .config import HumanizerConfig, RegexScrubRule

_STATE_MARKER = "<<<STATE>>>"

# -------------------- 内置反 AI 腔规则 --------------------

DEFAULT_ANTI_SLOP_RULES: List[RegexScrubRule] = [
    RegexScrubRule(
        id="slop_cn_air_froze",
        name="空气仿佛凝固",
        pattern=r"空气仿佛凝固了?",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_cn_smirk",
        name="嘴角勾起一抹",
        pattern=r"嘴角勾起一抹[^，。！？\n]{0,8}",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_cn_chill_spine",
        name="一阵寒意顺着脊背",
        pattern=r"一阵寒意顺着脊背[^，。！？\n]{0,8}",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_cn_eyes_flash",
        name="眼底闪过一丝",
        pattern=r"眼底闪过一丝[^，。！？\n]{0,8}",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_cn_involuntarily",
        name="不由自主地",
        pattern=r"不由自主地",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_cn_like_beast",
        name="宛如一头",
        pattern=r"宛如一头[^，。！？\n]{0,8}",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_cn_time_stopped",
        name="时间仿佛静止",
        pattern=r"时间仿佛静止了?",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_en_shivers_spine",
        name="shivers down spine",
        pattern=r"shivers down [^.!?]{0,20} spine",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_en_testament",
        name="a testament to",
        pattern=r"\ba testament to\b",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
    RegexScrubRule(
        id="slop_en_delve_into",
        name="delve into",
        pattern=r"\bdelve into\b",
        replacement="",
        scope="prompt_only",
        min_depth=1,
        builtin=True,
    ),
]


# -------------------- LRU 缓存正则清洗引擎 --------------------


@lru_cache(maxsize=1000)
def _compile_regex(pattern: str, case_insensitive: bool) -> Optional[re.Pattern[str]]:
    """编译并缓存正则表达式；非法模式安全返回 None。"""
    flags = re.IGNORECASE if case_insensitive else 0
    try:
        return re.compile(pattern, flags)
    except re.error:
        return None


class RegexScrubEngine:
    """支持作用域与历史深度过滤的 LRU 正则清洗引擎。"""

    def apply(
        self,
        text: str,
        rules: Sequence[RegexScrubRule],
        *,
        scope: str,
        depth: int = 0,
    ) -> str:
        """按规则顺序清洗文本；自动跳过禁用、作用域/深度不符及非法正则。"""
        if not text or not rules:
            return text
        current = text
        for rule in rules:
            if not rule.enabled:
                continue
            if rule.scope != scope and rule.scope != "permanent":
                continue
            if depth < rule.min_depth:
                continue
            if rule.max_depth is not None and depth > rule.max_depth:
                continue
            compiled = _compile_regex(rule.pattern, rule.case_insensitive)
            if compiled is None:
                continue
            current = compiled.sub(rule.replacement, current)
        return current


# -------------------- 输出卫生与截断函数 --------------------


def strip_partial_stop_suffix(text: str, stop_strings: List[str]) -> str:
    """剥离文本末尾命中的完整停止串或其部分前缀。"""
    if not text or not stop_strings:
        return text
    cleaned = text
    # 1. 剥离完整尾部停止串（支持多停止串连续出现）
    changed = True
    while changed and cleaned:
        changed = False
        for stop in stop_strings:
            if stop and cleaned.endswith(stop):
                cleaned = cleaned[: -len(stop)]
                changed = True

    # 2. 剥离长度 >= 2 的部分前缀（避免误删正常单字符）
    longest_prefix = 0
    for stop in stop_strings:
        if not stop:
            continue
        max_k = min(len(stop) - 1, len(cleaned))
        for k in range(max_k, 1, -1):
            if cleaned.endswith(stop[:k]):
                if k > longest_prefix:
                    longest_prefix = k
                break
    if longest_prefix > 0:
        cleaned = cleaned[:-longest_prefix]
    return cleaned


_LEADING_TAKEOVER_RE = re.compile(r"^\s*(?:玩家决定|玩家说道|玩家开口|玩家说[：:])[^\n]*\n?")


def truncate_godmoding(
    text: str,
    pc_name: str,
    other_names: Optional[List[str]] = None,
) -> str:
    """截断越权代写玩家或其他受保护角色的对话行。

    仅匹配行首说话人标记（`\\n名称：` / `\\n名称:` / `\\n【名称】`），
    不会误伤普通旁白句中对角色名的正常提及。
    """
    if not text:
        return text

    cleaned = _LEADING_TAKEOVER_RE.sub("", text, count=1) if _LEADING_TAKEOVER_RE.match(text) else text
    target_names: List[str] = []
    if pc_name and pc_name.strip():
        target_names.append(pc_name.strip())
    for name in other_names or []:
        n = (name or "").strip()
        if n and n not in target_names:
            target_names.append(n)

    if not target_names:
        return cleaned

    cut_pos: Optional[int] = None
    for name in target_names:
        escaped = re.escape(name)
        pattern = re.compile(rf"\r?\n[ \t]*(?:【{escaped}】|{escaped}[ \t]*[：:])")
        match = pattern.search(cleaned)
        if match is not None:
            if cut_pos is None or match.start() < cut_pos:
                cut_pos = match.start()

    if cut_pos is not None:
        cleaned = cleaned[:cut_pos].rstrip()
    return cleaned


_CJK_OR_FULLWIDTH_END = frozenset("。！？…")
_ASCII_END = frozenset(".!?")
_CLOSING_WRAPPERS = frozenset("”’」』】）)\"'")
_DANGLING_OPENERS = frozenset("\"'“‘「『*（(")


def trim_to_end_sentence(text: str) -> str:
    """裁剪末尾未完结的半句话（兼容中文/英文/Emoji，不误截小数与 snake_case）。"""
    if not text:
        return text
    stripped = text.rstrip()
    if not stripped:
        return stripped

    n = len(stripped)
    last_end = -1
    for i, ch in enumerate(stripped):
        if ch in _CJK_OR_FULLWIDTH_END:
            last_end = i
        elif ch in _ASCII_END:
            if ch == ".":
                prev_ch = stripped[i - 1] if i > 0 else ""
                next_ch = stripped[i + 1] if i + 1 < n else ""
                # 排除小数（3.14）、域名/属性/snake_case（foo.bar / a_b.c）
                if prev_ch.isdigit() and next_ch.isdigit():
                    continue
                if prev_ch.isalnum() and next_ch.isalnum():
                    continue
                if prev_ch == "_":
                    continue
                if next_ch.isalnum():
                    continue
            last_end = i

    if last_end == -1:
        # 没有任何句末标点时原样保留，避免把整段内容清空
        return stripped

    end_idx = last_end + 1
    # 吸收紧随句末标点的重复标点与成对右引号/右括号
    while end_idx < n and (
        stripped[end_idx] in _CJK_OR_FULLWIDTH_END
        or stripped[end_idx] in _ASCII_END
        or stripped[end_idx] in _CLOSING_WRAPPERS
    ):
        end_idx += 1

    trimmed = stripped[:end_idx].rstrip()
    # 若末尾残留孤立的空白后左引号/星号，安全退回
    while trimmed and trimmed[-1] in _DANGLING_OPENERS:
        if len(trimmed) == 1 or trimmed[-2].isspace() or trimmed[-2] in _CJK_OR_FULLWIDTH_END:
            trimmed = trimmed[:-1].rstrip()
        else:
            break
    return trimmed


_DOUBLE_STAR_SPACE_RE = re.compile(r"(?<!\*)\*\*[ \t]+([^*\n]+?)[ \t]+\*\*(?!\*)")
_SINGLE_STAR_SPACE_RE = re.compile(r"(?<!\*)\*(?!\*)[ \t]+([^*\n]+?)[ \t]+(?<!\*)\*(?!\*)")
_UNDERSCORE_SPACE_RE = re.compile(r"(?<![A-Za-z0-9_])_[ \t]+([^_\n]+?)[ \t]+_(?![A-Za-z0-9_])")


def repair_markdown_storage(text: str) -> str:
    """存储安全级 Markdown 修复：仅修正 `* text *` / `** text **` / `_ text _` 内侧多余空格。"""
    if not text:
        return text
    repaired = _DOUBLE_STAR_SPACE_RE.sub(r"**\1**", text)
    repaired = _SINGLE_STAR_SPACE_RE.sub(r"*\1*", repaired)
    repaired = _UNDERSCORE_SPACE_RE.sub(r"_\1_", repaired)
    return repaired


# -------------------- 输出净化总管道 --------------------


def sanitize_output(
    text: str,
    *,
    config: HumanizerConfig,
    pc_name: str = "",
    self_name: str = "",
    other_names: Optional[List[str]] = None,
    stop_strings: Optional[List[str]] = None,
    is_ooc: bool = False,
) -> Tuple[str, List[str]]:
    """执行输出卫生净化流水线，绝不修改 `<<<STATE>>>` JSON 尾部。

    返回 `(净化后文本, 实际生效步骤列表)`。
    """
    if not text:
        return text, []

    # 严格隔离并保护 <<<STATE>>> JSON 载荷
    prose = text
    state_suffix = ""
    marker_idx = text.find(_STATE_MARKER)
    if marker_idx != -1:
        prose = text[:marker_idx]
        state_suffix = text[marker_idx:]

    applied: List[str] = []
    if stop_strings:
        after = strip_partial_stop_suffix(prose, stop_strings)
        if after != prose:
            prose = after
            applied.append("strip_partial_stop_suffix")

    if not config.enabled or is_ooc:
        return f"{prose}{state_suffix}", applied

    # 可选：去除角色回复开头的重复自我名标签
    if self_name and self_name.strip():
        s_escaped = re.escape(self_name.strip())
        label_m = re.match(rf"^[ \t]*(?:【{s_escaped}】|{s_escaped}[ \t]*[：:])[ \t]*", prose)
        if label_m:
            prose = prose[label_m.end() :]
            applied.append("strip_self_label")

    if config.hygiene.anti_godmoding and (pc_name or other_names):
        after = truncate_godmoding(prose, pc_name=pc_name, other_names=other_names)
        if after != prose:
            prose = after
            applied.append("truncate_godmoding")

    if config.hygiene.repair_markdown_storage:
        after = repair_markdown_storage(prose)
        if after != prose:
            prose = after
            applied.append("repair_markdown_storage")

    if config.hygiene.trim_incomplete_sentence:
        after = trim_to_end_sentence(prose)
        if after != prose:
            prose = after
            applied.append("trim_incomplete_sentence")

    if config.hygiene.custom_regex_rules:
        engine = RegexScrubEngine()
        after = engine.apply(prose, config.hygiene.custom_regex_rules, scope="display_only", depth=0)
        if after != prose:
            prose = after
            applied.append("display_regex_scrub")

    return f"{prose}{state_suffix}", applied


# -------------------- 质量评估与自动重抽判定 --------------------

_REFUSAL_MARKERS: Tuple[str, ...] = (
    "作为一个人工智能",
    "作为一名ai",
    "作为ai语言模型",
    "我是一个ai",
    "作为大语言模型",
    "我无法继续",
    "我不能满足这个请求",
    "抱歉，我无法",
    "as an ai language model",
    "i cannot fulfill this request",
    "i can't fulfill this request",
    "i am unable to fulfill",
)


class QualityReport(BaseModel):
    """单次生成输出的质量评估报告。"""

    passed: bool = Field(default=True, description="是否通过质量门槛")
    reason: str = Field(default="", description="未通过原因摘要（中文）")
    char_count: int = Field(default=0, description="去空白与状态块后的字符数")
    refusal_hit: bool = Field(default=False, description="是否命中拒绝/AI 身份泄露")
    slop_hits: List[str] = Field(default_factory=list, description="命中的黑名单/陈词列表")
    repetition_ratio: float = Field(default=0.0, ge=0.0, le=1.0, description="文本片段重复率")
    score: float = Field(default=1.0, ge=0.0, le=1.0, description="综合质量分")


def _compute_repetition_ratio(text: str, gram_size: int = 6) -> float:
    """计算基于滑窗 n-gram 的正文重复率。"""
    compact = re.sub(r"\s+", "", text)
    if len(compact) < gram_size * 2:
        return 0.0
    total = len(compact) - gram_size + 1
    seen: Set[str] = set()
    dup_count = 0
    for i in range(total):
        gram = compact[i : i + gram_size]
        if gram in seen:
            dup_count += 1
        else:
            seen.add(gram)
    return round(min(1.0, dup_count / max(1, total)), 4)


def evaluate_output_quality(
    text: str,
    config: HumanizerConfig,
    is_ooc: bool = False,
) -> QualityReport:
    """评估单次生成输出质量，供自动重抽（Auto-Swipe）与前端报告使用。"""
    prose = text.split(_STATE_MARKER, 1)[0].strip() if text else ""
    char_count = len(prose)

    if is_ooc or not config.enabled:
        return QualityReport(
            passed=True,
            reason="",
            char_count=char_count,
            refusal_hit=False,
            slop_hits=[],
            repetition_ratio=0.0,
            score=1.0,
        )

    lower = prose.lower()
    refusal_hit = any(marker in lower for marker in _REFUSAL_MARKERS)

    slop_hits: List[str] = []
    for phrase in config.cowriting.auto_swipe_blacklist:
        p = (phrase or "").strip()
        if p and p.lower() in lower:
            slop_hits.append(p)

    repetition_ratio = _compute_repetition_ratio(prose)
    min_chars = config.cowriting.auto_swipe_min_chars
    threshold = config.cowriting.auto_swipe_blacklist_threshold

    reasons: List[str] = []
    if refusal_hit:
        reasons.append("命中拒绝或 AI 身份泄露表述")
    if char_count < min_chars:
        reasons.append(f"有效正文字数过短（{char_count} < {min_chars}）")
    if len(slop_hits) >= threshold:
        reasons.append(f"命中过多陈词/黑名单项（{len(slop_hits)} >= {threshold}）")
    if repetition_ratio >= 0.45:
        reasons.append(f"片段重复率过高（{repetition_ratio:.2f}）")

    score = 1.0
    if refusal_hit:
        score -= 0.6
    if char_count < min_chars:
        score -= 0.4
    score -= min(0.4, len(slop_hits) * 0.08)
    score -= min(0.4, repetition_ratio * 0.6)
    score = round(max(0.0, min(1.0, score)), 3)

    return QualityReport(
        passed=len(reasons) == 0,
        reason="；".join(reasons),
        char_count=char_count,
        refusal_hit=refusal_hit,
        slop_hits=slop_hits,
        repetition_ratio=repetition_ratio,
        score=score,
    )
