"""第 3 层：Wiki 粘滞/冷却定时效应（支持撤销回滚）与近期记忆去重保护。"""

import re
from typing import Any, Dict, List, Set, Tuple

from pydantic import BaseModel, Field

# -------------------- Wiki 定时效应 --------------------


class WikiTimedEffectEntry(BaseModel):
    """单个 Wiki 条目的粘滞/冷却/延迟状态记录。"""

    title: str = Field(..., description="Wiki 条目标题")
    start_round: int = Field(default=0, description="最近一次激活回合（用于撤销回滚）")
    sticky_until: int = Field(default=0, description="粘滞维持截止回合（含）")
    cooldown_until: int = Field(default=0, description="冷却抑制截止回合（含）")
    delay_until: int = Field(default=0, description="可选延迟激活回合")


def _build_wiki_snippet(page: Any, reason: str, score: float = 4.0) -> Any:
    """从 WorldWiki 页面对象构建兼容 RetrievedWikiSnippet 的片段对象。"""
    from ..pipeline.interfaces import RetrievedWikiSnippet

    content = (getattr(page, "content", "") or "").strip()
    if len(content) > 420:
        content = content[:420] + "……"
    pid = ""
    if hasattr(page, "normalized_id"):
        pid = page.normalized_id()
    else:
        pid = str(getattr(page, "page_id", "") or getattr(page, "title", ""))
    return RetrievedWikiSnippet(
        page_id=pid,
        title=str(getattr(page, "title", "")),
        category=str(getattr(page, "category", "")),
        content=content,
        score=score,
        reason=reason,
    )


def _find_wiki_page(wiki: Any, title: str) -> Any:
    """安全查找 Wiki 页面，不依赖具体实现细节。"""
    if wiki is None or not title:
        return None
    if hasattr(wiki, "find_by_title"):
        found = wiki.find_by_title(title)
        if found is not None:
            return found
    for page in getattr(wiki, "pages", []) or []:
        if getattr(page, "title", "") == title:
            return page
    return None


def apply_wiki_timed_effects(
    state: Any,
    raw_hits: List[Any],
    *,
    current_round: int,
    top_k: int = 4,
    max_chars: int = 1600,
    query: str = "",
) -> Tuple[List[Any], Dict[str, List[str]]]:
    """应用 Wiki 条目的粘滞/冷却定时效应并持久化于 `state.humanizer_runtime`。

    - 撤销安全：自动回滚丢弃 `start_round > current_round` 的未来记录。
    - 粘滞维持：即使不在本轮 `raw_hits` 中，仍从 `state.wiki` 补回活跃粘滞页。
    - 冷却抑制：冷却期内的条目被暂缓注入，除非 `query` 精确命中其标题。
    """
    cfg = getattr(state, "humanizer", None)
    if cfg is None or not getattr(cfg, "enabled", True) or not cfg.memory.wiki_timed_effects:
        return list(raw_hits[:top_k]), {"sticky": [], "cooldown": [], "new": []}

    sticky_turns = int(cfg.memory.wiki_sticky_turns)
    cooldown_turns = int(cfg.memory.wiki_cooldown_turns)
    runtime: Dict[str, Any] = getattr(state, "humanizer_runtime", None)
    if not isinstance(runtime, dict):
        runtime = {}
    raw_store: Dict[str, Any] = runtime.get("wiki_timed_effects") or {}

    # 1. 加载并回滚撤销后的未来条目
    entries: Dict[str, WikiTimedEffectEntry] = {}
    for title, payload in raw_store.items():
        try:
            entry = (
                payload
                if isinstance(payload, WikiTimedEffectEntry)
                else WikiTimedEffectEntry.model_validate(payload)
            )
        except Exception:
            continue
        if entry.start_round > current_round:
            # 会话已撤销到更早回合，丢弃未来状态
            continue
        entries[title] = entry

    q_lower = (query or "").lower()
    raw_by_title: Dict[str, Any] = {str(getattr(h, "title", "")): h for h in raw_hits}

    sticky_titles: List[str] = []
    cooldown_titles: List[str] = []
    new_titles: List[str] = []
    candidate_hits: List[Any] = []
    seen_titles: Set[str] = set()

    # 2. 先保留处于粘滞期内的条目（即使本轮未重新检索命中）
    wiki = getattr(state, "wiki", None)
    for title, entry in list(entries.items()):
        if entry.sticky_until >= current_round and entry.delay_until <= current_round:
            hit = raw_by_title.get(title)
            if hit is None:
                page = _find_wiki_page(wiki, title)
                if page is not None:
                    hit = _build_wiki_snippet(page, reason="粘滞维持", score=4.0)
            if hit is not None:
                candidate_hits.append(hit)
                seen_titles.add(title)
                sticky_titles.append(title)

    # 3. 处理本轮新命中的条目（过滤冷却期，除非标题被精确查询）
    for hit in raw_hits:
        title = str(getattr(hit, "title", ""))
        if not title or title in seen_titles:
            continue
        existing = entries.get(title)
        explicit_hit = bool(title.strip()) and title.strip().lower() in q_lower

        if (
            existing is not None
            and existing.sticky_until < current_round
            and existing.cooldown_until >= current_round
            and not explicit_hit
        ):
            cooldown_titles.append(title)
            continue

        candidate_hits.append(hit)
        seen_titles.add(title)
        new_titles.append(title)

        sticky_until = current_round + sticky_turns
        cooldown_until = sticky_until + cooldown_turns if cooldown_turns > 0 else 0
        entries[title] = WikiTimedEffectEntry(
            title=title,
            start_round=current_round,
            sticky_until=sticky_until,
            cooldown_until=cooldown_until,
            delay_until=0,
        )

    # 清理已经彻底过期（粘滞与冷却均已结束）的旧条目
    entries = {
        t: e
        for t, e in entries.items()
        if max(e.sticky_until, e.cooldown_until, e.delay_until) >= current_round
    }
    runtime["wiki_timed_effects"] = {t: e.model_dump() for t, e in entries.items()}
    if hasattr(state, "humanizer_runtime") and isinstance(state.humanizer_runtime, dict):
        state.humanizer_runtime["wiki_timed_effects"] = runtime["wiki_timed_effects"]

    # 4. 按 top_k 与 max_chars 裁剪输出
    final_hits: List[Any] = []
    used_chars = 0
    for hit in candidate_hits:
        if len(final_hits) >= top_k:
            break
        cost = len(str(getattr(hit, "title", ""))) + len(str(getattr(hit, "content", ""))) + 20
        if final_hits and used_chars + cost > max_chars:
            continue
        final_hits.append(hit)
        used_chars += cost

    return final_hits, {
        "sticky": sticky_titles,
        "cooldown": cooldown_titles,
        "new": new_titles,
    }


# -------------------- 近期消息记忆去重与相关度升序排列 --------------------

_NORMALIZE_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def _normalize_text(text: str) -> str:
    return _NORMALIZE_RE.sub("", (text or "").lower())


def _is_redundant_with_recent(mem_norm: str, recent_norms: List[str], joined_recent: str) -> bool:
    """判断一条记忆是否与近期受保护消息高度重复。"""
    if not mem_norm:
        return True
    if mem_norm in joined_recent:
        return True
    if len(mem_norm) < 8:
        return False
    # 4-gram 覆盖率检测
    gram_size = 4
    mem_grams = {mem_norm[i : i + gram_size] for i in range(len(mem_norm) - gram_size + 1)}
    if not mem_grams:
        return False
    for r_norm in recent_norms:
        if len(r_norm) < gram_size:
            continue
        overlap = sum(1 for g in mem_grams if g in r_norm)
        if overlap / len(mem_grams) >= 0.75:
            return True
    return False


def filter_protected_memories(
    state: Any,
    memories: List[Any],
    *,
    protect_recent: int = 5,
) -> List[Any]:
    """剔除已在近期受保护对话窗口中出现的冗余记忆，并按相关度升序排列。

    相关度升序（低分在前、高分在后）使最强记忆最贴近模型生成位置，提升近因利用率。
    """
    if not memories:
        return []

    messages = getattr(state, "messages", []) or []
    if protect_recent > 0 and messages:
        non_sys = [
            str(getattr(m, "content", "") or "")
            for m in messages
            if getattr(m, "kind", "") != "system" and str(getattr(m, "content", "") or "").strip()
        ]
        recent_slice = non_sys[-protect_recent:]
        recent_norms = [_normalize_text(t) for t in recent_slice]
        joined_recent = "".join(recent_norms)
    else:
        recent_norms = []
        joined_recent = ""

    kept: List[Any] = []
    for mem in memories:
        content = str(getattr(mem, "content", "") or "")
        if recent_norms:
            mem_norm = _normalize_text(content)
            if _is_redundant_with_recent(mem_norm, recent_norms, joined_recent):
                continue
        kept.append(mem)

    # 升序排列：最相关的记忆靠后（更接近生成点）
    kept.sort(key=lambda m: float(getattr(m, "score", 0.0) or 0.0))
    return kept
