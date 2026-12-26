"""动态世界 Wiki 检索器、长期记忆检索器与记忆维护器（默认轻量关键词实现）。"""

import re
from typing import Any, Dict, Iterator, List, Set

from ..humanizer import apply_wiki_timed_effects, filter_protected_memories
from ..models import MemoryEntry, SessionPatch, SessionState
from .interfaces import (
    DynamicWikiRetriever,
    LongTermMemoryRetriever,
    MemoryMaintainer,
    ParsedPlayerInput,
    RetrievedMemory,
    RetrievedWikiSnippet,
)

# -------------------- 轻量中英文分词与关键词提取 --------------------

_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_CN_RUN_RE = re.compile(r"[\u4e00-\u9fa5]{2,}")

_STOP_TERMS: Set[str] = {
    "我们", "你们", "他们", "她们", "自己", "什么", "怎么", "为什么", "可以", "应该",
    "开始", "继续", "一下", "一个", "这个", "那个", "这些", "那些", "这里", "那里",
    "然后", "但是", "因为", "所以", "如果", "虽然", "已经", "现在", "刚才", "可能",
    "需要", "想要", "觉得", "发现", "看到", "听到", "走出", "走进", "起来", "下去",
    "进行", "使用", "发动", "尝试", "仔细", "小心", "慢慢", "突然", "轻轻", "微微",
    "没有", "不是", "不会", "不能", "不要", "可以", "就是", "还是", "或者", "以及",
    "关于", "通过", "对于", "按照", "根据", "当前", "正在", "之前", "之后", "里面",
    "外面", "旁边", "前面", "后面", "知道", "明白", "告诉", "询问", "说话", "行动",
    "the", "and", "for", "with", "this", "that", "from", "into", "your", "have",
}


def extract_terms(text: str, max_terms: int = 40) -> List[str]:
    """零依赖提取中英文检索词（英文/数字词 + 中文 2–4 字滑窗词组，过滤高频停用词）。"""
    if not text:
        return []
    seen: Set[str] = set()
    terms: List[str] = []

    def _add(t: str) -> None:
        key = t.strip().lower()
        if not key or key in _STOP_TERMS or key in seen:
            return
        seen.add(key)
        terms.append(key)

    for tok in _EN_TOKEN_RE.findall(text):
        _add(tok)

    for run in _CN_RUN_RE.findall(text):
        if len(run) <= 4:
            _add(run)
        # 2 字与 3 字滑窗以兼顾中文实体与短词召回
        for size in (2, 3):
            if len(run) >= size:
                for i in range(0, len(run) - size + 1):
                    _add(run[i : i + size])
                    if len(terms) >= max_terms:
                        return terms
        if len(terms) >= max_terms:
            return terms
    return terms[:max_terms]


def _build_dynamic_query(state: SessionState, query: str = "") -> str:
    """汇总当前回合有效检索信号：显式 query + 场景 + 最近 2 条非系统消息 + 待检定目标。"""
    parts: List[str] = []
    if query and query.strip():
        parts.append(query.strip())
    if state.scene.location:
        parts.append(state.scene.location)
    if state.scene.mood:
        parts.append(state.scene.mood)
    non_sys = [m.content for m in state.messages[-6:] if m.kind != "system" and m.content.strip()]
    parts.extend(non_sys[-2:])
    for req in state.pending_checks:
        if req.target:
            parts.append(req.target)
        if req.reason:
            parts.append(req.reason)
    return "\n".join(parts)


# -------------------- 世界 Wiki 动态检索器 --------------------


class KeywordDynamicWikiRetriever(DynamicWikiRetriever):
    """基于标题/信息框/正文词频与 1 跳交叉链接扩展的世界 Wiki 动态检索器。"""

    upgrade_hint = "当前为轻量关键词+1跳链接图检索；可升级为 Embedding 向量 + BM25 混合检索。"

    def retrieve(
        self,
        state: SessionState,
        query: str = "",
        top_k: int = 4,
        max_chars: int = 1600,
    ) -> List[RetrievedWikiSnippet]:
        wiki = state.wiki
        if wiki is None or not wiki.pages:
            return []

        raw_query = _build_dynamic_query(state, query)
        q_lower = raw_query.lower()
        terms = extract_terms(raw_query)
        prepared_set = set(state.prepared_wiki_pages or [])

        # 初评每个页面
        page_by_title = {p.title: p for p in wiki.pages}
        scores: Dict[str, float] = {}
        reasons: Dict[str, List[str]] = {}

        for page in wiki.pages:
            pid = page.normalized_id()
            score = 0.0
            why: List[str] = []

            title_l = page.title.strip().lower()
            if title_l and title_l in q_lower:
                score += 8.0
                why.append("标题精确命中")
            else:
                t_hits = sum(1 for t in terms if len(t) >= 2 and t in title_l)
                if t_hits:
                    score += min(5.0, t_hits * 2.5)
                    why.append("标题相关")

            box_text = " ".join(
                f"{k} {v}" for k, v in (page.infobox or {}).items()
            ).lower()
            if box_text and terms:
                box_hits = sum(1 for t in terms if t in box_text)
                if box_hits:
                    score += min(9.0, box_hits * 3.0)
                    why.append("信息框命中")

            body_l = (page.content or "").lower()
            if body_l and terms:
                hit_count = sum(1 for t in terms if t in body_l)
                if hit_count:
                    cov = hit_count / max(1, min(len(terms), 12))
                    score += min(6.0, cov * 6.0)
                    why.append("正文相关")

            if page.title in prepared_set:
                score += 2.5
                why.append("备团重点页")

            if page.category == "规则":
                score += 2.0
                if not why:
                    why.append("核心规则")
            elif page.category == "概况":
                score += 1.5
                if not why:
                    why.append("世界概况")

            scores[pid] = score
            reasons[pid] = why

        # 1 跳交叉链接扩展：取前 3 高分页面，给它们链接的页面增加关联分
        ranked_initial = sorted(
            wiki.pages,
            key=lambda p: scores.get(p.normalized_id(), 0.0),
            reverse=True,
        )
        for src in ranked_initial[:3]:
            if scores.get(src.normalized_id(), 0.0) <= 2.0:
                continue
            for link_title in src.links:
                target_page = page_by_title.get(link_title)
                if target_page is None:
                    continue
                tpid = target_page.normalized_id()
                if tpid == src.normalized_id():
                    continue
                scores[tpid] = scores.get(tpid, 0.0) + 2.2
                reasons.setdefault(tpid, [])
                if "关联链接扩展" not in reasons[tpid]:
                    reasons[tpid].append("关联链接扩展")

        final_ranked = sorted(
            wiki.pages,
            key=lambda p: scores.get(p.normalized_id(), 0.0),
            reverse=True,
        )

        hcfg = getattr(state, "humanizer", None)
        use_timed = bool(
            hcfg is not None
            and getattr(hcfg, "enabled", False)
            and hcfg.memory.wiki_timed_effects
        )
        candidate_limit = max(top_k * 2, top_k + 4) if use_timed else top_k

        results: List[RetrievedWikiSnippet] = []
        used_chars = 0
        for page in final_ranked:
            if len(results) >= candidate_limit:
                break
            pid = page.normalized_id()
            sc = round(scores.get(pid, 0.0), 2)
            # 无任何相关性时仍允许保留高基础分条目（规则/概况/备团页）
            if sc <= 0.0 and results:
                continue
            snippet = (page.content or "").strip()
            if len(snippet) > 420:
                snippet = snippet[:420] + "……"
            cost = len(page.title) + len(snippet) + 20
            if not use_timed and results and used_chars + cost > max_chars:
                continue
            results.append(
                RetrievedWikiSnippet(
                    page_id=pid,
                    title=page.title,
                    category=page.category,
                    content=snippet,
                    score=sc,
                    reason=" / ".join(reasons.get(pid, [])) or "基础条目",
                )
            )
            used_chars += cost

        if use_timed:
            results, effect_tags = apply_wiki_timed_effects(
                state,
                results,
                current_round=state.round,
                top_k=top_k,
                max_chars=max_chars,
                query=query,
            )
            report = getattr(state, "last_humanizer_report", None)
            if isinstance(report, dict):
                report["wiki_timed_effects"] = effect_tags
        return results


# -------------------- 长期记忆检索器 --------------------


class KeywordLongTermMemoryRetriever(LongTermMemoryRetriever):
    """结合结构化 MemoryEntry 库与已折叠历史消息原文的长期记忆检索器。"""

    upgrade_hint = "当前为关键词+重要度检索；可升级为向量记忆库并叠加时间衰减与语义重排。"

    def retrieve(
        self,
        state: SessionState,
        query: str = "",
        top_k: int = 5,
        max_chars: int = 900,
    ) -> List[RetrievedMemory]:
        raw_query = (query or "").strip()
        if not raw_query:
            # 无显式查询时取最新 1 条非系统消息与场景
            non_sys = [m.content for m in state.messages[-4:] if m.kind != "system" and m.content.strip()]
            raw_query = " ".join(non_sys[-1:] + ([state.scene.location] if state.scene.location else []))
        terms = extract_terms(raw_query)
        q_lower = raw_query.lower()

        candidates: List[RetrievedMemory] = []
        seen_texts: Set[str] = set()

        # 1. 结构化记忆条目（memory_entries）
        for entry in state.memory_entries:
            content = (entry.content or "").strip()
            if not content or content in seen_texts:
                continue
            c_lower = content.lower()
            score = entry.importance * 2.0
            ent_hit = any(e.lower() in q_lower for e in entry.entities if e and len(e) >= 2)
            if ent_hit:
                score += 5.0
            kw_hits = sum(1 for t in terms if t in c_lower or any(t in kw.lower() for kw in entry.keywords))
            if kw_hits:
                score += min(6.0, kw_hits * 2.0)
            # 玩家修正记忆与高重要度线索优先保留
            if entry.kind == "correction":
                score += 1.5
            if kw_hits > 0 or ent_hit or entry.kind == "correction" or entry.importance >= 0.85:
                seen_texts.add(content)
                candidates.append(
                    RetrievedMemory(
                        entry_id=entry.id,
                        kind=entry.kind,
                        content=content[:260],
                        score=round(score, 2),
                        source="memory_entry",
                    )
                )

        # 2. 已折叠出短期窗口的历史原文（仅当存在显著关键词命中时召回，避免无关噪音）
        upto = max(0, min(state.summary_upto, len(state.messages)))
        if upto > 0 and terms:
            for idx in range(upto):
                msg = state.messages[idx]
                if msg.kind == "system" and "check" not in msg.meta:
                    continue
                m_text = f"{msg.name}：{msg.content}".strip()
                if not m_text or m_text in seen_texts:
                    continue
                m_lower = m_text.lower()
                hits = sum(1 for t in terms if len(t) >= 2 and t in m_lower)
                # 至少命中 2 个关键词（或 1 个长词 ≥ 4 字），防止无关短词误召回
                strong_hit = hits >= 2 or any(len(t) >= 4 and t in m_lower for t in terms)
                if not strong_hit:
                    continue
                seen_texts.add(m_text)
                candidates.append(
                    RetrievedMemory(
                        entry_id=msg.id,
                        kind="event",
                        content=m_text[:220] + ("……" if len(m_text) > 220 else ""),
                        score=round(1.0 + hits * 1.6, 2),
                        source="folded_history",
                    )
                )

        candidates.sort(key=lambda r: r.score, reverse=True)
        hcfg = getattr(state, "humanizer", None)
        if hcfg is not None and getattr(hcfg, "enabled", False):
            # 过滤近期受保护消息的冗余项，返回列表按相关度升序排列
            protected = filter_protected_memories(
                state,
                candidates,
                protect_recent=hcfg.memory.protect_recent_messages,
            )
            # 从高分端（列表末尾）挑选预算内的 top_k 条，并保持升序以利近因利用
            picked_rev: List[RetrievedMemory] = []
            used_chars = 0
            for item in reversed(protected):
                if len(picked_rev) >= top_k:
                    break
                cost = len(item.content) + 12
                if picked_rev and used_chars + cost > max_chars:
                    continue
                picked_rev.append(item)
                used_chars += cost
            picked_rev.reverse()
            return picked_rev

        selected: List[RetrievedMemory] = []
        used_chars = 0
        for item in candidates:
            if len(selected) >= top_k:
                break
            cost = len(item.content) + 12
            if selected and used_chars + cost > max_chars:
                continue
            selected.append(item)
            used_chars += cost
        return selected


# -------------------- 记忆维护器 --------------------


class DefaultMemoryMaintainer(MemoryMaintainer):
    """确定性回合记忆沉淀 + 周期性 Wiki 维护 + 滚动摘要折叠。"""

    MAX_MEMORY_ENTRIES = 120
    upgrade_hint = "当前为确定性记忆沉淀+滚动摘要；可升级为 LLM 事实/伏笔/关系自动抽取器。"

    def _append_entry(self, state: SessionState, entry: MemoryEntry) -> bool:
        norm = entry.content.strip()
        if not norm:
            return False
        # 去重：最近 20 条内容相同则跳过
        for existing in state.memory_entries[-20:]:
            if existing.content.strip() == norm and existing.kind == entry.kind:
                return False
        if not entry.keywords:
            entry.keywords = extract_terms(norm, max_terms=10)
        state.memory_entries.append(entry)
        if len(state.memory_entries) > self.MAX_MEMORY_ENTRIES:
            # 优先保留高重要度（修正/关键线索）与最新记忆
            corrections = [e for e in state.memory_entries if e.kind == "correction"][-20:]
            others = [e for e in state.memory_entries if e.kind != "correction"]
            keep_others = max(0, self.MAX_MEMORY_ENTRIES - len(corrections))
            state.memory_entries = corrections + others[-keep_others:]
        return True

    def record_turn(
        self,
        state: SessionState,
        patch: SessionPatch | None = None,
        parsed_input: ParsedPlayerInput | None = None,
    ) -> List[MemoryEntry]:
        from .scheduler import is_character_present

        added: List[MemoryEntry] = []
        rnd = state.round

        # 只读 OOC 查询：绝不沉淀世界事实/事件，避免污染世界记忆或泄漏给角色（DEF-003 / ENH-003）
        if parsed_input is not None and (
            parsed_input.intent == "ooc_query" or parsed_input.preserve_world_state
        ):
            return added

        # 计算当前在场亲历者名单（PC + 在场同伴）
        witnesses: List[str] = []
        pc_name = (state.persona.name or "").strip()
        if pc_name:
            witnesses.append(pc_name)
        for card in state.characters:
            if is_character_present(state, card) and card.name not in witnesses:
                witnesses.append(card.name)

        # 1. 玩家场外修正记录（高重要度，严格标记 visibility="ooc" 不泄漏给同伴）
        if parsed_input is not None and parsed_input.intent in ("correction", "ooc"):
            entry = MemoryEntry(
                round_start=rnd,
                round_end=rnd,
                kind="correction",
                content=f"玩家修正指令：{parsed_input.clean_text}",
                entities=[state.persona.name] if state.persona.name else [],
                importance=0.95,
                visibility="ooc",
                source_note="场外修正/OOC",
            )
            if self._append_entry(state, entry):
                added.append(entry)

        # 2. DM 补丁中的关键笔记与状态变更（标记在场亲历者）
        if patch is not None:
            note = (patch.wiki_notes or "").strip()
            if note:
                entry = MemoryEntry(
                    round_start=rnd,
                    round_end=rnd,
                    kind="fact",
                    content=note,
                    entities=[state.scene.location] if state.scene.location else [],
                    importance=0.8,
                    visibility="witnessed",
                    witnesses=list(witnesses),
                    source_note="本轮亲历",
                )
                if self._append_entry(state, entry):
                    added.append(entry)

            for sc in patch.state_changes:
                if sc.field in ("clue", "status", "location", "inventory"):
                    kind_val = "clue" if sc.field == "clue" else "event"
                    desc = f"{sc.target} {sc.field} → {sc.value}"
                    entry = MemoryEntry(
                        round_start=rnd,
                        round_end=rnd,
                        kind=kind_val,
                        content=desc,
                        entities=[sc.target] if sc.target not in ("world", "party") else [],
                        importance=0.78 if kind_val == "clue" else 0.72,
                        visibility="witnessed",
                        witnesses=list(witnesses),
                        source_note="本轮亲历",
                    )
                    if self._append_entry(state, entry):
                        added.append(entry)

        # 3. 本轮重要检定结果（大成功 / 大失败 / 有数值副作用）
        for msg in reversed(state.messages[-6:]):
            if msg.kind == "system" and isinstance(msg.meta.get("check"), dict):
                chk = msg.meta["check"]
                if chk.get("outcome") in ("critical", "fumble") or chk.get("applied"):
                    detail = str(chk.get("detail") or msg.content).strip()
                    actor = str((chk.get("request") or {}).get("actor") or "").strip()
                    entry = MemoryEntry(
                        round_start=rnd,
                        round_end=rnd,
                        kind="check",
                        content=detail,
                        entities=[actor] if actor else [],
                        importance=0.82,
                        visibility="witnessed",
                        witnesses=list(witnesses),
                        source_note="本轮亲历检定",
                    )
                    if self._append_entry(state, entry):
                        added.append(entry)
                break

        return added

    def maintain_round(self, session: Any) -> Iterator[Dict[str, Any]]:
        """回合收尾：round+1 -> 周期性 wiki 维护 -> 滚动剧情摘要折叠（并同步归档记忆）。"""
        state: SessionState = session.state
        state.round += 1

        interval = max(1, state.wiki_maintain_interval)
        if (
            session.wiki_agent is not None
            and state.wiki is not None
            and state.round % interval == 0
        ):
            changed, deleted = session.maintain_wiki()
            if changed or deleted:
                yield {"type": "wiki_updated", "changed": changed, "deleted": deleted}

        if self._maybe_fold_summary(session):
            yield {"type": "progress", "text": "已将较早对话折叠进剧情摘要并归档长期记忆。"}

    def _maybe_fold_summary(self, session: Any) -> bool:
        state: SessionState = session.state
        upto = max(0, min(state.summary_upto, len(state.messages)))
        unsummarized = state.messages[upto:]
        total_chars = sum(len(m.content) for m in unsummarized)
        if total_chars <= session.SUMMARY_FOLD_THRESHOLD:
            return False
        if len(unsummarized) <= session.SUMMARY_KEEP_RECENT:
            return False
        cut = len(state.messages) - session.SUMMARY_KEEP_RECENT
        to_fold = state.messages[upto:cut]
        if not to_fold:
            return False
        try:
            from ..prompts import build_summary_messages

            prompt = build_summary_messages(state.summary, to_fold)
            new_summary = session.client.chat_completion(messages=prompt, temperature=0.3).strip()
            if new_summary:
                state.summary = new_summary
                state.summary_upto = cut
                self._append_entry(
                    state,
                    MemoryEntry(
                        round_start=max(0, state.round - 5),
                        round_end=state.round,
                        kind="summary",
                        content=new_summary,
                        importance=0.88,
                    ),
                )
                return True
        except Exception:
            return False
        return False
