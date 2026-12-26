"""DM Agent：TRPG 主持人——单次可流式 <<<STATE>>> 协议解析与旁白生成。"""

import json
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

from pydantic import ValidationError
from writing_assistant import AdversaryUpdate, DeepSeekClient

from .humanizer import HumanizerConfig, TRPGHumanizedClient, sanitize_output
from .models import (
    AssetUpdate,
    CheckRequest,
    SceneInfo,
    SessionPatch,
    SessionState,
    SheetChange,
    StatePatch,
)
from .prompts import STATE_MARKER, build_dm_messages


# -------------------- <<<STATE>>> 解析 --------------------
def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return cleaned


def _parse_json_dict(raw: str) -> Dict[str, Any]:
    """宽松解析 JSON 对象（容忍代码围栏、控制字符与前后杂文）。"""
    cleaned = _strip_code_fence(raw)
    if not cleaned:
        return {}
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1], strict=False)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


def split_dm_output(text: str) -> Tuple[str, Dict[str, Any]]:
    """按 <<<STATE>>> 拆分 DM 输出为 (旁白正文, 补丁字典)。

    - 无标记时：整段作为旁白，返回空字典（静默容错）。
    - 标记后 JSON 无法解析时：旁白为标记前内容（若标记前为空则回退整段？保留标记前以免泄露坏 JSON），补丁为空字典。
    """
    raw = text or ""
    idx = raw.find(STATE_MARKER)
    if idx == -1:
        return raw.strip(), {}
    narration = raw[:idx].strip()
    patch_raw = raw[idx + len(STATE_MARKER) :].strip()
    patch_dict = _parse_json_dict(patch_raw)
    return narration, patch_dict


def _parse_list_models(items: Any, model_cls) -> list:
    """逐元素校验 Pydantic 列表，跳过个别非法条目以保证整体容错。"""
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            result.append(model_cls(**item))
        except ValidationError:
            continue
    return result


def build_session_patch(narration: str, data: Dict[str, Any]) -> SessionPatch:
    """将拆分后的旁白与 JSON 字典组装为强类型 SessionPatch。"""
    clean_narration = narration.strip() or "（DM 陷入了沉思……）"
    state_changes: List[StatePatch] = _parse_list_models(data.get("state_changes"), StatePatch)
    sheet_changes: List[SheetChange] = _parse_list_models(data.get("sheet_changes"), SheetChange)
    check_requests: List[CheckRequest] = _parse_list_models(data.get("check_requests"), CheckRequest)
    adversary_updates: List[AdversaryUpdate] = _parse_list_models(
        data.get("adversary_updates"), AdversaryUpdate
    )

    raw_actions = data.get("suggested_actions")
    suggested_actions: List[str] = []
    if isinstance(raw_actions, list):
        suggested_actions = [str(a).strip() for a in raw_actions if str(a).strip()][:4]

    scene: SceneInfo | None = None
    raw_scene = data.get("scene")
    if isinstance(raw_scene, dict) and any(str(v).strip() for v in raw_scene.values()):
        scene = SceneInfo(
            location=str(raw_scene.get("location", "")).strip(),
            time=str(raw_scene.get("time", "")).strip(),
            mood=str(raw_scene.get("mood", "")).strip(),
        )

    wiki_notes = data.get("wiki_notes", "")
    if not isinstance(wiki_notes, str):
        wiki_notes = ""

    return SessionPatch(
        narration=clean_narration,
        state_changes=state_changes,
        sheet_changes=sheet_changes,
        check_requests=check_requests,
        suggested_actions=suggested_actions,
        scene=scene,
        wiki_notes=wiki_notes,
        adversary_updates=adversary_updates,
        asset_updates=_parse_list_models(data.get("asset_updates"), AssetUpdate),
    )


# -------------------- 流式标记扣留器 --------------------
def _prefix_hold_len(text: str, marker: str = STATE_MARKER) -> int:
    """返回 text 尾部与 marker 前缀匹配的最长长度（确保流式时不泄露标记任何前缀）。"""
    max_check = min(len(text), len(marker) - 1)
    for k in range(max_check, 0, -1):
        if text.endswith(marker[:k]):
            return k
    return 0


class StreamMarkerFilter:
    """流式输出扣留器：在遇到 <<<STATE>>> 前实时放行旁白，遇标记后彻底拦截 JSON。"""

    def __init__(self, marker: str = STATE_MARKER):
        self.marker = marker
        self._buf = ""
        self._emitted = 0
        self._marker_seen = False

    def feed(self, chunk: str) -> str:
        """喂入新文本块，返回当前可安全发射的旁白增量。"""
        if not chunk:
            return ""
        self._buf += chunk
        if self._marker_seen:
            return ""
        idx = self._buf.find(self.marker)
        if idx != -1:
            self._marker_seen = True
            safe = self._buf[self._emitted : idx]
            self._emitted = idx
            return safe
        hold = _prefix_hold_len(self._buf, self.marker)
        safe_end = len(self._buf) - hold
        if safe_end > self._emitted:
            safe = self._buf[self._emitted : safe_end]
            self._emitted = safe_end
            return safe
        return ""

    def finish(self) -> Tuple[str, str]:
        """结束流：返回 (剩余未发射旁白尾部, 完整原始输出)。"""
        tail = ""
        if not self._marker_seen and self._emitted < len(self._buf):
            tail = self._buf[self._emitted :]
            self._emitted = len(self._buf)
        return tail, self._buf


# -------------------- DMAgent --------------------
def _get_humanizer_cfg(state: SessionState) -> HumanizerConfig:
    """安全读取会话拟人化配置（兼容不含 humanizer 字段的模拟对象）。"""
    cfg = getattr(state, "humanizer", None)
    if isinstance(cfg, HumanizerConfig):
        return cfg
    return HumanizerConfig(enabled=False)


class DMAgent:
    """DM/KP：输出旁白叙述与确定性补丁（<<<STATE>>> 协议）。"""

    def __init__(self, client: DeepSeekClient):
        self.client = client
        self._humanized = TRPGHumanizedClient(client)
        self.last_reasoning: str = ""
        self.last_sanitized_steps: List[str] = []

    def _hclient(self) -> TRPGHumanizedClient:
        if self._humanized.client is self.client:
            return self._humanized
        self._humanized = TRPGHumanizedClient(self.client)
        return self._humanized

    def narrate(
        self,
        state: SessionState,
        messages: Optional[List[Dict[str, str]]] = None,
        is_ooc: bool = False,
    ) -> SessionPatch:
        """非流式生成本轮旁白与状态补丁（复用同一 <<<STATE>>> 协议）。"""
        prompt_msgs = messages if messages is not None else build_dm_messages(state)
        cfg = _get_humanizer_cfg(state)
        raw, reasoning = self._hclient().complete(
            prompt_msgs,
            config=cfg,
            default_temperature=0.8,
        )
        narration, data = split_dm_output(raw)
        # 仅净化旁白正文，绝不触碰 <<<STATE>>> JSON 或结构化补丁字段
        clean_narration, steps = sanitize_output(
            narration,
            config=cfg,
            pc_name=state.persona.name,
            is_ooc=is_ooc,
        )
        self.last_reasoning = reasoning.strip()
        self.last_sanitized_steps = list(steps)
        return build_session_patch(clean_narration, data)

    def narrate_stream(
        self,
        state: SessionState,
        messages: Optional[List[Dict[str, str]]] = None,
        is_ooc: bool = False,
    ) -> Iterator[Tuple[str, Any]]:
        """流式生成本轮旁白与补丁。

        按需产出 ("reasoning", str) 思考链增量，
        逐项产出 ("token", str) 正文增量（已扣留 <<<STATE>>> 及后续 JSON），
        最后产出 ("patch", SessionPatch)。
        """
        prompt_msgs = messages if messages is not None else build_dm_messages(state)
        cfg = _get_humanizer_cfg(state)
        hclient = self._hclient()
        flt = StreamMarkerFilter()
        reasoning_parts: List[str] = []

        if hasattr(self.client, "chat_completion_stream") or hclient._is_real_openai_client():
            for ev_kind, payload in hclient.stream(
                prompt_msgs,
                config=cfg,
                default_temperature=0.8,
            ):
                if ev_kind == "reasoning":
                    if payload:
                        reasoning_parts.append(payload)
                        yield ("reasoning", payload)
                elif ev_kind == "token":
                    out = flt.feed(payload)
                    if out:
                        yield ("token", out)
        else:
            raw, reasoning = hclient.complete(
                prompt_msgs,
                config=cfg,
                default_temperature=0.8,
            )
            if reasoning:
                reasoning_parts.append(reasoning)
                yield ("reasoning", reasoning)
            out = flt.feed(raw)
            if out:
                yield ("token", out)

        tail, full_raw = flt.finish()
        if tail:
            yield ("token", tail)
        narration, data = split_dm_output(full_raw)
        # 仅净化旁白正文，绝不触碰 <<<STATE>>> JSON 或结构化补丁字段
        clean_narration, steps = sanitize_output(
            narration,
            config=cfg,
            pc_name=state.persona.name,
            is_ooc=is_ooc,
        )
        self.last_reasoning = "".join(reasoning_parts).strip()
        self.last_sanitized_steps = list(steps)
        yield ("patch", build_session_patch(clean_narration, data))
