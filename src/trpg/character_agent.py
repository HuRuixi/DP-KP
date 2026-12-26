"""角色 Agent：以角色卡扮演的 NPC（支持非流式与防串戏流式）。"""

from typing import Any, Iterator, List, Tuple

from writing_assistant import DeepSeekClient

from .humanizer import HumanizerConfig, TRPGHumanizedClient, sanitize_output
from .models import CharacterCard, SessionState
from .prompts import build_character_messages


def _stop_markers(state: SessionState, self_name: str) -> List[str]:
    names = [c.name for c in state.characters if c.name != self_name]
    names += [state.persona.name, "DM", "KP", "系统"]
    markers: List[str] = []
    for name in names:
        if not name:
            continue
        for marker in (f"\n{name}：", f"\n{name}:", f"\n【{name}】"):
            markers.append(marker)
    return markers


def _truncate_crosstalk(text: str, state: SessionState, self_name: str) -> str:
    """防串戏：输出中若出现其他角色/DM/玩家的名字前缀，从该处截断
    （借鉴 SillyTavern 群聊的 stop-string 思路）。"""
    cut = len(text)
    for marker in _stop_markers(state, self_name):
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut].strip()


def _hold_len_for_markers(text: str, markers: List[str]) -> int:
    hold = 0
    for marker in markers:
        max_check = min(len(text), len(marker) - 1)
        for k in range(max_check, hold, -1):
            if text.endswith(marker[:k]):
                hold = k
                break
    return hold


def _get_humanizer_cfg(state: SessionState) -> HumanizerConfig:
    """安全读取会话拟人化配置（兼容不含 humanizer 字段的模拟对象）。"""
    cfg = getattr(state, "humanizer", None)
    if isinstance(cfg, HumanizerConfig):
        return cfg
    return HumanizerConfig(enabled=False)


def _other_character_names(state: SessionState, self_name: str) -> List[str]:
    return [c.name for c in state.characters if c.name and c.name != self_name]


class CharacterAgent:
    """单角色扮演 Agent。"""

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

    def act(self, state: SessionState, card: CharacterCard) -> str:
        """以该角色身份产出一段发言（非流式）。"""
        messages = build_character_messages(state, card)
        cfg = _get_humanizer_cfg(state)
        text, reasoning = self._hclient().complete(
            messages,
            config=cfg,
            default_temperature=0.85,
        )
        cut = _truncate_crosstalk(text.strip(), state, card.name)
        cleaned, steps = sanitize_output(
            cut,
            config=cfg,
            pc_name=state.persona.name,
            self_name=card.name,
            other_names=_other_character_names(state, card.name),
        )
        self.last_reasoning = reasoning.strip()
        self.last_sanitized_steps = list(steps)
        return cleaned

    def act_stream(self, state: SessionState, card: CharacterCard) -> Iterator[Tuple[str, Any]]:
        """以该角色身份流式发言，按需产出 ("reasoning", str)，逐项产出 ("token", str)，末尾产出 ("text", str)。"""
        messages = build_character_messages(state, card)
        cfg = _get_humanizer_cfg(state)
        hclient = self._hclient()
        markers = _stop_markers(state, card.name)
        buf = ""
        emitted = 0
        stopped = False
        reasoning_parts: List[str] = []

        if hasattr(self.client, "chat_completion_stream") or hclient._is_real_openai_client():
            raw_source = hclient.stream(messages, config=cfg, default_temperature=0.85)
        else:
            raw_text, raw_reason = hclient.complete(messages, config=cfg, default_temperature=0.85)
            items: List[Tuple[str, str]] = []
            if raw_reason:
                items.append(("reasoning", raw_reason))
            items.append(("token", raw_text))
            raw_source = iter(items)

        for ev_kind, chunk in raw_source:
            if ev_kind == "reasoning":
                if chunk:
                    reasoning_parts.append(chunk)
                    yield ("reasoning", chunk)
                continue
            if ev_kind != "token" or not chunk or stopped:
                continue
            buf += chunk
            cut = len(buf)
            hit = False
            for marker in markers:
                idx = buf.find(marker)
                if idx != -1 and idx < cut:
                    cut = idx
                    hit = True
            if hit:
                stopped = True
                if cut > emitted:
                    yield ("token", buf[emitted:cut])
                    emitted = cut
                break
            hold = _hold_len_for_markers(buf, markers)
            safe_end = len(buf) - hold
            if safe_end > emitted:
                yield ("token", buf[emitted:safe_end])
                emitted = safe_end

        if not stopped and emitted < len(buf):
            yield ("token", buf[emitted:])

        cut_text = _truncate_crosstalk(buf.strip(), state, card.name)
        final_text, steps = sanitize_output(
            cut_text,
            config=cfg,
            pc_name=state.persona.name,
            self_name=card.name,
            other_names=_other_character_names(state, card.name),
        )
        self.last_reasoning = "".join(reasoning_parts).strip()
        self.last_sanitized_steps = list(steps)
        yield ("text", final_text)
