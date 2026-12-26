"""第 1 层：采样参数构造、Logit Bias 扩展、流式思考链隔离与拟人化 LLM 客户端包装器。"""

import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .config import HumanizerConfig, ModelCapabilities, detect_model_capabilities

# -------------------- Logit Bias 扩展 --------------------


def expand_logit_bias_terms(terms: Dict[str, float]) -> Dict[str, float]:
    """将词项偏置表扩展为兼容三种模式的映射。

    - `{verbatim}`：剥离花括号，按精确字符串原样保留。
    - `[raw_id]`：剥离方括号，保留原始 token ID 键。
    - 普通词项：展开前导空格与大小写变体（自动去重并钳制到 [-100, 100]）。
    """
    expanded: Dict[str, float] = {}
    for raw_key, raw_bias in (terms or {}).items():
        key = str(raw_key)
        if not key:
            continue
        bias = max(-100.0, min(100.0, float(raw_bias)))

        # 模式 1：精确原样
        if key.startswith("{") and key.endswith("}") and len(key) > 2:
            expanded[key[1:-1]] = bias
            continue

        # 模式 2：原始 token ID
        if key.startswith("[") and key.endswith("]") and len(key) > 2:
            expanded[key[1:-1].strip()] = bias
            continue

        # 模式 3：普通词项 -> 大小写与前导空格变体
        stripped = key.strip()
        if not stripped:
            continue
        case_variants: List[str] = []
        for variant in (stripped, stripped.lower(), stripped.upper(), stripped.capitalize()):
            if variant and variant not in case_variants:
                case_variants.append(variant)
        for variant in case_variants:
            expanded[variant] = bias
            expanded[f" {variant}"] = bias

    return expanded


# -------------------- 采样参数构造 --------------------


def build_sampling_kwargs(
    config: HumanizerConfig,
    capabilities: ModelCapabilities,
    default_temperature: float = 0.8,
    stop: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """依据配置与模型能力构建安全的 OpenAI 兼容采样参数字典。"""
    kwargs: Dict[str, Any] = {}
    if not config.enabled:
        kwargs["temperature"] = default_temperature
        if stop:
            kwargs["stop"] = list(stop)
        return kwargs

    s = config.sampling
    kwargs["temperature"] = s.temperature if s.temperature is not None else default_temperature

    if s.top_p is not None:
        kwargs["top_p"] = s.top_p
    if s.frequency_penalty is not None and capabilities.supports_frequency_penalty:
        kwargs["frequency_penalty"] = s.frequency_penalty
    if s.presence_penalty is not None and capabilities.supports_frequency_penalty:
        kwargs["presence_penalty"] = s.presence_penalty
    if stop:
        kwargs["stop"] = list(stop)

    # 扩展采样器写入 extra_body，仅在目标后端支持时下发
    extra_body: Dict[str, Any] = {}
    if s.min_p is not None and capabilities.supports_min_p:
        extra_body["min_p"] = s.min_p
    if s.dry_multiplier > 0.0 and capabilities.supports_dry:
        extra_body["dry_multiplier"] = s.dry_multiplier
        extra_body["dry_base"] = s.dry_base
        extra_body["dry_allowed_length"] = s.dry_allowed_length
        extra_body["dry_sequence_breakers"] = list(s.dry_sequence_breakers)
    if s.xtc_probability > 0.0 and capabilities.supports_xtc:
        extra_body["xtc_probability"] = s.xtc_probability
        extra_body["xtc_threshold"] = s.xtc_threshold

    if s.logit_bias_terms and capabilities.supports_logit_bias:
        expanded_bias = expand_logit_bias_terms(s.logit_bias_terms)
        if expanded_bias and all(k.lstrip("-").isdigit() for k in expanded_bias):
            kwargs["logit_bias"] = {int(k): v for k, v in expanded_bias.items()}
        elif expanded_bias and capabilities.provider_hint in ("local_open_weights", "openrouter"):
            extra_body["logit_bias"] = expanded_bias

    if extra_body:
        kwargs["extra_body"] = extra_body

    # 额外自定义参数最后合并，便于针对特定后端微调
    if s.extra_params:
        for key, value in s.extra_params.items():
            if key == "extra_body" and isinstance(value, dict):
                merged_eb = dict(kwargs.get("extra_body", {}))
                merged_eb.update(value)
                kwargs["extra_body"] = merged_eb
            else:
                kwargs[key] = value

    return kwargs


# -------------------- 流式思考链剥离器 --------------------

_OPEN_TAG_RE = re.compile(r"<(think|thought)>", re.IGNORECASE)
_OPEN_TAG_PREFIXES: Tuple[str, ...] = ("<think>", "<thought>")


def _partial_tag_prefix_len(text: str, candidates: Tuple[str, ...]) -> int:
    """返回 text 末尾与任意候选标签形成前缀重叠的最大长度。"""
    lower = text.lower()
    last_lt = lower.rfind("<")
    if last_lt == -1:
        return 0
    tail = lower[last_lt:]
    for tag in candidates:
        if tag.startswith(tail):
            return len(tail)
    return 0


class StreamReasoningExtractor:
    """有状态的流式思考链分离器。

    可正确处理任意分块边界上被拆开的 `<think>...</think>` / `<thought>...</thought>` 标签，
    同时汇总结构化 `reasoning_delta`。
    """

    def __init__(self) -> None:
        self._in_think: bool = False
        self._active_tag: str = ""
        self._buf: str = ""
        self._reasoning_parts: List[str] = []

    def feed(self, chunk: str, reasoning_delta: str = "") -> str:
        """输入一个流式分块与可选结构化思考增量，返回本块可直接展示的正文。"""
        if reasoning_delta:
            self._reasoning_parts.append(reasoning_delta)
        if not chunk:
            return ""

        self._buf += chunk
        prose_out: List[str] = []

        while self._buf:
            if not self._in_think:
                match = _OPEN_TAG_RE.search(self._buf)
                if match is not None:
                    if match.start() > 0:
                        prose_out.append(self._buf[: match.start()])
                    self._in_think = True
                    self._active_tag = match.group(1).lower()
                    self._buf = self._buf[match.end() :]
                    continue

                hold = _partial_tag_prefix_len(self._buf, _OPEN_TAG_PREFIXES)
                if hold > 0:
                    emit_len = len(self._buf) - hold
                    if emit_len > 0:
                        prose_out.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                else:
                    prose_out.append(self._buf)
                    self._buf = ""
                break

            close_tag = f"</{self._active_tag}>"
            idx = self._buf.lower().find(close_tag)
            if idx != -1:
                if idx > 0:
                    self._reasoning_parts.append(self._buf[:idx])
                self._in_think = False
                self._active_tag = ""
                self._buf = self._buf[idx + len(close_tag) :]
                continue

            hold = _partial_tag_prefix_len(self._buf, (close_tag,))
            if hold > 0:
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    self._reasoning_parts.append(self._buf[:emit_len])
                self._buf = self._buf[emit_len:]
            else:
                self._reasoning_parts.append(self._buf)
                self._buf = ""
            break

        return "".join(prose_out)

    def finish(self) -> Tuple[str, str]:
        """结束流并清空缓存，返回 `(剩余正文尾部, 完整思考文本)`。"""
        tail_prose = ""
        if self._buf:
            if self._in_think:
                self._reasoning_parts.append(self._buf)
            else:
                tail_prose = self._buf
            self._buf = ""
        self._in_think = False
        self._active_tag = ""
        full_reasoning = "".join(self._reasoning_parts).strip()
        return tail_prose, full_reasoning


# -------------------- 拟人化 LLM 客户端包装器 --------------------

_UNSUPPORTED_PARAM_HINTS: Tuple[str, ...] = (
    "unknown parameter",
    "unrecognized",
    "unsupported",
    "extra_forbidden",
    "not allowed",
    "invalid parameter",
    "unexpected keyword",
    "min_p",
    "dry_multiplier",
    "dry_base",
    "xtc_probability",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
    "extra_body",
)


def _is_unsupported_param_error(exc: Exception) -> bool:
    """判断异常是否属于服务商拒绝扩展/不受支持采样参数。"""
    msg = str(exc).lower()
    return any(hint in msg for hint in _UNSUPPORTED_PARAM_HINTS)


class TRPGHumanizedClient:
    """包装任意 TRPG LLM 客户端，统一处理拟人化采样、参数回退与思考链隔离。

    - 仅当被包装客户端同时暴露 `client.chat.completions.create` 与非空 `model_id` 时
      （即真实 `DeepSeekClient`），才会直接调用底层 OpenAI SDK 并传递 `extra_body`。
    - 对于 `FakeLLMClient` 或其他测试替身，直接委派至 `chat_completion` /
      `chat_completion_stream`，不注入多余关键字参数，但仍运行思考链剥离。
    """

    def __init__(self, client: Any) -> None:
        self.client = client

    def _is_real_openai_client(self) -> bool:
        inner = getattr(self.client, "client", None)
        if inner is None:
            return False
        chat = getattr(inner, "chat", None)
        completions = getattr(chat, "completions", None) if chat is not None else None
        create = getattr(completions, "create", None) if completions is not None else None
        model_id = getattr(self.client, "model_id", "")
        return callable(create) and bool(model_id)

    def _detect_capabilities(self) -> ModelCapabilities:
        model_id = str(getattr(self.client, "model_id", "") or "")
        base_url = str(getattr(self.client, "base_url", "") or "")
        return detect_model_capabilities(model_id=model_id, base_url=base_url)

    def _resolve_temperature(
        self,
        config: Optional[HumanizerConfig],
        default_temperature: float,
    ) -> float:
        if config is None or not config.enabled:
            return default_temperature
        if config.sampling.temperature is not None:
            return config.sampling.temperature
        return default_temperature

    def complete(
        self,
        messages: List[Dict[str, str]],
        config: Optional[HumanizerConfig] = None,
        default_temperature: float = 0.8,
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, str]:
        """非流式补全，返回 `(正文, 思考文本)`。"""
        cfg = config or HumanizerConfig()
        isolate = cfg.enabled and cfg.hygiene.isolate_reasoning

        if not self._is_real_openai_client():
            temp = self._resolve_temperature(cfg, default_temperature)
            raw = self.client.chat_completion(messages=messages, temperature=temp)
            if not isolate:
                return raw, ""
            extractor = StreamReasoningExtractor()
            prose = extractor.feed(raw or "")
            tail, reasoning = extractor.finish()
            return prose + tail, reasoning

        caps = self._detect_capabilities()
        sampling = build_sampling_kwargs(
            cfg, caps, default_temperature=default_temperature, stop=stop
        )
        params: Dict[str, Any] = {
            "model": self.client.model_id,
            "messages": messages,
            "stream": False,
            **sampling,
        }
        if max_tokens is not None:
            params["max_tokens"] = max_tokens

        create_fn = self.client.client.chat.completions.create
        try:
            response = create_fn(**params)
        except Exception as exc:
            if not _is_unsupported_param_error(exc):
                raise
            minimal: Dict[str, Any] = {
                "model": self.client.model_id,
                "messages": messages,
                "temperature": sampling.get("temperature", default_temperature),
                "stream": False,
            }
            if max_tokens is not None:
                minimal["max_tokens"] = max_tokens
            response = create_fn(**minimal)

        message = response.choices[0].message
        content = getattr(message, "content", None) or ""
        reasoning_delta = (
            getattr(message, "reasoning_content", None)
            or getattr(message, "thinking", None)
            or ""
        )

        if not isolate:
            return content, str(reasoning_delta)

        extractor = StreamReasoningExtractor()
        prose = extractor.feed(content, str(reasoning_delta))
        tail, reasoning = extractor.finish()
        return prose + tail, reasoning

    def stream(
        self,
        messages: List[Dict[str, str]],
        config: Optional[HumanizerConfig] = None,
        default_temperature: float = 0.8,
        stop: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[Tuple[str, str]]:
        """流式补全，依次产出 `("token", text)` / `("reasoning", text)`，末尾产出 `("done", full_prose)`。"""
        cfg = config or HumanizerConfig()
        isolate = cfg.enabled and cfg.hygiene.isolate_reasoning
        extractor = StreamReasoningExtractor()
        prose_parts: List[str] = []
        emitted_reasoning_len = 0

        if not self._is_real_openai_client():
            temp = self._resolve_temperature(cfg, default_temperature)
            for raw_chunk in self.client.chat_completion_stream(messages=messages, temperature=temp):
                if not raw_chunk:
                    continue
                if not isolate:
                    prose_parts.append(raw_chunk)
                    yield ("token", raw_chunk)
                    continue
                prose = extractor.feed(raw_chunk)
                cur_reasoning = "".join(extractor._reasoning_parts)
                if len(cur_reasoning) > emitted_reasoning_len:
                    yield ("reasoning", cur_reasoning[emitted_reasoning_len:])
                    emitted_reasoning_len = len(cur_reasoning)
                if prose:
                    prose_parts.append(prose)
                    yield ("token", prose)

            if isolate:
                tail, _ = extractor.finish()
                cur_reasoning = "".join(extractor._reasoning_parts)
                if len(cur_reasoning) > emitted_reasoning_len:
                    yield ("reasoning", cur_reasoning[emitted_reasoning_len:])
                if tail:
                    prose_parts.append(tail)
                    yield ("token", tail)
            yield ("done", "".join(prose_parts))
            return

        caps = self._detect_capabilities()
        sampling = build_sampling_kwargs(
            cfg, caps, default_temperature=default_temperature, stop=stop
        )
        params: Dict[str, Any] = {
            "model": self.client.model_id,
            "messages": messages,
            "stream": True,
            **sampling,
        }
        if max_tokens is not None:
            params["max_tokens"] = max_tokens

        create_fn = self.client.client.chat.completions.create
        try:
            raw_stream = create_fn(**params)
        except Exception as exc:
            if not _is_unsupported_param_error(exc):
                raise
            minimal: Dict[str, Any] = {
                "model": self.client.model_id,
                "messages": messages,
                "temperature": sampling.get("temperature", default_temperature),
                "stream": True,
            }
            if max_tokens is not None:
                minimal["max_tokens"] = max_tokens
            raw_stream = create_fn(**minimal)

        for chunk in raw_stream:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = choices[0].delta
            content = getattr(delta, "content", None) or ""
            reasoning_delta = (
                getattr(delta, "reasoning_content", None)
                or getattr(delta, "thinking", None)
                or ""
            )

            if not isolate:
                if reasoning_delta:
                    yield ("reasoning", str(reasoning_delta))
                if content:
                    prose_parts.append(content)
                    yield ("token", content)
                continue

            prose = extractor.feed(content, str(reasoning_delta))
            cur_reasoning = "".join(extractor._reasoning_parts)
            if len(cur_reasoning) > emitted_reasoning_len:
                yield ("reasoning", cur_reasoning[emitted_reasoning_len:])
                emitted_reasoning_len = len(cur_reasoning)
            if prose:
                prose_parts.append(prose)
                yield ("token", prose)

        if isolate:
            tail, _ = extractor.finish()
            cur_reasoning = "".join(extractor._reasoning_parts)
            if len(cur_reasoning) > emitted_reasoning_len:
                yield ("reasoning", cur_reasoning[emitted_reasoning_len:])
            if tail:
                prose_parts.append(tail)
                yield ("token", tail)

        yield ("done", "".join(prose_parts))
