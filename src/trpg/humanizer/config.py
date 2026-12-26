"""TRPG 拟人化与反 AI 腔配置模型、模型能力嗅探与风格预设。

本模块刻意不依赖 trpg.models，以避免与 SessionState 的循环导入。
"""

import copy
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# -------------------- 默认词表与常数 --------------------

DEFAULT_DRY_SEQUENCE_BREAKERS: List[str] = ["\n", ":", '"', "。", "”", "："]

DEFAULT_AUTO_SWIPE_BLACKLIST: List[str] = [
    # 常见拒绝/说教/AI 身份泄露
    "作为一个人工智能",
    "作为一名AI",
    "作为AI语言模型",
    "我是一个AI",
    "我无法继续",
    "我不能满足这个请求",
    "抱歉，我无法",
    "作为大语言模型",
    "as an ai language model",
    "as an ai,",
    "i cannot fulfill this request",
    "i can't fulfill this request",
    "i am unable to fulfill",
    # 高频中文 AI 腔陈词
    "空气仿佛凝固",
    "时间仿佛静止",
    "嘴角勾起一抹",
    "眼底闪过一丝",
    "寒意顺着脊背",
    "不由自主地",
    "宛如一头",
    # 高频英文 AI 腔陈词
    "shivers down",
    "a testament to",
    "delve into",
    "tapestry of",
    "unspoken understanding",
]


# -------------------- 模型能力模型与嗅探 --------------------


class ModelCapabilities(BaseModel):
    """目标模型/推理后端的采样与对话角色能力画像。"""

    is_reasoning_model: bool = Field(default=False, description="是否为推理/思考型模型")
    supports_prefill: bool = Field(default=True, description="是否允许末尾 assistant 预填充")
    supports_min_p: bool = Field(default=False, description="是否支持 min_p 采样参数")
    supports_dry: bool = Field(default=False, description="是否支持 DRY 反重复惩罚")
    supports_xtc: bool = Field(default=False, description="是否支持 XTC 创新采样")
    supports_logit_bias: bool = Field(default=True, description="是否支持 logit_bias")
    supports_frequency_penalty: bool = Field(
        default=True, description="是否支持 frequency_penalty / presence_penalty"
    )
    provider_hint: str = Field(default="openai_compat", description="推断的服务商/后端类型标识")


_REASONING_PATTERN = re.compile(
    r"(?:^|[-_/:.\s])(r1|reasoner|reasoning|o1|o3|o4|thinking|qwq|glm-z1)(?:$|[-_/:.\s])"
)
_NO_PREFILL_PATTERN = re.compile(
    r"(?:claude[-_]?4|claude[-_]?(?:sonnet|opus|haiku)[-_]?4|gemini[-_]?2\.5|gemini[-_]?3)"
)
_LOCAL_BACKEND_TOKENS: List[str] = [
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "kobold",
    "llamacpp",
    "llama.cpp",
    "ollama",
    "tabby",
    "aphrodite",
    "vllm",
    "ooba",
    "textgen",
    "lmstudio",
    ":11434",
    ":5001",
    ":5000",
    ":8080",
    ":1234",
]


def detect_model_capabilities(model_id: str = "", base_url: str = "") -> ModelCapabilities:
    """根据 model_id 与 base_url 启发式嗅探模型采样与 prefill 能力。"""
    mid = (model_id or "").strip().lower()
    url = (base_url or "").strip().lower()

    is_reasoning = bool(_REASONING_PATTERN.search(mid))
    is_no_prefill_family = bool(_NO_PREFILL_PATTERN.search(mid))

    # 识别后端类型
    provider_hint = "openai_compat"
    supports_min_p = False
    supports_dry = False
    supports_xtc = False
    supports_logit_bias = True
    supports_frequency_penalty = True
    supports_prefill = True

    if url.startswith("fake://") or mid == "fake-llm":
        provider_hint = "fake"
    elif "openrouter" in url:
        provider_hint = "openrouter"
        supports_min_p = True
        supports_dry = True
        supports_xtc = True
    elif any(tok in url for tok in _LOCAL_BACKEND_TOKENS):
        provider_hint = "local_open_weights"
        supports_min_p = True
        supports_dry = True
        supports_xtc = True
    elif "anthropic" in url or "claude" in mid:
        provider_hint = "anthropic_compat"
        supports_logit_bias = False
        supports_frequency_penalty = False
    elif "generativelanguage" in url or "gemini" in mid:
        provider_hint = "gemini_compat"
    elif "deepseek" in url or "deepseek" in mid:
        provider_hint = "deepseek"

    # 推理模型或明确禁用末尾预填充的模型家族
    if is_reasoning or is_no_prefill_family:
        supports_prefill = False

    # OpenAI o1/o3/o4 与 DeepSeek 推理模型通常拒绝惩罚项与 logit_bias
    if is_reasoning and provider_hint in ("openai_compat", "deepseek", "gemini_compat"):
        supports_logit_bias = False
        supports_frequency_penalty = False

    return ModelCapabilities(
        is_reasoning_model=is_reasoning,
        supports_prefill=supports_prefill,
        supports_min_p=supports_min_p,
        supports_dry=supports_dry,
        supports_xtc=supports_xtc,
        supports_logit_bias=supports_logit_bias,
        supports_frequency_penalty=supports_frequency_penalty,
        provider_hint=provider_hint,
    )


# -------------------- 正则清洗与五层配置模型 --------------------


class RegexScrubRule(BaseModel):
    """单条正则清洗规则，支持 prompt_only / display_only / permanent 三种作用域。"""

    id: str = Field(..., description="规则唯一标识")
    name: str = Field(..., description="规则显示名称")
    pattern: str = Field(..., description="正则表达式模式")
    replacement: str = Field(default="", description="替换文本")
    scope: Literal["prompt_only", "display_only", "permanent"] = Field(
        default="prompt_only", description="生效作用域"
    )
    min_depth: int = Field(default=1, ge=0, description="生效最小历史深度（从末尾计数）")
    max_depth: Optional[int] = Field(default=None, ge=0, description="生效最大历史深度（留空无上限）")
    enabled: bool = Field(default=True, description="是否启用")
    case_insensitive: bool = Field(default=True, description="是否忽略大小写")
    builtin: bool = Field(default=False, description="是否为内置规则")


class SamplingConfig(BaseModel):
    """第 1 层：采样与推理参数配置。"""

    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="采样温度（留空沿用默认）")
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="核采样 top_p")
    min_p: Optional[float] = Field(default=0.08, ge=0.0, le=1.0, description="最小概率截断 min_p")
    frequency_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0, description="词频惩罚")
    presence_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0, description="存在惩罚")
    dry_multiplier: float = Field(default=0.0, ge=0.0, le=5.0, description="DRY 反重复乘数")
    dry_base: float = Field(default=1.75, ge=1.0, le=4.0, description="DRY 指数底数")
    dry_allowed_length: int = Field(default=2, ge=1, le=20, description="DRY 允许重复长度阈值")
    dry_sequence_breakers: List[str] = Field(
        default_factory=lambda: list(DEFAULT_DRY_SEQUENCE_BREAKERS),
        description="DRY 序列断句符列表",
    )
    xtc_probability: float = Field(default=0.0, ge=0.0, le=1.0, description="XTC 剔除高概率词触发概率")
    xtc_threshold: float = Field(default=0.1, ge=0.0, le=0.5, description="XTC 候选概率下限")
    logit_bias_terms: Dict[str, float] = Field(
        default_factory=dict, description="词项/Token 偏置表（支持 {原样}、[token_id] 与普通词扩展）"
    )
    extra_params: Dict[str, Any] = Field(
        default_factory=dict, description="透传给底层 API 的额外参数（最后合并）"
    )


class FramingConfig(BaseModel):
    """第 2 层：提示词编排与角色规范化配置。"""

    authors_note: str = Field(default="", description="浮动作者注内容")
    authors_note_depth: int = Field(default=3, ge=0, le=12, description="作者注距历史末尾插入深度")
    authors_note_interval: int = Field(default=1, ge=1, le=10, description="作者注生效间隔（回合）")
    authors_note_role: Literal["system", "user"] = Field(default="system", description="作者注消息角色")
    de_assistant_prose: bool = Field(default=True, description="启用去客服腔文学技法引导块")
    role_normalization: Literal["standard", "merge", "semi", "strict", "single_transcript"] = Field(
        default="standard", description="消息角色序列规范化模式"
    )
    boundary_nudge: str = Field(default="", description="紧贴生成前的边界轻推提示")
    allow_assistant_prefill: bool = Field(default=False, description="是否启用末尾 assistant 预填充")
    assistant_prefill: str = Field(default="", description="末尾 assistant 预填充文本")


class MemoryHumanizerConfig(BaseModel):
    """第 3 层：Wiki 定时效应与近期记忆保护配置。"""

    wiki_timed_effects: bool = Field(default=True, description="启用 Wiki 条目粘滞/冷却定时效应")
    wiki_sticky_turns: int = Field(default=2, ge=0, le=10, description="命中 Wiki 条目的粘滞维持回合数")
    wiki_cooldown_turns: int = Field(default=2, ge=0, le=10, description="粘滞结束后的冷却抑制回合数")
    protect_recent_messages: int = Field(default=5, ge=0, le=20, description="去重保护的最近非系统消息数")
    enable_deterministic_macros: bool = Field(
        default=True, description="启用 {{pick::...}} 与 {{idle_duration}} 确定性宏展开"
    )


class HygieneConfig(BaseModel):
    """第 4 层：思考链隔离、防越权与输出卫生配置。"""

    isolate_reasoning: bool = Field(default=True, description="剥离并隔离 <think>/<thought> 与思考流")
    reinject_recent_reasoning: int = Field(
        default=0, ge=0, le=1, description="是否将最近 1 轮思考摘要回注上下文"
    )
    anti_godmoding: bool = Field(default=True, description="截断越权代写玩家角色的后续发言")
    trim_incomplete_sentence: bool = Field(default=True, description="裁剪末尾被截断的半句话")
    repair_markdown_storage: bool = Field(default=True, description="修复星号/下划线内部多余空格")
    anti_slop_regex_enabled: bool = Field(default=True, description="启用内置反 AI 腔正则清洗规则")
    custom_regex_rules: List[RegexScrubRule] = Field(
        default_factory=list, description="用户自定义正则清洗规则"
    )


class CoWritingConfig(BaseModel):
    """第 5 层：候选切换、质量自动重抽与平滑流式配置。"""

    enable_swipes: bool = Field(default=True, description="启用多候选回复（Swipes）")
    auto_swipe_enabled: bool = Field(default=True, description="启用低质输出自动重抽")
    auto_swipe_min_chars: int = Field(default=16, ge=0, le=500, description="最小有效正文字数阈值")
    auto_swipe_blacklist: List[str] = Field(
        default_factory=lambda: list(DEFAULT_AUTO_SWIPE_BLACKLIST),
        description="低质/拒绝/陈词黑名单",
    )
    auto_swipe_blacklist_threshold: int = Field(
        default=3, ge=1, le=20, description="触发自动重抽的黑名单命中次数阈值"
    )
    auto_swipe_max_retries: int = Field(default=1, ge=0, le=3, description="自动重抽最大重试次数")
    smooth_streaming: bool = Field(default=True, description="启用前端平滑打字机节流")
    smooth_streaming_speed_ms: int = Field(default=18, ge=0, le=80, description="平滑流式单步间隔（毫秒）")


class HumanizerConfig(BaseModel):
    """五层 TRPG 拟人化与反 AI 腔总配置。"""

    enabled: bool = Field(default=True, description="是否启用拟人化引擎")
    preset: Literal["balanced", "literary_cn", "gritty_noir", "fast_raw", "custom"] = Field(
        default="balanced", description="当前选用的预设方案"
    )
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    framing: FramingConfig = Field(default_factory=FramingConfig)
    memory: MemoryHumanizerConfig = Field(default_factory=MemoryHumanizerConfig)
    hygiene: HygieneConfig = Field(default_factory=HygieneConfig)
    cowriting: CoWritingConfig = Field(default_factory=CoWritingConfig)


# -------------------- 风格预设 --------------------

HUMANIZER_PRESETS: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "label": "均衡跑团",
        "description": "兼顾文笔自然度、规则稳定度与响应速度的默认配置。",
        "overrides": {
            "enabled": True,
            "sampling": {
                "temperature": None,
                "min_p": 0.08,
                "dry_multiplier": 0.0,
                "xtc_probability": 0.0,
            },
            "framing": {
                "de_assistant_prose": True,
                "authors_note": "",
                "authors_note_depth": 3,
            },
            "hygiene": {
                "isolate_reasoning": True,
                "anti_godmoding": True,
                "trim_incomplete_sentence": True,
                "anti_slop_regex_enabled": True,
            },
            "cowriting": {
                "auto_swipe_enabled": True,
                "auto_swipe_max_retries": 1,
                "smooth_streaming": True,
                "smooth_streaming_speed_ms": 18,
            },
        },
    },
    "literary_cn": {
        "label": "中文文学精雕",
        "description": "强化感官描写与句式变化，适合重沉浸、慢节奏的中文叙事团。",
        "overrides": {
            "enabled": True,
            "sampling": {
                "temperature": 0.92,
                "min_p": 0.06,
                "frequency_penalty": 0.25,
                "presence_penalty": 0.15,
                "dry_multiplier": 0.8,
                "xtc_probability": 0.1,
                "xtc_threshold": 0.12,
            },
            "framing": {
                "de_assistant_prose": True,
                "authors_note": "用克制而有质感的中文叙事，多落笔于动作、物件与感官细节，少做直白心理概括与总结。",
                "authors_note_depth": 3,
            },
            "hygiene": {
                "isolate_reasoning": True,
                "anti_godmoding": True,
                "trim_incomplete_sentence": True,
                "anti_slop_regex_enabled": True,
            },
            "cowriting": {
                "auto_swipe_enabled": True,
                "auto_swipe_blacklist_threshold": 2,
                "auto_swipe_max_retries": 2,
                "smooth_streaming": True,
                "smooth_streaming_speed_ms": 22,
            },
        },
    },
    "gritty_noir": {
        "label": "冷硬黑幕",
        "description": "短句、冷冽、高张力，适合克苏鲁调查与赛博朋克黑色叙事。",
        "overrides": {
            "enabled": True,
            "sampling": {
                "temperature": 0.85,
                "min_p": 0.1,
                "frequency_penalty": 0.3,
                "presence_penalty": 0.1,
                "dry_multiplier": 0.8,
                "xtc_probability": 0.0,
            },
            "framing": {
                "de_assistant_prose": True,
                "authors_note": "文风冷峻利落，多用短句与具体声光气味，保持悬疑压迫感，不要刻意缓和情绪或说教。",
                "authors_note_depth": 2,
            },
            "hygiene": {
                "isolate_reasoning": True,
                "anti_godmoding": True,
                "trim_incomplete_sentence": True,
                "anti_slop_regex_enabled": True,
            },
            "cowriting": {
                "auto_swipe_enabled": True,
                "auto_swipe_blacklist_threshold": 2,
                "auto_swipe_max_retries": 1,
                "smooth_streaming": True,
                "smooth_streaming_speed_ms": 14,
            },
        },
    },
    "fast_raw": {
        "label": "极速直出",
        "description": "关闭额外修饰与自动重抽，保留基础隔离与防越权，追求最低延迟。",
        "overrides": {
            "enabled": True,
            "sampling": {
                "temperature": None,
                "min_p": None,
                "frequency_penalty": None,
                "presence_penalty": None,
                "dry_multiplier": 0.0,
                "xtc_probability": 0.0,
            },
            "framing": {
                "de_assistant_prose": False,
                "authors_note": "",
            },
            "hygiene": {
                "isolate_reasoning": True,
                "anti_godmoding": True,
                "trim_incomplete_sentence": False,
                "anti_slop_regex_enabled": False,
            },
            "cowriting": {
                "auto_swipe_enabled": False,
                "auto_swipe_max_retries": 0,
                "smooth_streaming": False,
                "smooth_streaming_speed_ms": 0,
            },
        },
    },
}


def _deep_merge(target: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并配置覆盖字典，不修改原始对象。"""
    merged = copy.deepcopy(target)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_preset(preset_id: str, base: Optional[HumanizerConfig] = None) -> HumanizerConfig:
    """将指定预设覆盖合并到基础配置上，返回新的 HumanizerConfig。"""
    if preset_id not in HUMANIZER_PRESETS:
        raise ValueError(f"未知的拟人化预设：{preset_id}")
    base_data = (base or HumanizerConfig()).model_dump()
    merged = _deep_merge(base_data, HUMANIZER_PRESETS[preset_id]["overrides"])
    merged["preset"] = preset_id
    return HumanizerConfig.model_validate(merged)


def list_humanizer_presets() -> List[Dict[str, Any]]:
    """导出前端展示用的拟人化预设元数据列表。"""
    items: List[Dict[str, Any]] = []
    for pid, meta in HUMANIZER_PRESETS.items():
        items.append(
            {
                "id": pid,
                "label": meta["label"],
                "description": meta["description"],
                "overrides": copy.deepcopy(meta["overrides"]),
            }
        )
    return items
