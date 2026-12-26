"""五层拟人化与反 AI 腔系统（Humanizer）单元测试、集成测试与 HTTP API 契约测试。

完全离线执行（使用临时 DMKP_DATA_DIR 与 FakeLLMClient / Mock OpenAI SDK），
可通过 `python tests/test_humanizer.py` 或 `pytest tests/test_humanizer.py` 运行。
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for path_str in (str(REPO_ROOT), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from fastapi.testclient import TestClient

from server.app import app
from server.deps import reset_client_cache, update_llm_settings
from trpg import ChatMessage, Persona, SessionState, TRPGSession, TRPGStore
from trpg.fake_llm import FakeLLMClient
from trpg.humanizer import (
    DEFAULT_ANTI_SLOP_RULES,
    HUMANIZER_PRESETS,
    HumanizerConfig,
    ModelCapabilities,
    RegexScrubEngine,
    RegexScrubRule,
    StreamReasoningExtractor,
    TRPGHumanizedClient,
    apply_preset,
    apply_wiki_timed_effects,
    build_prose_steering_block,
    build_sampling_kwargs,
    detect_model_capabilities,
    evaluate_output_quality,
    expand_deterministic_macros,
    expand_logit_bias_terms,
    filter_protected_memories,
    list_humanizer_presets,
    normalize_messages,
    repair_markdown_storage,
    sanitize_output,
    splice_authors_note_into_history,
    strip_partial_stop_suffix,
    trim_to_end_sentence,
    truncate_godmoding,
)
from trpg.pipeline import ParsedPlayerInput, RetrievedMemory, RetrievedWikiSnippet, TRPGPipeline
from writing_assistant import WikiPage, WorldWiki


# -------------------- 辅助测试替身 --------------------


class _ScriptedFakeLLM:
    """可控输出序列的离线 LLM 测试替身（不依赖外部网络）。"""

    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.calls: List[List[Dict[str, str]]] = []
        self._idx = 0

    def _next(self, messages: List[Dict[str, str]]) -> str:
        self.calls.append(messages)
        if not self.responses:
            return ""
        val = self.responses[min(self._idx, len(self.responses) - 1)]
        self._idx += 1
        return val

    def chat_completion(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        return self._next(messages)

    def chat_completion_stream(
        self, messages: List[Dict[str, str]], temperature: float = 0.7
    ) -> Iterator[str]:
        text = self._next(messages)
        for i in range(0, len(text), 4):
            yield text[i : i + 4]


class _MockOpenAICompletions:
    """模拟 OpenAI SDK chat.completions.create，首轮对不支持的参数抛错以验证降级重试。"""

    def __init__(self, fail_first_with_unsupported: bool = False):
        self.fail_first_with_unsupported = fail_first_with_unsupported
        self.invocations: List[Dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.invocations.append(dict(kwargs))
        if self.fail_first_with_unsupported and len(self.invocations) == 1:
            raise RuntimeError("unknown parameter: extra_body min_p is unsupported")
        if kwargs.get("stream"):
            chunks = [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="", reasoning_content="推理草稿"))]
                ),
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="雨夜霓虹。", reasoning_content=""))]
                ),
            ]
            return iter(chunks)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="<think>内部推演</think>他推开了门。", reasoning_content="额外思考")
                )
            ]
        )


def _make_mock_openai_client(
    model_id: str = "mistral-local",
    base_url: str = "http://127.0.0.1:8080/v1",
    fail_first: bool = False,
) -> Any:
    completions = _MockOpenAICompletions(fail_first_with_unsupported=fail_first)
    wrapper = SimpleNamespace(
        model_id=model_id,
        base_url=base_url,
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        _completions=completions,
    )
    return wrapper


# -------------------- 第 1 层：采样、偏置、思考流隔离 --------------------


def test_layer1_capabilities_and_presets() -> None:
    """验证模型能力嗅探、预设列表与 apply_preset 覆盖语义。"""
    ds_r1 = detect_model_capabilities("deepseek-reasoner", "https://api.deepseek.com/v1")
    assert ds_r1.is_reasoning_model is True
    assert ds_r1.supports_prefill is False
    assert ds_r1.supports_logit_bias is False

    local = detect_model_capabilities("qwen-local", "http://127.0.0.1:5001/v1")
    assert local.provider_hint == "local_open_weights"
    assert local.supports_min_p is True
    assert local.supports_dry is True
    assert local.supports_xtc is True

    claude = detect_model_capabilities("claude-sonnet-4-20250514", "https://api.anthropic.com/v1")
    assert claude.supports_prefill is False
    assert claude.supports_frequency_penalty is False

    fake_caps = detect_model_capabilities("fake-llm", "fake://")
    assert fake_caps.provider_hint == "fake"

    presets = list_humanizer_presets()
    assert len(presets) == 4
    assert {p["id"] for p in presets} == set(HUMANIZER_PRESETS.keys())

    literary = apply_preset("literary_cn")
    assert literary.preset == "literary_cn"
    assert literary.sampling.dry_multiplier > 0
    assert literary.cowriting.auto_swipe_max_retries == 2


def test_layer1_logit_bias_and_sampling_kwargs() -> None:
    """验证三种 logit_bias 扩展模式与能力门控采样参数构建。"""
    expanded = expand_logit_bias_terms(
        {
            "{ExactToken}": -5.0,
            "[42]": -120.0,  # 应被钳制到 -100
            "delve": -2.5,
        }
    )
    assert expanded["ExactToken"] == -5.0
    assert expanded["42"] == -100.0
    assert expanded["delve"] == -2.5
    assert expanded[" delve"] == -2.5
    assert expanded["Delve"] == -2.5
    assert expanded["DELVE"] == -2.5

    cfg = apply_preset("literary_cn")
    cfg.sampling.logit_bias_terms = {"[101]": -3.0}
    local_caps = detect_model_capabilities("local-llm", "http://localhost:8080/v1")
    kw_local = build_sampling_kwargs(cfg, local_caps, stop=["<<<END>>>"])
    assert kw_local["stop"] == ["<<<END>>>"]
    assert kw_local["logit_bias"] == {101: -3.0}
    assert kw_local["extra_body"]["min_p"] == cfg.sampling.min_p
    assert kw_local["extra_body"]["dry_multiplier"] == cfg.sampling.dry_multiplier
    assert kw_local["extra_body"]["xtc_probability"] == cfg.sampling.xtc_probability

    ds_r1 = detect_model_capabilities("deepseek-r1", "https://api.deepseek.com/v1")
    kw_r1 = build_sampling_kwargs(cfg, ds_r1)
    assert "extra_body" not in kw_r1
    assert "frequency_penalty" not in kw_r1
    assert "logit_bias" not in kw_r1


def test_layer1_stream_reasoning_extractor_char_by_char() -> None:
    """逐字符切分 <think> / <thought> 与 reasoning_delta，确保思考文本不泄露到正文。"""
    sample = "序言。<think>先分析局势</think>正文第一句。<THOUGHT>再确认线索</thought>结尾。"
    extractor = StreamReasoningExtractor()
    prose_chunks: List[str] = []
    for ch in sample:
        prose_chunks.append(extractor.feed(ch))
    prose_chunks.append(extractor.feed("", reasoning_delta="｜结构化思考"))
    tail, reasoning = extractor.finish()
    full_prose = "".join(prose_chunks) + tail

    assert full_prose == "序言。正文第一句。结尾。"
    assert "先分析局势" in reasoning
    assert "再确认线索" in reasoning
    assert "结构化思考" in reasoning
    assert "<think>" not in full_prose
    assert "<thought>" not in full_prose.lower()


def test_layer1_humanized_client_fake_and_retry() -> None:
    """验证 TRPGHumanizedClient 兼容 FakeLLMClient 并对不支持参数执行单次降级重试。"""
    # FakeLLMClient 路径（仍需剥离 <think>）
    fake_llm = _ScriptedFakeLLM(["<think>推理步骤</think>柜台后的灯闪了一下。"])
    client = TRPGHumanizedClient(fake_llm)
    prose, reasoning = client.complete([{"role": "user", "content": "观察"}])
    assert prose == "柜台后的灯闪了一下。"
    assert "推理步骤" in reasoning

    stream_llm = _ScriptedFakeLLM(["<thought>思考流</thought>你听见走廊传来脚步声。"])
    events = list(TRPGHumanizedClient(stream_llm).stream([{"role": "user", "content": "倾听"}]))
    tokens = "".join(val for kind, val in events if kind == "token")
    reasonings = "".join(val for kind, val in events if kind == "reasoning")
    assert tokens == "你听见走廊传来脚步声。"
    assert "思考流" in reasonings
    assert events[-1][0] == "done"

    # Mocked OpenAI SDK 不支持参数 -> 单次降级重试（非流式）
    mock_oa = _make_mock_openai_client(fail_first=True)
    cfg = apply_preset("literary_cn")
    prose2, reasoning2 = TRPGHumanizedClient(mock_oa).complete(
        [{"role": "user", "content": "推门"}],
        config=cfg,
    )
    assert len(mock_oa._completions.invocations) == 2
    assert "extra_body" in mock_oa._completions.invocations[0]
    assert "extra_body" not in mock_oa._completions.invocations[1]
    assert prose2 == "他推开了门。"
    assert "内部推演" in reasoning2 and "额外思考" in reasoning2

    # Mocked OpenAI SDK 流式路径（含 reasoning_content）
    mock_oa_stream = _make_mock_openai_client(fail_first=True)
    s_events = list(TRPGHumanizedClient(mock_oa_stream).stream([{"role": "user", "content": "抬头"}], config=cfg))
    assert len(mock_oa_stream._completions.invocations) == 2
    assert "".join(v for k, v in s_events if k == "token") == "雨夜霓虹。"
    assert "".join(v for k, v in s_events if k == "reasoning") == "推理草稿"


# -------------------- 第 2 层：提示词编排、宏、作者注、角色规范化 --------------------


def test_layer2_prose_steering_and_macros() -> None:
    """验证文学技法引导块、{{pick::...}} 确定性宏及 {{idle_duration}}。"""
    cfg = HumanizerConfig()
    block = build_prose_steering_block("coc7", cfg)
    assert "【叙事质感要求】" in block
    assert "调查" in block

    cfg_off = HumanizerConfig(enabled=False)
    assert build_prose_steering_block("coc7", cfg_off) == ""

    tpl = "窗外{{pick::细雨绵绵::大雾弥漫::霓虹闪烁::铁锈味很重}}，距上次对话已过{{idle_duration}}。"
    out1 = expand_deterministic_macros(tpl, session_id="s1", reroll_seed=0, idle_minutes=95)
    out2 = expand_deterministic_macros(tpl, session_id="s1", reroll_seed=0, idle_minutes=95)
    assert out1 == out2
    assert "约 1 小时 35 分钟" in out1

    # 不同 reroll_seed 在有限次迭代内应产生变化
    variants = {
        expand_deterministic_macros(tpl, session_id="s1", reroll_seed=seed, idle_minutes=15)
        for seed in range(12)
    }
    assert len(variants) >= 2
    assert all("15 分钟" in v for v in variants)


def test_layer2_authors_note_and_role_normalization() -> None:
    """验证 @D 浮动作者注按深度插入，以及 merge/semi/strict/single_transcript 规范化。"""
    lines = ["L1", "L2", "L3", "L4", "L5"]
    spliced, applied = splice_authors_note_into_history(lines, "[作者注] 保持悬疑", depth=2)
    assert applied is True
    assert spliced == ["L1", "L2", "L3", "[作者注] 保持悬疑", "L4", "L5"]

    raw_msgs = [
        {"role": "system", "content": "S1"},
        {"role": "user", "content": "U1"},
        {"role": "user", "content": "U2"},
        {"role": "system", "content": "S2"},
        {"role": "assistant", "content": "A1"},
    ]

    merged = normalize_messages(raw_msgs, mode="merge")
    assert [m["role"] for m in merged] == ["system", "user", "system", "assistant"]
    assert "U1" in merged[1]["content"] and "U2" in merged[1]["content"]

    semi = normalize_messages(raw_msgs, mode="semi")
    assert semi[0]["role"] == "system"
    assert semi[1]["role"] == "user"
    assert "S2" in semi[1]["content"]

    strict = normalize_messages(
        [{"role": "assistant", "content": "A0"}, {"role": "system", "content": "SYS"}, {"role": "user", "content": "U0"}],
        mode="strict",
    )
    assert strict[0]["role"] == "system"
    assert strict[1]["role"] == "user"
    assert strict[2]["role"] == "assistant"

    transcript = normalize_messages(raw_msgs, mode="single_transcript")
    assert len(transcript) == 1
    assert transcript[0]["role"] == "user"
    assert "[系统]" in transcript[0]["content"] and "[主持人]" in transcript[0]["content"]

    # 能力门控 prefill：推理模型或 supports_prefill=False 禁止追加 assistant 预填充
    ok_caps = ModelCapabilities(supports_prefill=True, is_reasoning_model=False)
    with_prefill = normalize_messages(raw_msgs, mode="standard", capabilities=ok_caps, prefill="【旁白】")
    assert with_prefill[-1] == {"role": "assistant", "content": "【旁白】"}

    no_prefill_caps = ModelCapabilities(supports_prefill=True, is_reasoning_model=True)
    without_prefill = normalize_messages(raw_msgs, mode="standard", capabilities=no_prefill_caps, prefill="【旁白】")
    assert without_prefill[-1]["content"] != "【旁白】"


def test_layer2_dm_context_integration() -> None:
    """验证 DM 上下文装配：P78 文学引导、@D 作者注存活于预算裁剪、OOC 抑制文学引导。"""
    state = SessionState(
        title="雨夜码头",
        ruleset="coc7",
        persona=Persona(name="林默"),
        humanizer=HumanizerConfig(
            enabled=True,
            framing={
                "de_assistant_prose": True,
                "authors_note": "[作者注] 始终描写潮湿空气与煤油灯影",
                "authors_note_depth": 2,
                "authors_note_interval": 1,
            },
        ),
    )
    for i in range(6):
        state.messages.append(ChatMessage(name="林默", kind="user", content=f"行动 {i}：检查码头木箱。"))
        state.messages.append(ChatMessage(name="DM", kind="dm", content=f"回应 {i}：海水拍打栈桥。"))

    cm = TRPGPipeline.default().context_manager
    # 正常叙事回合
    msgs, report = cm.build_dm_context(
        state,
        parsed_input=ParsedPlayerInput(raw_text="掀开防水布", clean_text="掀开防水布", intent="in_character"),
    )
    joined = "\n".join(m["content"] for m in msgs)
    assert "【叙事质感要求】" in joined
    assert "[作者注] 始终描写潮湿空气与煤油灯影" in joined

    # OOC 回合应抑制文学技法引导
    msgs_ooc, _ = cm.build_dm_context(
        state,
        parsed_input=ParsedPlayerInput(
            raw_text="（OOC）请问还剩多少子弹",
            clean_text="请问还剩多少子弹",
            intent="ooc_query",
            preserve_world_state=True,
        ),
    )
    joined_ooc = "\n".join(m["content"] for m in msgs_ooc)
    assert "【叙事质感要求】" not in joined_ooc
    assert report.total_chars > 0


# -------------------- 第 3 层：Wiki 定时效应与近期记忆保护 --------------------


def test_layer3_wiki_timed_effects_and_undo_rollback() -> None:
    """验证 Wiki 粘滞维持、冷却抑制、精确标题穿透冷却以及撤销未来状态回滚。"""
    wiki = WorldWiki(
        title="港城",
        pages=[
            WikiPage(page_id="dock", title="黑水码头", category="地点", content="废弃货运码头。"),
        ],
    )
    state = SessionState(
        title="港城调查",
        humanizer=HumanizerConfig(
            memory={"wiki_timed_effects": True, "wiki_sticky_turns": 2, "wiki_cooldown_turns": 2}
        ),
    )
    state.wiki = wiki
    hit = RetrievedWikiSnippet(page_id="dock", title="黑水码头", category="地点", content="废弃货运码头。", score=5.0)

    # 第 1 回合命中
    res1, info1 = apply_wiki_timed_effects(state, [hit], current_round=1, query="码头")
    assert [h.title for h in res1] == ["黑水码头"]
    assert "黑水码头" in info1["new"]

    # 第 2 回合无新检索命中，应由粘滞维持补回
    res2, info2 = apply_wiki_timed_effects(state, [], current_round=2, query="喝杯茶")
    assert [h.title for h in res2] == ["黑水码头"]
    assert "黑水码头" in info2["sticky"]

    # 第 4 回合粘滞结束进入冷却（sticky_until=3, cooldown_until=5）：非精确查询应抑制
    res4, info4 = apply_wiki_timed_effects(state, [hit], current_round=4, query="看看天气")
    assert res4 == []
    assert "黑水码头" in info4["cooldown"]

    # 第 4 回合若玩家精确提及标题，应穿透冷却
    res4_bypass, info4_bypass = apply_wiki_timed_effects(state, [hit], current_round=4, query="前往黑水码头")
    assert [h.title for h in res4_bypass] == ["黑水码头"]
    assert "黑水码头" not in info4_bypass["cooldown"]

    # 模拟撤销回第 2 回合：start_round=4 > current_round=2 的未来条目应被丢弃
    apply_wiki_timed_effects(state, [], current_round=2, query="回退")
    runtime_entries = state.humanizer_runtime.get("wiki_timed_effects", {})
    assert "黑水码头" not in runtime_entries


def test_layer3_filter_protected_memories() -> None:
    """验证近期消息去重与相关度升序排列（最高分最靠近生成点）。"""
    state = SessionState(title="记忆测试")
    state.messages = [
        ChatMessage(name="系统", kind="system", content="系统提示不计入保护窗口"),
        ChatMessage(name="DM", kind="dm", content="你在旧书店夹层里找到了一把黄铜钥匙。"),
    ]
    m_dup = RetrievedMemory(entry_id="m1", content="你在旧书店夹层里找到了一把黄铜钥匙", score=9.0)
    m_low = RetrievedMemory(entry_id="m2", content="港城每逢周三凌晨都会停电检修。", score=2.0)
    m_high = RetrievedMemory(entry_id="m3", content="账本末页记着仓库三号的密码。", score=8.0)

    filtered = filter_protected_memories(state, [m_high, m_dup, m_low], protect_recent=5)
    assert [m.entry_id for m in filtered] == ["m2", "m3"]


# -------------------- 第 4 层：输出卫生、防越权、Markdown 修复与质量评估 --------------------


def test_layer4_regex_scrub_and_prompt_only_immutability() -> None:
    """验证 RegexScrubEngine 深度门控与 prompt_only 不改写 state.messages 原文。"""
    engine = RegexScrubEngine()
    raw = "空气仿佛凝固了，嘴角勾起一抹冷笑。"
    assert engine.apply(raw, DEFAULT_ANTI_SLOP_RULES, scope="prompt_only", depth=0) == raw
    scrubbed = engine.apply(raw, DEFAULT_ANTI_SLOP_RULES, scope="prompt_only", depth=2)
    assert "空气仿佛凝固" not in scrubbed
    assert "嘴角勾起一抹" not in scrubbed

    # 非法正则必须安全跳过，不能抛异常
    bad_rules = [RegexScrubRule(id="bad", name="坏正则", pattern="[unclosed", scope="prompt_only", min_depth=0)]
    assert engine.apply("保留文本", bad_rules, scope="prompt_only", depth=2) == "保留文本"

    # 通过 ContextManager 装配时，原文 state.messages 不得被篡改
    state = SessionState(title="不可变性")
    orig_text = "空气仿佛凝固了，他盯着门口。"
    state.messages = [
        ChatMessage(name="DM", kind="dm", content=orig_text),
        ChatMessage(name="玩家", kind="user", content="我继续观察。"),
        ChatMessage(name="DM", kind="dm", content="雨声渐密。"),
    ]
    TRPGPipeline.default().context_manager.build_dm_context(
        state,
        parsed_input=ParsedPlayerInput(raw_text="走过去", clean_text="走过去", intent="in_character"),
    )
    assert state.messages[0].content == orig_text


def test_layer4_sanitizers_and_state_tail_protection() -> None:
    """验证停止串后缀、防越权、句尾修剪、Markdown 存储修复及 <<<STATE>>> 载荷保护。"""
    assert strip_partial_stop_suffix("一段话<<<ST", ["<<<STATE>>>"]) == "一段话"
    assert strip_partial_stop_suffix("一段话<<<STATE>>>", ["<<<STATE>>>"]) == "一段话"

    # 防越权：仅截断行首说话人标记，不误伤普通旁白提及 PC 名
    gm_text = "林默面前的灯火摇曳着。\n林默：我拔出枪冲了进去。"
    assert truncate_godmoding(gm_text, pc_name="林默") == "林默面前的灯火摇曳着。"
    normal_text = "灯光照亮了林默紧皱的眉头，桌面上的信封已经拆开。"
    assert truncate_godmoding(normal_text, pc_name="林默") == normal_text

    # 句尾修剪：支持 CJK/ASCII/Emoji，保留 3.14 与 snake_case，去掉悬空左引号
    assert trim_to_end_sentence("圆周率约为 3.14，函数名是 foo_bar.baz。接下来他伸出“") == "圆周率约为 3.14，函数名是 foo_bar.baz。"
    assert trim_to_end_sentence("Hello world! Half") == "Hello world!"
    assert trim_to_end_sentence("他笑了。😀 接着说“") == "他笑了。"

    # 存储级 Markdown 修复：仅消内侧多余空格，不强行闭合未配对符号
    assert repair_markdown_storage("** 粗体 ** 与 * 斜体 * 与 _ 下划线 _") == "**粗体** 与 *斜体* 与 _下划线_"
    assert repair_markdown_storage("未闭合的 **文字") == "未闭合的 **文字"

    # sanitize_output 绝不改写 <<<STATE>>> JSON 尾部
    state_json = '<<<STATE>>>{"state_changes":[],"scene":{"location":"码头"}}'
    dirty = f"空气仿佛凝固。他停在 ** 阴影 ** 里。半句\n林默：我立刻跑。{state_json}"
    cleaned, steps = sanitize_output(
        dirty,
        config=HumanizerConfig(),
        pc_name="林默",
    )
    assert cleaned.endswith(state_json)
    assert "林默：我立刻跑" not in cleaned
    assert "**阴影**" in cleaned
    assert "truncate_godmoding" in steps


def test_layer4_quality_evaluation() -> None:
    """验证质量评估：跳过 OOC，识别拒绝表述、过短、黑名单与高重复率。"""
    cfg = HumanizerConfig()
    assert evaluate_output_quality("作为一个人工智能，我无法继续。", cfg, is_ooc=True).passed is True

    refusal = evaluate_output_quality("作为一个人工智能，我无法继续这个故事。", cfg)
    assert refusal.passed is False and refusal.refusal_hit is True

    short = evaluate_output_quality("好的。", cfg)
    assert short.passed is False

    slop = evaluate_output_quality("空气仿佛凝固，嘴角勾起一抹笑，眼底闪过一丝寒意，时间仿佛静止。", cfg)
    assert slop.passed is False and len(slop.slop_hits) >= cfg.cowriting.auto_swipe_blacklist_threshold

    rep = evaluate_output_quality("走廊里的灯一闪一闪的。" * 10, cfg)
    assert rep.passed is False and rep.repetition_ratio >= 0.45


# -------------------- 第 5 层：Auto-Swipe、Swipes、分支与撤销 --------------------


def test_layer5_auto_swipe_regenerate_switch_branch_undo() -> None:
    """验证自动重抽（跳过 OOC）、重新生成保留旧候选、切换候选、分支克隆与撤销恢复。"""
    # 1. 自动重抽：首稿命中拒绝/AI 腔 -> 重抽次稿胜出
    cfg = HumanizerConfig(
        cowriting={"enable_swipes": True, "auto_swipe_enabled": True, "auto_swipe_max_retries": 1}
    )
    state = SessionState(
        title="拟人化回合",
        persona=Persona(name="林默"),
        humanizer=cfg,
    )
    scripted = _ScriptedFakeLLM(
        [
            '作为一个人工智能，我无法继续。<<<STATE>>>{}',
            '潮湿的咸风卷过废弃栈桥，远处的信号灯在薄雾里明灭不定，铁锚链条随着浪涌发出沉闷的碰撞声。<<<STATE>>>{}',
        ]
    )
    session = TRPGSession(state, scripted)
    list(session.play({"type": "say", "text": "我走上栈桥观察四周。"}))
    dm_msgs = [m for m in state.messages if m.kind == "dm"]
    assert dm_msgs, "应生成 DM 消息"
    last_dm = dm_msgs[-1]
    assert "铁锚链条" in last_dm.content
    assert state.last_humanizer_report.get("auto_swipe_attempts", 0) >= 1

    # OOC 回合不得触发自动重抽
    ooc_llm = _ScriptedFakeLLM(['作为一个人工智能，我无法继续。<<<STATE>>>{}'])
    ooc_session = TRPGSession(state, ooc_llm)
    list(ooc_session.play({"type": "say", "text": "（OOC）请问现在第几回合？"}))
    assert len(ooc_llm.calls) == 1

    # 2. regenerate_last 保留上一条 swipe，并可来回切换
    prev_content = dm_msgs[-1].content
    state_regen = SessionState(title="重抽测试", persona=Persona(name="林默"), humanizer=cfg)
    regen_llm = _ScriptedFakeLLM(
        [
            '第一版开场白：港口笼罩在浓重的铁锈气味和低沉的汽笛声之中，木板在脚下吱呀作响。<<<STATE>>>{}',
            '第二版开场白：雨滴密集地砸在生锈的铁皮棚顶上，一盏孤零零的钨丝灯在穿堂风里晃动。<<<STATE>>>{}',
        ]
    )
    rs = TRPGSession(state_regen, regen_llm)
    list(rs.play({"type": "say", "text": "我推开仓库木门。"}))
    target_dm = [m for m in state_regen.messages if m.kind == "dm"][-1]
    first_ver = target_dm.content
    rs.regenerate_last()
    updated_dm = [m for m in state_regen.messages if m.kind == "dm"][-1]
    assert "第二版开场白" in updated_dm.content
    swipes = (updated_dm.meta or {}).get("swipes") or []
    assert len(swipes) >= 2
    rs.switch_swipe(updated_dm.id, 0)
    assert updated_dm.content == first_ver

    # 3. branch_from_message 克隆出独立新会话，源会话不受影响
    orig_len = len(state_regen.messages)
    branched = rs.branch_from_message(updated_dm.id, swipe_index=1, title="支线 A")
    assert branched.title == "支线 A"
    assert branched.session_id != state_regen.session_id
    assert "第二版开场白" in branched.messages[-1].content
    assert len(state_regen.messages) == orig_len
    assert prev_content  # 保留非空断言避免未用变量

    # 4. undo_last_turn 应恢复 humanizer / humanizer_runtime / last_humanizer_report
    state_regen.humanizer_runtime = {"wiki_timed_effects": {"旧港": {"title": "旧港", "start_round": 1, "sticky_until": 3, "cooldown_until": 5}}}
    state_regen.last_humanizer_report = {"marker": "before"}
    rs._save_snapshot()
    state_regen.humanizer.preset = "gritty_noir"
    state_regen.humanizer_runtime = {"wiki_timed_effects": {"新港": {"title": "新港", "start_round": 2, "sticky_until": 4, "cooldown_until": 6}}}
    state_regen.last_humanizer_report = {"marker": "after"}
    assert rs.undo_last_turn() is True
    assert state_regen.humanizer.preset != "gritty_noir"
    assert "旧港" in state_regen.humanizer_runtime.get("wiki_timed_effects", {})
    assert state_regen.last_humanizer_report.get("marker") == "before"


def test_legacy_session_json_backward_compat() -> None:
    """验证缺少 humanizer 字段的旧版 session.json 可无损加载。"""
    with tempfile.TemporaryDirectory() as tmp:
        store = TRPGStore(Path(tmp) / "sessions")
        sid = "legacy_001"
        sdir = store.session_dir(sid)
        sdir.mkdir(parents=True, exist_ok=True)
        legacy_payload = {
            "session_id": sid,
            "title": "旧存档冒险",
            "ruleset": "coc7",
            "round": 3,
        }
        (sdir / "session.json").write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")
        (sdir / "messages.jsonl").write_text("", encoding="utf-8")

        loaded = store.load_session(sid)
        assert loaded is not None
        assert loaded.humanizer.enabled is True
        assert loaded.humanizer.preset == "balanced"
        assert loaded.humanizer_runtime == {}
        assert loaded.last_humanizer_report == {}


# -------------------- HTTP API 端到端与安全校验 --------------------


def test_http_api_humanizer_swipe_branch_and_security() -> None:
    """使用临时 DMKP_DATA_DIR + DMKP_FAKE_LLM=1 验证全部新增 REST 路由与脱敏边界。"""
    prev_data = os.environ.get("DMKP_DATA_DIR")
    prev_fake = os.environ.get("DMKP_FAKE_LLM")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DMKP_DATA_DIR"] = tmp
        os.environ["DMKP_FAKE_LLM"] = "1"
        update_llm_settings(model_id="", base_url="", api_key="sk-secret-do-not-leak-123456")
        reset_client_cache()
        try:
            client = TestClient(app)

            # 1. 路由顺序检查：/api/sessions/humanizer/presets 不能被 /{session_id} 捕获
            r_presets = client.get("/api/sessions/humanizer/presets")
            assert r_presets.status_code == 200, r_presets.text
            presets_body = r_presets.json()
            assert len(presets_body["presets"]) == 4
            assert len(presets_body["default_regex_rules"]) >= len(DEFAULT_ANTI_SLOP_RULES)
            assert "capabilities" in presets_body
            assert "sk-secret" not in r_presets.text

            # 2. 创建带 secrets 的会话
            r_create = client.post(
                "/api/sessions",
                json={
                    "title": "API 拟人化测试团",
                    "ruleset": "coc7",
                    "secrets": "TOP_SECRET_CULT_NAME",
                    "persona": {"name": "苏黎"},
                },
            )
            assert r_create.status_code == 200, r_create.text
            sid = r_create.json()["session_id"]

            # 3. GET /humanizer 与零泄密断言
            r_get = client.get(f"/api/sessions/{sid}/humanizer")
            assert r_get.status_code == 200, r_get.text
            g_body = r_get.json()
            assert g_body["humanizer"]["preset"] == "balanced"
            assert "TOP_SECRET_CULT_NAME" not in r_get.text
            assert "dm_outline" not in r_get.text
            assert "turn_snapshots" not in r_get.text
            assert "secret_agenda" not in r_get.text
            assert "sk-secret" not in r_get.text

            # 4. PATCH /humanizer：预设切换 + 局部深合并 + 非法正则 400
            r_patch_preset = client.patch(
                f"/api/sessions/{sid}/humanizer",
                json={"preset": "gritty_noir"},
            )
            assert r_patch_preset.status_code == 200, r_patch_preset.text
            assert r_patch_preset.json()["humanizer"]["preset"] == "gritty_noir"

            r_patch_merge = client.patch(
                f"/api/sessions/{sid}/humanizer",
                json={"framing": {"authors_note": "强调霓虹倒影与雨声", "authors_note_depth": 4}},
            )
            assert r_patch_merge.status_code == 200, r_patch_merge.text
            merged_hz = r_patch_merge.json()["humanizer"]
            assert merged_hz["framing"]["authors_note"] == "强调霓虹倒影与雨声"
            assert merged_hz["framing"]["authors_note_depth"] == 4
            assert merged_hz["preset"] == "gritty_noir"
            assert "secrets" not in r_patch_merge.json()["state"]
            assert "turn_snapshots" not in r_patch_merge.json()["state"]

            r_bad_regex = client.patch(
                f"/api/sessions/{sid}/humanizer",
                json={
                    "hygiene": {
                        "custom_regex_rules": [
                            {
                                "id": "bad1",
                                "name": "非法",
                                "pattern": "(unclosed[",
                                "replacement": "",
                                "scope": "prompt_only",
                            }
                        ]
                    }
                },
            )
            assert r_bad_regex.status_code == 400

            # 5. INSPECTOR 包含 humanizer 与 last_humanizer_report 且不泄露私密字段
            r_insp = client.get(f"/api/sessions/{sid}/inspector")
            assert r_insp.status_code == 200, r_insp.text
            insp_body = r_insp.json()
            assert insp_body["humanizer"]["preset"] == "gritty_noir"
            assert "last_humanizer_report" in insp_body
            assert "TOP_SECRET_CULT_NAME" not in r_insp.text
            assert "turn_snapshots" not in insp_body
            assert "secret_agenda" not in r_insp.text

            # 6. 写入含 swipes 的消息并测试 swipe 切换、400 越界、404 缺失、branch 分支
            from server.deps import get_trpg_store

            store = get_trpg_store()
            st = store.load_session(sid)
            assert st is not None
            dm_msg = ChatMessage(
                name="DM",
                kind="dm",
                content="候选一：门缝里漏出煤油灯光。",
                meta={
                    "swipes": [
                        "候选一：门缝里漏出煤油灯光。",
                        "候选二：屋里传来低沉的留声机音乐。",
                    ],
                    "swipe_index": 0,
                },
            )
            st.messages.append(dm_msg)
            store.save_session(st)

            r_swipe_404 = client.post(
                f"/api/sessions/{sid}/messages/not_exist/swipe",
                json={"index": 0},
            )
            assert r_swipe_404.status_code == 404

            r_swipe_400 = client.post(
                f"/api/sessions/{sid}/messages/{dm_msg.id}/swipe",
                json={"index": 9},
            )
            assert r_swipe_400.status_code == 400

            r_swipe_ok = client.post(
                f"/api/sessions/{sid}/messages/{dm_msg.id}/swipe",
                json={"index": 1},
            )
            assert r_swipe_ok.status_code == 200, r_swipe_ok.text
            assert "留声机" in r_swipe_ok.json()["message"]["content"]
            assert "secrets" not in r_swipe_ok.json()["state"]

            r_branch = client.post(
                f"/api/sessions/{sid}/branch",
                json={"message_id": dm_msg.id, "swipe_index": 0, "title": "煤油灯分支"},
            )
            assert r_branch.status_code == 200, r_branch.text
            b_body = r_branch.json()
            assert b_body["session_id"] != sid
            assert b_body["state"]["title"] == "煤油灯分支"
            assert "煤油灯光" in b_body["messages"][-1]["content"]
            assert "TOP_SECRET_CULT_NAME" not in r_branch.text
            assert "dm_outline" not in r_branch.text
            assert "turn_snapshots" not in r_branch.text
            assert "secret_agenda" not in r_branch.text

            # 确认分支会话已登记到会话列表，且源会话未被修改
            sessions_list = client.get("/api/sessions").json()
            assert any(s["id"] == b_body["session_id"] for s in sessions_list)
            src_after = client.get(f"/api/sessions/{sid}").json()
            assert "留声机" in src_after["messages"][-1]["content"]
        finally:
            update_llm_settings(model_id="", base_url="", api_key="")
            reset_client_cache()
            if prev_data is None:
                os.environ.pop("DMKP_DATA_DIR", None)
            else:
                os.environ["DMKP_DATA_DIR"] = prev_data
            if prev_fake is None:
                os.environ.pop("DMKP_FAKE_LLM", None)
            else:
                os.environ["DMKP_FAKE_LLM"] = prev_fake


def main() -> None:
    tests = [
        test_layer1_capabilities_and_presets,
        test_layer1_logit_bias_and_sampling_kwargs,
        test_layer1_stream_reasoning_extractor_char_by_char,
        test_layer1_humanized_client_fake_and_retry,
        test_layer2_prose_steering_and_macros,
        test_layer2_authors_note_and_role_normalization,
        test_layer2_dm_context_integration,
        test_layer3_wiki_timed_effects_and_undo_rollback,
        test_layer3_filter_protected_memories,
        test_layer4_regex_scrub_and_prompt_only_immutability,
        test_layer4_sanitizers_and_state_tail_protection,
        test_layer4_quality_evaluation,
        test_layer5_auto_swipe_regenerate_switch_branch_undo,
        test_legacy_session_json_backward_compat,
        test_http_api_humanizer_swipe_branch_and_security,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"全部 {len(tests)} 项 Humanizer 测试通过！")


if __name__ == "__main__":
    main()
