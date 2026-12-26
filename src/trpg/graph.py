"""基于 LangGraph 的跑团交互状态图：显式架构环节、软/硬自适应门禁与条件路由。

图拓扑概览（对应目标架构图）：
START -> entry_gate --(拦截)--> finalize -> END
                    --(dismiss_checks)-> dismiss_checks -------------------> finalize
                    --(reopen)---------> reopen_session -------------------> finalize
                    --(start)----------> campaign_prep -> opening_companions -> context_assemble
                    --(say/correct)----> record_user_action -----------------> context_assemble
                    --(continue)-------> snapshot_continue ------------------> context_assemble
                    --(roll)-----------> resolve_pending_checks --(未清完)---> finalize
                                                                --(已清完)---> context_assemble_followup
                    --(speak)----------> manual_speak -----------------------> finalize
                    --(regenerate)-----> regenerate_last --------------------> finalize

context_assemble -> dm_narrate -> validate_patch --(需自动重裁)--> readjudicate_check -> check_dispatch_gate
                                               --(正常)---------------------------------> check_dispatch_gate
check_dispatch_gate --(玩家检定挂起)--> finalize
                    --(立即结算检定)--> context_assemble_followup -> dm_followup -> validate_followup_patch -> pc_vital_gate
                    --(无检定)---------------------------------------------------------------------------> pc_vital_gate

pc_vital_gate --(PC 终局失能/阵亡)--> end_round(非start) / finalize(start)
              --(start 开场完毕)----> finalize
              --(常规推进)----------> companion_schedule_gate --(有同伴)--> companions_act -> end_round -> finalize
                                                              --(无同伴 / 自然静默)---------> end_round -> finalize
"""

from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .models import CharacterCard, CheckRequest, SessionPatch
from .pipeline.interfaces import ParsedPlayerInput
from .prompts import _substitute

if TYPE_CHECKING:
    from .session import TRPGSession


VALID_TURN_ACTIONS = (
    "start",
    "say",
    "continue",
    "roll",
    "speak",
    "regenerate",
    "reopen",
    "correct",
    "dismiss_checks",
)

# 触发玩家主角终局门禁的状态关键词
PC_TERMINAL_CONDITIONS = ("死亡", "永久疯狂", "赛博精神病")


class TurnGraphState(TypedDict, total=False):
    """单次交互回合在 LangGraph 中流转的状态上下文。"""

    action: Dict[str, Any]
    act_type: str
    parsed_input: Optional[ParsedPlayerInput]
    gate_passed: bool
    gate_code: str
    gate_reason: str
    dm_messages: List[Dict[str, str]]
    patch: Optional[SessionPatch]
    rejected_checks: List[CheckRequest]
    needs_readjudication: bool
    readjudicated: bool
    immediate_checks: List[CheckRequest]
    deferred_checks: List[CheckRequest]
    roll_targets: List[CheckRequest]
    scheduled_companions: List[CharacterCard]
    pc_fallen: bool
    pc_fallen_reason: str
    skip_state_event: bool
    trace: List[str]


def _emit(event: Dict[str, Any]) -> None:
    """向 LangGraph custom stream 写入单条实时 SSE 事件。"""
    writer = get_stream_writer()
    writer(event)


def _detect_pc_terminal_reason(session: "TRPGSession") -> str:
    """检查玩家主角是否处于死亡/永久失能状态，返回原因描述（未触发返回空串）。"""
    state = session.state
    if state.mode != "扮演":
        return ""
    pc_name = state.persona.name.strip()
    status_map = state.variables.get("status", {})
    if isinstance(status_map, dict) and pc_name:
        raw_status = str(status_map.get(pc_name, ""))
        for term in PC_TERMINAL_CONDITIONS:
            if term in raw_status:
                return f"主角「{pc_name}」状态变为「{raw_status}」"
    if state.persona.sheet is not None:
        for cond in state.persona.sheet.conditions:
            for term in PC_TERMINAL_CONDITIONS:
                if term in cond:
                    return f"主角「{pc_name or state.persona.sheet.name}」陷入「{cond}」"
    return ""


def sync_session_phase(session: "TRPGSession") -> None:
    """根据会话数据对齐 phase 门禁状态（兼容旧存档加载与外部变更）。"""
    state = session.state
    if state.phase == "ended":
        return
    if state.pending_checks:
        state.phase = "awaiting_roll"
    else:
        state.phase = "idle"


def build_trpg_turn_graph(session: "TRPGSession"):
    """为指定 TRPGSession 构建并编译带软/硬门禁与完整架构环节的 LangGraph 状态图。"""

    def _emit_notice(
        code: str,
        message: str,
        record_system: bool = True,
        ooc: bool = False,
    ) -> None:
        _emit(
            {
                "type": "gate_notice",
                "code": code,
                "phase": session.state.phase,
                "gate_mode": session.state.gate_mode,
                "message": message,
            }
        )
        if record_system:
            note_meta = {"ooc": True} if ooc else None
            note = session.add_system_note(message, meta=note_meta)
            _emit({"type": "message", "message": note.model_dump()})

    # -------------------- 门禁 1：入口合法性、意图分类与软/硬自适应门禁 --------------------
    def entry_gate(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["entry_gate"]
        action = gstate.get("action") or {}
        act_type = str(action.get("type", "")).strip().lower()
        state = session.state
        sync_session_phase(session)

        def _reject(code: str, reason: str, emit_state: bool = True) -> Dict[str, Any]:
            _emit(
                {
                    "type": "gate_blocked",
                    "code": code,
                    "action": act_type,
                    "phase": state.phase,
                    "gate_mode": state.gate_mode,
                    "message": reason,
                }
            )
            _emit({"type": "error", "message": reason})
            return {
                "act_type": act_type,
                "gate_passed": False,
                "gate_code": code,
                "gate_reason": reason,
                "skip_state_event": not emit_state,
                "trace": trace,
            }

        if act_type not in VALID_TURN_ACTIONS:
            return _reject("unknown_action", f"未知动作类型：{act_type!r}", emit_state=False)

        # 显式解除终局或取消待检定：始终放行
        if act_type in ("reopen", "dismiss_checks"):
            return {
                "act_type": act_type,
                "gate_passed": True,
                "gate_code": "ok",
                "gate_reason": "",
                "trace": trace,
            }

        # 输入分类：提前识别 OOC 与规则/判定修正指令
        parsed_input: Optional[ParsedPlayerInput] = None
        if act_type in ("say", "correct"):
            raw_text = str(action.get("text", "")).strip()
            if not raw_text:
                return _reject("empty_input", "输入内容不能为空", emit_state=False)
            explicit = "correction" if act_type == "correct" else None
            parsed_input = session.pipeline.input_classifier.classify(
                raw_text, state, explicit_intent=explicit
            )

        is_readonly_query = parsed_input is not None and (
            parsed_input.intent == "ooc_query" or bool(parsed_input.preserve_world_state)
        )
        # 只读 OOC 咨询拥有最高通行权：无论软/硬门禁均放行，且绝不清理 pending_checks 或解除终局
        if is_readonly_query:
            return {
                "act_type": "say",
                "parsed_input": parsed_input,
                "gate_passed": True,
                "gate_code": "ooc_query_bypass",
                "gate_reason": "",
                "trace": trace,
            }

        is_correction = (
            act_type == "correct"
            or (parsed_input is not None and parsed_input.intent in ("correction", "ooc"))
        )

        # OOC / 修正指令拥有最高通行权：无论软/硬门禁，绝不拦截玩家的纠偏指令
        if is_correction:
            if state.phase == "ended" and (parsed_input is None or parsed_input.reopen_if_ended):
                state.ended_reason = ""
                state.phase = "awaiting_roll" if state.pending_checks else "idle"
                _emit_notice(
                    "session_reopened_by_ooc",
                    "已按修正指令解除终局锁定，交由主持人纠偏。",
                    ooc=True,
                )
            if state.pending_checks and (parsed_input is None or parsed_input.cancel_pending_checks):
                names = "、".join(f"{c.actor}({c.target or c.kind})" for c in state.pending_checks)
                state.pending_checks = []
                state.phase = "idle"
                _emit_notice(
                    "pending_checks_cancelled_by_ooc",
                    f"已按修正指令取消待结算检定【{names}】，交由主持人重新裁定。",
                    ooc=True,
                )
            return {
                "act_type": "say",
                "parsed_input": parsed_input,
                "gate_passed": True,
                "gate_code": "ooc_bypass",
                "gate_reason": "",
                "trace": trace,
            }

        # regenerate 始终允许（若当前有挂起检定则顺带清理重生成）
        if act_type == "regenerate":
            if state.pending_checks:
                state.pending_checks = []
                state.phase = "idle"
                _emit_notice("pending_checks_cleared_on_regen", "已清理待结算检定并重新生成上一条回复。")
            return {
                "act_type": act_type,
                "gate_passed": True,
                "gate_code": "ok",
                "gate_reason": "",
                "trace": trace,
            }

        is_soft = state.gate_mode != "strict"

        # 终局门禁（软模式下自动解锁并提醒；严格模式下拦截）
        if state.phase == "ended":
            reason = state.ended_reason or "战役已进入终局"
            if is_soft:
                state.ended_reason = ""
                state.phase = "awaiting_roll" if state.pending_checks else "idle"
                _emit_notice(
                    "session_soft_reopened",
                    f"软门禁提醒：此前触发「{reason}」，已自动解除锁定以响应你的新行动。",
                )
            else:
                return _reject(
                    "session_ended",
                    f"门禁拦截：{reason}。请使用「撤销」、发送 /ooc 修正指令或 reopen 解除终局锁定。",
                )

        # 待检定挂起门禁（软模式下跳过旧检定并继续；严格模式下强制先 roll）
        if state.pending_checks and act_type != "roll":
            names = "、".join(f"{c.actor}({c.target or c.kind})" for c in state.pending_checks)
            if is_soft:
                state.pending_checks = []
                state.phase = "idle"
                _emit_notice(
                    "pending_checks_bypassed",
                    f"软门禁提醒：已跳过待结算检定【{names}】，按你的新输入继续推进。",
                )
            else:
                return _reject(
                    "pending_checks_locked",
                    f"门禁拦截：当前存在待结算检定【{names}】，请先完成掷骰（roll）、取消检定或发送修正指令。",
                )

        # 空检定门禁：无待检定时拒绝 roll
        if act_type == "roll":
            check_ids = action.get("check_ids")
            if check_ids:
                wanted = set(check_ids)
                targets = [c for c in state.pending_checks if c.id in wanted]
            else:
                targets = list(state.pending_checks)
            if not targets:
                return _reject("no_pending_checks", "当前没有待结算的检定")
            return {
                "act_type": act_type,
                "gate_passed": True,
                "gate_code": "ok",
                "gate_reason": "",
                "roll_targets": targets,
                "trace": trace,
            }

        # 重复开团门禁：防止已开始的存档被重复执行 start
        if act_type == "start":
            if (state.round > 0 or len(state.messages) > 0) and not bool(action.get("force", False)):
                return _reject(
                    "already_started",
                    "门禁拦截：当前战役已经开团，不能重复执行开场（如需强制重开请传 force=true）。",
                )

        # 主角生死检查（严格模式下拦截；软模式下允许继续叙事或提示）
        if act_type == "say":
            terminal = _detect_pc_terminal_reason(session)
            if terminal:
                if is_soft:
                    _emit_notice(
                        "pc_terminal_soft_pass",
                        f"软门禁提醒：{terminal}，仍按你的输入继续由主持人处理。",
                        record_system=False,
                    )
                else:
                    state.phase = "ended"
                    state.ended_reason = terminal
                    return _reject("pc_dead", f"门禁拦截：{terminal}，无法继续扮演行动。")

        # 指定角色发言门禁：角色存在性与生死检查
        if act_type == "speak":
            char_name = str(action.get("character", "")).strip()
            card = session._find_card(char_name)
            if card is None:
                return _reject("character_not_found", f"未找到角色：{char_name}")
            if session._is_dead(card):
                return _reject("character_dead", f"角色「{char_name}」已死亡，无法发言")

        return {
            "act_type": act_type,
            "parsed_input": parsed_input,
            "gate_passed": True,
            "gate_code": "ok",
            "gate_reason": "",
            "trace": trace,
        }

    # -------------------- 入口路由器 --------------------
    def route_after_entry_gate(gstate: TurnGraphState) -> str:
        if not gstate.get("gate_passed", False):
            return "finalize"
        act_type = gstate.get("act_type", "")
        mapping = {
            "start": "campaign_prep",
            "say": "record_user_action",
            "continue": "snapshot_continue",
            "roll": "resolve_pending_checks",
            "speak": "manual_speak",
            "regenerate": "regenerate_last",
            "reopen": "reopen_session",
            "dismiss_checks": "dismiss_checks",
        }
        return mapping.get(act_type, "finalize")

    # -------------------- 动作前置节点 --------------------
    def reopen_session(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["reopen_session"]
        session.state.ended_reason = ""
        session.state.phase = "awaiting_roll" if session.state.pending_checks else "idle"
        msg = session.add_system_note("已解除终局门禁锁定，战役继续。")
        _emit({"type": "message", "message": msg.model_dump()})
        return {"trace": trace}

    def dismiss_checks(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["dismiss_checks"]
        if session.state.pending_checks:
            names = "、".join(f"{c.actor}({c.target or c.kind})" for c in session.state.pending_checks)
            session.state.pending_checks = []
            session.state.phase = "idle"
            msg = session.add_system_note(f"已取消待结算检定【{names}】。")
            _emit({"type": "message", "message": msg.model_dump()})
            _emit_notice("pending_checks_dismissed", f"已取消待结算检定【{names}】。", record_system=False)
        else:
            session.state.phase = "idle"
        return {"trace": trace}

    def campaign_prep(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["campaign_prep"]
        session._save_snapshot()
        action = gstate.get("action") or {}
        seed_wiki = bool(action.get("seed_wiki", False))
        for ev in session._prepare_campaign(seed_wiki=seed_wiki):
            _emit(ev)
        return {"trace": trace}

    def opening_companions(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["opening_companions"]
        user_name = session.state.persona.name
        for card in session.state.characters:
            if card.first_mes.strip():
                content = _substitute(card.first_mes.strip(), card.name, user_name)
                msg = session._append(card.name, "character", content)
                _emit({"type": "message", "message": msg.model_dump()})
        return {"trace": trace}

    def record_user_action(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["record_user_action"]
        parsed = gstate.get("parsed_input")
        is_readonly = parsed is not None and (
            parsed.intent == "ooc_query" or bool(parsed.preserve_world_state)
        )
        if not is_readonly:
            session._save_snapshot()
        raw_text = parsed.raw_text if parsed is not None else str((gstate.get("action") or {}).get("text", "")).strip()
        speaker = session.state.persona.name if session.state.mode == "扮演" else "导演"
        meta: Dict[str, Any] = {}
        if parsed is not None and (
            parsed.intent in ("correction", "ooc", "ooc_query") or parsed.preserve_world_state
        ):
            meta = {"ooc": True, "intent": parsed.intent}
        user_msg = session._append(speaker, "user", raw_text, meta=meta)
        _emit({"type": "message", "message": user_msg.model_dump()})
        return {"trace": trace}

    def snapshot_continue(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["snapshot_continue"]
        session._save_snapshot()
        return {"trace": trace}

    # -------------------- 上下文装配 -> DM 叙事 -> 状态变更校验 --------------------
    def context_assemble(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["context_assemble"]
        parsed = gstate.get("parsed_input")
        messages, report = session._assemble_dm_context(parsed_input=parsed)
        _emit({"type": "context_inspected", "report": report.to_public_dict()})
        return {"dm_messages": messages, "trace": trace}

    def dm_narrate(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["dm_narrate"]
        patch: Optional[SessionPatch] = None
        gen = session._stream_dm_raw(
            messages=gstate.get("dm_messages"),
            parsed_input=gstate.get("parsed_input"),
        )
        while True:
            try:
                _emit(next(gen))
            except StopIteration as stop:
                patch = stop.value
                break
        return {"patch": patch, "trace": trace}

    def validate_patch(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["validate_patch"]
        raw_patch = gstate.get("patch") or SessionPatch()
        parsed = gstate.get("parsed_input")
        validated_patch, vrep, sys_msgs = session._validate_and_apply_patch(
            raw_patch, parsed_input=parsed
        )
        if vrep.issues:
            _emit({"type": "validation_report", "report": vrep.to_public_dict()})
        for sys_msg in sys_msgs:
            _emit({"type": "message", "message": sys_msg.model_dump()})
        return {
            "patch": validated_patch,
            "rejected_checks": list(vrep.rejected_checks),
            "needs_readjudication": bool(vrep.needs_check_readjudication),
            "trace": trace,
        }

    def route_after_validate(gstate: TurnGraphState) -> str:
        parsed = gstate.get("parsed_input")
        is_readonly = parsed is not None and (
            parsed.intent == "ooc_query" or bool(parsed.preserve_world_state)
        )
        if (
            not is_readonly
            and gstate.get("needs_readjudication", False)
            and not gstate.get("readjudicated", False)
            and gstate.get("rejected_checks")
        ):
            return "readjudicate_check"
        return "check_dispatch_gate"

    def readjudicate_check(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["readjudicate_check"]
        rejected = list(gstate.get("rejected_checks") or [])
        updated_patch, sys_msgs = session._readjudicate_rejected_checks(
            rejected, gstate.get("patch"), parsed_input=gstate.get("parsed_input")
        )
        for sys_msg in sys_msgs:
            _emit({"type": "message", "message": sys_msg.model_dump()})
        return {
            "patch": updated_patch,
            "rejected_checks": [],
            "needs_readjudication": False,
            "readjudicated": True,
            "trace": trace,
        }

    # -------------------- 门禁 2：规则与骰子引擎分流（检定挂起 vs 立即结算） --------------------
    def check_dispatch_gate(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["check_dispatch_gate"]
        parsed = gstate.get("parsed_input")
        if parsed is not None and (
            parsed.intent == "ooc_query" or bool(parsed.preserve_world_state)
        ):
            # 只读咨询不改动 phase、不派发检定
            return {"immediate_checks": [], "deferred_checks": [], "trace": trace}
        patch = gstate.get("patch")
        reqs = list(patch.check_requests) if (patch is not None and patch.check_requests) else []
        if not reqs:
            session.state.phase = "idle"
            return {"immediate_checks": [], "deferred_checks": [], "trace": trace}

        immediate: List[CheckRequest] = []
        deferred: List[CheckRequest] = []
        for req in reqs:
            if not (req.actor or "").strip():
                continue
            if session._is_pc_actor(req.actor) and not session.state.auto_roll:
                deferred.append(req)
            else:
                immediate.append(req)

        for req in immediate:
            result, sys_msg = session._resolve_check(req)
            _emit({"type": "check_result", "result": result.model_dump()})
            _emit({"type": "message", "message": sys_msg.model_dump()})

        if deferred:
            session.state.pending_checks.extend(deferred)
            session.state.phase = "awaiting_roll"
            _emit({"type": "check_required", "checks": [c.model_dump() for c in deferred]})
            # 挂起时也记录本轮已产生的笔记/修正记忆
            session.pipeline.memory_maintainer.record_turn(
                session.state, patch=patch, parsed_input=gstate.get("parsed_input")
            )
        else:
            session.state.phase = "idle"

        return {
            "immediate_checks": immediate,
            "deferred_checks": deferred,
            "trace": trace,
        }

    def route_after_check_dispatch(gstate: TurnGraphState) -> str:
        if gstate.get("deferred_checks"):
            return "finalize"
        if gstate.get("immediate_checks"):
            return "context_assemble_followup"
        return "pc_vital_gate"

    # -------------------- 玩家手动掷骰结算与后续演绎 --------------------
    def resolve_pending_checks(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["resolve_pending_checks"]
        targets = list(gstate.get("roll_targets") or [])
        session._save_snapshot()
        resolved_ids = {c.id for c in targets}
        session.state.pending_checks = [
            c for c in session.state.pending_checks if c.id not in resolved_ids
        ]
        for req in targets:
            result, sys_msg = session._resolve_check(req)
            _emit({"type": "check_result", "result": result.model_dump()})
            _emit({"type": "message", "message": sys_msg.model_dump()})

        session.state.phase = "awaiting_roll" if session.state.pending_checks else "idle"
        return {"trace": trace}

    def route_after_roll(gstate: TurnGraphState) -> str:
        if session.state.pending_checks:
            return "finalize"
        return "context_assemble_followup"

    def context_assemble_followup(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["context_assemble_followup"]
        messages, report = session._assemble_dm_context(parsed_input=None)
        _emit({"type": "context_inspected", "report": report.to_public_dict()})
        return {"dm_messages": messages, "trace": trace}

    def dm_followup(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["dm_followup"]
        patch: Optional[SessionPatch] = None
        gen = session._stream_dm_raw(messages=gstate.get("dm_messages"))
        while True:
            try:
                _emit(next(gen))
            except StopIteration as stop:
                patch = stop.value
                break
        return {"patch": patch, "trace": trace}

    def validate_followup_patch(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["validate_followup_patch"]
        raw_patch = gstate.get("patch") or SessionPatch()
        validated_patch, vrep, sys_msgs = session._validate_and_apply_patch(
            raw_patch, parsed_input=None
        )
        if vrep.issues:
            _emit({"type": "validation_report", "report": vrep.to_public_dict()})
        for sys_msg in sys_msgs:
            _emit({"type": "message", "message": sys_msg.model_dump()})
        return {"patch": validated_patch, "trace": trace}

    # -------------------- 门禁 3：主角生死/心智终局门禁 --------------------
    def pc_vital_gate(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["pc_vital_gate"]
        parsed = gstate.get("parsed_input")
        # 玩家刚发完 OOC 修正/只读咨询指令时，不自动重新锁回终局
        if parsed is not None and (
            parsed.intent in ("correction", "ooc", "ooc_query") or parsed.preserve_world_state
        ):
            return {"pc_fallen": False, "pc_fallen_reason": "", "trace": trace}
        reason = _detect_pc_terminal_reason(session)
        if reason:
            session.state.phase = "ended"
            session.state.ended_reason = reason
            note = session.add_system_note(f"终局通告｜{reason}，本场冒险进入终局阶段。")
            _emit({"type": "message", "message": note.model_dump()})
            return {"pc_fallen": True, "pc_fallen_reason": reason, "trace": trace}
        return {"pc_fallen": False, "pc_fallen_reason": "", "trace": trace}

    def route_after_vital_gate(gstate: TurnGraphState) -> str:
        parsed = gstate.get("parsed_input")
        if parsed is not None and (
            parsed.intent == "ooc_query" or bool(parsed.preserve_world_state)
        ):
            # 只读咨询跳过同伴调度与 end_round，不消耗回合也不推进任何时钟
            return "finalize"
        act_type = gstate.get("act_type", "")
        if gstate.get("pc_fallen"):
            return "finalize" if act_type == "start" else "end_round"
        if act_type == "start":
            return "finalize"
        return "companion_schedule_gate"

    # -------------------- 门禁 4：同伴调度门禁与独立角色 Agent --------------------
    def companion_schedule_gate(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["companion_schedule_gate"]
        speakers = session._schedule(parsed_input=gstate.get("parsed_input"))
        return {"scheduled_companions": speakers, "trace": trace}

    def route_after_companion_gate(gstate: TurnGraphState) -> str:
        if gstate.get("scheduled_companions"):
            return "companions_act"
        return "end_round"

    def companions_act(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["companions_act"]
        for card in gstate.get("scheduled_companions") or []:
            for ev in session._stream_single_character(card):
                _emit(ev)
        return {"trace": trace}

    # -------------------- 单角色点名 / 重生成 / 回合收尾 --------------------
    def manual_speak(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["manual_speak"]
        char_name = str((gstate.get("action") or {}).get("character", "")).strip()
        card = session._find_card(char_name)
        if card is not None:
            for ev in session._stream_single_character(card):
                _emit(ev)
        return {"trace": trace}

    def regenerate_last(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["regenerate_last"]
        if not session.state.messages:
            return {"trace": trace}
        last = session.state.messages[-1]
        raw_swipes = last.meta.get("swipes")
        if isinstance(raw_swipes, list) and raw_swipes:
            prev_swipes = [str(s) for s in raw_swipes]
        else:
            prev_swipes = [last.content]
        raw_swipe_meta = last.meta.get("swipe_meta")
        if isinstance(raw_swipe_meta, list):
            prev_swipe_meta = [dict(m) for m in raw_swipe_meta if isinstance(m, dict)]
        else:
            prev_swipe_meta = [{"reasoning": str(last.meta.get("reasoning", "") or "")}]
        while len(prev_swipe_meta) < len(prev_swipes):
            prev_swipe_meta.append({})

        if last.kind == "dm":
            session._save_snapshot()
            if session.state.turn_snapshots:
                session.state.turn_snapshots[-1]["message_count"] = max(0, len(session.state.messages) - 1)
                session.state.turn_snapshots[-1]["replaced_message"] = last.model_dump()
            session.state.messages.pop()
            if (
                session.state.observable_trace
                and session.state.observable_trace[-1].step > session.state.round
            ):
                session.state.observable_trace.pop()
            regen_parsed: Optional[ParsedPlayerInput] = None
            if last.meta.get("ooc") and last.meta.get("intent") == "ooc_query":
                regen_parsed = ParsedPlayerInput(
                    raw_text="",
                    clean_text="",
                    intent="ooc_query",
                    preserve_world_state=True,
                )
            gen = session._stream_dm_turn(
                parsed_input=regen_parsed,
                prev_swipes=prev_swipes,
                prev_swipe_meta=prev_swipe_meta,
                reuse_message_id=last.id,
            )
            while True:
                try:
                    _emit(next(gen))
                except StopIteration:
                    break
        elif last.kind == "character":
            card = session._find_card(last.name)
            if card is not None:
                session._save_snapshot()
                if session.state.turn_snapshots:
                    session.state.turn_snapshots[-1]["message_count"] = max(0, len(session.state.messages) - 1)
                    session.state.turn_snapshots[-1]["replaced_message"] = last.model_dump()
                session.state.messages.pop()
                for ev in session._stream_single_character(
                    card,
                    prev_swipes=prev_swipes,
                    prev_swipe_meta=prev_swipe_meta,
                    reuse_message_id=last.id,
                ):
                    _emit(ev)
        return {"trace": trace}

    def end_round(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["end_round"]
        for ev in session._end_round_events(
            patch=gstate.get("patch"),
            parsed_input=gstate.get("parsed_input"),
        ):
            _emit(ev)
        return {"trace": trace}

    def finalize(gstate: TurnGraphState) -> Dict[str, Any]:
        trace = list(gstate.get("trace", [])) + ["finalize"]
        session.state.last_graph_trace = trace
        sync_session_phase(session)
        if not gstate.get("skip_state_event", False):
            _emit(session._event_state())
        _emit({"type": "done"})
        return {"trace": trace}

    # -------------------- 组装 LangGraph StateGraph --------------------
    workflow = StateGraph(TurnGraphState)

    workflow.add_node("entry_gate", entry_gate)
    workflow.add_node("reopen_session", reopen_session)
    workflow.add_node("dismiss_checks", dismiss_checks)
    workflow.add_node("campaign_prep", campaign_prep)
    workflow.add_node("opening_companions", opening_companions)
    workflow.add_node("record_user_action", record_user_action)
    workflow.add_node("snapshot_continue", snapshot_continue)
    workflow.add_node("context_assemble", context_assemble)
    workflow.add_node("dm_narrate", dm_narrate)
    workflow.add_node("validate_patch", validate_patch)
    workflow.add_node("readjudicate_check", readjudicate_check)
    workflow.add_node("check_dispatch_gate", check_dispatch_gate)
    workflow.add_node("resolve_pending_checks", resolve_pending_checks)
    workflow.add_node("context_assemble_followup", context_assemble_followup)
    workflow.add_node("dm_followup", dm_followup)
    workflow.add_node("validate_followup_patch", validate_followup_patch)
    workflow.add_node("pc_vital_gate", pc_vital_gate)
    workflow.add_node("companion_schedule_gate", companion_schedule_gate)
    workflow.add_node("companions_act", companions_act)
    workflow.add_node("manual_speak", manual_speak)
    workflow.add_node("regenerate_last", regenerate_last)
    workflow.add_node("end_round", end_round)
    workflow.add_node("finalize", finalize)

    workflow.add_edge(START, "entry_gate")
    workflow.add_conditional_edges(
        "entry_gate",
        route_after_entry_gate,
        {
            "campaign_prep": "campaign_prep",
            "record_user_action": "record_user_action",
            "snapshot_continue": "snapshot_continue",
            "resolve_pending_checks": "resolve_pending_checks",
            "manual_speak": "manual_speak",
            "regenerate_last": "regenerate_last",
            "reopen_session": "reopen_session",
            "dismiss_checks": "dismiss_checks",
            "finalize": "finalize",
        },
    )

    workflow.add_edge("campaign_prep", "opening_companions")
    workflow.add_edge("opening_companions", "context_assemble")
    workflow.add_edge("record_user_action", "context_assemble")
    workflow.add_edge("snapshot_continue", "context_assemble")
    workflow.add_edge("context_assemble", "dm_narrate")
    workflow.add_edge("dm_narrate", "validate_patch")
    workflow.add_conditional_edges(
        "validate_patch",
        route_after_validate,
        {
            "readjudicate_check": "readjudicate_check",
            "check_dispatch_gate": "check_dispatch_gate",
        },
    )
    workflow.add_edge("readjudicate_check", "check_dispatch_gate")

    workflow.add_conditional_edges(
        "check_dispatch_gate",
        route_after_check_dispatch,
        {
            "finalize": "finalize",
            "context_assemble_followup": "context_assemble_followup",
            "pc_vital_gate": "pc_vital_gate",
        },
    )

    workflow.add_conditional_edges(
        "resolve_pending_checks",
        route_after_roll,
        {
            "finalize": "finalize",
            "context_assemble_followup": "context_assemble_followup",
        },
    )

    workflow.add_edge("context_assemble_followup", "dm_followup")
    workflow.add_edge("dm_followup", "validate_followup_patch")
    workflow.add_edge("validate_followup_patch", "pc_vital_gate")

    workflow.add_conditional_edges(
        "pc_vital_gate",
        route_after_vital_gate,
        {
            "finalize": "finalize",
            "end_round": "end_round",
            "companion_schedule_gate": "companion_schedule_gate",
        },
    )

    workflow.add_conditional_edges(
        "companion_schedule_gate",
        route_after_companion_gate,
        {
            "companions_act": "companions_act",
            "end_round": "end_round",
        },
    )

    workflow.add_edge("companions_act", "end_round")
    workflow.add_edge("end_round", "finalize")
    workflow.add_edge("manual_speak", "finalize")
    workflow.add_edge("regenerate_last", "finalize")
    workflow.add_edge("reopen_session", "finalize")
    workflow.add_edge("dismiss_checks", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()


def run_trpg_turn(session: "TRPGSession", action: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """通过编译后的 LangGraph 状态图执行单次跑团交互，实时流式产出 SSE 事件。"""
    compiled = session._turn_graph
    for event in compiled.stream({"action": action or {}, "trace": []}, stream_mode="custom"):
        yield event


def get_trpg_graph_spec(session: Optional["TRPGSession"] = None) -> Dict[str, Any]:
    """导出 LangGraph 跑团状态图结构元数据、可升级组件清单与 Mermaid 图。"""
    if session is None:
        from .fake_llm import FakeLLMClient
        from .models import SessionState
        from .session import TRPGSession

        session = TRPGSession(SessionState(), FakeLLMClient())

    compiled = session._turn_graph
    drawable = compiled.get_graph()
    mermaid = drawable.draw_mermaid()
    nodes = [n for n in drawable.nodes.keys() if n not in ("__start__", "__end__")]
    edges = [
        {"source": e.source, "target": e.target, "conditional": bool(e.conditional)}
        for e in drawable.edges
    ]
    gates = [
        {
            "node": "entry_gate",
            "name": "入口合法性、意图分类与软/硬自适应门禁",
            "rules": [
                "OOC / 修正指令（/ooc、correct 或自然语言纠错）享有最高通行权，绕过全部锁并自动清理争议检定/终局",
                "软门禁模式（soft，默认）：待检定或终局下发新行动时仅发出 gate_notice 提醒并自动解封推进",
                "严格门禁模式（strict）：待检定或终局下阻止常规推进，返回 gate_blocked（仍允许 undo / reopen / OOC 修正）",
                "校验动作类型、非空输入、空检定 roll、重复 start 与点名角色生死状态",
            ],
        },
        {
            "node": "check_dispatch_gate",
            "name": "规则与骰子引擎分流门禁",
            "rules": [
                "仅接收经 validate_patch 净化后的合法检定请求（杜绝虚空技能进入骰子引擎）",
                "NPC 检定或 auto_roll 立即结算并路由至 context_assemble_followup -> dm_followup",
                "玩家手动检定写入 pending_checks，锁定 phase='awaiting_roll' 并中断回合",
            ],
        },
        {
            "node": "pc_vital_gate",
            "name": "主角生死与心智终局门禁",
            "rules": [
                "检测主角是否进入死亡 / 永久疯狂 / 赛博精神病（本轮为修正指令时不自动重锁）",
                "触发时切换 phase='ended'、发出系统终局通告并跳过同伴常规闲聊",
            ],
        },
        {
            "node": "companion_schedule_gate",
            "name": "同伴调度门禁（无强制兜底）",
            "rules": [
                "自动剔除已静音（muted）与已阵亡（死亡）同伴，OOC 修正期间保持全员静默",
                "natural 策略与单同伴 pooled 策略移除强制发言兜底，无人点名且未掷中时自然静默跳过 companions_act",
            ],
        },
    ]
    return {
        "engine": "langgraph",
        "phases": ["idle", "awaiting_roll", "ended"],
        "gate_modes": ["soft", "strict"],
        "nodes": nodes,
        "edges": edges,
        "gates": gates,
        "components": session.pipeline.describe(),
        "mermaid": mermaid,
    }
