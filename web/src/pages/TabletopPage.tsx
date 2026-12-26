import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useParams, useSearchParams } from 'react-router-dom'
import {
  askTerminalAssistant,
  createTerminalTodo,
  deleteTerminalTodo,
  getSessionTerminal,
  patchSessionClock,
  updateTerminalTodo,
} from '../api/client'
import type {
  ChatMessage,
  CheckResult,
  GateMode,
  SpeakerStrategy,
  TerminalDashboard,
} from '../api/types'
import { AssetManager, locationText } from '../components/AssetManager'
import { CheckCard } from '../components/CheckCard'
import { HumanizerPanel } from '../components/HumanizerPanel'
import { Markdown } from '../components/Markdown'
import { SheetView } from '../components/SheetEditor'
import { WikiDrawer } from '../components/WikiDrawer'
import {
  STRATEGY_LABELS,
  formatCheckSummary,
  formatGmTitle,
  formatRuleset,
  formatShortTime,
} from '../lib/labels'
import { useTabletopStore } from '../store/tabletop'

const QUICK_DICE = ['1d4', '1d6', '1d8', '1d10', '1d12', '1d20', '1d100', '2d6']

function extractCheckResult(msg: ChatMessage): CheckResult | null {
  const raw = msg.meta?.check
  if (!raw || typeof raw !== 'object') return null
  const c = raw as Partial<CheckResult>
  if (!c.request || !Array.isArray(c.rolls) || typeof c.total !== 'number') return null
  return c as CheckResult
}

function extractReasoning(msg: ChatMessage): string {
  const raw = msg.meta?.reasoning
  return typeof raw === 'string' ? raw.trim() : ''
}

function extractSwipes(msg: ChatMessage): { swipes: string[]; index: number } {
  const raw = msg.meta?.swipes
  const swipes = Array.isArray(raw) ? raw.map((item) => String(item)) : []
  const idxRaw = msg.meta?.swipe_index
  const index =
    typeof idxRaw === 'number' && idxRaw >= 0 && idxRaw < swipes.length ? idxRaw : 0
  return { swipes, index }
}

interface MessageQualityMeta {
  score?: number
  passed?: boolean
  retries?: number
  slopHits?: string[]
  reason?: string
}

function extractMessageQuality(msg: ChatMessage): MessageQualityMeta | null {
  const hz = msg.meta?.humanizer
  if (!hz || typeof hz !== 'object') return null
  const hzObj = hz as Record<string, unknown>
  const q = hzObj.quality
  if (!q || typeof q !== 'object') return null
  const qObj = q as Record<string, unknown>
  const retries =
    typeof hzObj.auto_swipe_attempts === 'number' ? hzObj.auto_swipe_attempts : undefined
  const score = typeof qObj.score === 'number' ? qObj.score : undefined
  const passed = typeof qObj.passed === 'boolean' ? qObj.passed : undefined
  const slopHits = Array.isArray(qObj.slop_hits)
    ? qObj.slop_hits.map((s) => String(s))
    : undefined
  const reason = typeof qObj.reason === 'string' ? qObj.reason : undefined
  if (score === undefined && retries === undefined && (!slopHits || slopHits.length === 0)) {
    return null
  }
  return { score, passed, retries, slopHits, reason }
}

export default function TabletopPage() {
  const { id } = useParams<{ id: string }>()
  const [searchParams, setSearchParams] = useSearchParams()
  const navigate = useNavigate()

  const {
    state,
    messages,
    streaming,
    isLoading,
    isStreaming,
    progressText,
    error,
    notice,
    wikiBadge,
    lastRollId,
    inspector,
    loadSession,
    loadInspector,
    runAction,
    undo,
    freeRoll,
    updateSettings,
    controlClock,
    controlPacer,
    resetTrajectory,
    switchSwipe,
    branchSession,
    applyHumanizerState,
    clearError,
    clearNotice,
    clearWikiBadge,
  } = useTabletopStore()

  const [input, setInput] = useState('')
  const [oocMode, setOocMode] = useState(false)
  const [sideTab, setSideTab] = useState<'sheet' | 'party' | 'summary' | 'terminal' | 'inspector' | 'humanizer'>('sheet')
  const [branchingId, setBranchingId] = useState<string | null>(null)
  const [wikiOpen, setWikiOpen] = useState(false)
  const [mobileSideOpen, setMobileSideOpen] = useState(false)
  const [customDice, setCustomDice] = useState('1d20+3')

  // 个人终端面板状态（FEAT-002 / FEAT-003 / ENH-001）
  const [terminal, setTerminal] = useState<TerminalDashboard | null>(null)
  const [terminalLoading, setTerminalLoading] = useState(false)
  const [terminalErr, setTerminalErr] = useState<string | null>(null)
  const [newTodoTitle, setNewTodoTitle] = useState('')
  const [askInput, setAskInput] = useState('')
  const [asking, setAsking] = useState(false)
  const [expandedAssetIds, setExpandedAssetIds] = useState<Record<string, boolean>>({})

  const scrollRef = useRef<HTMLDivElement | null>(null)
  const autoStartedRef = useRef<string | null>(null)

  useEffect(() => {
    if (id) {
      autoStartedRef.current = null
      loadSession(id)
    }
  }, [id, loadSession])

  // 开团向导跳入时自动触发 start
  useEffect(() => {
    if (!id || isLoading || isStreaming || !state) return
    if (searchParams.get('autostart') !== '1') return
    if (autoStartedRef.current === id) return
    autoStartedRef.current = id
    const nextParams = new URLSearchParams(searchParams)
    nextParams.delete('autostart')
    setSearchParams(nextParams, { replace: true })
    if (messages.length === 0) {
      runAction({ type: 'start' })
    }
  }, [id, isLoading, isStreaming, state, messages.length, searchParams, setSearchParams, runAction])

  // 流式更新与新消息时自动滚到底部
  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const distanceToBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    if (distanceToBottom < 220 || isStreaming) {
      el.scrollTop = el.scrollHeight
    }
  }, [messages.length, streaming, isStreaming, state?.pending_checks?.length])

  useEffect(() => {
    if (sideTab === 'inspector' && state?.session_id) {
      loadInspector()
    }
  }, [sideTab, state?.session_id, state?.round, messages.length, loadInspector])

  const loadTerminal = useCallback(async () => {
    if (!state?.session_id) return
    setTerminalLoading(true)
    setTerminalErr(null)
    try {
      const data = await getSessionTerminal(state.session_id)
      setTerminal(data)
    } catch (err) {
      setTerminalErr(err instanceof Error ? err.message : '读取个人终端失败')
    } finally {
      setTerminalLoading(false)
    }
  }, [state?.session_id])

  useEffect(() => {
    if (sideTab === 'terminal' && state?.session_id) {
      loadTerminal()
    }
  }, [sideTab, state?.session_id, state?.round, messages.length, loadTerminal])

  const handleAdvanceClock = async (minutes: number) => {
    if (!state?.session_id) return
    setTerminalErr(null)
    try {
      await patchSessionClock(state.session_id, { advance_minutes: minutes })
      await loadTerminal()
    } catch (err) {
      setTerminalErr(err instanceof Error ? err.message : '推进游戏时钟失败')
    }
  }

  const handleAddTodo = async () => {
    const title = newTodoTitle.trim()
    if (!state?.session_id || !title) return
    setTerminalErr(null)
    try {
      await createTerminalTodo(state.session_id, { title })
      setNewTodoTitle('')
      await loadTerminal()
    } catch (err) {
      setTerminalErr(err instanceof Error ? err.message : '新增待办失败')
    }
  }

  const handleToggleTodo = async (todoId: string, done: boolean) => {
    if (!state?.session_id) return
    setTerminalErr(null)
    try {
      await updateTerminalTodo(state.session_id, todoId, { done })
      await loadTerminal()
    } catch (err) {
      setTerminalErr(err instanceof Error ? err.message : '更新待办状态失败')
    }
  }

  const handleDeleteTodo = async (todoId: string) => {
    if (!state?.session_id) return
    setTerminalErr(null)
    try {
      await deleteTerminalTodo(state.session_id, todoId)
      await loadTerminal()
    } catch (err) {
      setTerminalErr(err instanceof Error ? err.message : '删除待办失败')
    }
  }

  const handleAskTerminal = async () => {
    const q = askInput.trim()
    if (!state?.session_id || !q || asking) return
    setAsking(true)
    setTerminalErr(null)
    try {
      await askTerminalAssistant(state.session_id, q)
      setAskInput('')
      await loadTerminal()
    } catch (err) {
      setTerminalErr(err instanceof Error ? err.message : '智能助理查询失败')
    } finally {
      setAsking(false)
    }
  }

  const toggleAssetHistory = (assetId: string) => {
    setExpandedAssetIds((prev) => ({ ...prev, [assetId]: !prev[assetId] }))
  }

  const handleSend = () => {
    const text = input.trim()
    if (!text || isStreaming) return
    setInput('')
    if (oocMode) {
      runAction({ type: 'correct', text })
    } else {
      runAction({ type: 'say', text })
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const toggleMute = (charName: string) => {
    if (!state) return
    const current = state.muted ?? []
    const next = current.includes(charName)
      ? current.filter((n) => n !== charName)
      : [...current, charName]
    updateSettings({ muted: next })
  }

  const handleFreeDice = (notation: string) => {
    const cleaned = notation.trim()
    if (!cleaned) return
    freeRoll(cleaned)
  }

  const handleBranch = async (messageId: string, swipeIndex?: number) => {
    if (isStreaming || branchingId) return
    setBranchingId(messageId)
    try {
      const newId = await branchSession(messageId, swipeIndex)
      if (newId) {
        navigate(`/play/${encodeURIComponent(newId)}`)
      }
    } finally {
      setBranchingId(null)
    }
  }

  if (isLoading && !state) {
    return (
      <div
        style={{
          flex: 1,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <span className="spinner" style={{ width: 28, height: 28 }} />
        <div style={{ color: 'var(--text-secondary)' }}>正在展开跑团桌面...</div>
      </div>
    )
  }

  if (!state) {
    return (
      <main className="page-container">
        <div className="alert alert-error" style={{ marginBottom: 16 }}>
          {error || '未找到该跑团存档'}
        </div>
        <button type="button" className="btn" onClick={() => navigate('/')}>
          ← 返回大厅
        </button>
      </main>
    )
  }

  const gmTitle = formatGmTitle(state.ruleset)
  const pendingChecks = state.pending_checks ?? []
  const phase = state.phase ?? (pendingChecks.length > 0 ? 'awaiting_roll' : 'idle')
  const gateMode: GateMode = state.gate_mode ?? 'soft'
  const isStrictGate = gateMode === 'strict'
  const isRollLocked = phase === 'awaiting_roll' || pendingChecks.length > 0
  const isEndedLocked = phase === 'ended'
  // 软门禁默认不锁死输入；即使在严格门禁下，开启 OOC/修正模式仍可随时发送纠偏指令
  const isActionGateLocked = isStrictGate && !oocMode && (isRollLocked || isEndedLocked)
  const isRegularButtonLocked = isStrictGate && (isRollLocked || isEndedLocked)
  const ctxReport = inspector?.context_report ?? state.last_context_report
  const valReport = inspector?.validation_report ?? state.last_validation_report
  const advEnabled = state.adversary_enabled !== false
  const advClocks = inspector?.adversary_clocks ?? state.adversary_clocks ?? []
  const trajEnabled = state.trajectory_enabled !== false
  const trajTrace = inspector?.observable_trace ?? state.observable_trace ?? []
  const pacerGlobalOn = inspector?.global_pacer_enabled !== false
  const pacerLocalOn = state.pacer_enabled !== false
  const pacerEffectiveOn = pacerLocalOn && pacerGlobalOn
  const pacerState = inspector?.pacer
  const pacerS = pacerState?.pressure_s ?? state.pacer_state?.pressure_s ?? 0.18
  const pacerRegime =
    pacerState?.regime ??
    (pacerS < 0.34 ? 'exploration' : pacerS < 0.58 ? 'bifurcation' : 'convergence')
  const pacerRegimeLabel =
    pacerState?.regime_label ??
    (pacerRegime === 'exploration'
      ? '第一幕·稳态探索区'
      : pacerRegime === 'bifurcation'
        ? '第二幕·分岔混沌区'
        : '第三幕·收敛决意区')
  const suggestedActions = state.suggested_actions ?? []
  const companions = state.characters ?? []
  const mutedList = state.muted ?? []

  return (
    <div className="tabletop-layout">
      {/* 左侧主叙事区 */}
      <section className="tabletop-main">
        {/* 场景顶栏 */}
        <div className="scene-bar">
          <div style={{ minWidth: 0 }}>
            <div className="row-wrap" style={{ gap: 8 }}>
              <h1 className="scene-title">{state.title}</h1>
              <span className="badge badge-accent">{formatRuleset(state.ruleset)}</span>
              <span className="badge">第 {state.round} 回合</span>
              {isEndedLocked ? (
                <span className="badge badge-danger" title={isStrictGate ? '严格终局门禁锁定中' : '终局提示（软门禁可随时继续或修正）'}>
                  🏁 {isStrictGate ? '终局锁定' : '终局阶段'}
                </span>
              ) : isRollLocked ? (
                <span className="badge badge-warning" title={isStrictGate ? '严格待掷骰门禁锁定中' : '有待检定（软门禁可随时继续或修正）'}>
                  🎲 {isStrictGate ? '待掷骰锁定' : '待检定'}
                </span>
              ) : (
                <span className="badge badge-info" title="状态机就绪">
                  ● {isStrictGate ? '严格门禁' : '软门禁'}
                </span>
              )}
            </div>
            {(state.scene?.location || state.scene?.time || state.scene?.mood) && (
              <div className="scene-meta" style={{ marginTop: 3 }}>
                {state.scene.location && <span>📍 {state.scene.location}</span>}
                {state.scene.time && <span>🕒 {state.scene.time}</span>}
                {state.scene.mood && <span>🌫 {state.scene.mood}</span>}
              </div>
            )}
          </div>

          <div className="row" style={{ gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setWikiOpen(true)}
            >
              📚 Wiki
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setMobileSideOpen((v) => !v)}
              title="展开/收起侧栏"
            >
              角色 / 队伍
            </button>
          </div>
        </div>

        {/* 错误、软门禁/校验提示与 Wiki 更新提示 */}
        {(error || notice || wikiBadge) && (
          <div style={{ padding: '8px 20px 0' }} className="stack">
            {error && (
              <div className="alert alert-error">
                <span>{error}</span>
                <button type="button" className="btn btn-ghost btn-xs" onClick={clearError}>
                  关闭
                </button>
              </div>
            )}
            {notice && (
              <div className="alert alert-warning">
                <span>{notice}</span>
                <button type="button" className="btn btn-ghost btn-xs" onClick={clearNotice}>
                  知道了
                </button>
              </div>
            )}
            {wikiBadge && (
              <div className="alert alert-info">
                <span>{wikiBadge}</span>
                <div className="row" style={{ gap: 6 }}>
                  <button type="button" className="btn btn-xs" onClick={() => setWikiOpen(true)}>
                    查看
                  </button>
                  <button type="button" className="btn btn-ghost btn-xs" onClick={clearWikiBadge}>
                    知道了
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* 书籍式流式日志 */}
        <div className="narrative-scroll" ref={scrollRef}>
          <div className="narrative-column">
            {messages.length === 0 && streaming.length === 0 && !isStreaming && (
              <div className="empty-state" style={{ marginTop: 40 }}>
                <div className="empty-state-title">冒险尚未揭幕</div>
                <p style={{ fontSize: 13, marginBottom: 16 }}>
                  点击下方按钮让 {gmTitle} 为你铺开第一幕场景。
                </p>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => runAction({ type: 'start' })}
                >
                  🎬 开始第一幕
                </button>
              </div>
            )}

            {messages.map((msg, idx) => {
              const key = msg.id ?? `m-${idx}`
              const checkRes = extractCheckResult(msg)

              if (checkRes) {
                return (
                  <div key={key} className="msg">
                    <CheckCard result={checkRes} animated={checkRes.request.id === lastRollId} />
                  </div>
                )
              }

              if (msg.kind === 'dm') {
                const reasoning = extractReasoning(msg)
                const { swipes, index: swipeIdx } = extractSwipes(msg)
                const quality = extractMessageQuality(msg)
                return (
                  <article key={key} className="msg msg-dm">
                    <div className="msg-speaker">
                      <span className="msg-speaker-name">{msg.name || gmTitle}</span>
                      <span>{gmTitle}</span>
                      {quality && (
                        <span
                          className={`badge hz-quality-badge ${quality.passed === false ? 'badge-warning' : ''}`}
                          title={[
                            quality.reason,
                            quality.slopHits?.length ? `命中: ${quality.slopHits.join('、')}` : '',
                          ]
                            .filter(Boolean)
                            .join(' | ')}
                        >
                          {typeof quality.score === 'number' ? `文质 ${quality.score.toFixed(2)}` : '已质检'}
                          {quality.retries && quality.retries > 0 ? ` · 重骰${quality.retries}` : ''}
                          {quality.slopHits && quality.slopHits.length > 0 ? ` · 腔${quality.slopHits.length}` : ''}
                        </span>
                      )}
                      {msg.timestamp && (
                        <span style={{ marginLeft: 'auto' }}>{formatShortTime(msg.timestamp)}</span>
                      )}
                    </div>
                    {reasoning && (
                      <details className="hz-reasoning">
                        <summary>💭 思考过程</summary>
                        <div className="hz-reasoning-body">{reasoning}</div>
                      </details>
                    )}
                    <Markdown text={msg.content} className="msg-body" />
                    {msg.id && (
                      <div className="hz-msg-footer">
                        {swipes.length > 1 && (
                          <div className="hz-swipe-ctrl">
                            <button
                              type="button"
                              className="hz-mini-btn"
                              disabled={isStreaming || swipeIdx <= 0}
                              onClick={() => switchSwipe(msg.id!, swipeIdx - 1)}
                              title="上一条备选回复"
                            >
                              ◀
                            </button>
                            <span className="mono">
                              {swipeIdx + 1}/{swipes.length}
                            </span>
                            <button
                              type="button"
                              className="hz-mini-btn"
                              disabled={isStreaming || swipeIdx >= swipes.length - 1}
                              onClick={() => switchSwipe(msg.id!, swipeIdx + 1)}
                              title="下一条备选回复"
                            >
                              ▶
                            </button>
                          </div>
                        )}
                        <button
                          type="button"
                          className="hz-mini-btn"
                          disabled={isStreaming || branchingId === msg.id}
                          onClick={() =>
                            handleBranch(msg.id!, swipes.length > 1 ? swipeIdx : undefined)
                          }
                          title="从此处分叉为新会话"
                        >
                          {branchingId === msg.id ? '创建中...' : '🌿 分支'}
                        </button>
                      </div>
                    )}
                  </article>
                )
              }

              if (msg.kind === 'character') {
                const reasoning = extractReasoning(msg)
                const { swipes, index: swipeIdx } = extractSwipes(msg)
                const quality = extractMessageQuality(msg)
                return (
                  <article key={key} className="msg msg-character">
                    <div className="msg-speaker">
                      <span className="msg-speaker-name">{msg.name}</span>
                      <span className="badge badge-info" style={{ padding: '0 6px', fontSize: 10 }}>
                        同伴
                      </span>
                      {quality && (
                        <span
                          className={`badge hz-quality-badge ${quality.passed === false ? 'badge-warning' : ''}`}
                          title={quality.reason}
                        >
                          {typeof quality.score === 'number' ? `文质 ${quality.score.toFixed(2)}` : '已质检'}
                          {quality.retries && quality.retries > 0 ? ` · 重骰${quality.retries}` : ''}
                        </span>
                      )}
                      {msg.timestamp && (
                        <span style={{ marginLeft: 'auto' }}>{formatShortTime(msg.timestamp)}</span>
                      )}
                    </div>
                    {reasoning && (
                      <details className="hz-reasoning">
                        <summary>💭 思考过程</summary>
                        <div className="hz-reasoning-body">{reasoning}</div>
                      </details>
                    )}
                    <Markdown text={msg.content} className="msg-body" />
                    {msg.id && (
                      <div className="hz-msg-footer">
                        {swipes.length > 1 && (
                          <div className="hz-swipe-ctrl">
                            <button
                              type="button"
                              className="hz-mini-btn"
                              disabled={isStreaming || swipeIdx <= 0}
                              onClick={() => switchSwipe(msg.id!, swipeIdx - 1)}
                              title="上一条备选回复"
                            >
                              ◀
                            </button>
                            <span className="mono">
                              {swipeIdx + 1}/{swipes.length}
                            </span>
                            <button
                              type="button"
                              className="hz-mini-btn"
                              disabled={isStreaming || swipeIdx >= swipes.length - 1}
                              onClick={() => switchSwipe(msg.id!, swipeIdx + 1)}
                              title="下一条备选回复"
                            >
                              ▶
                            </button>
                          </div>
                        )}
                        <button
                          type="button"
                          className="hz-mini-btn"
                          disabled={isStreaming || branchingId === msg.id}
                          onClick={() =>
                            handleBranch(msg.id!, swipes.length > 1 ? swipeIdx : undefined)
                          }
                          title="从此处分叉为新会话"
                        >
                          {branchingId === msg.id ? '创建中...' : '🌿 分支'}
                        </button>
                      </div>
                    )}
                  </article>
                )
              }

              if (msg.kind === 'user') {
                const isOoc = Boolean(msg.meta?.ooc)
                return (
                  <article key={key} className="msg msg-user">
                    <div className="msg-speaker">
                      {msg.timestamp && <span>{formatShortTime(msg.timestamp)}</span>}
                      {isOoc && (
                        <span className="badge badge-warning" style={{ padding: '0 6px', fontSize: 10 }}>
                          🛠️ 场外修正
                        </span>
                      )}
                      <span className="msg-speaker-name">{msg.name || state.persona.name}</span>
                    </div>
                    <div className="msg-body">{msg.content}</div>
                  </article>
                )
              }

              return (
                <div key={key} className="msg msg-system">
                  {msg.content}
                </div>
              )
            })}

            {/* 流式中的消息气泡 */}
            {streaming.map((bubble) => {
              const hasReasoning = Boolean(bubble.reasoning && bubble.reasoning.trim())
              if (bubble.kind === 'character') {
                return (
                  <article key={bubble.id} className="msg msg-character">
                    <div className="msg-speaker">
                      <span className="msg-speaker-name">{bubble.name}</span>
                      <span className="badge badge-info" style={{ padding: '0 6px', fontSize: 10 }}>
                        输入中
                      </span>
                    </div>
                    {hasReasoning && (
                      <details className="hz-reasoning" open={!bubble.content}>
                        <summary>💭 思考过程</summary>
                        <div className="hz-reasoning-body">{bubble.reasoning}</div>
                      </details>
                    )}
                    <Markdown text={bubble.content || ' '} className="msg-body" streaming />
                  </article>
                )
              }
              return (
                <article key={bubble.id} className="msg msg-dm">
                  <div className="msg-speaker">
                    <span className="msg-speaker-name">{bubble.name || gmTitle}</span>
                    <span>正在叙事...</span>
                  </div>
                  {hasReasoning && (
                    <details className="hz-reasoning" open={!bubble.content}>
                      <summary>💭 思考过程</summary>
                      <div className="hz-reasoning-body">{bubble.reasoning}</div>
                    </details>
                  )}
                  <Markdown text={bubble.content || ' '} className="msg-body" streaming />
                </article>
              )
            })}

            {isStreaming && progressText && (
              <div className="progress-toast">
                <span className="spinner" />
                <span>{progressText}</span>
              </div>
            )}
          </div>
        </div>

        {/* 终局门禁横幅 */}
        {isEndedLocked && (
          <div className="pending-banner" style={{ borderColor: 'rgba(239,68,68,0.45)' }}>
            <div className="row-wrap" style={{ justifyContent: 'space-between', gap: 10 }}>
              <div style={{ fontSize: 13 }}>
                <strong style={{ color: '#fca5a5' }}>🏁 终局门禁已触发：</strong>
                <span>{state.ended_reason || '主角已阵亡或战役已进入终局阶段'}</span>
              </div>
              <div className="row" style={{ gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={isStreaming || messages.length === 0}
                  onClick={undo}
                >
                  ↶ 撤销至上一回合
                </button>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={isStreaming}
                  onClick={() => runAction({ type: 'reopen' })}
                >
                  🔓 解除终局锁（后日谈）
                </button>
              </div>
            </div>
          </div>
        )}

        {/* 待检定横幅 */}
        {pendingChecks.length > 0 && (
          <div className="pending-banner">
            <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
              <strong style={{ fontSize: 13, color: '#fff' }}>
                🎲 {gmTitle} 请求检定（{pendingChecks.length} 项）— {isStrictGate ? '请掷骰或取消检定' : '可直接掷骰，也可跳过/发送修正'}
              </strong>
              <div className="row" style={{ gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={isStreaming}
                  onClick={() => runAction({ type: 'dismiss_checks' })}
                  title="跳过/取消当前挂起的检定"
                >
                  ✕ 跳过检定
                </button>
                {pendingChecks.length > 1 && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={isStreaming}
                    onClick={() => runAction({ type: 'roll' })}
                  >
                    🎲 全部掷骰
                  </button>
                )}
              </div>
            </div>
            {pendingChecks.map((req) => (
              <div key={req.id} className="pending-item">
                <div style={{ fontSize: 12.5 }}>
                  <strong style={{ color: 'var(--accent-hover)' }}>{req.actor}</strong>{' '}
                  <span className="mono">{formatCheckSummary(req)}</span>
                  {req.reason && (
                    <span style={{ color: 'var(--text-secondary)', marginLeft: 8 }}>
                      · {req.reason}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={isStreaming}
                  onClick={() => runAction({ type: 'roll', check_ids: [req.id] })}
                >
                  🎲 掷骰
                </button>
              </div>
            ))}
          </div>
        )}

        {/* 输入区与行动建议 */}
        <div className="composer">
          {suggestedActions.length > 0 && (
            <div className="chips">
              {suggestedActions.map((act, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="chip"
                  disabled={isStreaming || isRegularButtonLocked}
                  onClick={() => runAction({ type: 'say', text: act })}
                >
                  ✦ {act}
                </button>
              ))}
            </div>
          )}

          <div className="composer-row">
            <textarea
              className="composer-textarea"
              placeholder={
                oocMode
                  ? '输入场外修正指令（如：我没有这个技能，请改用侦查 / 刚才扣血有误请恢复 3 点 HP）...'
                  : isActionGateLocked
                    ? '严格门禁锁定中：可掷骰/解除锁定，或点击下方「🛠️ 修正/OOC」直接发送修正指令...'
                    : `以「${state.persona.name}」视角描述行动，或以 /ooc 开头发送场外修正（Enter 发送）`
              }
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isStreaming || isActionGateLocked}
            />
            <button
              type="button"
              className="btn btn-primary"
              style={{ height: 44, padding: '0 20px' }}
              disabled={isStreaming || isActionGateLocked || !input.trim()}
              onClick={handleSend}
            >
              {isStreaming ? <span className="spinner" /> : oocMode ? '发送修正' : '发送'}
            </button>
          </div>

          <div className="composer-actions">
            <div className="row-wrap" style={{ gap: 6 }}>
              <button
                type="button"
                className={`btn btn-xs${oocMode ? ' btn-primary' : ''}`}
                onClick={() => setOocMode((v) => !v)}
                title="开启后将输入作为场外（OOC）规则/技能/数值修正指令直接送交主持人，不受门禁拦截且同伴不打岔"
              >
                {oocMode ? '🛠️ 修正模式：开' : '🛠️ 修正/OOC'}
              </button>
              <button
                type="button"
                className="btn btn-xs"
                disabled={isStreaming || isRegularButtonLocked}
                onClick={() => runAction({ type: 'continue' })}
                title="让 DM 继续推进剧情"
              >
                ▶ 继续叙事
              </button>
              <button
                type="button"
                className="btn btn-xs"
                disabled={isStreaming || messages.length === 0}
                onClick={() => runAction({ type: 'regenerate' })}
                title="重新生成最后一条回复"
              >
                ↻ 重说
              </button>
              <button
                type="button"
                className="btn btn-xs"
                disabled={isStreaming || messages.length === 0}
                onClick={undo}
                title="撤销至上一回合快照"
              >
                ↶ 撤销回合
              </button>
            </div>

            <label className="checkbox-row" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
              <input
                type="checkbox"
                checked={Boolean(state.auto_roll)}
                onChange={(e) => updateSettings({ auto_roll: e.target.checked })}
              />
              <span>自动掷骰</span>
            </label>
          </div>
        </div>
      </section>

      {/* 右侧角色 / 队伍 / 摘要侧栏 + 自由骰盘 */}
      <aside className={`tabletop-side${mobileSideOpen ? ' mobile-open' : ''}`}>
        <div className="tabs" style={{ overflowX: 'auto' }}>
          <button
            type="button"
            className={`tab-btn${sideTab === 'sheet' ? ' active' : ''}`}
            style={{ padding: '9px 8px', fontSize: 11.5, whiteSpace: 'nowrap' }}
            onClick={() => setSideTab('sheet')}
          >
            角色卡
          </button>
          <button
            type="button"
            className={`tab-btn${sideTab === 'party' ? ' active' : ''}`}
            style={{ padding: '9px 8px', fontSize: 11.5, whiteSpace: 'nowrap' }}
            onClick={() => setSideTab('party')}
          >
            队伍({companions.length})
          </button>
          <button
            type="button"
            className={`tab-btn${sideTab === 'summary' ? ' active' : ''}`}
            style={{ padding: '9px 8px', fontSize: 11.5, whiteSpace: 'nowrap' }}
            onClick={() => setSideTab('summary')}
          >
            摘要
          </button>
          <button
            type="button"
            className={`tab-btn${sideTab === 'terminal' ? ' active' : ''}`}
            style={{ padding: '9px 8px', fontSize: 11.5, whiteSpace: 'nowrap' }}
            onClick={() => setSideTab('terminal')}
          >
            终端
          </button>
          <button
            type="button"
            className={`tab-btn${sideTab === 'inspector' ? ' active' : ''}`}
            style={{ padding: '9px 8px', fontSize: 11.5, whiteSpace: 'nowrap' }}
            onClick={() => setSideTab('inspector')}
          >
            检视
          </button>
          <button
            type="button"
            className={`tab-btn${sideTab === 'humanizer' ? ' active' : ''}`}
            style={{ padding: '9px 8px', fontSize: 11.5, whiteSpace: 'nowrap' }}
            onClick={() => setSideTab('humanizer')}
          >
            润色
          </button>
        </div>

        <div className="side-body">
          {sideTab === 'sheet' && (
            <div className="stack">
              <div
                style={{
                  padding: 12,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div style={{ fontSize: 15, fontWeight: 700, marginBottom: 4 }}>
                  {state.persona.name}
                </div>
                {state.persona.description && (
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap' }}>
                    {state.persona.description}
                  </div>
                )}
              </div>

              {state.persona.sheet ? (
                <SheetView sheet={state.persona.sheet} />
              ) : (
                <div className="field-hint">当前角色未附带数值表（自由叙事模式）。</div>
              )}
            </div>
          )}

          {sideTab === 'party' && (
            <div className="stack">
              <div className="field">
                <label className="field-label">发言调度策略</label>
                <select
                  className="select input-sm"
                  value={state.speaker_strategy}
                  onChange={(e) =>
                    updateSettings({ speaker_strategy: e.target.value as SpeakerStrategy })
                  }
                >
                  {(Object.keys(STRATEGY_LABELS) as SpeakerStrategy[]).map((key) => (
                    <option key={key} value={key}>
                      {STRATEGY_LABELS[key]}
                    </option>
                  ))}
                </select>
              </div>

              {companions.length === 0 ? (
                <div className="empty-state" style={{ padding: 24, fontSize: 12.5 }}>
                  当前为纯单人冒险，无同行 AI 同伴。
                </div>
              ) : (
                companions.map((c) => {
                  const isMuted = mutedList.includes(c.name)
                  const isDead =
                    (c.sheet?.conditions ?? []).some((cond) => cond.includes('死亡'))
                  return (
                    <div
                      key={c.name}
                      style={{
                        padding: 10,
                        borderRadius: 'var(--radius-md)',
                        background: 'var(--bg-elevated)',
                        border: '1px solid var(--border-subtle)',
                        opacity: isMuted || isDead ? 0.65 : 1,
                      }}
                      className="stack"
                    >
                      <div className="row" style={{ justifyContent: 'space-between' }}>
                        <strong style={{ fontSize: 13.5 }}>{c.name}</strong>
                        <div className="row" style={{ gap: 4 }}>
                          {isDead && <span className="badge badge-danger">阵亡</span>}
                          <span className="badge mono">
                            {Math.round((c.talkativeness ?? 0.5) * 100)}%
                          </span>
                        </div>
                      </div>
                      {c.personality && (
                        <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                          {c.personality}
                        </div>
                      )}
                      {c.sheet?.resources && Object.keys(c.sheet.resources).length > 0 && (
                        <div className="row-wrap" style={{ gap: 6 }}>
                          {Object.entries(c.sheet.resources).map(([k, r]) => (
                            <span key={k} className="badge mono" style={{ fontSize: 10 }}>
                              {k} {r.current}/{r.max}
                            </span>
                          ))}
                        </div>
                      )}
                      <div className="row" style={{ gap: 6 }}>
                        <button
                          type="button"
                          className="btn btn-xs"
                          style={{ flex: 1 }}
                          disabled={isStreaming || isDead}
                          onClick={() => runAction({ type: 'speak', character: c.name })}
                        >
                          💬 点名发言
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={() => toggleMute(c.name)}
                        >
                          {isMuted ? '取消静音' : '静音'}
                        </button>
                      </div>
                    </div>
                  )
                })
              )}
            </div>
          )}

          {sideTab === 'summary' && (
            <div className="stack">
              <div>
                <div className="panel-title">前情摘要</div>
                <div
                  style={{
                    fontSize: 12.5,
                    color: state.summary ? 'var(--text-primary)' : 'var(--text-muted)',
                    whiteSpace: 'pre-wrap',
                    lineHeight: 1.75,
                  }}
                >
                  {state.summary || '随着回合推进，较早的剧情将自动折叠整理至此。'}
                </div>
              </div>

              {state.variables && Object.keys(state.variables).length > 0 && (
                <div>
                  <div className="panel-title">世界状态变量</div>
                  <div className="stack" style={{ gap: 4 }}>
                    {Object.entries(state.variables).map(([k, v]) => (
                      <div
                        key={k}
                        className="row"
                        style={{
                          justifyContent: 'space-between',
                          fontSize: 12,
                          padding: '4px 8px',
                          background: 'var(--bg-elevated)',
                          borderRadius: 'var(--radius-sm)',
                        }}
                      >
                        <span className="mono" style={{ color: 'var(--text-muted)' }}>
                          {k}
                        </span>
                        <span style={{ textAlign: 'right', wordBreak: 'break-all' }}>
                          {typeof v === 'object' ? JSON.stringify(v) : String(v)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div>
                <div className="panel-title">战役公开设定</div>
                <div style={{ fontSize: 12, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap' }}>
                  {state.scenario || '无'}
                </div>
              </div>
            </div>
          )}

          {sideTab === 'terminal' && (
            <div className="stack" style={{ fontSize: 12, gap: 12 }}>
              {terminalErr && (
                <div className="alert alert-error" style={{ padding: '6px 8px', fontSize: 11.5 }}>
                  <span>{terminalErr}</span>
                </div>
              )}

              {/* 统一游戏时钟 */}
              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <strong style={{ fontSize: 12.5 }}>🕒 统一游戏时钟</strong>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    disabled={terminalLoading}
                    onClick={() => loadTerminal()}
                  >
                    {terminalLoading ? '刷新中' : '刷新'}
                  </button>
                </div>

                {terminal?.game_clock ? (
                  <>
                    <div
                      style={{
                        padding: '6px 8px',
                        borderRadius: 'var(--radius-sm)',
                        background: 'rgba(252,61,33,0.08)',
                        border: '1px solid rgba(252,61,33,0.25)',
                      }}
                    >
                      <div className="mono" style={{ fontSize: 13.5, fontWeight: 700, color: '#fff' }}>
                        {terminal.game_clock.formatted}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 2 }}>
                        第 {terminal.game_clock.day_index} 天 · {terminal.game_clock.date} {terminal.game_clock.time}
                        （默认步进 {terminal.game_clock.default_turn_minutes} 分钟）
                      </div>
                    </div>

                    <div className="row-wrap" style={{ gap: 4 }}>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => handleAdvanceClock(15)}
                      >
                        +15分钟
                      </button>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => handleAdvanceClock(60)}
                      >
                        +1小时
                      </button>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => handleAdvanceClock(480)}
                      >
                        +8小时
                      </button>
                    </div>

                    {(terminal.appointments ?? []).length > 0 && (
                      <div className="stack" style={{ gap: 4, marginTop: 4 }}>
                        <div style={{ fontSize: 11, color: 'var(--text-muted)', fontWeight: 600 }}>
                          预约日程（{terminal.appointments.length}）
                        </div>
                        {terminal.appointments.map((apt) => (
                          <div
                            key={apt.id}
                            style={{
                              padding: '5px 7px',
                              borderRadius: 'var(--radius-sm)',
                              background: 'rgba(255,255,255,0.03)',
                              borderLeft: `2px solid ${
                                apt.status === 'due'
                                  ? '#f59e0b'
                                  : apt.status === 'completed'
                                    ? '#10b981'
                                    : apt.status === 'missed'
                                      ? '#ef4444'
                                      : 'var(--accent)'
                              }`,
                            }}
                          >
                            <div className="row" style={{ justifyContent: 'space-between', gap: 4 }}>
                              <strong style={{ fontSize: 11.5 }}>{apt.title}</strong>
                              <span className="badge" style={{ fontSize: 9.5, padding: '0 4px' }}>
                                {apt.status === 'due'
                                  ? '已到期'
                                  : apt.status === 'completed'
                                    ? '已完成'
                                    : apt.status === 'missed'
                                      ? '已错过'
                                      : apt.status === 'cancelled'
                                        ? '已取消'
                                        : '待办'}
                              </span>
                            </div>
                            <div className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                              第 {Math.floor(apt.due_minute / 1440) + 1} 天{' '}
                              {String(Math.floor((apt.due_minute % 1440) / 60)).padStart(2, '0')}:
                              {String(apt.due_minute % 60).padStart(2, '0')}
                              {apt.location ? ` · ${apt.location}` : ''}
                              {apt.counterparty ? ` · ${apt.counterparty}` : ''}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {(terminal.projects ?? []).length > 0 && (
                      <div className="stack" style={{ gap: 5, marginTop: 4 }}>
                        <div style={{ fontSize: 11, color: 'var(--text-muted)', fontWeight: 600 }}>
                          长期工程（{terminal.projects.length}）
                        </div>
                        {terminal.projects.map((proj) => {
                          const req = Math.max(1, proj.required_minutes)
                          const pct = Math.max(0, Math.min(100, Math.round((proj.elapsed_minutes / req) * 100)))
                          return (
                            <div
                              key={proj.id}
                              style={{
                                padding: '5px 7px',
                                borderRadius: 'var(--radius-sm)',
                                background: 'rgba(255,255,255,0.03)',
                              }}
                              className="stack"
                            >
                              <div className="row" style={{ justifyContent: 'space-between', fontSize: 11.5 }}>
                                <strong>{proj.title}</strong>
                                <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                                  {proj.elapsed_minutes}/{proj.required_minutes}m ({pct}%)
                                </span>
                              </div>
                              <div
                                style={{
                                  height: 5,
                                  borderRadius: 3,
                                  background: 'rgba(255,255,255,0.08)',
                                  overflow: 'hidden',
                                }}
                              >
                                <div
                                  style={{
                                    width: `${pct}%`,
                                    height: '100%',
                                    background: proj.status === 'completed' ? '#10b981' : 'var(--accent)',
                                  }}
                                />
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    )}
                  </>
                ) : (
                  <div className="field-hint">{terminalLoading ? '加载时钟中...' : '暂无时钟数据。'}</div>
                )}
              </div>

              {/* 待办清单 */}
              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <strong style={{ fontSize: 12.5 }}>
                  ☑ 待办清单（{(terminal?.todos ?? []).filter((t) => !t.done).length}）
                </strong>
                <div className="row" style={{ gap: 4 }}>
                  <input
                    className="input input-sm"
                    style={{ flex: 1 }}
                    value={newTodoTitle}
                    onChange={(e) => setNewTodoTitle(e.target.value)}
                    placeholder="快速新增待办..."
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleAddTodo()
                    }}
                  />
                  <button
                    type="button"
                    className="btn btn-primary btn-xs"
                    disabled={!newTodoTitle.trim()}
                    onClick={handleAddTodo}
                  >
                    添加
                  </button>
                </div>
                {(terminal?.todos ?? []).length === 0 ? (
                  <div className="field-hint">暂无待办事项。</div>
                ) : (
                  <div className="stack" style={{ gap: 4 }}>
                    {(terminal?.todos ?? []).map((todo) => (
                      <div
                        key={todo.id}
                        className="row"
                        style={{
                          justifyContent: 'space-between',
                          gap: 6,
                          padding: '4px 6px',
                          borderRadius: 'var(--radius-sm)',
                          background: 'rgba(255,255,255,0.03)',
                          opacity: todo.done ? 0.6 : 1,
                        }}
                      >
                        <label
                          className="checkbox-row"
                          style={{ flex: 1, minWidth: 0, cursor: 'pointer', fontSize: 11.5 }}
                        >
                          <input
                            type="checkbox"
                            checked={todo.done}
                            onChange={(e) => handleToggleTodo(todo.id, e.target.checked)}
                          />
                          <span
                            style={{
                              textDecoration: todo.done ? 'line-through' : 'none',
                              wordBreak: 'break-word',
                            }}
                          >
                            {todo.title}
                          </span>
                        </label>
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          style={{ padding: '0 4px', fontSize: 11 }}
                          onClick={() => handleDeleteTodo(todo.id)}
                          title="删除待办"
                        >
                          ✕
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* 重要资产台账 */}
              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <strong style={{ fontSize: 12.5 }}>
                  🏷 重要资产台账（{(terminal?.assets ?? []).length}）
                </strong>
                <AssetManager key={state.session_id + ':' + state.round} state={state}
                  disabled={isStreaming || isLoading || terminalLoading}
                  refresh={async () => { await loadSession(state.session_id); await loadTerminal() }} />
                {(terminal?.assets ?? []).length === 0 ? (
                  <div className="field-hint">当前暂无登记编号的重要资产（AST-xxxx）。</div>
                ) : (
                  <div className="stack" style={{ gap: 6 }}>
                    {(terminal?.assets ?? []).map((asset) => {
                      const expanded = Boolean(expandedAssetIds[asset.asset_id])
                      const modEntries = Object.entries(asset.modifiers ?? {})
                      return (
                        <div
                          key={asset.asset_id}
                          style={{
                            padding: '6px 8px',
                            borderRadius: 'var(--radius-sm)',
                            background: 'rgba(255,255,255,0.03)',
                          }}
                          className="stack"
                        >
                          <div className="row-wrap" style={{ justifyContent: 'space-between', gap: 4 }}>
                            <div className="row" style={{ gap: 4 }}>
                              <span className="badge badge-accent mono" style={{ fontSize: 10, padding: '0 5px' }}>
                                {asset.asset_id}
                              </span>
                              <strong style={{ fontSize: 12 }}>{asset.name}</strong>
                            </div>
                            <span
                              className={`badge ${asset.equipped ? 'badge-success' : ''}`}
                              style={{ fontSize: 9.5, padding: '0 4px' }}
                            >
                              {asset.equipped ? '已装备' : asset.status}
                            </span>
                          </div>
                          <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                            归属：{asset.owner || '未指定'} · 领用：{asset.holder || '无'} · 位置：{locationText(asset, terminal?.assets ?? [])} · 状态：{asset.status}
                          </div>
                          {modEntries.length > 0 && (
                            <div className="row-wrap" style={{ gap: 4 }}>
                              {modEntries.map(([k, v]) => (
                                <span key={k} className="badge mono" style={{ fontSize: 10, padding: '0 4px' }}>
                                  {k} {v >= 0 ? `+${v}` : v}
                                </span>
                              ))}
                            </div>
                          )}
                          {(asset.history ?? []).length > 0 && (
                            <div>
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                style={{ padding: '0 4px', fontSize: 10.5 }}
                                onClick={() => toggleAssetHistory(asset.asset_id)}
                              >
                                {expanded ? '▾ 收起变更历史' : `▸ 变更历史（${asset.history.length}）`}
                              </button>
                              {expanded && (
                                <div className="stack" style={{ gap: 3, marginTop: 4 }}>
                                  {asset.history.map((h, idx) => (
                                    <div
                                      key={idx}
                                      style={{
                                        fontSize: 10.5,
                                        color: 'var(--text-muted)',
                                        paddingLeft: 6,
                                        borderLeft: '2px solid rgba(255,255,255,0.12)',
                                      }}
                                    >
                                      R{h.round} [{h.field}] {h.old_value ? `${h.old_value} → ` : ''}
                                      {h.new_value}
                                      {h.reason ? `（${h.reason}）` : ''}
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )
                    })}
                  </div>
                )}
              </div>

              {/* 智能助理问答 */}
              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <div>
                  <strong style={{ fontSize: 12.5 }}>🤖 智能助理问答</strong>
                  <div className="field-hint" style={{ fontSize: 10.5, marginTop: 2 }}>
                    不消耗回合，仅读取本人已知与公开信息
                  </div>
                </div>
                <div className="row" style={{ gap: 4 }}>
                  <input
                    className="input input-sm"
                    style={{ flex: 1 }}
                    value={askInput}
                    onChange={(e) => setAskInput(e.target.value)}
                    placeholder="询问当前时间、线索、装备或待办..."
                    disabled={asking}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleAskTerminal()
                    }}
                  />
                  <button
                    type="button"
                    className="btn btn-primary btn-xs"
                    disabled={asking || !askInput.trim()}
                    onClick={handleAskTerminal}
                  >
                    {asking ? '...' : '提问'}
                  </button>
                </div>
                {(terminal?.assistant_history ?? []).length > 0 && (
                  <div className="stack" style={{ gap: 6, maxHeight: 220, overflowY: 'auto' }}>
                    {[...(terminal?.assistant_history ?? [])].reverse().map((turn) => (
                      <div
                        key={turn.id}
                        style={{
                          padding: '6px 8px',
                          borderRadius: 'var(--radius-sm)',
                          background: 'rgba(255,255,255,0.03)',
                          fontSize: 11.5,
                        }}
                        className="stack"
                      >
                        <div style={{ color: 'var(--accent-hover)', fontWeight: 600 }}>
                          问：{turn.question}
                        </div>
                        <div style={{ color: 'var(--text-primary)', whiteSpace: 'pre-wrap' }}>
                          {turn.answer}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {sideTab === 'inspector' && (
            <div className="stack" style={{ fontSize: 12 }}>
              <div className="field">
                <label className="field-label">门禁策略</label>
                <select
                  className="select input-sm"
                  value={gateMode}
                  onChange={(e) => updateSettings({ gate_mode: e.target.value as GateMode })}
                >
                  <option value="soft">软门禁（推荐：提醒不死锁，随时可继续/修正）</option>
                  <option value="strict">严格门禁（待检定/终局强制锁定，修正指令仍通行）</option>
                </select>
              </div>

              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <div className="row" style={{ justifyContent: 'space-between', gap: 6 }}>
                  <strong style={{ fontSize: 12.5 }}>暗流与耦合势力时钟</strong>
                  <label className="checkbox-row" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                    <input
                      type="checkbox"
                      checked={advEnabled}
                      onChange={(e) => updateSettings({ adversary_enabled: e.target.checked })}
                    />
                    <span>启用</span>
                  </label>
                </div>
                {!advEnabled ? (
                  <div className="field-hint">已关闭幕后演化（100% 静默）。</div>
                ) : advClocks.length === 0 ? (
                  <div className="field-hint">当前战役暂无登记的对立势力时钟。</div>
                ) : (
                  <div className="stack" style={{ gap: 6 }}>
                    {advClocks.map((clk) => {
                      const segs = Array.from({ length: clk.max_segments }, (_, i) => i < clk.progress)
                      return (
                        <div
                          key={clk.id}
                          style={{
                            padding: '6px 8px',
                            borderRadius: 'var(--radius-sm)',
                            background: 'rgba(255,255,255,0.03)',
                          }}
                          className="stack"
                        >
                          <div className="row" style={{ justifyContent: 'space-between', gap: 6 }}>
                            <strong style={{ fontSize: 12 }}>{clk.display_name}</strong>
                            <span
                              className={`badge ${
                                clk.status === 'climax'
                                  ? 'badge-danger'
                                  : clk.status === 'paused' || clk.status === 'resolved'
                                    ? ''
                                    : 'badge-warning'
                              }`}
                              style={{ fontSize: 10 }}
                            >
                              {clk.status === 'active'
                                ? `警戒:${clk.alertness_level}`
                                : clk.status === 'paused'
                                  ? '已暂停'
                                  : clk.status === 'climax'
                                    ? '局势升级'
                                    : '已化解'}
                            </span>
                          </div>
                          <div className="row" style={{ gap: 3, alignItems: 'center' }}>
                            {segs.map((filled, idx) => (
                              <span
                                key={idx}
                                style={{
                                  width: 14,
                                  height: 6,
                                  borderRadius: 2,
                                  background: filled
                                    ? clk.status === 'climax'
                                      ? '#ef4444'
                                      : 'var(--accent)'
                                    : 'rgba(255,255,255,0.12)',
                                }}
                              />
                            ))}
                            <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)', marginLeft: 4 }}>
                              {clk.progress}/{clk.max_segments}
                            </span>
                          </div>
                          {clk.last_public_omen && (
                            <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                              征兆：{clk.last_public_omen}
                            </div>
                          )}
                          <div className="row" style={{ gap: 4 }}>
                            <button
                              type="button"
                              className="btn btn-xs"
                              disabled={clk.progress <= 0}
                              onClick={() => controlClock(clk.id, 'rewind')}
                              title="手动回退 1 格"
                            >
                              ⏪ -1格
                            </button>
                            <button
                              type="button"
                              className="btn btn-xs"
                              onClick={() => controlClock(clk.id, clk.status === 'paused' ? 'resume' : 'pause')}
                            >
                              {clk.status === 'paused' ? '▶ 恢复' : '⏸ 暂停'}
                            </button>
                            {clk.status !== 'resolved' && (
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                onClick={() => controlClock(clk.id, 'resolve')}
                              >
                                ✓ 化解
                              </button>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
              </div>

              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <div className="row" style={{ justifyContent: 'space-between', gap: 6 }}>
                  <strong style={{ fontSize: 12.5 }}>低维状态时序条（Takens 轨迹）</strong>
                  <div className="row" style={{ gap: 8, alignItems: 'center' }}>
                    <label className="checkbox-row" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                      <input
                        type="checkbox"
                        checked={trajEnabled}
                        onChange={(e) => updateSettings({ trajectory_enabled: e.target.checked })}
                      />
                      <span>启用</span>
                    </label>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      disabled={trajTrace.length === 0}
                      onClick={() => resetTrajectory()}
                      title="清空历史节奏惯性"
                    >
                      ↺ 重置
                    </button>
                  </div>
                </div>
                {!trajEnabled ? (
                  <div className="field-hint">已关闭状态轨迹参考（100% 静默）。</div>
                ) : trajTrace.length === 0 ? (
                  <div className="field-hint">回合推进 ≥ 2 轮后自动生成延迟状态轨迹（当前无惯性约束）。</div>
                ) : (
                  <div className="stack" style={{ gap: 6 }}>
                    <div className="row-wrap" style={{ gap: 4 }}>
                      {trajTrace.slice(-5).map((pt) => {
                        const color =
                          pt.tension_s >= 0.72
                            ? '#ef4444'
                            : pt.tension_s >= 0.5
                              ? '#f59e0b'
                              : '#10b981'
                        return (
                          <div
                            key={`${pt.step}-${pt.mood}`}
                            style={{
                              padding: '4px 6px',
                              borderRadius: 'var(--radius-sm)',
                              background: 'rgba(255,255,255,0.03)',
                              borderLeft: `2px solid ${color}`,
                              fontSize: 11,
                              minWidth: 74,
                            }}
                          >
                            <div className="mono" style={{ color: 'var(--text-muted)', fontSize: 10 }}>
                              #{pt.step} s:{pt.tension_s.toFixed(2)} x:{pt.involvement_x.toFixed(2)}
                            </div>
                            <div style={{ color: 'var(--text-secondary)', fontSize: 10.5 }}>
                              {pt.mood}
                              {pt.location ? ` · ${pt.location}` : ''}
                              {pt.note ? ` (${pt.note})` : ''}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                    {trajTrace.length < 2 && (
                      <div className="field-hint">再推进 1 轮后将形成延迟趋势（当前仅记录起点）。</div>
                    )}
                    <div className="field-hint" style={{ fontSize: 10.5 }}>
                      仅作惯性观测，玩家行动、休整转换与场外修正随时覆盖。
                    </div>
                  </div>
                )}
              </div>

              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <div className="row" style={{ justifyContent: 'space-between', gap: 6, flexWrap: 'wrap' }}>
                  <div className="row" style={{ gap: 6 }}>
                    <strong style={{ fontSize: 12.5 }}>相变节拍器</strong>
                    <span className="badge badge-warning" style={{ fontSize: 9.5 }}>
                      测试特性 Beta
                    </span>
                  </div>
                  <label className="checkbox-row" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                    <input
                      type="checkbox"
                      checked={pacerLocalOn}
                      onChange={(e) => controlPacer(e.target.checked ? 'enable' : 'disable')}
                    />
                    <span>启用</span>
                  </label>
                </div>
                {!pacerGlobalOn ? (
                  <div className="field-hint">已在「系统设置」中全局关闭该测试特性（当前 100% 静默）。</div>
                ) : !pacerEffectiveOn ? (
                  <div className="field-hint">当前会话已关闭相变节拍器（100% 静默）。</div>
                ) : (
                  <div className="stack" style={{ gap: 6 }}>
                    <div className="row" style={{ justifyContent: 'space-between', fontSize: 11.5 }}>
                      <span className="mono">压力 s = {pacerS.toFixed(2)}</span>
                      <span className="badge" style={{ fontSize: 10 }}>
                        {pacerRegimeLabel}
                      </span>
                    </div>
                    <div
                      style={{
                        position: 'relative',
                        height: 8,
                        borderRadius: 4,
                        background: 'rgba(255,255,255,0.08)',
                        overflow: 'hidden',
                      }}
                    >
                      <div
                        style={{
                          width: `${Math.max(4, Math.min(100, Math.round(pacerS * 100)))}%`,
                          height: '100%',
                          background:
                            pacerRegime === 'convergence'
                              ? '#ef4444'
                              : pacerRegime === 'bifurcation'
                                ? '#f59e0b'
                                : '#10b981',
                        }}
                      />
                      <span
                        title="第一分岔临界点 s1=0.34"
                        style={{
                          position: 'absolute',
                          left: '34%',
                          top: 0,
                          bottom: 0,
                          width: 1,
                          background: 'rgba(255,255,255,0.6)',
                        }}
                      />
                      <span
                        title="第二分岔临界点 s2=0.58"
                        style={{
                          position: 'absolute',
                          left: '58%',
                          top: 0,
                          bottom: 0,
                          width: 1,
                          background: 'rgba(255,255,255,0.6)',
                        }}
                      />
                    </div>
                    <div className="row" style={{ gap: 4 }}>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => controlPacer('adjust', { delta: -0.15 })}
                      >
                        ⏪ -0.15 降压
                      </button>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => controlPacer('adjust', { delta: 0.15 })}
                      >
                        ⏩ +0.15 升压
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => controlPacer('reset')}
                      >
                        ↺ 重置
                      </button>
                    </div>
                    <div className="field-hint" style={{ fontSize: 10.5 }}>
                      阈值 s1=0.34 / s2=0.58；仅作软性节奏参考，玩家行动与修正随时优先。
                    </div>
                  </div>
                )}
              </div>

              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <strong style={{ fontSize: 12.5 }}>上下文检查器</strong>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    onClick={() => loadInspector()}
                  >
                    刷新
                  </button>
                </div>
                {ctxReport && typeof ctxReport.total_chars === 'number' ? (
                  <>
                    <div className="row-wrap" style={{ gap: 6 }}>
                      <span className="badge mono">
                        {ctxReport.total_chars} / {ctxReport.budget_chars} 字
                      </span>
                      <span className="badge mono">≈{ctxReport.estimated_tokens} tok</span>
                      <span className="badge">意图：{ctxReport.intent}</span>
                    </div>
                    {ctxReport.retrieved_wiki_titles && ctxReport.retrieved_wiki_titles.length > 0 && (
                      <div style={{ color: 'var(--text-secondary)' }}>
                        动态 Wiki 召回：{ctxReport.retrieved_wiki_titles.join('、')}
                      </div>
                    )}
                    <div style={{ color: 'var(--text-secondary)' }}>
                      长期记忆召回：{ctxReport.retrieved_memory_count ?? 0} 条｜近期消息：{ctxReport.recent_message_count ?? 0} 条
                    </div>
                    {ctxReport.warnings && ctxReport.warnings.length > 0 && (
                      <div className="stack" style={{ gap: 4 }}>
                        {ctxReport.warnings.map((w, i) => (
                          <div key={i} className="alert alert-warning" style={{ padding: '4px 8px', fontSize: 11.5 }}>
                            {w}
                          </div>
                        ))}
                      </div>
                    )}
                    {ctxReport.sections && ctxReport.sections.length > 0 && (
                      <div className="stack" style={{ gap: 3 }}>
                        {ctxReport.sections.map((sec) => (
                          <div
                            key={sec.key}
                            className="row"
                            style={{
                              justifyContent: 'space-between',
                              padding: '3px 6px',
                              borderRadius: 'var(--radius-sm)',
                              background: 'rgba(255,255,255,0.03)',
                              fontSize: 11,
                            }}
                          >
                            <span>
                              {sec.title}
                              {sec.redacted ? ' 🔒' : ''}
                              {sec.truncated ? ' ✂' : ''}
                            </span>
                            <span className="mono" style={{ color: 'var(--text-muted)' }}>
                              P{sec.priority} · {sec.chars}字
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </>
                ) : (
                  <div className="field-hint">发送一次回合或点击「刷新」查看上下文报告。</div>
                )}
              </div>

              <div
                style={{
                  padding: 10,
                  borderRadius: 'var(--radius-md)',
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-subtle)',
                }}
                className="stack"
              >
                <strong style={{ fontSize: 12.5 }}>状态变更校验（防幻觉）</strong>
                {valReport && typeof valReport.issue_count === 'number' ? (
                  valReport.issue_count === 0 ? (
                    <div className="badge badge-success" style={{ alignSelf: 'flex-start' }}>
                      ✓ 最近一轮无幻觉技能或非法变更
                    </div>
                  ) : (
                    <div className="stack" style={{ gap: 4 }}>
                      <div className="row-wrap" style={{ gap: 6 }}>
                        <span className="badge badge-warning">纠偏 {valReport.corrected_count ?? 0}</span>
                        <span className="badge badge-danger">拦截 {valReport.rejected_count ?? 0}</span>
                        <span className="badge">提醒 {valReport.warning_count ?? 0}</span>
                      </div>
                      {(valReport.issues ?? []).map((iss, idx) => (
                        <div
                          key={idx}
                          style={{
                            fontSize: 11.5,
                            padding: '4px 6px',
                            borderRadius: 'var(--radius-sm)',
                            background: 'rgba(255,255,255,0.04)',
                            color: iss.severity === 'rejected' ? '#fca5a5' : 'var(--text-secondary)',
                          }}
                        >
                          {iss.message}
                        </div>
                      ))}
                    </div>
                  )
                ) : (
                  <div className="field-hint">暂无校验记录。</div>
                )}
              </div>

              {(inspector?.graph_trace ?? state.last_graph_trace ?? []).length > 0 && (
                <div>
                  <div className="panel-title">最近执行轨迹</div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)', wordBreak: 'break-all' }}>
                    {(inspector?.graph_trace ?? state.last_graph_trace ?? []).join(' → ')}
                  </div>
                </div>
              )}

              {inspector && inspector.recent_memories.length > 0 && (
                <div>
                  <div className="panel-title">长期记忆库（{inspector.memory_count}）</div>
                  <div className="stack" style={{ gap: 4 }}>
                    {inspector.recent_memories.slice(-5).reverse().map((m) => (
                      <div
                        key={m.id}
                        style={{
                          fontSize: 11,
                          padding: '4px 6px',
                          background: 'var(--bg-elevated)',
                          borderRadius: 'var(--radius-sm)',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        <span className="badge" style={{ fontSize: 10, padding: '0 4px', marginRight: 6 }}>
                          {m.kind}
                        </span>
                        {m.content}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
          {sideTab === 'humanizer' && (
            <HumanizerPanel
              sessionId={state.session_id}
              lastReport={state.last_humanizer_report}
              onSaved={applyHumanizerState}
            />
          )}
        </div>

        {/* 自由掷骰盘 */}
        <div className="dice-tray">
          <div className="panel-title" style={{ margin: 0 }}>
            <span>🎲 自由掷骰盘</span>
          </div>
          <div className="dice-btn-grid">
            {QUICK_DICE.map((d) => (
              <button
                key={d}
                type="button"
                className="dice-btn"
                onClick={() => handleFreeDice(d)}
                title={`掷 ${d}`}
              >
                {d}
              </button>
            ))}
          </div>
          <div className="row" style={{ gap: 6 }}>
            <input
              className="input input-sm mono"
              value={customDice}
              onChange={(e) => setCustomDice(e.target.value)}
              placeholder="如 2d6+3"
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleFreeDice(customDice)
              }}
            />
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleFreeDice(customDice)}
            >
              掷
            </button>
          </div>
        </div>
      </aside>

      {/* Wiki 抽屉 */}
      <WikiDrawer
        sessionId={state.session_id}
        sessionTitle={state.title}
        open={wikiOpen}
        onClose={() => setWikiOpen(false)}
      />
    </div>
  )
}
