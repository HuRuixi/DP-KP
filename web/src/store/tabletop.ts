import { create } from 'zustand'
import {
  branchFromMessage,
  controlSessionAdversaryClock,
  controlSessionPacer,
  getSession,
  getSessionInspector,
  patchSession,
  resetSessionTrajectory,
  rollDice,
  streamTurn,
  switchMessageSwipe,
  undoSession,
} from '../api/client'
import type {
  ChatMessage,
  CheckResult,
  MessageKind,
  PublicSessionState,
  SSEEvent,
  SessionInspectorResponse,
  SessionPatchRequest,
  TurnAction,
} from '../api/types'
import { SmoothTokenQueue } from '../lib/smoothStream'

export interface StreamingBubble {
  id: string
  name: string
  kind: MessageKind
  content: string
  reasoning?: string
}

interface TabletopStore {
  sessionId: string | null
  state: PublicSessionState | null
  messages: ChatMessage[]
  streaming: StreamingBubble[]
  isLoading: boolean
  isStreaming: boolean
  progressText: string
  error: string | null
  notice: string | null
  wikiBadge: string | null
  lastRollId: string | null
  inspector: SessionInspectorResponse | null

  loadSession: (sessionId: string) => Promise<void>
  loadInspector: () => Promise<void>
  runAction: (action: TurnAction) => Promise<void>
  undo: () => Promise<void>
  freeRoll: (notation: string) => Promise<void>
  updateSettings: (patch: SessionPatchRequest) => Promise<void>
  controlClock: (clockId: string, action: 'pause' | 'resume' | 'rewind' | 'advance' | 'resolve') => Promise<void>
  controlPacer: (action: 'enable' | 'disable' | 'adjust' | 'set' | 'reset', opts?: { delta?: number; value?: number | null }) => Promise<void>
  resetTrajectory: () => Promise<void>
  switchSwipe: (messageId: string, index: number) => Promise<void>
  branchSession: (messageId: string, swipeIndex?: number, title?: string) => Promise<string | null>
  refreshSessionState: () => Promise<void>
  applyHumanizerState: (nextState: PublicSessionState) => void
  clearError: () => void
  clearNotice: () => void
  clearWikiBadge: () => void
}

let activeController: AbortController | null = null
const activeTokenQueues = new Map<string, SmoothTokenQueue>()

function flushAllTokenQueues(): void {
  for (const queue of activeTokenQueues.values()) {
    queue.flush()
  }
  activeTokenQueues.clear()
}

function flushTokenQueue(id?: string): void {
  if (!id) {
    flushAllTokenQueues()
    return
  }
  const queue = activeTokenQueues.get(id)
  if (queue) {
    queue.flush()
    activeTokenQueues.delete(id)
  }
}

function cancelAllTokenQueues(): void {
  for (const queue of activeTokenQueues.values()) {
    queue.cancel()
  }
  activeTokenQueues.clear()
}

export const useTabletopStore = create<TabletopStore>((set, get) => ({
  sessionId: null,
  state: null,
  messages: [],
  streaming: [],
  isLoading: false,
  isStreaming: false,
  progressText: '',
  error: null,
  notice: null,
  wikiBadge: null,
  lastRollId: null,
  inspector: null,

  loadSession: async (sessionId: string) => {
    cancelAllTokenQueues()
    if (activeController) {
      activeController.abort()
      activeController = null
    }
    set({
      sessionId,
      isLoading: true,
      isStreaming: false,
      streaming: [],
      progressText: '',
      error: null,
      notice: null,
      wikiBadge: null,
      inspector: null,
    })
    try {
      const data = await getSession(sessionId)
      set({
        state: data.state,
        messages: data.messages ?? [],
        isLoading: false,
      })
    } catch (err) {
      set({
        error: err instanceof Error ? err.message : '加载会话失败',
        isLoading: false,
      })
    }
  },

  loadInspector: async () => {
    const { sessionId } = get()
    if (!sessionId) return
    try {
      const data = await getSessionInspector(sessionId)
      set({ inspector: data })
    } catch {
      // 忽略检视面板后台加载错误，保留已有报告
    }
  },

  runAction: async (action: TurnAction) => {
    const { sessionId, isStreaming } = get()
    if (!sessionId || isStreaming) return

    const controller = new AbortController()
    activeController = controller

    set({
      isStreaming: true,
      streaming: [],
      progressText: '',
      error: null,
      notice: null,
    })

    const appendBubbleToken = (id: string, delta: string) => {
      if (!delta) return
      set((s) => {
        const exists = s.streaming.some((b) => b.id === id)
        if (!exists) {
          return {
            streaming: [
              ...s.streaming,
              { id, name: 'DM', kind: 'dm', content: delta },
            ],
          }
        }
        return {
          streaming: s.streaming.map((b) =>
            b.id === id ? { ...b, content: b.content + delta } : b,
          ),
        }
      })
    }

    const handleEvent = (ev: SSEEvent) => {
      switch (ev.type) {
        case 'message_start':
          set((s) => ({
            progressText: '',
            streaming: [
              ...s.streaming.filter((b) => b.id !== ev.id),
              { id: ev.id, name: ev.name, kind: ev.kind, content: '', reasoning: '' },
            ],
          }))
          break
        case 'reasoning':
          set((s) => {
            const exists = s.streaming.some((b) => b.id === ev.id)
            if (!exists) {
              return {
                streaming: [
                  ...s.streaming,
                  { id: ev.id, name: 'DM', kind: 'dm', content: '', reasoning: ev.text },
                ],
              }
            }
            return {
              streaming: s.streaming.map((b) =>
                b.id === ev.id ? { ...b, reasoning: (b.reasoning ?? '') + ev.text } : b,
              ),
            }
          })
          break
        case 'token': {
          const st = get().state
          const smoothEnabled =
            st?.humanizer?.enabled !== false &&
            st?.humanizer?.cowriting?.smooth_streaming !== false
          if (smoothEnabled) {
            const speedMs = st?.humanizer?.cowriting?.smooth_streaming_speed_ms ?? 18
            let queue = activeTokenQueues.get(ev.id)
            if (!queue) {
              queue = new SmoothTokenQueue((chunk) => appendBubbleToken(ev.id, chunk), speedMs)
              activeTokenQueues.set(ev.id, queue)
            } else {
              queue.setSpeed(speedMs)
            }
            queue.enqueue(ev.text)
          } else {
            appendBubbleToken(ev.id, ev.text)
          }
          break
        }
        case 'message':
          flushTokenQueue(ev.message.id)
          set((s) => {
            const msgId = ev.message.id
            const nextStreaming = msgId
              ? s.streaming.filter((b) => b.id !== msgId)
              : s.streaming.length > 0
                ? s.streaming.slice(1)
                : []
            // 避免重复添加同一条 id 消息
            const dup = msgId && s.messages.some((m) => m.id === msgId)
            return {
              streaming: nextStreaming,
              messages: dup
                ? s.messages.map((m) => (m.id === msgId ? ev.message : m))
                : [...s.messages, ev.message],
            }
          })
          break
        case 'check_result': {
          const check: CheckResult = ev.result
          set({ lastRollId: check.request.id })
          break
        }
        case 'check_required':
          set((s) => ({
            state: s.state
              ? { ...s.state, pending_checks: ev.checks, phase: 'awaiting_roll' }
              : s.state,
          }))
          break
        case 'gate_blocked':
          set({ error: ev.message })
          break
        case 'gate_notice':
          set({ notice: ev.message })
          break
        case 'context_inspected':
          set((s) => ({
            state: s.state ? { ...s.state, last_context_report: ev.report } : s.state,
          }))
          break
        case 'validation_report':
          set((s) => {
            const parts: string[] = []
            if (ev.report.corrected_count > 0) parts.push(`纠偏 ${ev.report.corrected_count} 项`)
            if (ev.report.rejected_count > 0) parts.push(`拦截 ${ev.report.rejected_count} 项`)
            if (ev.report.warning_count > 0) parts.push(`提醒 ${ev.report.warning_count} 项`)
            const tip = parts.length > 0 ? `状态校验：${parts.join(' / ')}（详情见右侧「检视」面板）` : s.notice
            return {
              notice: tip,
              state: s.state ? { ...s.state, last_validation_report: ev.report } : s.state,
            }
          })
          break
        case 'adversary_tick': {
          const first = ev.ticks?.[0]
          if (first) {
            const msg = first.public_omen || `「${first.display_name}」态势推进至 ${first.new_progress}/${first.max_segments}`
            set({ notice: `暗流涌动：${msg}` })
          }
          break
        }
        case 'progress':
          set({ progressText: ev.text })
          break
        case 'state':
          set({ state: ev.state })
          break
        case 'wiki_updated':
          set({
            wikiBadge: `Wiki 已自动更新：变更 ${ev.changed} 页 / 删除 ${ev.deleted} 页`,
          })
          break
        case 'error':
          flushAllTokenQueues()
          set({ error: ev.message })
          break
        case 'done':
          flushAllTokenQueues()
          break
      }
    }

    try {
      await streamTurn(sessionId, action, handleEvent, controller.signal)
    } catch (err) {
      flushAllTokenQueues()
      if ((err as { name?: string })?.name !== 'AbortError') {
        set({ error: err instanceof Error ? err.message : '流式请求中断' })
      }
    } finally {
      flushAllTokenQueues()
      if (activeController === controller) {
        activeController = null
      }
      set({
        isStreaming: false,
        streaming: [],
        progressText: '',
      })
    }
  },

  undo: async () => {
    const { sessionId, isStreaming } = get()
    if (!sessionId || isStreaming) return
    set({ error: null })
    try {
      const res = await undoSession(sessionId)
      set({ state: res.state, messages: res.messages })
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '撤销失败' })
    }
  },

  freeRoll: async (notation: string) => {
    const { sessionId } = get()
    if (!sessionId) return
    set({ error: null })
    try {
      const res = await rollDice(sessionId, notation)
      if (res.message) {
        const msg = res.message
        set((s) => ({ messages: [...s.messages, msg] }))
      } else {
        const detail = await getSession(sessionId)
        set({ state: detail.state, messages: detail.messages })
      }
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '掷骰失败' })
    }
  },

  updateSettings: async (patch: SessionPatchRequest) => {
    const { sessionId } = get()
    if (!sessionId) return
    set({ error: null })
    try {
      const res = await patchSession(sessionId, patch)
      const nextState = 'state' in res ? res.state : res
      set({ state: nextState })
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '更新设置失败' })
    }
  },

  controlClock: async (clockId, action) => {
    const { sessionId } = get()
    if (!sessionId) return
    set({ error: null })
    try {
      const res = await controlSessionAdversaryClock(sessionId, clockId, { action, step: 1 })
      set((s) => ({
        state: res.state,
        inspector: s.inspector
          ? {
              ...s.inspector,
              adversary_clocks: res.state.adversary_clocks ?? s.inspector.adversary_clocks,
            }
          : s.inspector,
      }))
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '调整态势时钟失败' })
    }
  },

  controlPacer: async (action, opts) => {
    const { sessionId } = get()
    if (!sessionId) return
    set({ error: null })
    try {
      const res = await controlSessionPacer(sessionId, { action, ...opts })
      set((s) => ({
        state: res.state,
        inspector: s.inspector
          ? {
              ...s.inspector,
              pacer_enabled: res.pacer.enabled,
              local_pacer_enabled: res.state.pacer_enabled,
              pacer: res.pacer,
            }
          : s.inspector,
      }))
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '调整相变节拍器失败' })
    }
  },

  resetTrajectory: async () => {
    const { sessionId } = get()
    if (!sessionId) return
    set({ error: null })
    try {
      const res = await resetSessionTrajectory(sessionId)
      set((s) => ({
        state: res.state,
        notice: '已重置低维状态延迟轨迹，历史节奏惯性已清空。',
        inspector: s.inspector
          ? {
              ...s.inspector,
              observable_trace: [],
              trajectory_strip: '',
            }
          : s.inspector,
      }))
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '重置状态轨迹失败' })
    }
  },

  switchSwipe: async (messageId: string, index: number) => {
    const { sessionId, isStreaming } = get()
    if (!sessionId || isStreaming) return
    set({ error: null })
    try {
      const res = await switchMessageSwipe(sessionId, messageId, index)
      set((s) => ({
        state: res.state,
        messages: s.messages.map((m) => (m.id === messageId ? res.message : m)),
      }))
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '切换备选回复失败' })
    }
  },

  branchSession: async (messageId: string, swipeIndex?: number, title?: string) => {
    const { sessionId, isStreaming } = get()
    if (!sessionId || isStreaming) return null
    set({ error: null })
    try {
      const res = await branchFromMessage(sessionId, {
        message_id: messageId,
        swipe_index: swipeIndex,
        title,
      })
      return res.session_id
    } catch (err) {
      set({ error: err instanceof Error ? err.message : '创建分支会话失败' })
      return null
    }
  },

  refreshSessionState: async () => {
    const { sessionId } = get()
    if (!sessionId) return
    try {
      const detail = await getSession(sessionId)
      set({ state: detail.state, messages: detail.messages ?? [] })
    } catch {
      // 忽略静默刷新失败
    }
  },

  applyHumanizerState: (nextState: PublicSessionState) => {
    set({ state: nextState })
  },

  clearError: () => set({ error: null }),
  clearNotice: () => set({ notice: null }),
  clearWikiBadge: () => set({ wikiBadge: null }),
}))
