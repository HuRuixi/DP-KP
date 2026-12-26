/* ==================== 标点感知平滑流式输出队列 ==================== */

const COMMA_PAUSE_RE = /[,，、；;\n]/
const SENTENCE_STOP_RE = /[.!?。！？]/

function isDocumentHidden(): boolean {
  return typeof document !== 'undefined' && document.hidden === true
}

function getCharDelayMs(ch: string, baseDelayMs: number): number {
  if (SENTENCE_STOP_RE.test(ch)) return baseDelayMs * 16
  if (COMMA_PAUSE_RE.test(ch)) return baseDelayMs * 8
  return baseDelayMs
}

export class SmoothTokenQueue {
  private queue: string[] = []
  private timer: ReturnType<typeof setTimeout> | null = null
  private baseDelayMs: number
  private onEmit: (text: string) => void

  constructor(onEmit: (text: string) => void, baseDelayMs = 18) {
    this.onEmit = onEmit
    this.baseDelayMs = Number.isFinite(baseDelayMs) ? Math.max(0, baseDelayMs) : 18
  }

  enqueue(chunk: string): void {
    if (!chunk) return
    if (this.baseDelayMs <= 0 || isDocumentHidden()) {
      const pending = this.queue.length > 0 ? this.queue.join('') : ''
      this.clearTimer()
      this.queue = []
      this.onEmit(pending + chunk)
      return
    }
    const chars = Array.from(chunk)
    this.queue.push(...chars)
    if (this.timer === null) {
      this.pump()
    }
  }

  setSpeed(ms: number): void {
    this.baseDelayMs = Number.isFinite(ms) ? Math.max(0, ms) : 18
    if (this.baseDelayMs <= 0 && this.queue.length > 0) {
      this.flush()
    }
  }

  flush(): void {
    this.clearTimer()
    if (this.queue.length === 0) return
    const text = this.queue.join('')
    this.queue = []
    this.onEmit(text)
  }

  cancel(): void {
    this.clearTimer()
    this.queue = []
  }

  private clearTimer(): void {
    if (this.timer !== null) {
      clearTimeout(this.timer)
      this.timer = null
    }
  }

  private pump(): void {
    if (this.queue.length === 0) {
      this.timer = null
      return
    }
    if (this.baseDelayMs <= 0 || isDocumentHidden()) {
      this.flush()
      return
    }
    const ch = this.queue.shift()!
    this.onEmit(ch)
    if (this.queue.length === 0) {
      this.timer = null
      return
    }
    const delay = getCharDelayMs(ch, this.baseDelayMs)
    this.timer = setTimeout(() => {
      this.timer = null
      this.pump()
    }, delay)
  }
}
