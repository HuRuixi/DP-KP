/* ==================== REST 与 POST SSE 客户端 ==================== */

import type {
  BudgetValidationResult,
  CharacterCard,
  CharacterSheet,
  CreateAssetRequest,
  CreatePresetWikiRequest,
  CreateSessionRequest,
  CreateSessionResponse,
  DiceRollResponse,
  ExperimentalFeatures,
  GameClockSummary,
  HealthResponse,
  HumanizerConfig,
  HumanizerPresetsResponse,
  LLMSettings,
  LLMSettingsUpdate,
  ModelCapabilities,
  ModuleDetail,
  ModuleSummary,
  PatchGameClockRequest,
  PhasePacerPublicState,
  PresetWikiSummary,
  PublicAdversaryClock,
  RoleTemplateSummary,
  RulesetInfo,
  SSEEvent,
  SessionAssetsResponse,
  SessionDetailResponse,
  SessionHumanizerResponse,
  SessionInspectorResponse,
  SessionPatchRequest,
  SessionSummary,
  TerminalAssistantTurn,
  TerminalDashboard,
  TodoItem,
  TrackedAsset,
  TurnAction,
  UndoResponse,
  UnifiedCharacterImportResponse,
  UpdateAssetRequest,
  WikiExportResponse,
  WikiMaintainResponse,
  WikiPage,
  WikiResponse,
} from './types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (init?.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const resp = await fetch(path, { ...init, headers })
  if (!resp.ok) {
    let message = `请求失败 (${resp.status})`
    try {
      const data = await resp.json()
      if (typeof data?.detail === 'string') message = data.detail
      else if (typeof data?.message === 'string') message = data.message
      else if (typeof data?.error === 'string') message = data.error
    } catch {
      const text = await resp.text().catch(() => '')
      if (text) message = text.slice(0, 240)
    }
    throw new ApiError(resp.status, message)
  }
  if (resp.status === 204) return undefined as T
  return (await resp.json()) as T
}

/* ---------- 平台健康与 LLM 设置 ---------- */

export const getHealth = () => request<HealthResponse>('/api/health')

export const getLLMSettings = () => request<LLMSettings>('/api/settings/llm')

export const updateLLMSettings = (body: LLMSettingsUpdate) =>
  request<LLMSettings>('/api/settings/llm', {
    method: 'PUT',
    body: JSON.stringify(body),
  })

export const getExperimentalFeatures = () =>
  request<ExperimentalFeatures>('/api/settings/features')

export const updateExperimentalFeatures = (body: Partial<ExperimentalFeatures>) =>
  request<ExperimentalFeatures>('/api/settings/features', {
    method: 'PUT',
    body: JSON.stringify(body),
  })

/* ---------- 规则集与建卡 ---------- */

export const listRulesets = () => request<RulesetInfo[]>('/api/rulesets')

export const randomSheet = (rulesetId: string, name: string) =>
  request<CharacterSheet>(`/api/rulesets/${encodeURIComponent(rulesetId)}/sheet/random`, {
    method: 'POST',
    body: JSON.stringify({ name }),
  })

export const listRulesetTemplates = (rulesetId: string) =>
  request<RoleTemplateSummary[]>(`/api/rulesets/${encodeURIComponent(rulesetId)}/templates`)

export const createSheetFromTemplate = (
  rulesetId: string,
  body: { role_id: string; name?: string },
) =>
  request<CharacterSheet>(`/api/rulesets/${encodeURIComponent(rulesetId)}/sheet/template`, {
    method: 'POST',
    body: JSON.stringify(body),
  })

export const validateRulesetSheet = (
  rulesetId: string,
  sheet: CharacterSheet,
  mode: 'lite' | 'standard' = 'lite',
) =>
  request<BudgetValidationResult>(`/api/rulesets/${encodeURIComponent(rulesetId)}/sheet/validate`, {
    method: 'POST',
    body: JSON.stringify({ sheet, mode }),
  })

/* ---------- 原创模组 ---------- */

export const listModules = () => request<ModuleSummary[]>('/api/modules')

export const getModule = (moduleId: string) =>
  request<ModuleDetail>(`/api/modules/${encodeURIComponent(moduleId)}`)

/* ---------- 会话管理 ---------- */

export const listSessions = () => request<SessionSummary[]>('/api/sessions')

export const createSession = (body: CreateSessionRequest) =>
  request<CreateSessionResponse>('/api/sessions', {
    method: 'POST',
    body: JSON.stringify(body),
  })

export const getSession = (sessionId: string) =>
  request<SessionDetailResponse>(`/api/sessions/${encodeURIComponent(sessionId)}`)

export const patchSession = (sessionId: string, body: SessionPatchRequest) =>
  request<{ state: SessionDetailResponse['state'] } | SessionDetailResponse['state']>(
    `/api/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify(body),
    },
  )

export const deleteSession = (sessionId: string) =>
  request<{ ok: boolean }>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  })

export const undoSession = (sessionId: string) =>
  request<UndoResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/undo`, {
    method: 'POST',
  })

export const getSessionInspector = (sessionId: string) =>
  request<SessionInspectorResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/inspector`)

export const controlSessionAdversaryClock = (
  sessionId: string,
  clockId: string,
  body: { action: 'pause' | 'resume' | 'rewind' | 'advance' | 'resolve'; step?: number },
) =>
  request<{ clock: PublicAdversaryClock; state: SessionDetailResponse['state'] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/adversary/${encodeURIComponent(clockId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify(body),
    },
  )

export const resetSessionTrajectory = (sessionId: string) =>
  request<{ ok: boolean; state: SessionDetailResponse['state'] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/trajectory/reset`,
    { method: 'POST' },
  )

export const controlSessionPacer = (
  sessionId: string,
  body: { action: 'enable' | 'disable' | 'adjust' | 'set' | 'reset'; delta?: number; value?: number | null },
) =>
  request<{ pacer: PhasePacerPublicState; state: SessionDetailResponse['state'] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/pacer`,
    {
      method: 'PATCH',
      body: JSON.stringify(body),
    },
  )

export const rollDice = (sessionId: string, notation: string) =>
  request<DiceRollResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/dice`, {
    method: 'POST',
    body: JSON.stringify({ notation }),
  })

/* ---------- 拟人化润色 / Swipe / 分支 ---------- */

export const getHumanizerPresets = () =>
  request<HumanizerPresetsResponse>('/api/sessions/humanizer/presets')

export const getSessionHumanizer = (sessionId: string) =>
  request<SessionHumanizerResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/humanizer`,
  )

export const patchSessionHumanizer = (
  sessionId: string,
  body: { preset?: string; patch?: Partial<HumanizerConfig> } & Partial<HumanizerConfig>,
) =>
  request<{
    humanizer: HumanizerConfig
    state: SessionDetailResponse['state']
    capabilities: ModelCapabilities
  }>(`/api/sessions/${encodeURIComponent(sessionId)}/humanizer`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  })

export const switchMessageSwipe = (
  sessionId: string,
  messageId: string,
  index: number,
) =>
  request<{ message: SessionDetailResponse['messages'][number]; state: SessionDetailResponse['state'] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(messageId)}/swipe`,
    {
      method: 'POST',
      body: JSON.stringify({ index }),
    },
  )

export const branchFromMessage = (
  sessionId: string,
  body: { message_id: string; swipe_index?: number; title?: string },
) =>
  request<{
    session_id: string
    state: SessionDetailResponse['state']
    messages: SessionDetailResponse['messages']
  }>(`/api/sessions/${encodeURIComponent(sessionId)}/branch`, {
    method: 'POST',
    body: JSON.stringify(body),
  })

/* ---------- 重要资产台账、统一游戏时钟与个人终端 ---------- */

export const getSessionAssets = (sessionId: string) =>
  request<SessionAssetsResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/assets`)

export const createSessionAsset = (sessionId: string, body: CreateAssetRequest) =>
  request<{ asset: TrackedAsset; assets: TrackedAsset[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/assets`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  )

export const updateSessionAsset = (
  sessionId: string,
  assetId: string,
  body: UpdateAssetRequest,
) =>
  request<{ asset: TrackedAsset; assets: TrackedAsset[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/assets/${encodeURIComponent(assetId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify(body),
    },
  )

export const deleteSessionAsset = (sessionId: string, assetId: string) =>
  request<{ ok: boolean; assets: TrackedAsset[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/assets/${encodeURIComponent(assetId)}`,
    { method: 'DELETE' },
  )

export const getSessionClock = (sessionId: string) =>
  request<GameClockSummary>(`/api/sessions/${encodeURIComponent(sessionId)}/clock`)

export const patchSessionClock = (sessionId: string, body: PatchGameClockRequest) =>
  request<GameClockSummary>(`/api/sessions/${encodeURIComponent(sessionId)}/clock`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  })

export const getSessionTerminal = (sessionId: string) =>
  request<TerminalDashboard>(`/api/sessions/${encodeURIComponent(sessionId)}/terminal`)

export const createTerminalTodo = (
  sessionId: string,
  body: { title: string; detail?: string; priority?: 'low' | 'normal' | 'high'; due_minute?: number | null },
) =>
  request<{ todo: TodoItem; todos: TodoItem[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/terminal/todos`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  )

export const updateTerminalTodo = (
  sessionId: string,
  todoId: string,
  body: { title?: string; detail?: string; priority?: 'low' | 'normal' | 'high'; done?: boolean; due_minute?: number | null },
) =>
  request<{ todo: TodoItem; todos: TodoItem[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/terminal/todos/${encodeURIComponent(todoId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify(body),
    },
  )

export const deleteTerminalTodo = (sessionId: string, todoId: string) =>
  request<{ ok: boolean; todos: TodoItem[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/terminal/todos/${encodeURIComponent(todoId)}`,
    { method: 'DELETE' },
  )

export const askTerminalAssistant = (sessionId: string, question: string) =>
  request<{ turn: TerminalAssistantTurn; assistant_history: TerminalAssistantTurn[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/terminal/ask`,
    {
      method: 'POST',
      body: JSON.stringify({ question }),
    },
  )

/* ---------- 会话 Wiki ---------- */

export const getSessionWiki = (sessionId: string) =>
  request<WikiResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/wiki`)

export const updateSessionWikiPage = (
  sessionId: string,
  pageId: string,
  body: Partial<WikiPage>,
) =>
  request<WikiPage>(
    `/api/sessions/${encodeURIComponent(sessionId)}/wiki/pages/${encodeURIComponent(pageId)}`,
    {
      method: 'PUT',
      body: JSON.stringify(body),
    },
  )

export const maintainSessionWiki = (sessionId: string) =>
  request<WikiMaintainResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/wiki/maintain`, {
    method: 'POST',
  })

export const exportSessionWikiToWork = (
  sessionId: string,
  body: { work_id?: string; title?: string },
) =>
  request<WikiExportResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/wiki/export-to-work`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  )

/* ---------- 角色卡库 ---------- */

export const listCards = () => request<CharacterCard[]>('/api/cards')

export const getCard = (name: string) =>
  request<CharacterCard>(`/api/cards/${encodeURIComponent(name)}`)

export const saveCard = (name: string, card: CharacterCard) =>
  request<CharacterCard>(`/api/cards/${encodeURIComponent(name)}`, {
    method: 'PUT',
    body: JSON.stringify(card),
  })

export const deleteCard = (name: string) =>
  request<{ ok: boolean }>(`/api/cards/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  })

export const importCardFromText = (text: string) =>
  request<CharacterCard>('/api/cards/import', {
    method: 'POST',
    body: JSON.stringify({ text }),
  })

export const forgeCardFromText = (text: string) =>
  request<CharacterCard>('/api/cards/forge', {
    method: 'POST',
    body: JSON.stringify({ text }),
  })

/* ---------- 统一角色库与多格式角色导入 ---------- */

export const listCharacters = (params?: {
  kind?: string
  ruleset?: string
  q?: string
  tag?: string
}) => {
  const sp = new URLSearchParams()
  if (params?.kind && params.kind !== 'all') sp.set('kind', params.kind)
  if (params?.ruleset && params.ruleset !== 'all') sp.set('ruleset', params.ruleset)
  if (params?.q) sp.set('q', params.q)
  if (params?.tag) sp.set('tag', params.tag)
  const qs = sp.toString()
  return request<CharacterCard[]>(qs ? `/api/characters?${qs}` : '/api/characters')
}

export const saveCharacter = (charIdOrName: string, card: CharacterCard) =>
  request<CharacterCard>(`/api/characters/${encodeURIComponent(charIdOrName)}`, {
    method: 'PUT',
    body: JSON.stringify(card),
  })

export const deleteCharacter = (charIdOrName: string) =>
  request<{ ok: boolean }>(`/api/characters/${encodeURIComponent(charIdOrName)}`, {
    method: 'DELETE',
  })

export const importCharactersUnified = (body: {
  content: string
  format?: string
  ruleset?: string
  kind?: string
  save?: boolean
  use_llm?: boolean
  generate_sheet?: boolean
}) =>
  request<UnifiedCharacterImportResponse>('/api/characters/import', {
    method: 'POST',
    body: JSON.stringify(body),
  })

export async function importCharactersFile(params: {
  file: File
  format?: string
  ruleset?: string
  kind?: string
  save?: boolean
  use_llm?: boolean
  generate_sheet?: boolean
}): Promise<UnifiedCharacterImportResponse> {
  const form = new FormData()
  form.append('file', params.file)
  form.append('format', params.format ?? 'auto')
  form.append('ruleset', params.ruleset ?? '')
  form.append('kind', params.kind ?? '')
  form.append('save', String(params.save ?? true))
  form.append('use_llm', String(params.use_llm ?? false))
  form.append('generate_sheet', String(params.generate_sheet ?? false))

  const resp = await fetch('/api/characters/import-file', {
    method: 'POST',
    body: form,
  })
  if (!resp.ok) {
    let message = `文件导入失败 (${resp.status})`
    try {
      const data = await resp.json()
      if (typeof data?.detail === 'string') message = data.detail
    } catch {
      // ignore
    }
    throw new ApiError(resp.status, message)
  }
  return (await resp.json()) as UnifiedCharacterImportResponse
}

export const importCharactersFromSource = (body: {
  source_type: 'module' | 'session' | 'work'
  source_id: string
  save?: boolean
}) =>
  request<UnifiedCharacterImportResponse>('/api/characters/import-from-source', {
    method: 'POST',
    body: JSON.stringify(body),
  })

export const listPresetWikis = (ruleset?: string) =>
  request<PresetWikiSummary[]>(
    ruleset ? `/api/preset-wikis?ruleset=${encodeURIComponent(ruleset)}` : '/api/preset-wikis',
  )

export const createPresetWiki = (body: CreatePresetWikiRequest) =>
  request<PresetWikiSummary>('/api/preset-wikis', {
    method: 'POST',
    body: JSON.stringify(body),
  })

export const deletePresetWiki = (presetId: string) =>
  request<{ ok: boolean }>(`/api/preset-wikis/${encodeURIComponent(presetId)}`, {
    method: 'DELETE',
  })

export const importPresetWikiToSession = (
  sessionId: string,
  body: { preset_wiki_id: string; mode?: 'merge' | 'replace' },
) =>
  request<{
    preset_wiki_id: string
    mode: string
    added: number
    total_pages: number
    version: number
  }>(`/api/sessions/${encodeURIComponent(sessionId)}/wiki/import-preset`, {
    method: 'POST',
    body: JSON.stringify(body),
  })

/* ---------- 可选作品列表（开团时导入作品 wiki，来自 Studio API） ---------- */

export async function listWorksSafe(): Promise<{ id: string; title: string }[]> {
  try {
    const resp = await fetch('/api/studio/works')
    if (!resp.ok) return []
    const data = await resp.json()
    const items = Array.isArray(data) ? data : data?.works ?? []
    return items
      .map((w: Record<string, unknown>) => ({
        id: String(w.work_id ?? w.id ?? ''),
        title: String(w.title ?? w.name ?? w.work_id ?? w.id ?? '未命名作品'),
      }))
      .filter((w: { id: string }) => Boolean(w.id))
  } catch {
    return []
  }
}

/* ---------- fetch + ReadableStream POST SSE 流式客户端 ---------- */

export async function streamTurn(
  sessionId: string,
  action: TurnAction,
  onEvent: (event: SSEEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/turn`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(action),
    signal,
  })

  if (!resp.ok) {
    let message = `回合请求失败 (${resp.status})`
    try {
      const data = await resp.json()
      if (typeof data?.detail === 'string') message = data.detail
      else if (typeof data?.message === 'string') message = data.message
    } catch {
      const text = await resp.text().catch(() => '')
      if (text) message = text.slice(0, 200)
    }
    throw new ApiError(resp.status, message)
  }

  if (!resp.body) {
    throw new ApiError(500, '响应不包含流式内容')
  }

  const reader = resp.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const flushBlock = (block: string) => {
    const lines = block.split('\n')
    const dataLines: string[] = []
    for (const raw of lines) {
      const line = raw.trimEnd()
      if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart())
      }
    }
    if (dataLines.length === 0) return
    const payload = dataLines.join('\n')
    try {
      const parsed = JSON.parse(payload) as SSEEvent
      if (parsed && typeof parsed.type === 'string') {
        onEvent(parsed)
      }
    } catch {
      // 忽略损坏的非 JSON 数据行
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    // 兼容 \r\n\r\n 与 \n\n 事件分隔
    buffer = buffer.replace(/\r\n/g, '\n')
    let sepIndex = buffer.indexOf('\n\n')
    while (sepIndex !== -1) {
      const block = buffer.slice(0, sepIndex)
      buffer = buffer.slice(sepIndex + 2)
      if (block.trim()) flushBlock(block)
      sepIndex = buffer.indexOf('\n\n')
    }
  }

  if (buffer.trim()) {
    flushBlock(buffer)
  }
}
