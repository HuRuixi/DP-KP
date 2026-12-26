import { useCallback, useEffect, useState } from 'react'
import { getSessionHumanizer, patchSessionHumanizer } from '../api/client'
import type {
  HumanizerConfig,
  HumanizerPresetItem,
  HumanizerReport,
  ModelCapabilities,
  PublicSessionState,
  RegexScrubRule,
} from '../api/types'

const ROLE_NORM_OPTIONS: { value: HumanizerConfig['framing']['role_normalization']; label: string }[] = [
  { value: 'standard', label: 'standard（标准多轮）' },
  { value: 'merge', label: 'merge（合并连续同角色）' },
  { value: 'semi', label: 'semi（半严格交替）' },
  { value: 'strict', label: 'strict（严格交替）' },
  { value: 'single_transcript', label: 'single_transcript（单一剧本）' },
]

const SCOPE_LABELS: Record<RegexScrubRule['scope'], string> = {
  prompt_only: '仅提示词',
  display_only: '仅展示层',
  permanent: '永久清洗',
}

const FALLBACK_PRESET_LABELS: Record<string, { label: string; description: string }> = {
  balanced: { label: '均衡叙事', description: '默认反 AI 腔与流畅度平衡' },
  literary_cn: { label: '中文文学', description: '更强文风约束与低模板化表达' },
  gritty_noir: { label: '冷硬黑色', description: '短句克制、去说教、冷峻质感' },
  fast_raw: { label: '高速直出', description: '最小介入、关闭平滑缓冲与自动重骰' },
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === 'object' && !Array.isArray(v)
}

function deepMergeConfig(base: HumanizerConfig, overrides: Record<string, unknown>): HumanizerConfig {
  const clone: Record<string, unknown> = structuredClone(base) as unknown as Record<string, unknown>
  for (const [k, v] of Object.entries(overrides)) {
    if (isPlainObject(v) && isPlainObject(clone[k])) {
      clone[k] = { ...(clone[k] as Record<string, unknown>), ...v }
    } else {
      clone[k] = v
    }
  }
  return clone as unknown as HumanizerConfig
}

function parseNullableNumber(raw: string): number | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  const num = Number(trimmed)
  return Number.isFinite(num) ? num : null
}

function parseNumber(raw: string, fallback: number): number {
  const num = Number(raw)
  return Number.isFinite(num) ? num : fallback
}

function makeRuleId(): string {
  return `custom_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`
}

function validateRegex(pattern: string): string | null {
  if (!pattern.trim()) return '正则表达式不能为空'
  try {
    // 仅作前端语法预检，不实际执行
    new RegExp(pattern)
    return null
  } catch (err) {
    return err instanceof Error ? err.message : '正则表达式语法错误'
  }
}

interface HumanizerPanelProps {
  sessionId: string
  lastReport?: HumanizerReport
  onSaved?: (nextState: PublicSessionState) => void
}

export function HumanizerPanel({ sessionId, lastReport: propReport, onSaved }: HumanizerPanelProps) {
  const [draft, setDraft] = useState<HumanizerConfig | null>(null)
  const [presets, setPresets] = useState<HumanizerPresetItem[]>([])
  const [capabilities, setCapabilities] = useState<ModelCapabilities | null>(null)
  const [defaultRules, setDefaultRules] = useState<RegexScrubRule[]>([])
  const [fetchedReport, setFetchedReport] = useState<HumanizerReport | null>(null)

  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [savedMsg, setSavedMsg] = useState<string | null>(null)
  const [showBuiltins, setShowBuiltins] = useState(false)

  // 新增自定义正则表单状态
  const [newRuleName, setNewRuleName] = useState('')
  const [newRulePattern, setNewRulePattern] = useState('')
  const [newRuleReplacement, setNewRuleReplacement] = useState('')
  const [newRuleScope, setNewRuleScope] = useState<RegexScrubRule['scope']>('prompt_only')
  const [newRuleCaseInsensitive, setNewRuleCaseInsensitive] = useState(true)
  const [newRuleError, setNewRuleError] = useState<string | null>(null)

  const loadConfig = useCallback(async () => {
    if (!sessionId) return
    setLoading(true)
    setError(null)
    try {
      const res = await getSessionHumanizer(sessionId)
      setDraft(res.humanizer)
      setPresets(res.presets ?? [])
      setCapabilities(res.capabilities ?? null)
      setDefaultRules(res.default_regex_rules ?? [])
      setFetchedReport(res.last_report ?? null)
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载润色配置失败')
    } finally {
      setLoading(false)
    }
  }, [sessionId])

  useEffect(() => {
    loadConfig()
  }, [loadConfig])

  const updateDraft = (updater: (prev: HumanizerConfig) => HumanizerConfig, markCustom = true) => {
    setSavedMsg(null)
    setDraft((prev) => {
      if (!prev) return prev
      const next = updater(prev)
      if (markCustom && next.preset !== 'custom') {
        return { ...next, preset: 'custom' }
      }
      return next
    })
  }

  const applyPreset = (presetItem: HumanizerPresetItem) => {
    setSavedMsg(null)
    setDraft((prev) => {
      if (!prev) return prev
      const merged = deepMergeConfig(prev, presetItem.overrides ?? {})
      return {
        ...merged,
        preset: presetItem.id as HumanizerConfig['preset'],
      }
    })
  }

  const handleSave = async () => {
    if (!draft || saving) return
    setSaving(true)
    setError(null)
    setSavedMsg(null)
    try {
      const res = await patchSessionHumanizer(sessionId, {
        ...draft,
        preset: draft.preset,
        patch: draft,
      })
      setDraft(res.humanizer)
      if (res.capabilities) setCapabilities(res.capabilities)
      onSaved?.(res.state)
      setSavedMsg('已保存并生效')
    } catch (err) {
      setError(err instanceof Error ? err.message : '保存润色配置失败')
    } finally {
      setSaving(false)
    }
  }

  const handleAddRule = () => {
    const err = validateRegex(newRulePattern)
    if (err) {
      setNewRuleError(err)
      return
    }
    setNewRuleError(null)
    const rule: RegexScrubRule = {
      id: makeRuleId(),
      name: newRuleName.trim() || '自定义规则',
      pattern: newRulePattern,
      replacement: newRuleReplacement,
      scope: newRuleScope,
      min_depth: 0,
      max_depth: null,
      enabled: true,
      case_insensitive: newRuleCaseInsensitive,
      builtin: false,
    }
    updateDraft((prev) => ({
      ...prev,
      hygiene: {
        ...prev.hygiene,
        custom_regex_rules: [...(prev.hygiene.custom_regex_rules ?? []), rule],
      },
    }))
    setNewRuleName('')
    setNewRulePattern('')
    setNewRuleReplacement('')
  }

  const handleToggleRule = (ruleId: string, enabled: boolean) => {
    updateDraft((prev) => ({
      ...prev,
      hygiene: {
        ...prev.hygiene,
        custom_regex_rules: (prev.hygiene.custom_regex_rules ?? []).map((r) =>
          r.id === ruleId ? { ...r, enabled } : r,
        ),
      },
    }))
  }

  const handleDeleteRule = (ruleId: string) => {
    updateDraft((prev) => ({
      ...prev,
      hygiene: {
        ...prev.hygiene,
        custom_regex_rules: (prev.hygiene.custom_regex_rules ?? []).filter((r) => r.id !== ruleId),
      },
    }))
  }

  const report =
    propReport && Object.keys(propReport).length > 0 ? propReport : fetchedReport ?? propReport

  if (loading && !draft) {
    return (
      <div className="stack" style={{ padding: '16px 4px', alignItems: 'center', fontSize: 12 }}>
        <span className="spinner" />
        <span style={{ color: 'var(--text-muted)' }}>加载润色配置中...</span>
      </div>
    )
  }

  if (!draft) {
    return (
      <div className="stack" style={{ fontSize: 12 }}>
        {error && <div className="alert alert-error">{error}</div>}
        <button type="button" className="btn btn-sm" onClick={loadConfig}>
          重新加载
        </button>
      </div>
    )
  }

  const displayPresets: HumanizerPresetItem[] =
    presets.length > 0
      ? presets
      : Object.entries(FALLBACK_PRESET_LABELS).map(([id, info]) => ({
          id,
          label: info.label,
          description: info.description,
          overrides: {},
        }))

  const capBadges: { label: string; ok: boolean }[] = capabilities
    ? [
        { label: '推理模型', ok: capabilities.is_reasoning_model },
        { label: '支持 Prefill', ok: capabilities.supports_prefill },
        { label: '支持 Min-P', ok: capabilities.supports_min_p },
        { label: '支持 DRY', ok: capabilities.supports_dry },
        { label: '支持 XTC', ok: capabilities.supports_xtc },
      ]
    : []

  const quality = report?.quality
  const wikiTimed = report?.wiki_timed_effects

  return (
    <div className="stack hz-panel">
      {/* 顶部总开关 */}
      <div className="hz-card">
        <div className="row" style={{ justifyContent: 'space-between', gap: 8 }}>
          <label className="checkbox-row" style={{ fontSize: 12.5, fontWeight: 600 }}>
            <input
              type="checkbox"
              checked={draft.enabled}
              onChange={(e) =>
                updateDraft((prev) => ({ ...prev, enabled: e.target.checked }), false)
              }
            />
            <span>启用拟人化 / 反 AI 腔</span>
          </label>
          <button
            type="button"
            className="btn btn-ghost btn-xs"
            disabled={loading}
            onClick={loadConfig}
            title="从服务器重新读取配置"
          >
            刷新
          </button>
        </div>

        {/* 预设卡片 */}
        <div className="hz-preset-grid">
          {displayPresets.map((item) => {
            const active = draft.preset === item.id
            const fallback = FALLBACK_PRESET_LABELS[item.id]
            return (
              <button
                key={item.id}
                type="button"
                className={`hz-preset-card${active ? ' active' : ''}`}
                onClick={() => applyPreset(item)}
              >
                <div className="hz-preset-title">{item.label || fallback?.label || item.id}</div>
                <div className="hz-preset-desc">
                  {item.description || fallback?.description || ''}
                </div>
              </button>
            )
          })}
        </div>
        {draft.preset === 'custom' && (
          <div className="field-hint mono" style={{ fontSize: 10.5 }}>
            当前预设：custom（已自定义微调）
          </div>
        )}
      </div>

      {/* 模型能力徽章 */}
      {capBadges.length > 0 && (
        <div className="hz-card">
          <div className="row" style={{ justifyContent: 'space-between', gap: 6 }}>
            <span className="hz-section-title">模型能力探测</span>
            {capabilities?.provider_hint && (
              <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                {capabilities.provider_hint}
              </span>
            )}
          </div>
          <div className="row-wrap" style={{ gap: 5 }}>
            {capBadges.map((cap) => (
              <span
                key={cap.label}
                className={`badge hz-cap ${cap.ok ? 'hz-cap--on' : 'hz-cap--off'}`}
                title={cap.ok ? `${cap.label}：当前模型支持` : `${cap.label}：当前模型不支持或未探测到`}
              >
                {cap.ok ? '●' : '○'} {cap.label}
                {!cap.ok && <span style={{ opacity: 0.75 }}>·不支持</span>}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* 浮动作者注 (@D) 与语域框架 */}
      <div className="hz-card">
        <span className="hz-section-title">浮动作者注（@D）与框架</span>
        <div className="field" style={{ gap: 4 }}>
          <label className="field-label" style={{ fontSize: 11.5 }}>
            作者注内容（Author&apos;s Note）
          </label>
          <textarea
            className="textarea input-sm"
            style={{ minHeight: 62, fontSize: 11.5 }}
            value={draft.framing.authors_note}
            onChange={(e) =>
              updateDraft((prev) => ({
                ...prev,
                framing: { ...prev.framing, authors_note: e.target.value },
              }))
            }
            placeholder="例如：保持克制的白描质感，少用感叹号与情绪总结..."
          />
        </div>

        <div className="hz-grid-3">
          <div className="field" style={{ gap: 3 }}>
            <label className="field-label" style={{ fontSize: 11 }}>
              深度 @D
            </label>
            <input
              type="number"
              min={0}
              max={12}
              className="input input-sm mono"
              value={draft.framing.authors_note_depth}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  framing: {
                    ...prev.framing,
                    authors_note_depth: Math.max(0, Math.min(12, Math.round(parseNumber(e.target.value, 2)))),
                  },
                }))
              }
            />
          </div>
          <div className="field" style={{ gap: 3 }}>
            <label className="field-label" style={{ fontSize: 11 }}>
              间隔回合
            </label>
            <input
              type="number"
              min={1}
              max={10}
              className="input input-sm mono"
              value={draft.framing.authors_note_interval}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  framing: {
                    ...prev.framing,
                    authors_note_interval: Math.max(1, Math.min(10, Math.round(parseNumber(e.target.value, 1)))),
                  },
                }))
              }
            />
          </div>
          <div className="field" style={{ gap: 3 }}>
            <label className="field-label" style={{ fontSize: 11 }}>
              注入角色
            </label>
            <select
              className="select input-sm"
              value={draft.framing.authors_note_role}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  framing: {
                    ...prev.framing,
                    authors_note_role: e.target.value as 'system' | 'user',
                  },
                }))
              }
            >
              <option value="system">system</option>
              <option value="user">user</option>
            </select>
          </div>
        </div>

        <label className="checkbox-row" style={{ fontSize: 11.5 }}>
          <input
            type="checkbox"
            checked={draft.framing.de_assistant_prose}
            onChange={(e) =>
              updateDraft((prev) => ({
                ...prev,
                framing: { ...prev.framing, de_assistant_prose: e.target.checked },
              }))
            }
          />
          <span>去助手腔（抑制总结/说教/免责声明）</span>
        </label>

        <div className="field" style={{ gap: 3 }}>
          <label className="field-label" style={{ fontSize: 11 }}>
            角色序列规范化
          </label>
          <select
            className="select input-sm"
            value={draft.framing.role_normalization}
            onChange={(e) =>
              updateDraft((prev) => ({
                ...prev,
                framing: {
                  ...prev.framing,
                  role_normalization: e.target.value as HumanizerConfig['framing']['role_normalization'],
                },
              }))
            }
          >
            {ROLE_NORM_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        <div className="field" style={{ gap: 3 }}>
          <label className="field-label" style={{ fontSize: 11 }}>
            边界提示（Boundary Nudge）
          </label>
          <input
            className="input input-sm"
            value={draft.framing.boundary_nudge}
            onChange={(e) =>
              updateDraft((prev) => ({
                ...prev,
                framing: { ...prev.framing, boundary_nudge: e.target.value },
              }))
            }
            placeholder="可选：紧贴最新输入前的轻量衔接提示"
          />
        </div>
      </div>

      {/* 采样参数 */}
      <div className="hz-card">
        <span className="hz-section-title">采样参数（Layer 1）</span>
        <div className="hz-grid-2">
          <div className="field" style={{ gap: 3 }}>
            <label className="field-label" style={{ fontSize: 11 }}>
              <span>Temperature</span>
              <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                {draft.sampling.temperature ?? '默认'}
              </span>
            </label>
            <input
              type="number"
              step="0.05"
              min={0}
              max={2}
              className="input input-sm mono"
              placeholder="默认"
              value={draft.sampling.temperature ?? ''}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  sampling: { ...prev.sampling, temperature: parseNullableNumber(e.target.value) },
                }))
              }
            />
          </div>

          <div
            className="field"
            style={{ gap: 3, opacity: capabilities && !capabilities.supports_min_p ? 0.6 : 1 }}
          >
            <label className="field-label" style={{ fontSize: 11 }}>
              <span>Min-P</span>
              {capabilities && !capabilities.supports_min_p && (
                <span style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>不支持</span>
              )}
            </label>
            <input
              type="number"
              step="0.01"
              min={0}
              max={1}
              className="input input-sm mono"
              placeholder="默认"
              value={draft.sampling.min_p ?? ''}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  sampling: { ...prev.sampling, min_p: parseNullableNumber(e.target.value) },
                }))
              }
            />
          </div>

          <div
            className="field"
            style={{ gap: 3, opacity: capabilities && !capabilities.supports_dry ? 0.6 : 1 }}
          >
            <label className="field-label" style={{ fontSize: 11 }}>
              <span>DRY 惩罚</span>
              {capabilities && !capabilities.supports_dry && (
                <span style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>不支持</span>
              )}
            </label>
            <input
              type="number"
              step="0.1"
              min={0}
              max={5}
              className="input input-sm mono"
              value={draft.sampling.dry_multiplier}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  sampling: {
                    ...prev.sampling,
                    dry_multiplier: Math.max(0, parseNumber(e.target.value, 0)),
                  },
                }))
              }
            />
          </div>

          <div
            className="field"
            style={{ gap: 3, opacity: capabilities && !capabilities.supports_xtc ? 0.6 : 1 }}
          >
            <label className="field-label" style={{ fontSize: 11 }}>
              <span>XTC 概率</span>
              {capabilities && !capabilities.supports_xtc && (
                <span style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>不支持</span>
              )}
            </label>
            <input
              type="number"
              step="0.05"
              min={0}
              max={1}
              className="input input-sm mono"
              value={draft.sampling.xtc_probability}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  sampling: {
                    ...prev.sampling,
                    xtc_probability: Math.max(0, Math.min(1, parseNumber(e.target.value, 0))),
                  },
                }))
              }
            />
          </div>

          <div
            className="field"
            style={{
              gap: 3,
              gridColumn: '1 / -1',
              opacity: capabilities && !capabilities.supports_frequency_penalty ? 0.6 : 1,
            }}
          >
            <label className="field-label" style={{ fontSize: 11 }}>
              <span>Frequency Penalty</span>
              {capabilities && !capabilities.supports_frequency_penalty && (
                <span style={{ fontSize: 9.5, color: 'var(--text-muted)' }}>不支持</span>
              )}
            </label>
            <input
              type="number"
              step="0.05"
              min={-2}
              max={2}
              className="input input-sm mono"
              placeholder="默认"
              value={draft.sampling.frequency_penalty ?? ''}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  sampling: {
                    ...prev.sampling,
                    frequency_penalty: parseNullableNumber(e.target.value),
                  },
                }))
              }
            />
          </div>
        </div>
      </div>

      {/* 反 AI 腔正则清洗规则 */}
      <div className="hz-card">
        <div className="row" style={{ justifyContent: 'space-between', gap: 6 }}>
          <span className="hz-section-title">反 AI 腔正则清洗</span>
          <label className="checkbox-row" style={{ fontSize: 11 }}>
            <input
              type="checkbox"
              checked={draft.hygiene.anti_slop_regex_enabled}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  hygiene: { ...prev.hygiene, anti_slop_regex_enabled: e.target.checked },
                }))
              }
            />
            <span>启用</span>
          </label>
        </div>

        {/* 内置规则预览 */}
        {defaultRules.length > 0 && (
          <div>
            <button
              type="button"
              className="btn btn-ghost btn-xs"
              style={{ padding: '0 4px', fontSize: 11 }}
              onClick={() => setShowBuiltins((v) => !v)}
            >
              {showBuiltins
                ? `▾ 收起内置规则（${defaultRules.length}）`
                : `▸ 查看内置规则（${defaultRules.length}，只读）`}
            </button>
            {showBuiltins && (
              <div className="stack" style={{ gap: 4, marginTop: 6 }}>
                {defaultRules.map((rule) => (
                  <div key={rule.id} className="hz-rule-item hz-rule-item--builtin">
                    <div className="row" style={{ justifyContent: 'space-between', gap: 4 }}>
                      <strong style={{ fontSize: 11 }}>{rule.name}</strong>
                      <span className="badge" style={{ fontSize: 9.5, padding: '0 5px' }}>
                        {SCOPE_LABELS[rule.scope] ?? rule.scope}
                      </span>
                    </div>
                    <div className="mono hz-rule-pattern">/{rule.pattern}/</div>
                    {rule.replacement && (
                      <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                        → {rule.replacement}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* 自定义规则列表 */}
        {(draft.hygiene.custom_regex_rules ?? []).length > 0 && (
          <div className="stack" style={{ gap: 4 }}>
            {(draft.hygiene.custom_regex_rules ?? []).map((rule) => (
              <div key={rule.id} className="hz-rule-item">
                <div className="row" style={{ justifyContent: 'space-between', gap: 4 }}>
                  <label className="checkbox-row" style={{ fontSize: 11, minWidth: 0 }}>
                    <input
                      type="checkbox"
                      checked={rule.enabled}
                      onChange={(e) => handleToggleRule(rule.id, e.target.checked)}
                    />
                    <strong style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {rule.name}
                    </strong>
                  </label>
                  <div className="row" style={{ gap: 4, flexShrink: 0 }}>
                    <span className="badge" style={{ fontSize: 9.5, padding: '0 5px' }}>
                      {SCOPE_LABELS[rule.scope] ?? rule.scope}
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      style={{ padding: '0 4px', fontSize: 10.5 }}
                      onClick={() => handleDeleteRule(rule.id)}
                      title="删除规则"
                    >
                      ✕
                    </button>
                  </div>
                </div>
                <div className="mono hz-rule-pattern">
                  /{rule.pattern}/{rule.case_insensitive ? 'i' : ''}
                </div>
                <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                  替换：{rule.replacement || '（删除匹配）'}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* 新增自定义规则 */}
        <div className="stack" style={{ gap: 5, paddingTop: 4, borderTop: '1px solid var(--border-subtle)' }}>
          <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>新增自定义正则规则</div>
          <div className="hz-grid-2">
            <input
              className="input input-sm"
              placeholder="规则名称"
              value={newRuleName}
              onChange={(e) => setNewRuleName(e.target.value)}
            />
            <select
              className="select input-sm"
              value={newRuleScope}
              onChange={(e) => setNewRuleScope(e.target.value as RegexScrubRule['scope'])}
            >
              <option value="prompt_only">仅提示词</option>
              <option value="display_only">仅展示层</option>
              <option value="permanent">永久清洗</option>
            </select>
          </div>
          <input
            className="input input-sm mono"
            placeholder="正则表达式（如：不禁|空气仿佛凝固）"
            value={newRulePattern}
            onChange={(e) => {
              setNewRulePattern(e.target.value)
              if (newRuleError) setNewRuleError(null)
            }}
          />
          <div className="row" style={{ gap: 4 }}>
            <input
              className="input input-sm"
              placeholder="替换为（留空即移除）"
              value={newRuleReplacement}
              onChange={(e) => setNewRuleReplacement(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleAddRule}
              disabled={!newRulePattern.trim()}
            >
              添加
            </button>
          </div>
          <label className="checkbox-row" style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>
            <input
              type="checkbox"
              checked={newRuleCaseInsensitive}
              onChange={(e) => setNewRuleCaseInsensitive(e.target.checked)}
            />
            <span>忽略大小写（i）</span>
          </label>
          {newRuleError && (
            <div style={{ fontSize: 11, color: '#fca5a5' }}>{newRuleError}</div>
          )}
        </div>
      </div>

      {/* 共创与节奏 */}
      <div className="hz-card">
        <span className="hz-section-title">共创重试与流式节奏</span>
        <label className="checkbox-row" style={{ fontSize: 11.5 }}>
          <input
            type="checkbox"
            checked={draft.cowriting.auto_swipe_enabled}
            onChange={(e) =>
              updateDraft((prev) => ({
                ...prev,
                cowriting: { ...prev.cowriting, auto_swipe_enabled: e.target.checked },
              }))
            }
          />
          <span>质量不达标时自动重骰（Auto-Swipe）</span>
        </label>

        <div className="hz-grid-2">
          <div className="field" style={{ gap: 3 }}>
            <label className="field-label" style={{ fontSize: 11 }}>
              最短字数阈值
            </label>
            <input
              type="number"
              min={0}
              max={500}
              className="input input-sm mono"
              value={draft.cowriting.auto_swipe_min_chars}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  cowriting: {
                    ...prev.cowriting,
                    auto_swipe_min_chars: Math.max(0, Math.min(500, Math.round(parseNumber(e.target.value, 0)))),
                  },
                }))
              }
            />
          </div>
          <div className="field" style={{ gap: 3 }}>
            <label className="field-label" style={{ fontSize: 11 }}>
              最多重试次数
            </label>
            <input
              type="number"
              min={0}
              max={3}
              className="input input-sm mono"
              value={draft.cowriting.auto_swipe_max_retries}
              onChange={(e) =>
                updateDraft((prev) => ({
                  ...prev,
                  cowriting: {
                    ...prev.cowriting,
                    auto_swipe_max_retries: Math.max(0, Math.min(3, Math.round(parseNumber(e.target.value, 1)))),
                  },
                }))
              }
            />
          </div>
        </div>

        <label className="checkbox-row" style={{ fontSize: 11.5 }}>
          <input
            type="checkbox"
            checked={draft.cowriting.smooth_streaming}
            onChange={(e) =>
              updateDraft((prev) => ({
                ...prev,
                cowriting: { ...prev.cowriting, smooth_streaming: e.target.checked },
              }))
            }
          />
          <span>标点感知平滑流式输出</span>
        </label>

        <div className="field" style={{ gap: 3 }}>
          <label className="field-label" style={{ fontSize: 11 }}>
            <span>单字基础间隔（ms）</span>
            <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
              {draft.cowriting.smooth_streaming_speed_ms} ms
            </span>
          </label>
          <input
            type="range"
            min={0}
            max={60}
            step={2}
            value={draft.cowriting.smooth_streaming_speed_ms}
            onChange={(e) =>
              updateDraft((prev) => ({
                ...prev,
                cowriting: {
                  ...prev.cowriting,
                  smooth_streaming_speed_ms: Math.max(0, Math.round(parseNumber(e.target.value, 18))),
                },
              }))
            }
            style={{ accentColor: 'var(--accent)', width: '100%' }}
          />
          <div className="field-hint" style={{ fontSize: 10 }}>
            逗号/换行 8× · 句号/问叹 16× · 后台标签页或 0ms 时瞬时刷出
          </div>
        </div>
      </div>

      {/* 保存按钮与反馈 */}
      <div className="stack" style={{ gap: 6 }}>
        {error && (
          <div className="alert alert-error" style={{ padding: '6px 10px', fontSize: 11.5 }}>
            <span>{error}</span>
          </div>
        )}
        {savedMsg && (
          <div className="alert alert-success" style={{ padding: '6px 10px', fontSize: 11.5 }}>
            <span>✓ {savedMsg}</span>
          </div>
        )}
        <button
          type="button"
          className="btn btn-primary btn-sm"
          style={{ width: '100%' }}
          disabled={saving}
          onClick={handleSave}
        >
          {saving ? (
            <>
              <span className="spinner" /> 保存中...
            </>
          ) : (
            '保存润色配置'
          )}
        </button>
      </div>

      {/* 最近回合遥测摘要 */}
      <div className="hz-card">
        <span className="hz-section-title">最近回合遥测（Telemetry）</span>
        {!report || Object.keys(report).length === 0 ? (
          <div className="field-hint">发送一次回合后将显示润色与清洗报告。</div>
        ) : (
          <div className="stack" style={{ gap: 6, fontSize: 11 }}>
            <div className="row-wrap" style={{ gap: 5 }}>
              {quality && (
                <span
                  className={`badge ${quality.passed ? 'badge-success' : 'badge-warning'}`}
                  style={{ fontSize: 10 }}
                >
                  {quality.passed ? '✓ 质检通过' : '⚠ 未达标'}
                  {typeof quality.score === 'number' ? ` · ${quality.score.toFixed(2)}` : ''}
                </span>
              )}
              {typeof report.auto_swipe_attempts === 'number' && (
                <span className="badge mono" style={{ fontSize: 10 }}>
                  重骰 {report.auto_swipe_attempts} 次
                </span>
              )}
              {typeof report.scrubbed_history_count === 'number' && (
                <span className="badge mono" style={{ fontSize: 10 }}>
                  清洗历史 {report.scrubbed_history_count} 条
                </span>
              )}
              {report.authors_note_applied && (
                <span className="badge badge-info mono" style={{ fontSize: 10 }}>
                  @D{report.authors_note_depth ?? draft.framing.authors_note_depth}
                </span>
              )}
              {report.role_normalization && (
                <span className="badge mono" style={{ fontSize: 10 }}>
                  {report.role_normalization}
                </span>
              )}
            </div>

            {quality?.reason && (
              <div style={{ color: 'var(--text-secondary)' }}>质检说明：{quality.reason}</div>
            )}

            {quality?.slop_hits && quality.slop_hits.length > 0 && (
              <div style={{ color: '#fcd34d' }}>
                命中 AI 腔：{quality.slop_hits.join('、')}
              </div>
            )}

            {report.sanitized_steps && report.sanitized_steps.length > 0 && (
              <div style={{ color: 'var(--text-secondary)' }}>
                清洗步骤：
                <span className="mono">{report.sanitized_steps.join(' → ')}</span>
              </div>
            )}

            {wikiTimed &&
              ((wikiTimed.sticky?.length ?? 0) > 0 ||
                (wikiTimed.cooldown?.length ?? 0) > 0 ||
                (wikiTimed.new?.length ?? 0) > 0) && (
                <div className="stack" style={{ gap: 2, color: 'var(--text-secondary)' }}>
                  {(wikiTimed.sticky?.length ?? 0) > 0 && (
                    <div>Wiki 粘滞：{wikiTimed.sticky!.join('、')}</div>
                  )}
                  {(wikiTimed.cooldown?.length ?? 0) > 0 && (
                    <div>Wiki 冷却：{wikiTimed.cooldown!.join('、')}</div>
                  )}
                  {(wikiTimed.new?.length ?? 0) > 0 && (
                    <div>Wiki 新增：{wikiTimed.new!.join('、')}</div>
                  )}
                </div>
              )}
          </div>
        )}
      </div>
    </div>
  )
}
