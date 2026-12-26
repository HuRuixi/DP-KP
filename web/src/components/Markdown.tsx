import { useMemo } from 'react'
import { marked } from 'marked'

marked.setOptions({
  breaks: true,
  gfm: true,
})

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

/** Phase 2 展示层只读 Markdown 补全：仅在流式渲染输出时闭合悬空的 ``` / * / "，绝不修改存储原文 */
export function fixMarkdownForDisplay(text: string, streaming: boolean): string {
  if (!text || !streaming) return text

  let inFence = false
  let inInlineCode = false
  let boldOpen = false
  let italicOpen = false
  let quoteOpen = false
  let atLineStart = true

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]

    if (ch === '\\' && i + 1 < text.length) {
      i += 1
      atLineStart = false
      continue
    }

    if (text.startsWith('```', i)) {
      if (!inInlineCode) {
        inFence = !inFence
      }
      i += 2
      atLineStart = false
      continue
    }

    if (inFence) {
      atLineStart = ch === '\n'
      continue
    }

    if (ch === '`') {
      inInlineCode = !inInlineCode
      atLineStart = false
      continue
    }

    if (inInlineCode) {
      atLineStart = ch === '\n'
      continue
    }

    if (ch === '\n') {
      atLineStart = true
      continue
    }

    if (ch === '*' && text[i + 1] === '*') {
      boldOpen = !boldOpen
      i += 1
      atLineStart = false
      continue
    }

    if (ch === '*') {
      // 忽略行首无序列表标记 "* "
      const isBullet = atLineStart && text[i + 1] === ' '
      if (!isBullet) {
        italicOpen = !italicOpen
      }
      atLineStart = false
      continue
    }

    if (ch === '"') {
      quoteOpen = !quoteOpen
      atLineStart = false
      continue
    }

    if (atLineStart && ch !== ' ' && ch !== '\t') {
      atLineStart = false
    }
  }

  let fixed = text
  if (quoteOpen) fixed += '"'
  if (italicOpen) fixed += '*'
  if (boldOpen) fixed += '**'
  if (inInlineCode) fixed += '`'
  if (inFence) fixed += '\n```'
  return fixed
}

/** 轻量消毒：转义危险标签与事件处理器，保留常见 Markdown HTML 输出 */
function renderSafeMarkdown(text: string): string {
  const safeInput = escapeHtml(text)
  const html = marked.parse(safeInput, { async: false }) as string
  return html.replace(/href="javascript:[^"]*"/gi, 'href="#"')
}

interface MarkdownProps {
  text: string
  className?: string
  streaming?: boolean
}

export function Markdown({ text, className = '', streaming = false }: MarkdownProps) {
  const html = useMemo(() => {
    const displayText = fixMarkdownForDisplay(text, streaming)
    return renderSafeMarkdown(displayText)
  }, [text, streaming])
  return (
    <div className={`prose ${className}`}>
      <div dangerouslySetInnerHTML={{ __html: html }} />
      {streaming && <span className="streaming-cursor" aria-hidden="true" />}
    </div>
  )
}
