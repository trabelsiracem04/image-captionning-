import { useState } from 'react'

interface CaptionCardProps {
  caption: string
  elapsedMs: number
  decoder: string
}

export function CaptionCard({ caption, elapsedMs, decoder }: CaptionCardProps) {
  const [copied, setCopied] = useState(false)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(caption)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      // clipboard access can be denied; nothing else to do
    }
  }

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
        <span className="uppercase tracking-wide">Caption · {decoder}</span>
        <span>{Math.round(elapsedMs)} ms</span>
      </div>
      <p className="text-lg leading-snug text-slate-900" aria-live="polite">
        {caption}
      </p>
      <button
        type="button"
        onClick={copy}
        className="mt-3 text-sm font-medium text-blue-600 transition hover:text-blue-700"
      >
        {copied ? 'Copied' : 'Copy caption'}
      </button>
    </div>
  )
}
