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
    <div className="rounded-xl border border-gray-700 bg-gray-900 p-5 shadow-lg shadow-black/20">
      <div className="mb-3 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-gray-300">
        <span>Generated caption <span className="text-cyan-200">· {decoder}</span></span>
        <span>{Math.round(elapsedMs)} ms</span>
      </div>
      <p className="text-xl font-medium leading-relaxed text-white" aria-live="polite">
        {caption}
      </p>
      <button
        type="button"
        onClick={copy}
        className="mt-4 rounded-md border border-gray-500 px-3 py-1.5 text-sm font-semibold text-cyan-200 transition hover:border-cyan-200 hover:bg-gray-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-200"
      >
        {copied ? 'Copied' : 'Copy caption'}
      </button>
    </div>
  )
}
