import type { WordAttention } from '../api/types'

interface AttentionHeatmapProps {
  words: WordAttention[]
  grid: number
  wordIndex: number
}

export interface AttentionStats {
  min: number
  max: number
  ratio: number
  nearUniform: boolean
}

export function attentionStats(word: WordAttention | undefined): AttentionStats | null {
  if (!word || word.attention.length === 0) return null
  const min = Math.min(...word.attention)
  const max = Math.max(...word.attention)
  const ratio = max / Math.max(min, 1e-9)
  return { min, max, ratio, nearUniform: ratio < 1.15 }
}

export function AttentionHeatmap({ words, grid, wordIndex }: AttentionHeatmapProps) {
  const word = words[wordIndex]
  if (!word || word.attention.length !== grid * grid) return null

  const min = Math.min(...word.attention)
  const max = Math.max(...word.attention)
  const span = max - min

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-0"
      style={{
        display: 'grid',
        gridTemplateColumns: `repeat(${grid}, 1fr)`,
        gridTemplateRows: `repeat(${grid}, 1fr)`,
      }}
    >
      {word.attention.map((value, index) => {
        // Contrast-stretch relative to this word: the model's attention is very
        // flat, so absolute values would tint the whole image evenly. Keep only
        // the upper part of the range so the overlay stays readable.
        const t = span > 1e-9 ? (value - min) / span : 0
        const cut = 0.72
        const intensity = t <= cut ? 0 : Math.pow((t - cut) / (1 - cut), 1.6)
        return (
          <div
            key={index}
            style={{
              background: `rgba(255, 90, 0, ${(0.72 * intensity).toFixed(3)})`,
              boxShadow: 'inset 0 0 0 0.5px rgba(255, 255, 255, 0.10)',
            }}
          />
        )
      })}
    </div>
  )
}
