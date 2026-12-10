import type { WordAttention } from '../api/types'

// High-contrast health stats — large text, strong colors
export function attentionStats(word: WordAttention | undefined): { min: number; max: number; ratio: number; nearUniform: boolean } | null {
  if (!word || word.attention.length === 0) return null
  const min = Math.min(...word.attention)
  const max = Math.max(...word.attention)
  const ratio = max / Math.max(min, 1e-9)
  return { min, max, ratio, nearUniform: ratio < 1.15 }
}

// Three-metric classification with high-contrast colors
// Colors: green=healthy, amber=partial, red=critical
function healthClass(
  entropy: number | undefined,
  ratio_median: number | undefined,
  max_weight_mean: number | undefined
): string {
  const entropyOk = entropy !== undefined && entropy <= 3.0
  const ratioOk = ratio_median !== undefined && ratio_median >= 3.0
  const maxWOk = max_weight_mean !== undefined && max_weight_mean <= 0.7

  const allOk = entropyOk && ratioOk && maxWOk
  const twoOk = (entropyOk ? 1 : 0) + (ratioOk ? 1 : 0) + (maxWOk ? 1 : 0) >= 2

  if (allOk) return 'bg-green-900 text-green-200'       // solid green on dark
  if (twoOk) return 'bg-amber-900 text-amber-200'       // amber on dark
  return 'bg-red-900 text-red-200'                      // red on dark
}

// High-contrast class for individual value lines
function valueClass(isOk: boolean): string {
  return isOk ? 'text-green-200' : 'text-red-300'
}

export function useAttentionHealthClass(
  entropy: number | undefined,
  ratio_median: number | undefined,
  max_weight_mean: number | undefined
): string {
  const entropyOk = entropy !== undefined && entropy <= 3.0
  const ratioOk = ratio_median !== undefined && ratio_median >= 3.0
  const maxWOk = max_weight_mean !== undefined && max_weight_mean <= 0.7

  const allOk = entropyOk && ratioOk && maxWOk
  const twoOk = (entropyOk ? 1 : 0) + (ratioOk ? 1 : 0) + (maxWOk ? 1 : 0) >= 2

  if (allOk) return 'bg-green-900 text-green-200'
  if (twoOk) return 'bg-amber-900 text-amber-200'
  return 'bg-red-900 text-red-200'
}

export function attentionHealthStats(
  word: WordAttention | undefined,
  modelHealth?: { entropy: number; ratio_median: number; max_weight_mean: number } | null
): { min: number; max: number; ratio: number; nearUniform: boolean; entropy?: number; ratio_median?: number; max_weight_mean?: number } | null {
  if (!word || word.attention.length === 0) return null
  const min = Math.min(...word.attention)
  const max = Math.max(...word.attention)
  const ratio = max / Math.max(min, 1e-9)
  const nearUniform = ratio < 1.15
  return {
    min,
    max,
    ratio,
    nearUniform,
    entropy: modelHealth?.entropy ?? undefined,
    ratio_median: modelHealth?.ratio_median ?? undefined,
    max_weight_mean: modelHealth?.max_weight_mean ?? undefined,
  }
}