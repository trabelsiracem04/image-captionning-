import type { CaptionResponse } from '../api/types'
import { attentionStats, useAttentionHealthClass, attentionHealthStats } from './AttentionHealth'
import type { ModelInfo } from '../api/types'

interface ImageStageProps {
  previewUrl: string | null
  data: CaptionResponse | null
  wordIndex: number
  onWordIndex: (index: number) => void
}

export function ImageStage({ previewUrl, data, wordIndex, onWordIndex }: ImageStageProps) {
  const src = data?.preview ?? previewUrl
  const word = data?.words[wordIndex]
  const stats = attentionStats(word)

  // Model health from /api/model — may be undefined if fetching not done yet
  const modelHealth = data?.model
    ? {
        entropy: data.model.entropy,
        ratio_median: data.model.ratio_median,
        max_weight_mean: data.model.max_weight_mean,
      }
    : undefined

  const healthClass = useAttentionHealthClass(
    modelHealth?.entropy,
    modelHealth?.ratio_median,
    modelHealth?.max_weight_mean
  )

  // Per-word attention min/max/% — high contrast display
  const minPct = (stats.min * 100).toFixed(0)
  const maxPct = (stats.max * 100).toFixed(0)

  return (
    <div className="space-y-4 bg-gray-900 min-h-screen p-4">
      {src ? (
        <div className="relative rounded-2xl border border-gray-700 bg-gray-900 overflow-hidden">
          <img
            src={src}
            alt="Image to caption"
            className="w-full h-64 object-cover"
          />
          {data ? (
            <div className="absolute inset-0 overflow-hidden">
              <div className="fixed inset-0 bg-black/40 backdrop-blur-sm" />
              <AttentionHeatmap
                words={data.words}
                grid={data.model.attention_grid}
                wordIndex={wordIndex}
              />
            </div>
          ) : null}
          {data && word && stats ? (
            <div className="pointer-events-none absolute inset-x-0 top-0 flex justify-between px-3 py-2 text-xs font-medium">
              <span className="bg-green-800/40 text-green-200 px-2 py-0.5 rounded-full backdrop-blur-sm">
                attention: {word.token}
              </span>
              <span className="bg-red-800/40 text-red-200 px-2 py-0.5 rounded-full backdrop-blur-sm">
                {minPct}% – {maxPct}%
              </span>
            </div>
          ) : null}
          {data && word ? (
            <div className="mt-4 p-4 bg-gray-800 rounded-lg border border-gray-600">
              <span className="text-xs font-medium text-gray-300 uppercase tracking-wider">attention health</span>
              {data.model && modelHealth ? (
                <div className="grid grid-cols-3 gap-2 my-3">
                  <div>
                    <span className="text-[10px] block text-gray-300">entropy</span>
                    <span className={valueClass(isHealthy = modelHealth.entropy <= 3.0)} className="font-medium bg-green-800/30 text-green-200 p-1 rounded text-sm">
                      {(modelHealth.entropy ?? 'n/a').toFixed(2)} nats
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] block text-gray-300">ratio</span>
                    <span className={valueClass(modelHealth.ratio_median >= 3.0)} className="font-medium bg-amber-800/30 text-amber-200 p-1 rounded text-sm">
                      {(modelHealth.ratio_median ?? 'n/a').toFixed(2)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] block text-gray-300">maxW</span>
                    <span className={valueClass(modelHealth.max_weight_mean <= 0.7)} className="font-medium bg-red-800/30 text-red-200 p-1 rounded text-sm">
                      {(modelHealth.max_weight_mean ?? 'n/a').toFixed(3)}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-3 gap-1 my-2">
                  <div>
                    <span className="text-[10px] block text-gray-300">entropy</span>
                    <span className="font-medium bg-gray-700/30 text-gray-200 p-1 rounded text-sm">n/a</span>
                  </div>
                  <div>
                    <span className="text-[10px] block text-gray-300">ratio</span>
                    <span className="font-medium bg-gray-700/30 text-gray-200 p-1 rounded text-sm">n/a</span>
                  </div>
                  <div>
                    <span className="text-[10px] block text-gray-300">maxW</span>
                    <span className="font-medium bg-gray-700/30 text-gray-200 p-1 rounded text-sm">n/a</span>
                  </div>
                </div>
              )}
              {stats.nearUniform && modelHealth ? (
                <p className="mt-3 text-xs text-gray-300">
                  This checkpoint&apos;s attention is almost uniform (weights differ by only{' '}
                  {((modelHealth?.ratio_median ?? 1) - 1) * 100).toFixed(1)}%), so the overlay shows subtle relative
                  differences rather than a localized gaze.
                </p>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : (
        <div className="relative h-64 rounded-2xl border border-gray-700 bg-gray-900 flex items-center justify-center text-xs text-gray-300">
          Your image will appear here
        </div>
      )}

      {data && data.words.length > 0 ? (
        <div className="mt-6 flex flex-wrap gap-2">
          <p className="text-xs text-gray-300 uppercase tracking-wider">
            Click a word to see its 7×7 attention grid. Cell color is normalized per word
            (contrast-stretched).
          </p>
          <div className="flex flex-wrap gap-2">
            {data.words.map((word, index) => (
              <button
                key={`${word.token}-${index}`}
                type="button"
                onClick={() => onWordIndex(index)}
                aria-pressed={index === wordIndex}
                className={[
                  'rounded-full px-3 py-1 text-sm transition',
                  'font-medium',
                  index === wordIndex
                    ? 'bg-green-800 text-white'
                    : 'bg-gray-700 text-gray-200 ring-1 ring-gray-400 hover:bg-gray-600',
                ].join(' ')}
              >
                {word.token}
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  )
}

// Helper — value text color based on whether metric is in acceptable range
function valueClass(isOk: boolean): string {
  return isOk ? 'text-green-200' : 'text-red-300'
}