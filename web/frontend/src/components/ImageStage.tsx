import type { CaptionResponse } from '../api/types'
import { AttentionHeatmap, attentionStats } from './AttentionHeatmap'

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

  return (
    <div className="space-y-4 rounded-xl border border-gray-700 bg-gray-900 p-4 text-gray-100">
      {src ? (
        <div className="relative mx-auto aspect-square w-full max-w-xl overflow-hidden rounded-xl border border-gray-600 bg-gray-950">
          <img src={src} alt="Image to caption" className="block h-full w-full object-cover" />
          {data && word ? (
            <AttentionHeatmap
              words={data.words}
              grid={data.model.attention_grid}
              wordIndex={wordIndex}
            />
          ) : null}
          {word && stats ? (
            <div className="pointer-events-none absolute inset-x-0 top-0 flex justify-between p-3 text-xs font-semibold">
              <span className="rounded-md bg-black/90 px-3 py-1.5 text-white ring-1 ring-white/60">
                Selected word: {word.token}
              </span>
              <span className="rounded-md bg-black/90 px-3 py-1.5 tabular-nums text-white ring-1 ring-white/60">
                {(stats.min * 100).toFixed(2)}% – {(stats.max * 100).toFixed(2)}%
              </span>
            </div>
          ) : null}
        </div>
      ) : (
        <div className="mx-auto flex aspect-square w-full max-w-xl items-center justify-center rounded-xl border-2 border-dashed border-gray-500 bg-gray-950 text-center text-sm text-gray-300">
          Upload an image to see the caption and attention map.
        </div>
      )}

      {data && data.words.length > 0 ? (
        <div className="mx-auto max-w-xl space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-white">Word-level attention</h2>
            <p className="text-xs text-gray-300">Select a word to inspect its {data.model.attention_grid}×{data.model.attention_grid} map.</p>
          </div>
          <div className="flex flex-wrap gap-2">
            {data.words.map((item, index) => (
              <button
                key={`${item.token}-${index}`}
                type="button"
                onClick={() => onWordIndex(index)}
                aria-pressed={index === wordIndex}
                className={[
                  'rounded-md border px-3 py-1.5 text-sm font-semibold transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-300',
                  index === wordIndex
                    ? 'border-cyan-300 bg-cyan-300 text-gray-950'
                    : 'border-gray-500 bg-gray-800 text-white hover:border-white hover:bg-gray-700',
                ].join(' ')}
              >
                {item.token}
              </button>
            ))}
          </div>
          {stats?.nearUniform ? (
            <p role="status" className="rounded-md border border-amber-300 bg-amber-950 px-3 py-2 text-sm text-amber-100">
              Attention for this word is nearly uniform (max/min {stats.ratio.toFixed(2)}). The overlay is contrast-stretched to expose small differences; it should not be read as a reliable localized gaze.
            </p>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
