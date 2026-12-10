import type { ModelInfo } from '../api/types'

export function ModelBadge({ model }: { model: ModelInfo | null }) {
  if (!model) {
    return <span className="text-xs text-slate-300">model info unavailable</span>
  }

  const bleu = model.val_bleu1 !== null ? model.val_bleu1.toFixed(3) : '—'
  const epoch = model.epoch ?? '—'
  const device = model.device ?? '—'
  const checkpoint = model.checkpoint ?? '—'
  const vocabSize = model.vocab_size ?? '—'
  const attentionGrid = model.attention_grid ?? '—'
  const decoders = model.decoders ?? []

  // Attention health — gracefully degrade if fields absent
  const entropy = model.entropy !== undefined ? model.entropy.toFixed(2) : 'n/a'
  const ratio = model.ratio_median !== undefined ? model.ratio_median.toFixed(2) : 'n/a'
  const maxWeightMean = model.max_weight_mean !== undefined ? (model.max_weight_mean * 100).toFixed(1) : 'n/a'
  const saturated = model.saturated !== undefined ? (model.saturated * 100).toFixed(0) : 'n/a'
  const beta = model.beta !== undefined ? model.beta.toFixed(2) : 'n/a'

  // Health color classification — high contrast dark theme
  const isHealthy =
    model.entropy !== undefined &&
    model.ratio_median !== undefined &&
    model.max_weight_mean !== undefined &&
    model.entropy <= 3.0 &&
    model.ratio_median >= 3.0 &&
    model.max_weight_mean <= 0.7

  // Status badges — high contrast: green=healthy, amber=partial, red=critical
  const statusClass = isHealthy
    ? 'bg-green-800 text-green-200'
    : model.entropy !== undefined && model.entropy > 3.5
      ? 'bg-red-800 text-red-200'
      : model.ratio_median !== undefined && model.ratio_median < 1.5
        ? 'bg-red-800 text-red-200'
        : model.max_weight_mean !== undefined && model.max_weight_mean > 0.85
          ? 'bg-red-800 text-red-200'
          : 'bg-amber-800 text-amber-200'

  return (
    <div className="space-y-4 p-4 bg-gray-900 rounded-lg border border-gray-700">
      <div className="grid grid-cols-2 gap-3 text-sm">
        <div>
          <span className="text-xs text-gray-300 uppercase tracking-wider">BLEU-1</span>
          <span className="text-xl font-bold text-green-200">{bleu}</span>
        </div>
        <div>
          <span className="text-xs text-gray-300 uppercase tracking-winner">epoch</span>
          <span className="text-xl font-bold">{epoch}</span>
        </div>
        <div>
          <span className="text-xs text-gray-300 uppercase tracking-wider">device</span>
          <span className="text-xl font-bold text-cyan-200">{device}</span>
        </div>
        <div>
          <span className="text-xs text-gray-300 uppercase tracking-winner">checkpoint</span>
          <span className="text-xl font-bold text-yellow-200">{checkpoint}</span>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2 text-xs my-3">
        <div>
          <span className="text-xs text-gray-300 uppercase tracking-wider">vocab</span>
          <span className="text-xl font-bold text-cyan-200">{vocabSize}</span>
        </div>
        <div>
          <span className="text-xs text-gray-300 uppercase tracking-wider">attn grid</span>
          <span className="text-xl font-bold text-cyan-200">{attentionGrid}</span>
        </div>
        <div>
          <span className="text-xs text-gray-300 uppercase tracking-wider">decoders</span>
          <span className="text-xl font-bold text-cyan-200">{decoders.join(', ') || '—'}</span>
        </div>
      </div>

      {/* Attention health sub-section — high contrast dark card */}
      <div className="mt-3 p-3 bg-gray-900 rounded-lg border border-gray-700">
        <span className="text-xs font-medium text-gray-300 uppercase tracking-wider">attention health</span>
        <div className="grid grid-cols-3 gap-2 my-3">
          <div>
            <span className="text-[10px] block text-gray-300">entropy</span>
            <span className={valueClass(isHealthy)} className="font-medium bg-green-800/30 text-green-200 p-1 rounded text-sm">{entropy} nats</span>
          </div>
          <div>
            <span className="text-[10px] block text-gray-300">ratio</span>
            <span className={valueClass(isHealthy)} className="font-medium bg-amber-800/30 text-amber-200 p-1 rounded text-sm">{ratio}</span>
          </div>
          <div>
            <span className="text-[10px] block text-gray-300">maxW</span>
            <span className={valueClass(isHealthy)} className="font-medium bg-red-800/30 text-red-200 p-1 rounded text-sm">{maxWeightMean}%</span>
          </div>
        </div>
        <div className="mt-2 text-xs text-gray-300">
          saturated: {saturated}% · beta: {beta}
        </div>
      </div>
    </div>
  )
}