import type { ModelInfo } from '../api/types'

export function ModelBadge({ model }: { model: ModelInfo | null }) {
  if (!model) {
    return <span className="text-sm font-medium text-amber-200">Model information unavailable</span>
  }

  const bleu = model.val_bleu1 !== null ? model.val_bleu1.toFixed(3) : '—'

  return (
    <div className="grid grid-cols-2 gap-x-4 gap-y-1 rounded-lg border border-gray-600 bg-gray-950 px-4 py-3 text-xs sm:grid-cols-3">
      <div><span className="text-gray-300">Checkpoint </span><span className="font-semibold text-white">{model.checkpoint}</span></div>
      <div><span className="text-gray-300">Epoch </span><span className="font-semibold text-white">{model.epoch ?? '—'}</span></div>
      <div><span className="text-gray-300">Val BLEU-1 </span><span className="font-bold text-cyan-200">{bleu}</span></div>
      <div><span className="text-gray-300">Device </span><span className="font-semibold text-white">{model.device}</span></div>
      <div><span className="text-gray-300">Vocabulary </span><span className="font-semibold text-white">{model.vocab_size}</span></div>
      <div><span className="text-gray-300">Attention </span><span className="font-semibold text-white">{model.attention_grid}×{model.attention_grid}</span></div>
    </div>
  )
}
