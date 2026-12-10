export type Decoder = 'greedy' | 'beam'

export interface ModelInfo {
  checkpoint: string
  epoch: number | null
  val_bleu1: number | null
  device: string
  vocab_size: number
  attention_grid: number
  decoders: string[]
}

export interface WordAttention {
  token: string
  attention: number[]
}

export interface CaptionResponse {
  caption: string
  words: WordAttention[]
  preview: string
  decoder: Decoder
  beam_width?: number
  max_length: number
  elapsed_ms: number
  model: ModelInfo
}

export interface CaptionOptions {
  decoder: Decoder
  beamWidth: number
  maxLength: number
}

export interface HealthResponse {
  status: string
  model_loaded: boolean
  device: string
}
