import type { CaptionOptions, CaptionResponse, HealthResponse, ModelInfo } from './types'

export class ApiError extends Error {
  readonly code: string
  readonly status: number

  constructor(code: string, message: string, status = 0) {
    super(message)
    this.name = 'ApiError'
    this.code = code
    this.status = status
  }
}

async function toApiError(response: Response): Promise<ApiError> {
  try {
    const body = await response.json()
    const detail = body?.error
    if (detail?.code) {
      return new ApiError(detail.code, detail.message ?? 'Request failed', response.status)
    }
  } catch {
    // response was not JSON; fall through to the generic error
  }
  return new ApiError('http_error', `Request failed (${response.status})`, response.status)
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch('/api/health', { signal })
  if (!response.ok) throw await toApiError(response)
  return response.json()
}

export async function getModel(signal?: AbortSignal): Promise<ModelInfo> {
  const response = await fetch('/api/model', { signal })
  if (!response.ok) throw await toApiError(response)
  return response.json()
}

export async function captionImage(
  file: File,
  options: CaptionOptions,
  signal?: AbortSignal,
): Promise<CaptionResponse> {
  const params = new URLSearchParams({
    decoder: options.decoder,
    beam_width: String(options.beamWidth),
    max_length: String(options.maxLength),
  })
  const form = new FormData()
  form.append('file', file)

  let response: Response
  try {
    response = await fetch(`/api/caption?${params.toString()}`, {
      method: 'POST',
      body: form,
      signal,
    })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError('network', 'Cannot reach the server. Is FastAPI running?')
  }

  if (!response.ok) throw await toApiError(response)
  return response.json()
}
