import type { ApiError } from '../api/client'

const MESSAGES: Record<string, string> = {
  invalid_image: "That file isn't a readable image.",
  image_too_large: 'The image is too large (max 10 MB).',
  model_unavailable: "The model isn't available on the server.",
  network: 'Cannot reach the server — is FastAPI running?',
}

export function ErrorBanner({ error }: { error: ApiError }) {
  return (
    <div
      role="alert"
      className="rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700"
    >
      <p className="font-medium">Could not caption this image</p>
      <p className="mt-1">{MESSAGES[error.code] ?? error.message}</p>
    </div>
  )
}
