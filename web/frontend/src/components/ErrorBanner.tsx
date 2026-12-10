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
      className="rounded-xl border-2 border-red-400 bg-red-950 p-4 text-sm text-red-100"
    >
      <p className="font-medium">Could not caption this image</p>
      <p className="mt-1">{MESSAGES[error.code] ?? error.message}</p>
    </div>
  )
}
