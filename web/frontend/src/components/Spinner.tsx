export function Spinner() {
  return (
    <div role="status" className="flex items-center gap-3 rounded-lg border border-cyan-800 bg-gray-900 px-4 py-3 text-sm font-medium text-cyan-100">
      <span className="h-5 w-5 animate-spin rounded-full border-2 border-gray-600 border-t-cyan-300" />
      Captioning…
    </div>
  )
}
