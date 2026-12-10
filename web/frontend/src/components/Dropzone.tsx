import { useEffect, useRef, useState } from 'react'

interface DropzoneProps {
  onFile: (file: File) => void
  disabled?: boolean
}

export function Dropzone({ onFile, disabled = false }: DropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  const accept = (files: FileList | null) => {
    const next = files?.[0]
    if (next && next.type.startsWith('image/')) onFile(next)
  }

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const item = Array.from(event.clipboardData?.items ?? []).find((entry) =>
        entry.type.startsWith('image/'),
      )
      const pasted = item?.getAsFile()
      if (pasted) onFile(pasted)
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [onFile])

  return (
    <div
      role="button"
      tabIndex={0}
      aria-label="Upload an image"
      onClick={() => inputRef.current?.click()}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') inputRef.current?.click()
      }}
      onDragOver={(event) => {
        event.preventDefault()
        if (!disabled) setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault()
        setDragging(false)
        if (!disabled) accept(event.dataTransfer.files)
      }}
      className={[
        'flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-8 text-center transition',
        dragging ? 'border-orange-400 bg-orange-50' : 'border-slate-300 bg-white hover:bg-slate-50',
        disabled ? 'pointer-events-none opacity-50' : '',
      ].join(' ')}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="hidden"
        disabled={disabled}
        onChange={(event) => {
          accept(event.target.files)
          event.target.value = ''
        }}
      />
      <span className="text-sm font-medium text-slate-700">Drag &amp; drop an image</span>
      <span className="mt-1 text-xs text-slate-500">or click to browse · paste from clipboard</span>
      <span className="mt-1 text-xs text-slate-400">JPEG · PNG · WebP · max 10 MB</span>
    </div>
  )
}
