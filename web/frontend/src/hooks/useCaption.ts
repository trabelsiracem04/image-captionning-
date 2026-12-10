import { useCallback, useEffect, useRef, useState } from 'react'

import { ApiError, captionImage } from '../api/client'
import type { CaptionOptions, CaptionResponse } from '../api/types'

export type CaptionStatus = 'idle' | 'captioning' | 'success' | 'error'

export function useCaption() {
  const [file, setFile] = useState<File | null>(null)
  const [localPreview, setLocalPreview] = useState<string | null>(null)
  const [data, setData] = useState<CaptionResponse | null>(null)
  const [status, setStatus] = useState<CaptionStatus>('idle')
  const [error, setError] = useState<ApiError | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const urlRef = useRef<string | null>(null)

  const run = useCallback(async (nextFile: File, options: CaptionOptions) => {
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    setStatus('captioning')
    setError(null)

    try {
      const result = await captionImage(nextFile, options, controller.signal)
      if (controller.signal.aborted) return
      setData(result)
      setStatus('success')
    } catch (caught) {
      if (controller.signal.aborted) return
      const apiError =
        caught instanceof ApiError ? caught : new ApiError('unknown', 'Something went wrong.')
      setError(apiError)
      setStatus('error')
    }
  }, [])

  const selectFile = useCallback(
    (nextFile: File, options: CaptionOptions) => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
      const url = URL.createObjectURL(nextFile)
      urlRef.current = url
      setFile(nextFile)
      setLocalPreview(url)
      setData(null)
      void run(nextFile, options)
    },
    [run],
  )

  const rerun = useCallback(
    (options: CaptionOptions) => {
      if (file) void run(file, options)
    },
    [file, run],
  )

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
    }
  }, [])

  return { file, localPreview, data, status, error, selectFile, rerun }
}
