import { useCallback, useEffect, useState } from 'react'

import { getModel } from './api/client'
import type { CaptionOptions, ModelInfo } from './api/types'
import { CaptionCard } from './components/CaptionCard'
import { Dropzone } from './components/Dropzone'
import { ErrorBanner } from './components/ErrorBanner'
import { ImageStage } from './components/ImageStage'
import { ModelBadge } from './components/ModelBadge'
import { SettingsPanel } from './components/SettingsPanel'
import { Spinner } from './components/Spinner'
import { useCaption } from './hooks/useCaption'

const INITIAL_OPTIONS: CaptionOptions = { decoder: 'beam', beamWidth: 3, maxLength: 30 }

export default function App() {
  const [options, setOptions] = useState<CaptionOptions>(INITIAL_OPTIONS)
  const [wordIndex, setWordIndex] = useState(0)
  const [model, setModel] = useState<ModelInfo | null>(null)
  const { localPreview, data, status, error, selectFile, rerun } = useCaption()

  useEffect(() => {
    const controller = new AbortController()
    getModel(controller.signal)
      .then(setModel)
      .catch(() => setModel(null))
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!data || data.words.length === 0) {
      setWordIndex(0)
      return
    }
    // The trained attention is nearly flat; default to the word with the most
    // spatial variation so the first overlay is the most informative one.
    let best = 0
    let bestSpan = -1
    data.words.forEach((word, index) => {
      const span = Math.max(...word.attention) - Math.min(...word.attention)
      if (span > bestSpan) {
        bestSpan = span
        best = index
      }
    })
    setWordIndex(best)
  }, [data])

  const handleFile = useCallback(
    (file: File) => {
      selectFile(file, options)
    },
    [selectFile, options],
  )

  return (
    <div className="min-h-screen bg-gray-950 text-white">
      <header className="border-b border-gray-700 bg-gray-900">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-white">Image Captioning</h1>
            <p className="mt-1 text-sm text-gray-300">
              Show, Attend and Tell <span className="px-1 text-gray-500">/</span> ResNet-50 + attention LSTM
            </p>
          </div>
          <ModelBadge model={model} />
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl gap-6 px-4 py-6 lg:grid-cols-[minmax(0,3fr)_minmax(320px,2fr)]">
        <section className="space-y-4">
          <Dropzone onFile={handleFile} disabled={status === 'captioning'} />
          <ImageStage
            previewUrl={localPreview}
            data={data}
            wordIndex={wordIndex}
            onWordIndex={setWordIndex}
          />
        </section>

        <section className="space-y-4">
          <SettingsPanel
            options={options}
            onChange={setOptions}
            onRerun={() => rerun(options)}
            disabled={status === 'captioning'}
            hasFile={Boolean(localPreview)}
          />
          {status === 'captioning' ? <Spinner /> : null}
          {error ? <ErrorBanner error={error} /> : null}
          {data ? (
            <CaptionCard
              caption={data.caption}
              elapsedMs={data.elapsed_ms}
              decoder={data.decoder}
            />
          ) : null}
        </section>
      </main>
    </div>
  )
}
