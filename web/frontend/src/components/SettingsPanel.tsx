import type { CaptionOptions, Decoder } from '../api/types'

interface SettingsPanelProps {
  options: CaptionOptions
  onChange: (next: CaptionOptions) => void
  onRerun: () => void
  disabled: boolean
  hasFile: boolean
}

const DECODERS: Decoder[] = ['greedy', 'beam']

export function SettingsPanel({
  options,
  onChange,
  onRerun,
  disabled,
  hasFile,
}: SettingsPanelProps) {
  return (
    <div className="rounded-xl border border-gray-700 bg-gray-900 p-5 shadow-lg shadow-black/20">
      <h2 className="mb-4 text-sm font-bold uppercase tracking-wider text-white">
        Decoding
      </h2>

      <div className="mb-5 inline-flex rounded-lg border border-gray-600 bg-gray-950 p-1">
        {DECODERS.map((decoder) => (
          <button
            key={decoder}
            type="button"
            onClick={() => onChange({ ...options, decoder })}
            className={[
              'rounded-md px-3 py-1.5 text-sm font-medium capitalize transition',
              options.decoder === decoder
                ? 'bg-cyan-300 text-gray-950 shadow'
                : 'text-gray-200 hover:bg-gray-800 hover:text-white',
            ].join(' ')}
          >
            {decoder}
          </button>
        ))}
      </div>

      <label
        className={[
          'block text-sm font-medium text-gray-100',
          options.decoder === 'greedy' ? 'opacity-40' : '',
        ].join(' ')}
      >
        <span className="flex items-center justify-between">
          <span>Beam width</span>
          <span className="font-medium">{options.beamWidth}</span>
        </span>
        <input
          type="range"
          min={1}
          max={5}
          step={1}
          value={options.beamWidth}
          disabled={options.decoder === 'greedy' || disabled}
          onChange={(event) => onChange({ ...options, beamWidth: Number(event.target.value) })}
          className="mt-2 w-full accent-cyan-300"
        />
      </label>

      <label className="mt-4 block text-sm text-slate-700">
        <span className="flex items-center justify-between">
          <span>Max length</span>
          <span className="font-medium">{options.maxLength}</span>
        </span>
        <input
          type="range"
          min={10}
          max={40}
          step={1}
          value={options.maxLength}
          disabled={disabled}
          onChange={(event) => onChange({ ...options, maxLength: Number(event.target.value) })}
          className="mt-2 w-full accent-cyan-300"
        />
      </label>

      <button
        type="button"
        onClick={onRerun}
        disabled={disabled || !hasFile}
        className="mt-5 w-full rounded-lg border border-cyan-200 bg-cyan-300 px-4 py-2.5 text-sm font-bold text-gray-950 transition hover:bg-cyan-200 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-200 disabled:cursor-not-allowed disabled:border-gray-600 disabled:bg-gray-700 disabled:text-gray-400"
      >
        Re-run caption
      </button>
    </div>
  )
}
