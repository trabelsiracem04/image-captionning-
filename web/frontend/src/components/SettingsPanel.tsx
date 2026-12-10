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
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <h2 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
        Decoding
      </h2>

      <div className="mb-4 inline-flex rounded-lg bg-slate-100 p-1">
        {DECODERS.map((decoder) => (
          <button
            key={decoder}
            type="button"
            onClick={() => onChange({ ...options, decoder })}
            className={[
              'rounded-md px-3 py-1.5 text-sm font-medium capitalize transition',
              options.decoder === decoder
                ? 'bg-white text-slate-900 shadow'
                : 'text-slate-600 hover:text-slate-900',
            ].join(' ')}
          >
            {decoder}
          </button>
        ))}
      </div>

      <label
        className={[
          'block text-sm text-slate-700',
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
          className="mt-2 w-full accent-slate-900"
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
          className="mt-2 w-full accent-slate-900"
        />
      </label>

      <button
        type="button"
        onClick={onRerun}
        disabled={disabled || !hasFile}
        className="mt-4 w-full rounded-lg bg-slate-900 px-3 py-2 text-sm font-medium text-white transition disabled:cursor-not-allowed disabled:opacity-40"
      >
        Re-run caption
      </button>
    </div>
  )
}
