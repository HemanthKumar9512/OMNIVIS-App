/**
 * OMNIVIS — Scan image analysis panel (experimental, non-diagnostic)
 * Upload an X-ray / MRI / CT / ultrasound image to see measured image features.
 */
import React, { useCallback, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { apiFetch } from '../lib/api'

interface Observation {
  type: string
  label: string
  measurement: string
  level: 'low' | 'medium' | 'high'
  region?: { x: number; y: number; w: number; h: number } | null
}

interface ScanResult {
  estimated_modality: string
  modality_source: string
  observations: Observation[]
  quality: Observation[]
  feature_score: number
  summary: string
  annotated_image: string | null
  inference_ms: number
  disclaimer: string
}

const LEVEL_STYLE: Record<Observation['level'], string> = {
  low: 'bg-emerald-500/10 border-emerald-500/25 text-emerald-300',
  medium: 'bg-amber-500/10 border-amber-500/25 text-amber-300',
  high: 'bg-rose-500/10 border-rose-500/25 text-rose-300',
}
const MODALITIES = ['auto', 'x-ray', 'mri', 'ct_scan', 'ultrasound'] as const

export const MedicalScanPanel: React.FC = () => {
  const { t } = useTranslation()
  const inputRef = useRef<HTMLInputElement>(null)
  const [modality, setModality] = useState<(typeof MODALITIES)[number]>('auto')
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<ScanResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  const lastFile = useRef<File | null>(null)

  const analyze = useCallback(async (file: File, mod: string) => {
    if (!file.type.startsWith('image/')) {
      setError(t('medical.imageOnly'))
      return
    }
    lastFile.current = file
    setPreview((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(file) })
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('scan_type', mod)
      const res = await apiFetch('/api/medical/analyze', { method: 'POST', body: form })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setResult(data as ScanResult)
    } catch (err: any) {
      setError(err?.message || t('medical.failed'))
    } finally {
      setBusy(false)
    }
  }, [t])

  const pick = (file?: File) => { if (file) analyze(file, modality) }

  return (
    <div className="space-y-3 text-white/80">
      <div className="text-[10px] leading-snug rounded-lg border border-amber-500/30 bg-amber-500/10 text-amber-200/90 px-3 py-2">
        ⚠️ {result?.disclaimer || t('medical.disclaimer')}
      </div>

      <div className="flex items-center gap-2">
        <label className="text-[10px] text-white/45">{t('medical.modality')}</label>
        <select value={modality}
          onChange={(e) => {
            const m = e.target.value as (typeof MODALITIES)[number]
            setModality(m)
            if (lastFile.current) analyze(lastFile.current, m)
          }}
          className="flex-1 rounded-lg px-2 py-1 text-xs focus:outline-none">
          {MODALITIES.map((m) => <option key={m} value={m}>{t(`medical.mod.${m}`)}</option>)}
        </select>
      </div>

      <div
        className={`rounded-lg border border-dashed p-3 text-center cursor-pointer transition-colors
          ${dragging ? 'border-teal-400 bg-teal-500/10' : 'border-white/20 hover:border-teal-500/50'}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); pick(e.dataTransfer.files[0]) }}
        onClick={() => inputRef.current?.click()}
      >
        <input ref={inputRef} type="file" accept="image/*" className="hidden"
          onChange={(e) => { pick(e.target.files?.[0]); e.target.value = '' }} />
        {preview || result?.annotated_image ? (
          <img alt="scan" className="mx-auto max-h-56 object-contain rounded"
            src={result?.annotated_image ? `data:image/jpeg;base64,${result.annotated_image}` : preview!} />
        ) : (
          <div className="py-4">
            <div className="text-2xl mb-1">🩻</div>
            <div className="text-[11px] text-white/55">{t('medical.drop')}</div>
            <div className="text-[9px] text-white/25 mt-1">PNG · JPG · WebP</div>
          </div>
        )}
        {busy && <div className="text-[10px] text-teal-300 mt-2 animate-pulse">{t('medical.analyzing')}</div>}
      </div>

      {error && <div className="text-[11px] text-red-300 bg-red-500/10 border border-red-500/20 rounded px-2 py-1">{error}</div>}

      {result && (
        <div className="space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span>
              {t('medical.modalityResult')}: <b className="text-teal-300">{t(`medical.mod.${result.estimated_modality}`, { defaultValue: result.estimated_modality })}</b>
              <span className="text-white/35"> ({result.modality_source})</span>
            </span>
            <span className="font-mono text-white/35">{result.inference_ms.toFixed(0)} ms</span>
          </div>

          <div>
            <div className="flex justify-between text-[10px] text-white/45 mb-1">
              <span>{t('medical.featureScore')}</span><span className="font-mono">{(result.feature_score * 100).toFixed(0)}%</span>
            </div>
            <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
              <div className="h-full bg-gradient-to-r from-teal-500 to-amber-400" style={{ width: `${Math.min(100, result.feature_score * 100)}%` }} />
            </div>
          </div>

          <p className="text-[11px] text-white/60">{result.summary}</p>

          {result.observations.length > 0 && (
            <div className="space-y-1">
              <div className="text-[10px] uppercase tracking-wider text-white/40">{t('medical.observations')}</div>
              {(() => {
                let n = 0
                return result.observations.map((o, i) => (
                  <div key={i} className={`flex items-center gap-2 rounded-lg border px-2 py-1 text-[11px] ${LEVEL_STYLE[o.level]}`}>
                    {o.region ? <span className="w-4 text-center font-bold">{++n}</span> : <span className="w-4 text-center opacity-50">·</span>}
                    <span className="flex-1">{o.label}</span>
                    {o.measurement && <span className="font-mono text-[10px] opacity-75">{o.measurement}</span>}
                  </div>
                ))
              })()}
            </div>
          )}

          {result.quality.length > 0 && (
            <div className="space-y-1">
              <div className="text-[10px] uppercase tracking-wider text-white/40">{t('medical.quality')}</div>
              {result.quality.map((q, i) => (
                <div key={i} className="flex items-center justify-between rounded-lg bg-white/[0.03] border border-white/10 px-2 py-1 text-[11px] text-white/60">
                  <span>{q.label}</span>{q.measurement && <span className="font-mono text-[10px]">{q.measurement}</span>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
