/**
 * OMNIVIS — per-module latency breakdown for the latest frame
 */
import React from 'react'
import { useTranslation } from 'react-i18next'
import { useOmnivisStore } from '../store/omnivis.store'

const COLORS: Record<string, string> = {
  detection: '#10b981', depth: '#06b6d4', pose: '#eab308', face: '#8b5cf6', optical_flow: '#ec4899',
  reconstruction: '#3b82f6', tracking: '#f59e0b', anomaly: '#ef4444', scene_graph: '#6366f1', trajectory: '#14b8a6',
}

export const TimingsBar: React.FC = () => {
  const { t } = useTranslation()
  const timings = useOmnivisStore((s) => s.frame.timings)
  const total = useOmnivisStore((s) => s.currentInferenceMs)
  const entries = Object.entries(timings).filter(([, v]) => v >= 0.5).sort((a, b) => b[1] - a[1])
  const sum = entries.reduce((a, [, v]) => a + v, 0) || 1

  return (
    <div className="glass-card p-3">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-medium text-white/50 uppercase tracking-wider">⏱ {t('analytics.timings')}</span>
        <span className="text-[11px] font-mono text-white/60">{total.toFixed(0)} ms</span>
      </div>
      <div className="flex h-2.5 rounded-full overflow-hidden bg-white/5">
        {entries.map(([k, v]) => (
          <div key={k} style={{ width: `${(v / sum) * 100}%`, background: COLORS[k] || '#64748b' }} title={`${k}: ${v} ms`} />
        ))}
      </div>
      <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-0.5">
        {entries.slice(0, 8).map(([k, v]) => (
          <div key={k} className="flex items-center gap-1.5 text-[10px] text-white/50">
            <span className="w-2 h-2 rounded-sm" style={{ background: COLORS[k] || '#64748b' }} />
            <span className="truncate">{t(`modules.${k}`, { defaultValue: k })}</span>
            <span className="ml-auto font-mono text-white/40">{v.toFixed(0)}</span>
          </div>
        ))}
        {entries.length === 0 && <span className="text-[10px] text-white/25 col-span-2">—</span>}
      </div>
    </div>
  )
}
