/**
 * OMNIVIS — bottom strip: class summary, per-object chips and pose postures
 */
import React, { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { useOmnivisStore } from '../store/omnivis.store'
import { classColor } from '../lib/draw'

export const DetectionStrip: React.FC = () => {
  const { t } = useTranslation()
  const detections = useOmnivisStore((s) => s.frame.detections)
  const persons = useOmnivisStore((s) => s.frame.persons)

  const summary = useMemo(() => {
    const m = new Map<string, { n: number; id: number }>()
    detections.forEach((d) => {
      const e = m.get(d.class_name) ?? { n: 0, id: d.class_id }
      e.n++
      m.set(d.class_name, e)
    })
    return [...m.entries()].sort((a, b) => b[1].n - a[1].n)
  }, [detections])

  return (
    <footer className="glass-sidebar border-t border-white/5 px-4 py-2 flex-shrink-0">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2 flex-shrink-0">
          <div className="min-w-6 h-6 px-1.5 rounded-lg bg-omni-500/20 flex items-center justify-center">
            <span className="text-xs font-bold text-omni-300">{detections.length}</span>
          </div>
          <span className="text-[10px] text-white/35 uppercase tracking-wider">{t('strip.detections')}</span>
        </div>
        {summary.length > 0 && (
          <>
            <div className="h-4 w-px bg-white/10" />
            <div className="flex items-center gap-2 flex-shrink-0">
              {summary.slice(0, 5).map(([name, { n, id }]) => (
                <span key={name} className="text-[11px] font-semibold" style={{ color: classColor(id) }}>
                  {name}<span className="text-white/40 font-normal"> ×{n}</span>
                </span>
              ))}
            </div>
          </>
        )}
        <div className="h-4 w-px bg-white/10" />
        <div className="flex-1 overflow-x-auto flex items-center gap-1.5 min-w-0 scrollbar-hide">
          {detections.length === 0 ? (
            <span className="text-xs text-white/25 italic">{t('strip.none')}</span>
          ) : (
            [...detections].sort((a, b) => b.confidence - a.confidence).slice(0, 30).map((d, i) => {
              const c = classColor(d.class_id)
              return (
                <div key={`${d.track_id ?? 'n'}-${i}`} className="detection-chip flex-shrink-0"
                  style={{ borderColor: `${c}55`, background: `${c}18`, color: c }}>
                  <span className="font-medium text-[11px]">{d.class_name}</span>
                  <span className="text-[10px] opacity-70">{(d.confidence * 100).toFixed(0)}%</span>
                  {d.track_id != null && <span className="text-[9px] px-1 rounded bg-white/10 text-white/60">#{d.track_id}</span>}
                </div>
              )
            })
          )}
        </div>
        {persons.length > 0 && (
          <>
            <div className="h-4 w-px bg-white/10" />
            <div className="flex items-center gap-1.5 flex-shrink-0">
              {persons.slice(0, 3).map((p, i) => (
                <span key={i} className={`detection-chip text-[11px] ${p.posture === 'fallen' ? 'border-red-500/50 bg-red-500/15 text-red-300' : 'border-violet-500/30 bg-violet-500/10 text-violet-300'}`}>
                  🚶 {p.track_id != null ? `#${p.track_id} ` : ''}{p.posture}
                </span>
              ))}
            </div>
          </>
        )}
      </div>
    </footer>
  )
}
