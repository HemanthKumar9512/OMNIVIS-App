/**
 * OMNIVIS — circular resource gauges
 */
import React from 'react'
import { useTranslation } from 'react-i18next'
import { useOmnivisStore } from '../store/omnivis.store'

interface GaugeProps { value: number; max: number; label: string; unit: string; color: string; size?: number }

export const MetricGauge: React.FC<GaugeProps> = ({ value, max, label, unit, color, size = 64 }) => {
  const pct = Math.min(100, Math.max(0, (value / max) * 100))
  const r = (size - 10) / 2
  const circ = 2 * Math.PI * r
  return (
    <div className="flex flex-col items-center gap-1">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size} className="-rotate-90">
          <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth={4} />
          <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth={4} strokeLinecap="round"
            strokeDasharray={circ} strokeDashoffset={circ * (1 - pct / 100)}
            className="transition-all duration-500 ease-out" style={{ filter: `drop-shadow(0 0 5px ${color}55)` }} />
        </svg>
        <div className="absolute inset-0 flex items-center justify-center text-[13px] font-bold font-mono text-white">
          {value >= 1000 ? `${(value / 1000).toFixed(1)}k` : value.toFixed(0)}
        </div>
      </div>
      <div className="text-center leading-tight">
        <div className="text-[9px] text-white/45 uppercase tracking-widest">{label}</div>
        <div className="text-[9px] font-mono text-white/25">{unit}</div>
      </div>
    </div>
  )
}

export const MetricGaugeRow: React.FC = () => {
  const { t } = useTranslation()
  const sys = useOmnivisStore((s) => s.systemMetrics)
  const latency = useOmnivisStore((s) => s.currentInferenceMs)
  const gpu = useOmnivisStore((s) => s.serverInfo?.gpu ?? false)
  const device = useOmnivisStore((s) => s.serverInfo?.device)
  return (
    <div className="glass-card p-3">
      <div className="flex items-center justify-between mb-3">
        <span className="text-[11px] font-medium text-white/50 uppercase tracking-wider">{t('analytics.resources')}</span>
        {device && <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-white/5 text-white/40 uppercase">{device}</span>}
      </div>
      <div className="flex items-center justify-around">
        <MetricGauge value={sys.cpu_percent} max={100} label={t('analytics.cpu')} unit="%" color="#f59e0b" />
        <MetricGauge value={sys.memory_percent} max={100} label={t('analytics.ram')} unit="%" color="#10b981" />
        {gpu && <MetricGauge value={sys.gpu_util} max={100} label={t('analytics.gpu')} unit="%" color="#6366f1" />}
        <MetricGauge value={latency} max={gpu ? 200 : 1500} label={t('analytics.latency')} unit="ms" color="#ec4899" />
      </div>
    </div>
  )
}
