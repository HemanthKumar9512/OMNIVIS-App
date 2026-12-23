/**
 * OMNIVIS — anomaly status and alert history
 */
import React from 'react'
import { useTranslation } from 'react-i18next'
import { useOmnivisStore } from '../store/omnivis.store'

const CFG = {
  green: { cls: 'alert-green', icon: '✓', key: 'normal', dot: 'status-green' },
  yellow: { cls: 'alert-yellow', icon: '⚠', key: 'suspicious', dot: 'status-yellow' },
  red: { cls: 'alert-red', icon: '🚨', key: 'anomaly', dot: 'status-red' },
} as const

export const AlertBanner: React.FC = () => {
  const { t } = useTranslation()
  const level = useOmnivisStore((s) => s.alertLevel)
  const active = useOmnivisStore((s) => s.activeAnomalies)
  const history = useOmnivisStore((s) => s.anomalies)
  const clear = useOmnivisStore((s) => s.clearAnomalies)
  const enabled = useOmnivisStore((s) => s.modules.anomaly)
  const c = CFG[level]

  return (
    <div className="flex flex-col gap-2">
      <div className={`alert-banner ${c.cls} ${!enabled ? 'opacity-40' : ''}`}>
        <span className="text-lg">{c.icon}</span>
        <div className="flex-1 min-w-0">
          <div className="text-xs font-bold uppercase tracking-wider">{t(`alerts.${c.key}`)}</div>
          <div className="text-[10px] opacity-75 truncate">
            {active.length ? active[0].description : t(`alerts.${c.key}Desc`)}
          </div>
        </div>
        <div className={`status-dot ${c.dot}`} />
      </div>

      {history.length > 0 && (
        <div className="glass p-3">
          <div className="flex items-center justify-between mb-2">
            <span className="text-[11px] font-medium text-white/50 uppercase tracking-wider">
              {t('alerts.history')} <span className="text-white/30">({history.length})</span>
            </span>
            <button onClick={clear} className="text-[10px] text-white/35 hover:text-white/70">{t('alerts.clear')}</button>
          </div>
          <div className="max-h-[150px] overflow-y-auto space-y-1 pr-1">
            {history.slice(0, 50).map((a) => (
              <div key={a.id} className={`flex items-start gap-2 px-2 py-1.5 rounded-lg text-[10px] animate-slide-in
                ${a.severity === 'red' ? 'bg-red-500/10' : 'bg-amber-500/10'}`}>
                <span className={`mt-1 w-1.5 h-1.5 rounded-full flex-shrink-0 ${a.severity === 'red' ? 'bg-red-400' : 'bg-amber-400'}`} />
                <div className="flex-1 min-w-0">
                  <div className="font-medium text-white/70">{a.description}</div>
                  <div className="text-white/35 mt-0.5 font-mono">
                    {a.type.replace(/_/g, ' ')} · {(a.score * 100).toFixed(0)}% · {new Date(a.timestamp * 1000).toLocaleTimeString()}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
