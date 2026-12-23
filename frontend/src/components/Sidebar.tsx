/**
 * OMNIVIS — Sidebars
 * Left: input source, model, thresholds, modules.  Right: analytics.
 */
import React from 'react'
import { useTranslation } from 'react-i18next'
import { InputSource, ModuleName, useOmnivisStore } from '../store/omnivis.store'
import { stream } from '../lib/stream'
import { FileSource, StreamSource, WebcamSource } from './InputSources'
import { MetricCharts } from './MetricChart'
import { MetricGaugeRow } from './MetricGauge'
import { AlertBanner } from './AlertBanner'
import { SceneGraphView } from './SceneGraphView'
import { TimingsBar } from './TimingsBar'

const MODULE_ICONS: Record<ModuleName, string> = {
  detection: '🎯', segmentation: '🧩', face: '👤', optical_flow: '🌊', depth: '🏔️', reconstruction: '🧊',
  tracking: '📍', scene_graph: '🕸️', trajectory: '📐', anomaly: '🚨', gait: '🚶',
}
const MODULE_ORDER: ModuleName[] = ['detection', 'segmentation', 'tracking', 'trajectory', 'depth', 'reconstruction',
  'optical_flow', 'face', 'gait', 'scene_graph', 'anomaly']

const MODELS = [
  { value: 'yolov8n', label: 'YOLOv8n — fastest', heavy: false },
  { value: 'yolov8s', label: 'YOLOv8s — balanced', heavy: false },
  { value: 'yolov8m', label: 'YOLOv8m — accurate', heavy: true },
  { value: 'yolov8l', label: 'YOLOv8l — high accuracy', heavy: true },
  { value: 'yolov8x', label: 'YOLOv8x — maximum accuracy', heavy: true },
]

const Card: React.FC<{ title: string; children: React.ReactNode; right?: React.ReactNode }> = ({ title, children, right }) => (
  <div className="glass p-3 space-y-2">
    <div className="flex items-center justify-between">
      <span className="text-[11px] font-semibold text-white/55 uppercase tracking-wider">{title}</span>
      {right}
    </div>
    {children}
  </div>
)

const Slider: React.FC<{ label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void }> = (
  { label, value, min, max, step, onChange },
) => (
  <div>
    <div className="flex items-center justify-between mb-1">
      <span className="text-[10px] text-white/45">{label}</span>
      <span className="text-[10px] font-mono text-omni-300">{value.toFixed(2)}</span>
    </div>
    <input type="range" min={min} max={max} step={step} value={value} className="omni-slider"
      onChange={(e) => onChange(parseFloat(e.target.value))} />
  </div>
)

export const LeftSidebar: React.FC = () => {
  const { t } = useTranslation()
  const s = useOmnivisStore()
  const isCpu = s.serverInfo ? !s.serverInfo.gpu : false
  const canStart = s.isConnected && (s.inputSource === 'webcam' || (s.inputSource === 'file' && !!s.uploadedFile) ||
    (s.inputSource === 'stream' && s.streamUrl.trim().length > 4))

  const start = () => {
    if (s.inputSource === 'stream') stream.startUrl(s.streamUrl.trim())
    else stream.startSession(s.inputSource === 'webcam' ? 'webcam' : s.uploadedFile?.kind === 'image' ? 'file_image' : 'file_video')
    s.setRunning(true)
  }
  const stop = () => {
    if (s.inputSource === 'stream') stream.stopUrl()
    s.setRunning(false)
  }

  return (
    <aside className="glass-sidebar w-[272px] flex flex-col h-full overflow-hidden flex-shrink-0">
      <div className="px-4 py-3 border-b border-white/5">
        <h2 className="text-xs font-bold text-white/60 uppercase tracking-widest">{t('controls.title')}</h2>
      </div>
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        <Card title={`📡 ${t('controls.source')}`}>
          <select value={s.inputSource} disabled={s.isRunning}
            onChange={(e) => s.setInputSource(e.target.value as InputSource)}
            className="w-full rounded-lg px-3 py-1.5 text-xs focus:outline-none disabled:opacity-60">
            <option value="webcam">{t('controls.webcam')}</option>
            <option value="file">{t('controls.file')}</option>
            <option value="stream">{t('controls.stream')}</option>
          </select>
          {s.inputSource === 'webcam' && <WebcamSource />}
          {s.inputSource === 'file' && <FileSource />}
          {s.inputSource === 'stream' && <StreamSource />}
          <div className="flex gap-2">
            {!s.isRunning ? (
              <button onClick={start} disabled={!canStart}
                className="flex-1 py-2 rounded-lg text-xs font-semibold bg-gradient-to-r from-omni-500 to-violet-500 text-white shadow-lg shadow-omni-500/25 hover:brightness-110 transition disabled:opacity-40 disabled:cursor-not-allowed">
                ▶ {t('controls.start')}
              </button>
            ) : (
              <button onClick={stop}
                className="flex-1 py-2 rounded-lg text-xs font-semibold bg-red-500/20 text-red-300 border border-red-500/30 hover:bg-red-500/30 transition">
                ■ {t('controls.stop')}
              </button>
            )}
            <button onClick={() => stream.send('reset')} title={t('controls.reset')}
              className="px-2.5 rounded-lg text-xs bg-white/5 border border-white/10 text-white/50 hover:text-white hover:bg-white/10">↺</button>
          </div>
        </Card>

        <Card title={`🧠 ${t('controls.model')}`}>
          <select value={s.selectedModel} onChange={(e) => s.setSelectedModel(e.target.value)}
            className="w-full rounded-lg px-3 py-1.5 text-xs focus:outline-none">
            {MODELS.filter((m) => !s.serverInfo?.available_models || s.serverInfo.available_models.includes(m.value)).map((m) => (
              <option key={m.value} value={m.value}>{m.label}{isCpu && m.heavy ? ' (slow on CPU)' : ''}</option>
            ))}
          </select>
          {s.frame.detectionModel && (
            <div className="text-[10px] text-white/40 font-mono">
              active: {s.frame.detectionModel} · {s.serverInfo?.device ?? ''}
              {s.serverInfo?.runtime === 'onnx' ? ' · ONNX' : ''}
              {s.frame.loadingModel && <span className="text-amber-300"> · loading {s.frame.loadingModel}…</span>}
            </div>
          )}
        </Card>

        <Card title={`⚙️ ${t('controls.thresholds')}`}>
          <Slider label={t('controls.confidence')} value={s.confidenceThreshold} min={0.05} max={0.95} step={0.05}
            onChange={s.setConfidenceThreshold} />
          <Slider label={t('controls.nms')} value={s.nmsThreshold} min={0.1} max={0.9} step={0.05} onChange={s.setNmsThreshold} />
          <button onClick={s.togglePrivacyBlur} className="w-full flex items-center justify-between pt-1">
            <span className="text-[10px] text-white/50">🔒 {t('controls.privacy')}</span>
            <span className={`toggle-switch ${s.privacyBlur ? 'active' : ''}`} />
          </button>
        </Card>

        <div className="space-y-1">
          <span className="text-[11px] font-semibold text-white/55 uppercase tracking-wider px-1">🔌 {t('controls.modules')}</span>
          {MODULE_ORDER.map((key) => {
            const on = s.modules[key]
            const st = s.moduleStatus[key]
            const dot = !st ? 'bg-white/20' : st.state === 'ready' ? 'bg-emerald-400' : st.state === 'loading' ? 'bg-amber-400 animate-pulse'
              : st.state === 'error' ? 'bg-red-500' : 'bg-white/30'
            return (
              <button key={key} onClick={() => s.toggleModule(key)} title={st?.detail || ''}
                className={`w-full flex items-center gap-2.5 px-3 py-1.5 rounded-lg transition-all text-left border
                  ${on ? 'bg-omni-500/10 border-omni-500/20 text-white/85' : 'bg-white/[0.02] border-transparent text-white/35 hover:bg-white/5'}`}>
                <span className="text-sm">{MODULE_ICONS[key]}</span>
                <div className="flex-1 min-w-0">
                  <div className="text-[11px] font-medium flex items-center gap-1.5">
                    {t(`modules.${key}`)} <span className={`w-1.5 h-1.5 rounded-full ${dot}`} />
                  </div>
                  <div className="text-[9px] opacity-55 truncate">{t(`desc.${key}`)}</div>
                </div>
                <span className={`toggle-switch ${on ? 'active' : ''}`} />
              </button>
            )
          })}
        </div>
      </div>
    </aside>
  )
}

export const RightSidebar: React.FC = () => {
  const { t } = useTranslation()
  return (
    <aside className="glass-sidebar w-[310px] flex flex-col h-full overflow-hidden border-l border-white/5 flex-shrink-0">
      <div className="px-4 py-3 border-b border-white/5">
        <h2 className="text-xs font-bold text-white/60 uppercase tracking-widest">{t('analytics.title')}</h2>
      </div>
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        <MetricGaugeRow />
        <AlertBanner />
        <TimingsBar />
        <div className="glass-card p-3">
          <div className="text-[11px] font-medium text-white/50 uppercase tracking-wider mb-2">🕸️ {t('analytics.sceneGraph')}</div>
          <SceneGraphView compact />
        </div>
        <MetricCharts />
      </div>
    </aside>
  )
}
