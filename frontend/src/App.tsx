/**
 * OMNIVIS — application shell
 */
import React, { useEffect, useRef } from 'react'
import { Toaster, toast } from 'react-hot-toast'
import { useTranslation } from 'react-i18next'
import i18n from './i18n'
import { Language, useOmnivisStore } from './store/omnivis.store'
import { stream } from './lib/stream'
import { apiFetch, apiUrl } from './lib/api'
import { CanvasPanel, panelCanvases } from './components/CanvasPanel'
import { LeftSidebar, RightSidebar } from './components/Sidebar'
import { DetectionStrip } from './components/DetectionStrip'

function useRecorder() {
  const recorder = useRef<MediaRecorder | null>(null)
  const setRecording = useOmnivisStore((s) => s.setRecording)

  const start = () => {
    const panels = useOmnivisStore.getState().panels
    const preferred = panels.findIndex((p) => p.isFullscreen)
    const canvas = (preferred >= 0 ? panelCanvases[preferred] : null) ?? panelCanvases.find(Boolean)
      ?? document.querySelector<HTMLCanvasElement>('[data-panel] canvas')
    if (!canvas) return toast.error('Start a source first — nothing to record yet')
    const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m))
    const mr = new MediaRecorder(canvas.captureStream(15), mime ? { mimeType: mime, videoBitsPerSecond: 4_000_000 } : undefined)
    const chunks: Blob[] = []
    mr.ondataavailable = (e) => e.data.size && chunks.push(e.data)
    mr.onstop = () => {
      const url = URL.createObjectURL(new Blob(chunks, { type: 'video/webm' }))
      const a = document.createElement('a')
      a.href = url
      a.download = `omnivis_recording_${new Date().toISOString().replace(/[:.]/g, '-')}.webm`
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 5000)
      setRecording(false)
    }
    mr.start(1000)
    recorder.current = mr
    setRecording(true)
    toast.success('Recording started', { id: 'rec' })
  }
  const stop = () => recorder.current?.state === 'recording' && recorder.current.stop()
  return { start, stop }
}

const App: React.FC = () => {
  const { t } = useTranslation()
  const isConnected = useOmnivisStore((s) => s.isConnected)
  const theme = useOmnivisStore((s) => s.theme)
  const toggleTheme = useOmnivisStore((s) => s.toggleTheme)
  const language = useOmnivisStore((s) => s.language)
  const setLanguage = useOmnivisStore((s) => s.setLanguage)
  const fps = useOmnivisStore((s) => s.currentFps)
  const latency = useOmnivisStore((s) => s.currentInferenceMs)
  const objects = useOmnivisStore((s) => s.frame.detections.length)
  const alertLevel = useOmnivisStore((s) => s.alertLevel)
  const sessionId = useOmnivisStore((s) => s.sessionId)
  const isRunning = useOmnivisStore((s) => s.isRunning)
  const isRecording = useOmnivisStore((s) => s.isRecording)
  const serverInfo = useOmnivisStore((s) => s.serverInfo)
  const anyFullscreen = useOmnivisStore((s) => s.panels.some((p) => p.isFullscreen))
  const recorder = useRecorder()

  useEffect(() => { stream.start() }, [])

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark')
    document.documentElement.classList.toggle('light', theme === 'light')
  }, [theme])

  useEffect(() => { i18n.changeLanguage(language) }, [language])

  // Keep module load states fresh (models warm up in the background on the server).
  useEffect(() => {
    if (!isConnected) return
    const poll = async () => {
      try {
        const r = await apiFetch('/api/modules')
        if (!r.ok) return
        const st = await r.json()
        const prev = useOmnivisStore.getState().serverInfo
        useOmnivisStore.getState().setServerHello(
          {
            version: prev?.version ?? '', device: st.device, gpu: st.gpu, default_model: st.default_model,
            loaded_models: st.loaded_models, available_models: st.available_models, runtime: st.runtime,
          },
          st.modules,
        )
      } catch { /* server restarting */ }
    }
    poll()
    const id = setInterval(poll, 4000)
    return () => clearInterval(id)
  }, [isConnected])

  const downloadReport = () => {
    if (!sessionId) return
    window.open(apiUrl(`/api/session/${sessionId}/report`), '_blank')
  }

  return (
    <div className="h-screen w-screen flex flex-col bg-surface-950 bg-grid overflow-hidden text-white">
      <Toaster position="bottom-center" toastOptions={{
        style: { background: 'rgba(15,23,42,0.95)', color: '#e2e8f0', border: '1px solid rgba(255,255,255,0.1)', fontSize: 12 },
      }} />

      <header className="h-12 flex items-center justify-between px-4 border-b border-white/5 bg-surface-900/70 backdrop-blur-xl z-30 flex-shrink-0">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-omni-500 to-violet-700 flex items-center justify-center shadow-lg shadow-omni-500/30">
              <svg className="w-5 h-5 text-white" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2}>
                <circle cx="12" cy="12" r="3" />
                <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z" />
              </svg>
            </div>
            <div className="leading-tight">
              <h1 className="text-sm font-black tracking-tight gradient-text">OMNIVIS</h1>
              <span className="text-[9px] text-white/35 font-medium tracking-widest uppercase">{t('app.subtitle')}</span>
            </div>
          </div>

          <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-white/5 border border-white/5"
            title={serverInfo ? `OMNIVIS ${serverInfo.version} · ${serverInfo.device}` : ''}>
            <div className={`status-dot ${isConnected ? 'status-green' : 'status-red'}`} />
            <span className="text-[10px] font-medium text-white/55">{isConnected ? t('app.connected') : t('app.disconnected')}</span>
          </div>

          <div className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[10px] font-bold uppercase tracking-wider
            ${alertLevel === 'green' ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-400'
              : alertLevel === 'yellow' ? 'bg-amber-500/10 border-amber-500/20 text-amber-400'
                : 'bg-red-500/15 border-red-500/30 text-red-400 animate-pulse'}`}>
            <span>{alertLevel === 'green' ? '✓' : alertLevel === 'yellow' ? '⚠' : '🚨'}</span>
            {t(`alerts.${alertLevel === 'green' ? 'normal' : alertLevel === 'yellow' ? 'suspicious' : 'anomaly'}`)}
          </div>
        </div>

        <div className="flex items-center gap-4 px-4 py-1 rounded-full bg-white/[0.03] border border-white/5">
          <Stat value={fps.toFixed(1)} label={t('header.fps')} color="text-emerald-400" />
          <div className="w-px h-6 bg-white/10" />
          <Stat value={latency.toFixed(0)} label={t('header.latency')} color="text-amber-400" />
          <div className="w-px h-6 bg-white/10" />
          <Stat value={String(objects)} label={t('header.objects')} color="text-omni-300" />
        </div>

        <div className="flex items-center gap-1.5">
          {isRunning && (
            <div className="flex items-center gap-1.5 px-2 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/20 mr-1">
              <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span className="text-[10px] text-emerald-400 font-semibold">{t('app.live')}</span>
            </div>
          )}
          <HeaderButton title={t('header.report')} onClick={downloadReport} disabled={!sessionId}>
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 17v-2m3 2v-4m3 4v-6m2 10H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
          </HeaderButton>
          <button onClick={isRecording ? recorder.stop : recorder.start}
            className={`p-2 rounded-lg transition-all ${isRecording ? 'bg-red-500/20 text-red-400' : 'hover:bg-white/5 text-white/45'}`}
            title={isRecording ? t('header.stopRecord') : t('header.record')}>
            <div className={`w-3 h-3 rounded-full ${isRecording ? 'bg-red-500 animate-pulse' : 'border-2 border-current'}`} />
          </button>
          <select value={language} onChange={(e) => setLanguage(e.target.value as Language)}
            className="rounded-lg px-2 py-1 text-[10px] focus:outline-none">
            <option value="en">EN</option>
            <option value="ta">தமிழ்</option>
            <option value="hi">हिंदी</option>
          </select>
          <HeaderButton title={t('header.theme')} onClick={toggleTheme}>
            {theme === 'dark'
              ? <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 3v1m0 16v1m9-9h-1M4 12H3m15.364 6.364l-.707-.707M6.343 6.343l-.707-.707m12.728 0l-.707.707M6.343 17.657l-.707.707M16 12a4 4 0 11-8 0 4 4 0 018 0z" />
              : <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M20.354 15.354A9 9 0 018.646 3.646 9.003 9.003 0 0012 21a9.003 9.003 0 008.354-5.646z" />}
          </HeaderButton>
        </div>
      </header>

      <div className="flex-1 flex overflow-hidden min-h-0">
        <LeftSidebar />
        <main className={`flex-1 p-3 min-w-0 min-h-0 ${anyFullscreen ? '' : 'overflow-hidden'}`}>
          <div className="h-full grid grid-cols-2 grid-rows-2 gap-3 min-h-0">
            {[0, 1, 2, 3].map((i) => <CanvasPanel key={i} panelIndex={i} />)}
          </div>
        </main>
        <RightSidebar />
      </div>

      <DetectionStrip />
    </div>
  )
}

const Stat: React.FC<{ value: string; label: string; color: string }> = ({ value, label, color }) => (
  <div className="text-center min-w-[36px]">
    <div className={`text-sm font-bold font-mono ${color}`}>{value}</div>
    <div className="text-[8px] text-white/35 uppercase">{label}</div>
  </div>
)

const HeaderButton: React.FC<{ title: string; onClick: () => void; disabled?: boolean; children: React.ReactNode }> = (
  { title, onClick, disabled, children },
) => (
  <button onClick={onClick} disabled={disabled} title={title}
    className="p-2 rounded-lg hover:bg-white/5 transition-colors text-white/45 hover:text-white/85 disabled:opacity-30 disabled:cursor-not-allowed">
    <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">{children}</svg>
  </button>
)

export default App
