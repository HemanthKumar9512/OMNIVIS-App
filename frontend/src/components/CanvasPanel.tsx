/**
 * OMNIVIS — Visualisation panel
 * Renders the processed frame with a per-panel overlay (detection, masks,
 * tracks, depth, flow, faces, pose) or a 3D / graph view.
 */
import React, { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { CanvasPanelType, ModuleName, useOmnivisStore } from '../store/omnivis.store'
import {
  drawBadge, drawDepthLegend, drawDetections, drawFaces, drawFlowLegend, drawPose, drawSegmentation, drawTracks,
} from '../lib/draw'
import { PointCloud3D } from './PointCloud3D'
import { SceneGraphView } from './SceneGraphView'
import { MedicalScanPanel } from './MedicalScanPanel'

export const PANEL_TYPES: CanvasPanelType[] = ['detection', 'segmentation', 'tracking', 'depth', 'flow', 'face', 'gait', '3d', 'scene_graph', 'medical']
const PANEL_ICON: Record<CanvasPanelType, string> = {
  detection: '🎯', segmentation: '🧩', tracking: '📍', depth: '🏔️', flow: '🌊', face: '👤', gait: '🚶', '3d': '🧊', scene_graph: '🕸️',
  medical: '🩻',
}
/** Pipeline module behind each panel (null: standalone tool, e.g. scan analysis). */
export const PANEL_MODULE: Record<CanvasPanelType, ModuleName | null> = {
  detection: 'detection', segmentation: 'segmentation', tracking: 'tracking', depth: 'depth', flow: 'optical_flow',
  face: 'face', gait: 'gait', '3d': 'reconstruction', scene_graph: 'scene_graph', medical: null,
}
const ACCENT: Record<CanvasPanelType, string> = {
  detection: '#10b981', segmentation: '#22c55e', tracking: '#f59e0b', depth: '#06b6d4', flow: '#ec4899',
  face: '#8b5cf6', gait: '#eab308', '3d': '#3b82f6', scene_graph: '#6366f1', medical: '#14b8a6',
}

/** Canvas elements by panel index (used by the recorder). */
export const panelCanvases: (HTMLCanvasElement | null)[] = []

export const CanvasPanel: React.FC<{ panelIndex: number }> = ({ panelIndex }) => {
  const { t } = useTranslation()
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const [menuOpen, setMenuOpen] = useState(false)

  const panel = useOmnivisStore((s) => s.panels[panelIndex])
  const frame = useOmnivisStore((s) => s.frame)
  const modules = useOmnivisStore((s) => s.modules)
  const status = useOmnivisStore((s) => s.moduleStatus)
  const privacyBlur = useOmnivisStore((s) => s.privacyBlur)
  const setPanelType = useOmnivisStore((s) => s.setPanelType)
  const toggleFullscreen = useOmnivisStore((s) => s.togglePanelFullscreen)
  const toggleLabels = useOmnivisStore((s) => s.togglePanelLabels)
  const toggleModule = useOmnivisStore((s) => s.toggleModule)

  const type = panel.type
  const module = PANEL_MODULE[type]
  const enabled = module === null || (modules[module] && (type !== 'tracking' || modules.detection))
  const isCanvas = type !== '3d' && type !== 'scene_graph' && type !== 'medical'

  useEffect(() => {
    panelCanvases[panelIndex] = isCanvas ? canvasRef.current : null
    return () => { panelCanvases[panelIndex] = null }
  })

  useEffect(() => {
    if (!menuOpen) return
    const close = (e: MouseEvent) => { if (!menuRef.current?.contains(e.target as Node)) setMenuOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [menuOpen])

  useEffect(() => {
    if (!panel.isFullscreen) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') toggleFullscreen(panelIndex) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [panel.isFullscreen, panelIndex, toggleFullscreen])

  // ── Render ──────────────────────────────────────────────
  useEffect(() => {
    const canvas = canvasRef.current
    const img = frame.image
    if (!canvas || !img || !isCanvas) return
    const W = frame.width || img.naturalWidth, H = frame.height || img.naturalHeight
    if (canvas.width !== W) canvas.width = W
    if (canvas.height !== H) canvas.height = H
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const labels = panel.showLabels
    ctx.globalAlpha = 1
    ctx.globalCompositeOperation = 'source-over'

    // Base layer
    if (type === 'depth' && frame.depthImage && enabled) {
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(frame.depthImage, 0, 0, W, H)
    } else if (type === 'flow' && enabled) {
      ctx.drawImage(img, 0, 0, W, H)
      ctx.fillStyle = 'rgba(2, 6, 23, 0.7)'
      ctx.fillRect(0, 0, W, H)
      if (frame.flowImage) {
        ctx.globalCompositeOperation = 'screen'
        ctx.drawImage(frame.flowImage, 0, 0, W, H)
        ctx.globalCompositeOperation = 'source-over'
      }
    } else {
      ctx.drawImage(img, 0, 0, W, H)
    }
    if (privacyBlur && frame.faces.length && type !== 'depth' && type !== 'flow') {
      drawFaces(ctx, img, frame.faces, true)
    }
    if (!enabled) return

    const lines: string[] = []
    switch (type) {
      case 'detection':
        drawDetections(ctx, frame.detections, { labels, masks: frame.hasMasks })
        lines.push(`${frame.detections.length} objects`, frame.detectionModel ?? '')
        break
      case 'segmentation': {
        drawSegmentation(ctx, frame.detections, labels)
        const masks = frame.detections.filter((d) => d.polygon?.length).length
        lines.push(`${masks} instance masks`)
        break
      }
      case 'tracking':
        drawTracks(ctx, frame.tracks, frame.trails, modules.trajectory ? frame.predictions : {}, labels)
        lines.push(`${frame.tracks.length} tracks`, `${Object.keys(frame.predictions).length} forecasts`)
        break
      case 'depth':
        if (labels) {
          for (const d of frame.detections) {
            if (d.nearness == null) continue
            ctx.fillStyle = 'rgba(2,6,23,0.75)'
            const txt = `${d.class_name} ${(d.nearness * 100).toFixed(0)}%`
            ctx.font = `600 ${Math.max(11, W / 58)}px Inter, sans-serif`
            const tw = ctx.measureText(txt).width
            const cx = (d.bbox.x1 + d.bbox.x2) / 2, cy = (d.bbox.y1 + d.bbox.y2) / 2
            ctx.fillRect(cx - tw / 2 - 4, cy - 10, tw + 8, 20)
            ctx.fillStyle = '#fff'
            ctx.fillText(txt, cx - tw / 2, cy + 5)
          }
        }
        drawDepthLegend(ctx)
        lines.push(frame.depthModel ? `MiDaS ${frame.depthModel.replace('MiDaS_', '')}` : 'Depth', 'relative nearness')
        break
      case 'flow':
        drawFlowLegend(ctx)
        if (frame.flowStats) {
          lines.push(`${frame.flowStats.method} flow`, `mean ${frame.flowStats.mean.toFixed(2)} px/frame`,
            `moving ${(frame.flowStats.moving * 100).toFixed(0)}%`)
        }
        break
      case 'face':
        drawFaces(ctx, img, frame.faces, false)
        lines.push(`${frame.faces.length} faces`, frame.faceDetector ?? '')
        break
      case 'gait': {
        drawPose(ctx, frame.persons, labels)
        const postures = frame.persons.reduce<Record<string, number>>((a, p) => {
          a[p.posture ?? 'unknown'] = (a[p.posture ?? 'unknown'] || 0) + 1
          return a
        }, {})
        lines.push(`${frame.persons.length} people`, Object.entries(postures).map(([k, v]) => `${v} ${k}`).join(', '))
        break
      }
    }
    drawBadge(ctx, lines.filter(Boolean), ACCENT[type])
  }, [frame, type, enabled, panel.showLabels, privacyBlur, isCanvas, modules.trajectory])

  const screenshot = () => {
    const c = canvasRef.current ?? document.querySelector<HTMLCanvasElement>(`[data-panel="${panelIndex}"] canvas`)
    if (!c) return
    const a = document.createElement('a')
    a.download = `omnivis_${type}_${Date.now()}.png`
    a.href = c.toDataURL('image/png')
    a.click()
  }

  const loading = (type === 'detection' || type === 'segmentation') && frame.loadingModel
    ? frame.loadingModel : (type === 'gait' && enabled && frame.poseLoading) ? 'yolov8n-pose'
      : module && status[module]?.state === 'loading' ? status[module].detail : null
  const moduleError = module && status[module]?.state === 'error' ? status[module].detail : null

  return (
    <div data-panel={panelIndex} className={`canvas-panel ${panel.isFullscreen ? 'fullscreen' : ''} flex flex-col min-h-0`}>
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-white/5 bg-black/30">
        <div className="relative" ref={menuRef}>
          <button onClick={() => setMenuOpen(!menuOpen)}
            className="text-xs font-semibold text-white/75 hover:text-white transition-colors flex items-center gap-1.5">
            <span>{PANEL_ICON[type]}</span>{t(`panels.${type}`)}
            <svg className="w-3 h-3 opacity-50" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
            </svg>
          </button>
          {menuOpen && (
            <div className="absolute top-full left-0 mt-1 z-50 glass-menu p-1 min-w-[210px] animate-fade-in">
              {PANEL_TYPES.map((pt) => (
                <button key={pt} onClick={() => { setPanelType(panelIndex, pt); setMenuOpen(false) }}
                  className={`flex w-full items-center gap-2 text-left px-3 py-1.5 text-xs rounded-lg transition-colors
                    ${type === pt ? 'bg-omni-500/25 text-omni-200' : 'hover:bg-white/5 text-white/65 hover:text-white'}`}>
                  <span>{PANEL_ICON[pt]}</span>{t(`panels.${pt}`)}
                  {PANEL_MODULE[pt] && !modules[PANEL_MODULE[pt]!] && <span className="ml-auto text-[9px] text-white/30">off</span>}
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="flex items-center gap-1">
          {loading && <span className="text-[10px] text-amber-300/90 animate-pulse mr-1">⏳ {loading}</span>}
          {isCanvas && (
            <IconButton title={t('panel.labels')} onClick={() => toggleLabels(panelIndex)} active={panel.showLabels}>
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 7h.01M7 3h5a1.99 1.99 0 011.414.586l7 7a2 2 0 010 2.828l-7 7a2 2 0 01-2.828 0l-7-7A2 2 0 013 12V7a4 4 0 014-4z" />
            </IconButton>
          )}
          <IconButton title={t('panel.screenshot')} onClick={screenshot}>
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 9a2 2 0 012-2h.93a2 2 0 001.664-.89l.812-1.22A2 2 0 0110.07 4h3.86a2 2 0 011.664.89l.812 1.22A2 2 0 0018.07 7H19a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2V9z" />
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 13a3 3 0 11-6 0 3 3 0 016 0z" />
          </IconButton>
          <IconButton title={t('panel.fullscreen')} onClick={() => toggleFullscreen(panelIndex)} active={panel.isFullscreen}>
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4" />
          </IconButton>
        </div>
      </div>

      <div className="flex-1 relative flex items-center justify-center bg-black/50 min-h-0 overflow-hidden">
        {type === '3d' ? <PointCloud3D />
          : type === 'scene_graph' ? <div className="absolute inset-0 p-2"><SceneGraphView /></div>
          : type === 'medical' ? <div className="absolute inset-0 overflow-y-auto p-3"><MedicalScanPanel /></div>
            : frame.image ? <canvas ref={canvasRef} className="max-w-full max-h-full object-contain" />
              : (
                <div className="flex flex-col items-center gap-3 text-white/30">
                  <div className="w-14 h-14 rounded-2xl bg-white/5 flex items-center justify-center text-2xl">{PANEL_ICON[type]}</div>
                  <span className="text-xs">{t('panel.waiting')}</span>
                </div>
              )}

        {!enabled && module && (frame.image || !isCanvas) && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/55 backdrop-blur-[2px]">
            <div className="text-center">
              <div className="text-xs text-white/60 mb-2">{t('panel.disabled')}: {t(`modules.${module}`)}</div>
              <button onClick={() => toggleModule(module)}
                className="px-3 py-1 rounded-lg text-xs bg-omni-500/25 border border-omni-500/40 text-omni-200 hover:bg-omni-500/40">
                {t('panel.enable')}
              </button>
            </div>
          </div>
        )}
        {moduleError && enabled && (
          <div className="absolute bottom-2 left-2 right-2 text-[10px] text-red-300 bg-red-950/70 px-2 py-1 rounded">⚠ {moduleError}</div>
        )}
      </div>
    </div>
  )
}

const IconButton: React.FC<{ title: string; onClick: () => void; active?: boolean; children: React.ReactNode }> = (
  { title, onClick, active, children },
) => (
  <button onClick={onClick} title={title}
    className={`p-1 rounded transition-colors ${active ? 'text-omni-300 bg-omni-500/15' : 'text-white/45 hover:text-white hover:bg-white/10'}`}>
    <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">{children}</svg>
  </button>
)
