/**
 * OMNIVIS — Input sources (webcam, image/video file, server-side stream URL)
 */
import React, { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import toast from 'react-hot-toast'
import { useOmnivisStore } from '../store/omnivis.store'
import { stream } from '../lib/stream'
import { useCamera } from '../hooks/useCamera'
import { useFramePump } from '../hooks/useFramePump'

// ── Webcam ───────────────────────────────────────────────────
export const WebcamSource: React.FC = () => {
  const running = useOmnivisStore((s) => s.isRunning)
  const { videoRef, isActive, error } = useCamera(running)
  useFramePump(videoRef, running && isActive)
  return (
    <div className="space-y-1.5">
      <div className={`relative rounded-lg overflow-hidden bg-black/50 aspect-video ${running ? '' : 'hidden'}`}>
        <video ref={videoRef} muted playsInline className="w-full h-full object-cover" />
        {running && isActive && (
          <span className="absolute top-1.5 left-1.5 flex items-center gap-1 text-[9px] font-bold text-red-300 bg-black/60 px-1.5 py-0.5 rounded">
            <span className="w-1.5 h-1.5 rounded-full bg-red-500 animate-pulse" /> REC
          </span>
        )}
      </div>
      {error && <div className="text-[10px] text-red-300 bg-red-500/10 border border-red-500/20 rounded px-2 py-1">📷 {error}</div>}
    </div>
  )
}

// ── File (image / video) ─────────────────────────────────────
function imageToJpeg(url: string, maxWidth = 960): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => {
      const scale = Math.min(1, maxWidth / img.naturalWidth)
      const c = document.createElement('canvas')
      c.width = Math.round(img.naturalWidth * scale)
      c.height = Math.round(img.naturalHeight * scale)
      c.getContext('2d')!.drawImage(img, 0, 0, c.width, c.height)
      resolve(c.toDataURL('image/jpeg', 0.9))
    }
    img.onerror = reject
    img.src = url
  })
}

export const FileSource: React.FC = () => {
  const { t } = useTranslation()
  const file = useOmnivisStore((s) => s.uploadedFile)
  const setFile = useOmnivisStore((s) => s.setUploadedFile)
  const running = useOmnivisStore((s) => s.isRunning)
  const videoRef = useRef<HTMLVideoElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const imageJpeg = useRef<string | null>(null)

  useFramePump(videoRef, running && file?.kind === 'video')

  const pick = useCallback((f: File | undefined) => {
    if (!f) return
    const kind = f.type.startsWith('image/') ? 'image' : f.type.startsWith('video/') ? 'video' : null
    if (!kind) return
    const old = useOmnivisStore.getState().uploadedFile
    if (old) URL.revokeObjectURL(old.url)
    imageJpeg.current = null
    setFile({ kind, name: f.name, url: URL.createObjectURL(f) })
  }, [setFile])

  // Video playback follows the running state.
  useEffect(() => {
    const v = videoRef.current
    if (!v || file?.kind !== 'video') return
    if (running) v.play().catch(() => undefined)
    else v.pause()
  }, [running, file])

  // Still image: send once, and again whenever the pipeline configuration changes.
  useEffect(() => {
    if (!running || file?.kind !== 'image') return
    let cancelled = false
    let poll: ReturnType<typeof setInterval> | null = null
    const send = async () => {
      if (!imageJpeg.current) {
        try {
          imageJpeg.current = await imageToJpeg(file.url)
        } catch {
          toast.error(`Could not read image "${file.name}"`)
          useOmnivisStore.getState().setRunning(false)
          return
        }
      }
      if (cancelled) return
      if (poll) clearInterval(poll)
      poll = setInterval(() => {
        if (cancelled) return
        if (stream.sendFrame(imageJpeg.current!)) { clearInterval(poll!); poll = null }
      }, 30)
    }
    send()
    let debounce: ReturnType<typeof setTimeout> | null = null
    const unsub = useOmnivisStore.subscribe((s, p) => {
      if (s.modules !== p.modules || s.confidenceThreshold !== p.confidenceThreshold ||
          s.nmsThreshold !== p.nmsThreshold || s.selectedModel !== p.selectedModel || s.privacyBlur !== p.privacyBlur) {
        if (debounce) clearTimeout(debounce)
        debounce = setTimeout(send, 200)
      }
    })
    return () => {
      cancelled = true
      unsub()
      if (poll) clearInterval(poll)
      if (debounce) clearTimeout(debounce)
    }
  }, [running, file])

  if (!file) {
    return (
      <div
        className={`border border-dashed rounded-lg p-4 text-center cursor-pointer transition-colors
          ${dragging ? 'border-omni-400 bg-omni-500/10' : 'border-white/20 hover:border-omni-500/50'}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); pick(e.dataTransfer.files[0]) }}
        onClick={() => inputRef.current?.click()}
      >
        <input ref={inputRef} type="file" accept="image/*,video/*" className="hidden"
          onChange={(e) => { pick(e.target.files?.[0]); e.target.value = '' }} />
        <div className="text-xl mb-1">📁</div>
        <div className="text-[11px] text-white/55">{t('controls.dropFile')}</div>
        <div className="text-[9px] text-white/25 mt-1">{t('controls.fileTypes')}</div>
      </div>
    )
  }

  return (
    <div className="space-y-1.5">
      <div className="relative rounded-lg overflow-hidden bg-black/50">
        {file.kind === 'image'
          ? <img src={file.url} alt={file.name} className="w-full max-h-36 object-contain" />
          : <video ref={videoRef} src={file.url} controls muted playsInline loop className="w-full max-h-40 object-contain" />}
      </div>
      <div className="flex items-center justify-between text-[10px] text-white/55">
        <span className="truncate">{file.kind === 'image' ? '🖼️' : '🎬'} {file.name}</span>
        <button onClick={() => { URL.revokeObjectURL(file.url); setFile(null) }}
          className="text-red-400 hover:text-red-300 ml-2" title="Remove">✕</button>
      </div>
    </div>
  )
}

// ── Stream URL (processed server-side) ───────────────────────
export const StreamSource: React.FC = () => {
  const { t } = useTranslation()
  const url = useOmnivisStore((s) => s.streamUrl)
  const setUrl = useOmnivisStore((s) => s.setStreamUrl)
  const state = useOmnivisStore((s) => s.streamState)
  const running = useOmnivisStore((s) => s.isRunning)
  return (
    <div className="space-y-1.5">
      <input type="text" value={url} onChange={(e) => setUrl(e.target.value)} disabled={running}
        placeholder={t('controls.streamPlaceholder')}
        className="w-full bg-white/5 border border-white/10 rounded-lg px-3 py-1.5 text-xs text-white/85 placeholder-white/25 focus:outline-none focus:border-omni-500/50 disabled:opacity-60" />
      {state !== 'idle' && (
        <div className={`text-[10px] ${state === 'error' ? 'text-red-300' : state === 'live' ? 'text-emerald-300' : 'text-amber-300 animate-pulse'}`}>
          ● {state === 'connecting' ? 'Connecting…' : state === 'live' ? 'Live' : 'Error'}
        </div>
      )}
    </div>
  )
}
