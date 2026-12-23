/**
 * OMNIVIS — Frame pump
 * Samples the current frame of a <video> element and sends it to the server
 * whenever the previous frame has been processed (adaptive frame rate).
 */
import { RefObject, useEffect } from 'react'
import { stream } from '../lib/stream'

const MAX_WIDTH = 640
const JPEG_QUALITY = 0.8

export function captureVideoFrame(video: HTMLVideoElement, canvas: HTMLCanvasElement): string | null {
  const vw = video.videoWidth, vh = video.videoHeight
  if (!vw || !vh) return null
  const scale = Math.min(1, MAX_WIDTH / vw)
  const w = Math.round(vw * scale), h = Math.round(vh * scale)
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w
    canvas.height = h
  }
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  ctx.drawImage(video, 0, 0, w, h)
  return canvas.toDataURL('image/jpeg', JPEG_QUALITY)
}

export function useFramePump(videoRef: RefObject<HTMLVideoElement>, active: boolean) {
  useEffect(() => {
    if (!active) return
    const canvas = document.createElement('canvas')
    let lastTime = -1
    const id = setInterval(() => {
      const video = videoRef.current
      if (!video || video.readyState < 2 || video.paused || video.ended) return
      if (!stream.isReady()) return
      // For files, avoid re-sending an identical frame.
      if (!video.srcObject && video.currentTime === lastTime) return
      lastTime = video.currentTime
      const url = captureVideoFrame(video, canvas)
      if (url) stream.sendFrame(url)
    }, 15)
    return () => clearInterval(id)
  }, [videoRef, active])
}
