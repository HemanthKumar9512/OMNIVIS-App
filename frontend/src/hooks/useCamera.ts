/**
 * OMNIVIS — Webcam hook
 * Attaches a getUserMedia stream to a <video> element while `enabled`.
 */
import { useEffect, useRef, useState } from 'react'

export function useCamera(enabled: boolean, width = 1280, height = 720) {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const [isActive, setIsActive] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!enabled) return
    let stream: MediaStream | null = null
    let cancelled = false

    ;(async () => {
      try {
        setError(null)
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error('Camera API unavailable — open the app via http://localhost or HTTPS')
        }
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: width }, height: { ideal: height }, facingMode: 'user' },
          audio: false,
        })
        if (cancelled) return stream.getTracks().forEach((t) => t.stop())
        const video = videoRef.current
        if (video) {
          video.srcObject = stream
          await video.play()
        }
        setIsActive(true)
      } catch (err: any) {
        const msg = err?.name === 'NotAllowedError' ? 'Camera permission denied'
          : err?.name === 'NotFoundError' ? 'No camera found' : err?.message || 'Camera unavailable'
        setError(msg)
        setIsActive(false)
      }
    })()

    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
      if (videoRef.current) videoRef.current.srcObject = null
      setIsActive(false)
    }
  }, [enabled, width, height])

  return { videoRef, isActive, error }
}
