/**
 * OMNIVIS — chart data derived from the rolling metrics history
 */
import { useMemo } from 'react'
import { useOmnivisStore } from '../store/omnivis.store'

export function useMetrics() {
  const history = useOmnivisStore((s) => s.metricsHistory)
  const chartData = useMemo(() => history.slice(-60).map((m, i) => ({
    time: i,
    fps: Math.round(m.fps * 10) / 10,
    latency: Math.round(m.inference_ms),
    detections: m.detection_count,
    tracks: m.track_count,
  })), [history])
  return { chartData }
}
