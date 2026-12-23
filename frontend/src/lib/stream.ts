/**
 * OMNIVIS — real-time stream client
 * One WebSocket per tab (outside React so StrictMode/HMR never duplicate it).
 * Backpressure: only one frame is in flight; capture loops call `isReady()`
 * before grabbing the next frame, so latency never accumulates.
 */
import toast from 'react-hot-toast'
import {
  AnomalyAlert, FrameState, ModuleName, ModuleStatus, PointCloud, Severity, useOmnivisStore,
} from '../store/omnivis.store'

const WS_URL = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/stream`
const INFLIGHT_TIMEOUT_MS = 6000

function loadImage(src: string): Promise<HTMLImageElement> {
  const img = new Image()
  img.src = src
  return img.decode().then(() => img)
}

function unpackPointCloud(points: number[], colors: number[], method: string): PointCloud {
  const count = Math.min(Math.floor(points.length / 3), colors.length)
  const positions = new Float32Array(points.slice(0, count * 3))
  const cols = new Float32Array(count * 3)
  for (let i = 0; i < count; i++) {
    const c = colors[i]
    cols[i * 3] = ((c >> 16) & 255) / 255
    cols[i * 3 + 1] = ((c >> 8) & 255) / 255
    cols[i * 3 + 2] = (c & 255) / 255
  }
  return { positions, colors: cols, count, method }
}

class StreamClient {
  private ws: WebSocket | null = null
  private attempts = 0
  private timer: ReturnType<typeof setTimeout> | null = null
  private inflight = false
  private inflightSince = 0
  private seq = 0
  private pending = new Map<number, string>()
  private started = false
  private lastFrameUrl: string | null = null
  private unsubscribe: (() => void) | null = null
  private lastResultAt = 0
  /** The first hello of a page load adopts the server's defaults (e.g. a lite profile). */
  private adoptedServerDefaults = false

  start() {
    if (this.started) return
    this.started = true
    this.connect()
    this.unsubscribe = useOmnivisStore.subscribe((s, prev) => {
      if (!s.isConnected) return
      if (s.modules !== prev.modules) this.send('config', { modules: s.modules })
      if (s.confidenceThreshold !== prev.confidenceThreshold || s.nmsThreshold !== prev.nmsThreshold ||
          s.selectedModel !== prev.selectedModel || s.privacyBlur !== prev.privacyBlur) {
        this.send('config', this.detectionConfig())
      }
    })
  }

  private detectionConfig() {
    const s = useOmnivisStore.getState()
    return {
      module: 'detection',
      confidence_threshold: s.confidenceThreshold,
      nms_threshold: s.nmsThreshold,
      model_variant: s.selectedModel,
      privacy_blur: s.privacyBlur,
    }
  }

  private connect() {
    try {
      const ws = new WebSocket(WS_URL)
      this.ws = ws
      ws.onopen = () => {
        this.attempts = 0
        this.inflight = false
        useOmnivisStore.getState().setConnected(true)
        // Configuration is synced once the server's hello arrives.
      }
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data)
          this.handle(msg.type, msg.data || {})
        } catch (err) {
          console.error('[OMNIVIS] bad message', err)
        }
      }
      ws.onclose = () => {
        if (this.ws !== ws) return
        this.ws = null
        this.inflight = false
        const store = useOmnivisStore.getState()
        if (store.isConnected) toast.error('Disconnected from OMNIVIS server — reconnecting…', { id: 'conn' })
        store.setConnected(false)
        this.scheduleReconnect()
      }
      ws.onerror = () => ws.close()
    } catch {
      this.scheduleReconnect()
    }
  }

  private scheduleReconnect() {
    if (this.timer) clearTimeout(this.timer)
    const delay = Math.min(1000 * 2 ** this.attempts, 10000)
    this.attempts++
    this.timer = setTimeout(() => this.connect(), delay)
  }

  send(type: string, data: Record<string, unknown> = {}): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false
    this.ws.send(JSON.stringify({ type, data }))
    return true
  }

  /** True when a new frame may be sent (connected and nothing in flight). */
  isReady(): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false
    if (this.inflight && performance.now() - this.inflightSince > INFLIGHT_TIMEOUT_MS) this.inflight = false
    return !this.inflight
  }

  /** Send a JPEG data URL for processing. Returns false if not ready. */
  sendFrame(dataUrl: string): boolean {
    if (!this.isReady()) return false
    const id = ++this.seq
    this.pending.set(id, dataUrl)
    for (const key of this.pending.keys()) if (key < id - 4) this.pending.delete(key)
    this.inflight = true
    this.inflightSince = performance.now()
    return this.send('frame', { frame: dataUrl.slice(dataUrl.indexOf(',') + 1), frame_id: id })
  }

  startSession(sourceType: 'webcam' | 'file_image' | 'file_video') {
    useOmnivisStore.getState().resetLive()
    this.send('start', { source_type: sourceType })
  }

  startUrl(url: string) {
    useOmnivisStore.getState().resetLive()
    useOmnivisStore.getState().setStreamState('connecting')
    this.send('source', { action: 'start', url })
  }

  stopUrl() {
    this.send('source', { action: 'stop' })
    useOmnivisStore.getState().setStreamState('idle')
  }

  private handle(type: string, data: any) {
    const store = useOmnivisStore.getState()
    switch (type) {
      case 'hello': {
        const { modules, version, device, gpu, default_model, loaded_models, available_models, runtime } = data
        store.setServerHello({ version, device, gpu, default_model, loaded_models, available_models, runtime },
          modules as Record<string, ModuleStatus>)
        if (available_models?.length && !available_models.includes(store.selectedModel)) {
          store.setSelectedModel(available_models.includes(default_model) ? default_model : available_models[0])
        }
        if (!this.adoptedServerDefaults && data.enabled) {
          this.adoptedServerDefaults = true
          store.setModules(data.enabled)   // subscription echoes it back to the server
        } else {
          this.send('config', { modules: useOmnivisStore.getState().modules })
        }
        this.send('config', this.detectionConfig())
        break
      }
      case 'session':
        store.setSessionId(data.session_id ?? null)
        break
      case 'config_ack':
        break
      case 'status':
        if (data.source === 'ended' || data.source === 'stopped') {
          store.setStreamState('idle')
          store.setRunning(false)
        }
        if (data.message && data.level !== 'debug') toast(data.message, { id: 'status', icon: 'ℹ️' })
        break
      case 'error':
        this.inflight = false
        if (data.source === 'error') {
          store.setStreamState('error')
          store.setRunning(false)
        }
        toast.error(data.message || 'Server error', { id: `err-${data.message}` })
        break
      case 'result':
        this.inflight = false
        this.onResult(data)
        break
    }
  }

  private async onResult(d: any) {
    const store = useOmnivisStore.getState()
    let frameUrl: string | null = null
    if (d.frame) {
      frameUrl = `data:image/jpeg;base64,${d.frame}`
      if (store.streamState === 'connecting') store.setStreamState('live')
    } else if (d.frame_id != null && this.pending.has(d.frame_id)) {
      frameUrl = this.pending.get(d.frame_id)!
      for (const key of this.pending.keys()) if (key <= d.frame_id) this.pending.delete(key)
    }
    frameUrl = frameUrl ?? this.lastFrameUrl
    if (!frameUrl) return
    this.lastFrameUrl = frameUrl

    const prev = store.frame
    let image: HTMLImageElement, flowImage = prev.flowImage, depthImage = prev.depthImage
    try {
      ;[image, flowImage, depthImage] = await Promise.all([
        loadImage(frameUrl),
        d.optical_flow?.image ? loadImage(`data:image/jpeg;base64,${d.optical_flow.image}`) : Promise.resolve(prev.flowImage),
        d.depth?.image ? loadImage(`data:image/jpeg;base64,${d.depth.image}`) : Promise.resolve(prev.depthImage),
      ])
    } catch {
      return
    }
    const modules = store.modules
    const det = d.detection || {}
    const frame: FrameState = {
      image,
      width: d.frame_size?.[0] ?? image.naturalWidth,
      height: d.frame_size?.[1] ?? image.naturalHeight,
      frameIndex: d.frame_index ?? 0,
      detections: det.detections || [],
      detectionModel: det.model ?? null,
      loadingModel: det.loading_model ?? null,
      hasMasks: !!d.segmentation?.has_masks,
      tracks: d.tracking?.tracks || [],
      trails: d.tracking?.trails || {},
      predictions: d.trajectory?.predictions || {},
      faces: d.face?.faces || [],
      faceDetector: d.face?.detector ?? null,
      persons: d.pose?.persons || [],
      poseLoading: !!d.pose?.loading,
      sceneGraph: d.scene_graph || { nodes: [], edges: [], triplets: [] },
      flowImage: modules.optical_flow ? flowImage : null,
      flowStats: d.optical_flow ? {
        mean: d.optical_flow.mean_magnitude, max: d.optical_flow.max_magnitude,
        moving: d.optical_flow.moving_fraction, direction: d.optical_flow.direction_deg,
        method: d.optical_flow.method,
      } : (modules.optical_flow ? prev.flowStats : null),
      depthImage: modules.depth ? depthImage : null,
      depthModel: d.depth?.model ?? (modules.depth ? prev.depthModel : null),
      timings: d.timings || {},
    }
    store.setFrame(frame)

    if (d.reconstruction?.points?.length) {
      store.setPointCloud(unpackPointCloud(d.reconstruction.points, d.reconstruction.colors, d.reconstruction.method))
    } else if (!modules.reconstruction && store.pointCloud) {
      store.setPointCloud(null)
    }

    if (d.anomaly) {
      const toAlert = (a: any, i: number): AnomalyAlert => ({
        id: `${a.type}-${a.timestamp ?? d.timestamp}-${i}`,
        timestamp: a.timestamp ?? d.timestamp,
        type: a.type, severity: a.severity as Severity, score: a.score ?? 0, description: a.description,
      })
      const events: AnomalyAlert[] = (d.anomaly.events || []).map(toAlert)
      for (const e of events) {
        if (e.severity === 'red') toast.error(e.description, { id: e.type, icon: '🚨' })
      }
      store.setAnomalyState(d.anomaly.alert_level, (d.anomaly.anomalies || []).map(toAlert), events)
    }

    const sys = d.system_metrics || {}
    store.addMetrics({
      timestamp: d.timestamp ?? Date.now() / 1000,
      fps: d.fps ?? 0,
      inference_ms: d.total_inference_ms ?? 0,
      detection_count: frame.detections.length,
      track_count: frame.tracks.length,
      cpu_util: sys.cpu_percent ?? 0,
      gpu_util: sys.gpu_util ?? 0,
    }, {
      cpu_percent: sys.cpu_percent ?? 0, memory_percent: sys.memory_percent ?? 0,
      gpu_util: sys.gpu_util ?? 0, gpu_memory_mb: sys.gpu_memory_mb ?? 0,
    })
    if (d.session_id && d.session_id !== store.sessionId) store.setSessionId(d.session_id)
    this.lastResultAt = performance.now()
  }

  /** Resend the last client frame (e.g. after a threshold change on a still image). */
  resendLast() {
    if (this.lastFrameUrl && this.isReady()) this.sendFrame(this.lastFrameUrl)
  }

  get secondsSinceResult() {
    return this.lastResultAt ? (performance.now() - this.lastResultAt) / 1000 : Infinity
  }
}

export const stream = new StreamClient()
export type { ModuleName }
