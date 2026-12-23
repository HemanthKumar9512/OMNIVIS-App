/**
 * OMNIVIS — Global state (Zustand)
 */
import { create } from 'zustand'

// ── Types ──────────────────────────────────────────────────
export interface BBox { x1: number; y1: number; x2: number; y2: number }

export interface Detection {
  class_name: string
  class_id: number
  confidence: number
  bbox: BBox
  track_id?: number
  nearness?: number
  polygon?: number[][]
}

export interface Track {
  track_id: number
  class_name: string
  confidence: number
  bbox: BBox
  center: number[]
  velocity: number[]
  nearness?: number
}

export interface Prediction { path: number[][]; uncertainty: number[]; speed_px_per_frame: number }

export interface Face { bbox: BBox; confidence: number | null; landmarks: number[][] }

export interface PosePerson {
  bbox: BBox
  confidence: number
  keypoints: number[][]
  track_id?: number
  posture?: 'standing' | 'sitting' | 'walking' | 'running' | 'fallen'
  angles?: Record<string, number>
  torso_tilt?: number
  cadence_spm?: number
  knee_symmetry?: number
}

export type Severity = 'green' | 'yellow' | 'red'

export interface AnomalyAlert {
  id: string
  timestamp: number
  type: string
  severity: Severity
  score: number
  description: string
}

export interface SceneNode { id: number; label: string; confidence: number; center: number[]; track_id?: number }
export interface SceneEdge { source: number; target: number; predicate: string; confidence: number }
export interface Triplet { subject: string; predicate: string; object: string; confidence: number }
export interface SceneGraph { nodes: SceneNode[]; edges: SceneEdge[]; triplets: Triplet[] }

export interface PointCloud { positions: Float32Array; colors: Float32Array; count: number; method: string }

export interface MetricSample {
  timestamp: number
  fps: number
  inference_ms: number
  detection_count: number
  track_count: number
  cpu_util: number
  gpu_util: number
}

export interface ModuleStatus { state: 'pending' | 'loading' | 'ready' | 'error'; detail: string }

export interface ServerInfo {
  version: string
  device: string
  gpu: boolean
  default_model: string
  loaded_models: string[]
  available_models?: string[]
  runtime?: 'torch' | 'onnx'
}

export type ModuleName =
  | 'detection' | 'segmentation' | 'face' | 'optical_flow' | 'depth' | 'reconstruction'
  | 'tracking' | 'scene_graph' | 'trajectory' | 'anomaly' | 'gait'

export type CanvasPanelType =
  | 'detection' | 'segmentation' | 'tracking' | 'depth' | 'flow' | 'face' | 'gait' | '3d' | 'scene_graph' | 'medical'

export interface PanelConfig { type: CanvasPanelType; isFullscreen: boolean; showLabels: boolean }

export type InputSource = 'webcam' | 'file' | 'stream'
export type ThemeMode = 'dark' | 'light'
export type Language = 'en' | 'ta' | 'hi'

export interface UploadedFile { kind: 'image' | 'video'; name: string; url: string }

/** Everything derived from the latest processed frame — replaced atomically per result. */
export interface FrameState {
  image: HTMLImageElement | null
  width: number
  height: number
  frameIndex: number
  detections: Detection[]
  detectionModel: string | null
  loadingModel: string | null
  hasMasks: boolean
  tracks: Track[]
  trails: Record<string, number[][]>
  predictions: Record<string, Prediction>
  faces: Face[]
  faceDetector: string | null
  persons: PosePerson[]
  poseLoading: boolean
  sceneGraph: SceneGraph
  flowImage: HTMLImageElement | null
  flowStats: { mean: number; max: number; moving: number; direction: number | null; method: string } | null
  depthImage: HTMLImageElement | null
  depthModel: string | null
  timings: Record<string, number>
}

export const emptyFrame: FrameState = {
  image: null, width: 0, height: 0, frameIndex: 0,
  detections: [], detectionModel: null, loadingModel: null, hasMasks: false,
  tracks: [], trails: {}, predictions: {}, faces: [], faceDetector: null,
  persons: [], poseLoading: false, sceneGraph: { nodes: [], edges: [], triplets: [] },
  flowImage: null, flowStats: null, depthImage: null, depthModel: null, timings: {},
}

export const DEFAULT_MODULES: Record<ModuleName, boolean> = {
  detection: true, segmentation: true, face: true, optical_flow: true, depth: true,
  reconstruction: true, tracking: true, scene_graph: true, trajectory: true, anomaly: true, gait: false,
}

const savedTheme = (localStorage.getItem('omnivis.theme') as ThemeMode) || 'dark'
const savedLang = (localStorage.getItem('omnivis.lang') as Language) || 'en'

interface OmnivisStore {
  // Connection & server
  isConnected: boolean
  setConnected: (v: boolean) => void
  serverInfo: ServerInfo | null
  moduleStatus: Record<string, ModuleStatus>
  setServerHello: (info: ServerInfo, status: Record<string, ModuleStatus>) => void
  sessionId: string | null
  setSessionId: (id: string | null) => void

  // Appearance
  theme: ThemeMode
  toggleTheme: () => void
  language: Language
  setLanguage: (l: Language) => void

  // Input
  inputSource: InputSource
  setInputSource: (s: InputSource) => void
  streamUrl: string
  setStreamUrl: (u: string) => void
  uploadedFile: UploadedFile | null
  setUploadedFile: (f: UploadedFile | null) => void
  isRunning: boolean
  setRunning: (v: boolean) => void
  streamState: 'idle' | 'connecting' | 'live' | 'error'
  setStreamState: (s: 'idle' | 'connecting' | 'live' | 'error') => void

  // Pipeline configuration
  modules: Record<ModuleName, boolean>
  toggleModule: (name: ModuleName) => void
  setModules: (modules: Partial<Record<ModuleName, boolean>>) => void
  confidenceThreshold: number
  setConfidenceThreshold: (v: number) => void
  nmsThreshold: number
  setNmsThreshold: (v: number) => void
  selectedModel: string
  setSelectedModel: (m: string) => void
  privacyBlur: boolean
  togglePrivacyBlur: () => void

  // Panels
  panels: PanelConfig[]
  setPanelType: (idx: number, type: CanvasPanelType) => void
  togglePanelFullscreen: (idx: number) => void
  togglePanelLabels: (idx: number) => void

  // Live results
  frame: FrameState
  setFrame: (f: FrameState) => void
  pointCloud: PointCloud | null
  setPointCloud: (pc: PointCloud | null) => void
  alertLevel: Severity
  activeAnomalies: AnomalyAlert[]
  anomalies: AnomalyAlert[]
  setAnomalyState: (level: Severity, active: AnomalyAlert[], events: AnomalyAlert[]) => void
  clearAnomalies: () => void

  // Metrics
  metricsHistory: MetricSample[]
  currentFps: number
  currentInferenceMs: number
  systemMetrics: { cpu_percent: number; memory_percent: number; gpu_util: number; gpu_memory_mb: number }
  addMetrics: (m: MetricSample, sys: OmnivisStore['systemMetrics']) => void

  // Recording
  isRecording: boolean
  setRecording: (v: boolean) => void

  resetLive: () => void
}

export const useOmnivisStore = create<OmnivisStore>((set) => ({
  isConnected: false,
  setConnected: (v) => set({ isConnected: v }),
  serverInfo: null,
  moduleStatus: {},
  setServerHello: (info, status) => set({ serverInfo: info, moduleStatus: status }),
  sessionId: null,
  setSessionId: (id) => set({ sessionId: id }),

  theme: savedTheme,
  toggleTheme: () => set((s) => {
    const theme = s.theme === 'dark' ? 'light' : 'dark'
    localStorage.setItem('omnivis.theme', theme)
    return { theme }
  }),
  language: savedLang,
  setLanguage: (language) => {
    localStorage.setItem('omnivis.lang', language)
    set({ language })
  },

  inputSource: 'webcam',
  setInputSource: (inputSource) => set({ inputSource, isRunning: false }),
  streamUrl: '',
  setStreamUrl: (streamUrl) => set({ streamUrl }),
  uploadedFile: null,
  setUploadedFile: (uploadedFile) => set({ uploadedFile, isRunning: false }),
  isRunning: false,
  setRunning: (isRunning) => set({ isRunning }),
  streamState: 'idle',
  setStreamState: (streamState) => set({ streamState }),

  modules: { ...DEFAULT_MODULES },
  toggleModule: (name) => set((s) => ({ modules: { ...s.modules, [name]: !s.modules[name] } })),
  setModules: (modules) => set((s) => ({ modules: { ...s.modules, ...modules } })),
  confidenceThreshold: 0.35,
  setConfidenceThreshold: (confidenceThreshold) => set({ confidenceThreshold }),
  nmsThreshold: 0.45,
  setNmsThreshold: (nmsThreshold) => set({ nmsThreshold }),
  selectedModel: 'yolov8n',
  setSelectedModel: (selectedModel) => set({ selectedModel }),
  privacyBlur: false,
  togglePrivacyBlur: () => set((s) => ({ privacyBlur: !s.privacyBlur })),

  panels: [
    { type: 'detection', isFullscreen: false, showLabels: true },
    { type: 'depth', isFullscreen: false, showLabels: true },
    { type: 'tracking', isFullscreen: false, showLabels: true },
    { type: '3d', isFullscreen: false, showLabels: true },
  ],
  setPanelType: (idx, type) => set((s) => {
    const panels = [...s.panels]
    panels[idx] = { ...panels[idx], type }
    return { panels }
  }),
  togglePanelFullscreen: (idx) => set((s) => {
    const panels = s.panels.map((p, i) => ({ ...p, isFullscreen: i === idx ? !p.isFullscreen : false }))
    return { panels }
  }),
  togglePanelLabels: (idx) => set((s) => {
    const panels = [...s.panels]
    panels[idx] = { ...panels[idx], showLabels: !panels[idx].showLabels }
    return { panels }
  }),

  frame: emptyFrame,
  setFrame: (frame) => set({ frame }),
  pointCloud: null,
  setPointCloud: (pointCloud) => set({ pointCloud }),
  alertLevel: 'green',
  activeAnomalies: [],
  anomalies: [],
  setAnomalyState: (alertLevel, activeAnomalies, events) => set((s) => ({
    alertLevel,
    activeAnomalies,
    anomalies: events.length ? [...events, ...s.anomalies].slice(0, 200) : s.anomalies,
  })),
  clearAnomalies: () => set({ anomalies: [] }),

  metricsHistory: [],
  currentFps: 0,
  currentInferenceMs: 0,
  systemMetrics: { cpu_percent: 0, memory_percent: 0, gpu_util: 0, gpu_memory_mb: 0 },
  addMetrics: (m, systemMetrics) => set((s) => ({
    metricsHistory: [...s.metricsHistory, m].slice(-120),
    currentFps: m.fps,
    currentInferenceMs: m.inference_ms,
    systemMetrics,
  })),

  isRecording: false,
  setRecording: (isRecording) => set({ isRecording }),

  resetLive: () => set({
    frame: emptyFrame, pointCloud: null, alertLevel: 'green', activeAnomalies: [],
    metricsHistory: [], currentFps: 0, currentInferenceMs: 0,
  }),
}))
