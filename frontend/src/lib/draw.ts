/**
 * OMNIVIS — canvas overlay renderers
 */
import type { Detection, Face, PosePerson, Prediction, Track } from '../store/omnivis.store'

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  if (typeof ctx.roundRect === 'function') ctx.roundRect(x, y, w, h, r)
  else ctx.rect(x, y, w, h)
}

const PALETTE = [
  '#6366f1', '#10b981', '#f59e0b', '#ec4899', '#06b6d4', '#ef4444', '#8b5cf6', '#84cc16',
  '#f97316', '#14b8a6', '#e11d48', '#3b82f6', '#a855f7', '#22c55e', '#eab308', '#0ea5e9',
]

export function classColor(classId: number): string {
  return PALETTE[((classId % PALETTE.length) + PALETTE.length) % PALETTE.length]
}

export function trackColor(trackId: number): string {
  return `hsl(${(trackId * 137.508) % 360}, 85%, 58%)`
}

function withAlpha(hex: string, alpha: number): string {
  if (hex.startsWith('hsl')) return hex.replace('hsl', 'hsla').replace(')', `, ${alpha})`)
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`
}

/** Scale factor so strokes/text stay readable regardless of frame resolution. */
export function uiScale(ctx: CanvasRenderingContext2D) {
  return Math.max(1, ctx.canvas.width / 640)
}

export function drawLabel(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string,
  textColor = '#fff') {
  const s = uiScale(ctx)
  ctx.font = `600 ${11 * s}px Inter, system-ui, sans-serif`
  const w = ctx.measureText(text).width + 8 * s
  const h = 16 * s
  const top = y - h < 0 ? y : y - h
  ctx.fillStyle = color
  ctx.beginPath()
  roundRect(ctx, x, top, w, h, 3 * s)
  ctx.fill()
  ctx.fillStyle = textColor
  ctx.textBaseline = 'middle'
  ctx.fillText(text, x + 4 * s, top + h / 2 + 0.5)
  ctx.textBaseline = 'alphabetic'
}

export function drawBadge(ctx: CanvasRenderingContext2D, lines: string[], color: string) {
  const s = uiScale(ctx)
  ctx.font = `600 ${11 * s}px Inter, system-ui, sans-serif`
  const w = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 16 * s
  const h = (lines.length * 15 + 10) * s
  ctx.fillStyle = 'rgba(2, 6, 23, 0.72)'
  ctx.beginPath()
  roundRect(ctx, 8 * s, 8 * s, w, h, 6 * s)
  ctx.fill()
  ctx.fillStyle = color
  ctx.fillRect(8 * s, 8 * s, 3 * s, h)
  ctx.fillStyle = '#e2e8f0'
  lines.forEach((l, i) => ctx.fillText(l, 18 * s, (8 + 17 + i * 15) * s - 4 * s))
}

function nearnessLabel(n?: number) {
  if (n == null) return ''
  return n > 0.66 ? ' · near' : n > 0.33 ? ' · mid' : ' · far'
}

export function drawDetections(ctx: CanvasRenderingContext2D, dets: Detection[], opts: { labels: boolean; masks: boolean }) {
  const s = uiScale(ctx)
  for (const d of dets) {
    const c = classColor(d.class_id)
    const { x1, y1, x2, y2 } = d.bbox
    if (opts.masks && d.polygon?.length) {
      ctx.fillStyle = withAlpha(c, 0.22)
      tracePolygon(ctx, d.polygon)
      ctx.fill()
    }
    ctx.strokeStyle = c
    ctx.lineWidth = 2 * s
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
    if (opts.labels) {
      const id = d.track_id != null ? ` #${d.track_id}` : ''
      drawLabel(ctx, `${d.class_name}${id} ${(d.confidence * 100).toFixed(0)}%${nearnessLabel(d.nearness)}`, x1, y1, c)
    }
  }
}

function tracePolygon(ctx: CanvasRenderingContext2D, poly: number[][]) {
  ctx.beginPath()
  poly.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
  ctx.closePath()
}

export function drawSegmentation(ctx: CanvasRenderingContext2D, dets: Detection[], labels: boolean) {
  const s = uiScale(ctx)
  // Dim the background so instances pop.
  ctx.fillStyle = 'rgba(2, 6, 23, 0.35)'
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height)
  for (const d of dets) {
    if (!d.polygon?.length) continue
    const c = classColor(d.class_id)
    ctx.fillStyle = withAlpha(c, 0.5)
    tracePolygon(ctx, d.polygon)
    ctx.fill()
    ctx.strokeStyle = c
    ctx.lineWidth = 1.5 * s
    ctx.stroke()
  }
  if (labels) {
    for (const d of dets) {
      if (!d.polygon?.length) continue
      const cx = (d.bbox.x1 + d.bbox.x2) / 2
      drawLabel(ctx, d.class_name, cx - 20 * s, d.bbox.y1 + 18 * s, classColor(d.class_id))
    }
  }
}

export function drawTracks(ctx: CanvasRenderingContext2D, tracks: Track[], trails: Record<string, number[][]>,
  predictions: Record<string, Prediction>, labels: boolean) {
  const s = uiScale(ctx)
  for (const [id, pts] of Object.entries(trails)) {
    if (pts.length < 2) continue
    const c = trackColor(Number(id))
    ctx.lineCap = 'round'
    for (let i = 1; i < pts.length; i++) {
      ctx.strokeStyle = withAlpha(c, 0.15 + 0.85 * (i / pts.length))
      ctx.lineWidth = (1 + 2.5 * (i / pts.length)) * s
      ctx.beginPath()
      ctx.moveTo(pts[i - 1][0], pts[i - 1][1])
      ctx.lineTo(pts[i][0], pts[i][1])
      ctx.stroke()
    }
  }
  for (const [id, pred] of Object.entries(predictions)) {
    const tr = tracks.find((t) => String(t.track_id) === id)
    if (!tr || !pred.path.length) continue
    const c = trackColor(Number(id))
    ctx.setLineDash([6 * s, 5 * s])
    ctx.strokeStyle = withAlpha(c, 0.9)
    ctx.lineWidth = 2 * s
    ctx.beginPath()
    ctx.moveTo(tr.center[0], tr.center[1])
    pred.path.forEach(([x, y]) => ctx.lineTo(x, y))
    ctx.stroke()
    ctx.setLineDash([])
    const [ex, ey] = pred.path[pred.path.length - 1]
    const r = Math.min(pred.uncertainty[pred.uncertainty.length - 1] ?? 8, 80)
    ctx.fillStyle = withAlpha(c, 0.12)
    ctx.strokeStyle = withAlpha(c, 0.5)
    ctx.beginPath()
    ctx.arc(ex, ey, Math.max(r, 6 * s), 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
  }
  for (const t of tracks) {
    const c = trackColor(t.track_id)
    const { x1, y1, x2, y2 } = t.bbox
    ctx.strokeStyle = c
    ctx.lineWidth = 2 * s
    const L = Math.min(18 * s, (x2 - x1) / 3, (y2 - y1) / 3)
    ctx.beginPath()  // corner brackets
    ctx.moveTo(x1, y1 + L); ctx.lineTo(x1, y1); ctx.lineTo(x1 + L, y1)
    ctx.moveTo(x2 - L, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + L)
    ctx.moveTo(x2, y2 - L); ctx.lineTo(x2, y2); ctx.lineTo(x2 - L, y2)
    ctx.moveTo(x1 + L, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - L)
    ctx.stroke()
    ctx.fillStyle = c
    ctx.beginPath()
    ctx.arc(t.center[0], t.center[1], 3 * s, 0, Math.PI * 2)
    ctx.fill()
    if (labels) drawLabel(ctx, `#${t.track_id} ${t.class_name}`, x1, y1, c, '#020617')
  }
}

export function drawFaces(ctx: CanvasRenderingContext2D, img: HTMLImageElement, faces: Face[], blur: boolean) {
  const s = uiScale(ctx)
  for (const f of faces) {
    const { x1, y1, x2, y2 } = f.bbox
    if (blur) {
      ctx.save()
      ctx.beginPath()
      ctx.ellipse((x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 1.8, (y2 - y1) / 1.6, 0, 0, Math.PI * 2)
      ctx.clip()
      ctx.filter = `blur(${Math.max(8, (x2 - x1) / 6)}px)`
      ctx.drawImage(img, 0, 0, ctx.canvas.width, ctx.canvas.height)
      ctx.restore()
      ctx.filter = 'none'
    }
    ctx.strokeStyle = '#a78bfa'
    ctx.lineWidth = 2 * s
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
    ctx.fillStyle = '#f0abfc'
    for (const [lx, ly] of f.landmarks) {
      ctx.beginPath()
      ctx.arc(lx, ly, 2.5 * s, 0, Math.PI * 2)
      ctx.fill()
    }
    if (f.confidence != null) drawLabel(ctx, `face ${(f.confidence * 100).toFixed(0)}%`, x1, y1, '#8b5cf6')
  }
}

const SKELETON: [number, number][] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4],
]
const POSTURE_COLOR: Record<string, string> = {
  standing: '#10b981', sitting: '#06b6d4', walking: '#6366f1', running: '#f59e0b', fallen: '#ef4444',
}

export function drawPose(ctx: CanvasRenderingContext2D, persons: PosePerson[], labels: boolean) {
  const s = uiScale(ctx)
  for (const p of persons) {
    const c = POSTURE_COLOR[p.posture || 'standing']
    const k = p.keypoints
    ctx.lineWidth = 3 * s
    ctx.lineCap = 'round'
    for (const [a, b] of SKELETON) {
      if (k[a][2] < 0.35 || k[b][2] < 0.35) continue
      ctx.strokeStyle = a <= 4 ? withAlpha('#ffffff', 0.7) : c
      ctx.beginPath()
      ctx.moveTo(k[a][0], k[a][1])
      ctx.lineTo(k[b][0], k[b][1])
      ctx.stroke()
    }
    for (const [x, y, conf] of k) {
      if (conf < 0.35) continue
      ctx.fillStyle = '#fff'
      ctx.beginPath()
      ctx.arc(x, y, 3 * s, 0, Math.PI * 2)
      ctx.fill()
    }
    if (labels) {
      const parts = [p.posture ?? 'person']
      if (p.track_id != null) parts.unshift(`#${p.track_id}`)
      if (p.cadence_spm) parts.push(`${p.cadence_spm.toFixed(0)} spm`)
      if (p.knee_symmetry != null) parts.push(`sym ${(p.knee_symmetry * 100).toFixed(0)}%`)
      drawLabel(ctx, parts.join(' · '), p.bbox.x1, p.bbox.y1, c, '#020617')
    }
  }
}

export function drawFlowLegend(ctx: CanvasRenderingContext2D) {
  const s = uiScale(ctx)
  const r = 22 * s
  const cx = ctx.canvas.width - r - 12 * s, cy = ctx.canvas.height - r - 12 * s
  for (let a = 0; a < 360; a += 6) {
    ctx.fillStyle = `hsl(${a}, 100%, 50%)`
    ctx.beginPath()
    ctx.moveTo(cx, cy)
    ctx.arc(cx, cy, r, (a * Math.PI) / 180, ((a + 7) * Math.PI) / 180)
    ctx.fill()
  }
  const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r)
  g.addColorStop(0, 'rgba(0,0,0,1)')
  g.addColorStop(1, 'rgba(0,0,0,0)')
  ctx.fillStyle = g
  ctx.beginPath()
  ctx.arc(cx, cy, r, 0, Math.PI * 2)
  ctx.fill()
}

export function drawDepthLegend(ctx: CanvasRenderingContext2D) {
  const s = uiScale(ctx)
  const w = 120 * s, h = 8 * s
  const x = ctx.canvas.width - w - 12 * s, y = ctx.canvas.height - h - 22 * s
  const g = ctx.createLinearGradient(x, 0, x + w, 0)
  ;['#000004', '#420a68', '#932667', '#dd513a', '#fca50a', '#fcffa4'].forEach((c, i, arr) => g.addColorStop(i / (arr.length - 1), c))
  ctx.fillStyle = g
  ctx.fillRect(x, y, w, h)
  ctx.fillStyle = '#e2e8f0'
  ctx.font = `500 ${10 * s}px Inter, sans-serif`
  ctx.fillText('far', x, y + h + 12 * s)
  ctx.fillText('near', x + w - ctx.measureText('near').width, y + h + 12 * s)
}

