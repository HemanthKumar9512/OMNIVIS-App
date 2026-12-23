/**
 * OMNIVIS — Scene graph view
 * Nodes are placed at their real image positions (with collision relaxation),
 * so the graph mirrors the scene layout and stays stable between frames.
 */
import React, { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { useOmnivisStore } from '../store/omnivis.store'
import { classColor } from '../lib/draw'

const PRED_COLOR: Record<string, string> = {
  holding: '#f59e0b', using: '#f59e0b', wearing: '#f59e0b', riding: '#ec4899', 'sitting on': '#06b6d4',
  inside: '#a78bfa', on: '#10b981', 'in front of': '#38bdf8', behind: '#38bdf8',
}

export const SceneGraphView: React.FC<{ compact?: boolean }> = ({ compact }) => {
  const { t } = useTranslation()
  const graph = useOmnivisStore((s) => s.frame.sceneGraph)
  const dets = useOmnivisStore((s) => s.frame.detections)
  const fw = useOmnivisStore((s) => s.frame.width) || 640
  const fh = useOmnivisStore((s) => s.frame.height) || 480
  const W = 400, H = Math.round((400 * fh) / fw)

  const layout = useMemo(() => {
    const classIds: Record<string, number> = {}
    dets.forEach((d) => { classIds[d.class_name] = d.class_id })
    const pts = graph.nodes.map((n) => ({
      x: 24 + n.center[0] * (W - 48), y: 24 + n.center[1] * (H - 48),
      r: 9 + n.confidence * 7, node: n, color: classColor(classIds[n.label] ?? n.id),
    }))
    for (let iter = 0; iter < 40; iter++) {  // resolve overlaps
      for (let i = 0; i < pts.length; i++) {
        for (let j = i + 1; j < pts.length; j++) {
          const dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y
          const d = Math.hypot(dx, dy) || 0.01, min = pts[i].r + pts[j].r + 18
          if (d < min) {
            const push = (min - d) / 2, ux = dx / d, uy = dy / d
            pts[i].x -= ux * push; pts[i].y -= uy * push
            pts[j].x += ux * push; pts[j].y += uy * push
          }
        }
      }
    }
    pts.forEach((p) => { p.x = Math.max(p.r, Math.min(W - p.r, p.x)); p.y = Math.max(p.r, Math.min(H - p.r, p.y)) })
    return pts
  }, [graph, dets, W, H])

  // Fit the view to the occupied area (labels included) so the graph fills short/wide panels.
  const viewBox = useMemo(() => {
    if (!layout.length) return `0 0 ${W} ${H}`
    const pad = 48
    let x0 = Math.min(...layout.map((p) => p.x - p.r)) - pad, x1 = Math.max(...layout.map((p) => p.x + p.r)) + pad
    let y0 = Math.min(...layout.map((p) => p.y - p.r)) - pad, y1 = Math.max(...layout.map((p) => p.y + p.r)) + pad
    const minW = 220, minH = 140
    if (x1 - x0 < minW) { const c = (x0 + x1) / 2; x0 = c - minW / 2; x1 = c + minW / 2 }
    if (y1 - y0 < minH) { const c = (y0 + y1) / 2; y0 = c - minH / 2; y1 = c + minH / 2 }
    return `${x0.toFixed(1)} ${y0.toFixed(1)} ${(x1 - x0).toFixed(1)} ${(y1 - y0).toFixed(1)}`
  }, [layout, W, H])

  return (
    <div className="w-full h-full flex flex-col min-h-0">
      <svg viewBox={viewBox} className={`w-full ${compact ? 'h-[170px]' : 'flex-1 min-h-0'} rounded-lg bg-black/30`}
        preserveAspectRatio="xMidYMid meet">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(165,180,252,0.8)" />
          </marker>
        </defs>
        {layout.length === 0 && (
          <text x={W / 2} y={H / 2} textAnchor="middle" fill="rgba(255,255,255,0.25)" fontSize="13">{t('panel.noNodes')}</text>
        )}
        {graph.edges.map((e, i) => {
          const a = layout[e.source], b = layout[e.target]
          if (!a || !b) return null
          const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1
          const x1 = a.x + (dx / d) * a.r, y1 = a.y + (dy / d) * a.r
          const x2 = b.x - (dx / d) * (b.r + 3), y2 = b.y - (dy / d) * (b.r + 3)
          const c = PRED_COLOR[e.predicate] || 'rgba(165,180,252,0.7)'
          return (
            <g key={i} opacity={0.35 + e.confidence * 0.65}>
              <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={c} strokeWidth={1.2 + e.confidence} markerEnd="url(#arrow)" />
              <text x={(x1 + x2) / 2} y={(y1 + y2) / 2 - 4} textAnchor="middle" fill={c} fontSize="10" fontWeight={600}
                paintOrder="stroke" stroke="#020617" strokeWidth={3}>{e.predicate}</text>
            </g>
          )
        })}
        {layout.map((p, i) => (
          <g key={i}>
            <circle cx={p.x} cy={p.y} r={p.r} fill={p.color} fillOpacity={0.3} stroke={p.color} strokeWidth={1.5} />
            <text x={p.x} y={p.y + p.r + 12} textAnchor="middle" fill="#e2e8f0" fontSize="11" fontWeight={500}
              paintOrder="stroke" stroke="#020617" strokeWidth={3}>
              {p.node.label}{p.node.track_id != null ? ` #${p.node.track_id}` : ''}
            </text>
          </g>
        ))}
      </svg>
      {graph.triplets.length > 0 && (
        <div className={`mt-2 space-y-0.5 overflow-y-auto ${compact ? 'max-h-[84px]' : 'max-h-[30%]'}`}>
          {graph.triplets.slice(0, 8).map((tr, i) => (
            <div key={i} className="text-[11px] text-white/50 flex items-center gap-1.5">
              <span className="text-omni-300">{tr.subject}</span>
              <span className="text-amber-300/80 italic">{tr.predicate}</span>
              <span className="text-emerald-300">{tr.object}</span>
              <span className="ml-auto font-mono text-white/25">{(tr.confidence * 100).toFixed(0)}%</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
