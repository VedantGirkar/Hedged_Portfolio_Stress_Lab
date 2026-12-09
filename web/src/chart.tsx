/* One Plotly chart. Every chart goes through here: theme layout, direct end labels, and (for charts over dates)
   one crosshair and one zoom shared by all of them. */
import { createContext, useContext, useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'
import type { Mode, Tokens } from './theme'

export interface Look { mode: Mode; T: Tokens; font: string; mono: string }
export const LookCtx = createContext<Look>(null as any)
export const useLook = () => useContext(LookCtx)

export function merge(a: any, b: any): any {
  const out = { ...a }
  for (const k in b) out[k] = b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] && typeof a[k] === 'object' ? merge(a[k], b[k]) : b[k]
  return out
}

export function baseLayout(L: Look, height: number): any {
  const { T } = L
  const ax = {
    gridcolor: T.grid, linecolor: T.rule, zeroline: false, ticks: '', showline: true, automargin: true,
    tickfont: { color: T.muted, size: 12, family: L.mono }, title: { font: { color: T.muted, size: 12 } },
    showspikes: false,
  }
  const out: any = {
    height, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { family: L.font, color: T.ink, size: 13 },
    margin: { l: 8, r: 12, t: 8, b: 8 }, hovermode: 'x unified',
    hoverlabel: { bgcolor: T.card, bordercolor: T.rule, font: { family: L.mono, color: T.ink, size: 12 } },
    legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', bgcolor: 'rgba(0,0,0,0)', font: { color: T.muted, size: 12 } },
    showlegend: true, uirevision: 'keep',
  }
  for (const k of ['xaxis', 'yaxis', 'xaxis2', 'yaxis2', 'xaxis3', 'yaxis3']) out[k] = { ...ax }
  return out
}

// The last value of the flagship, the twin and SPY written beside each line's end (the legend carries the rest).
// Labels are pushed apart so they never overlap, and the x range is pinned so the labels don't stretch it.
export function endLabels(L: Look, traces: any[], layout: any, fmt: (v: number) => string, log = false) {
  const items = traces.filter(t => t.visible === true && t._lab && t.x?.length).map(t => {
    let i = t.y.length - 1
    while (i > 0 && t.y[i] == null) i--
    return { x: t.x[i], y: t.y[i] as number, c: t.line.color, n: t._lab as string, ty: 0 }
  }).sort((a, b) => b.y - a.y)
  const f = (v: number) => (log ? Math.log10(Math.max(v, 1e-12)) : v)
  const all = traces.filter(t => t.visible === true && t.mode === 'lines').flatMap(t => t.y.filter((v: number | null) => v != null))
  const span = f(Math.max(...all)) - f(Math.min(...all)) || 1
  const gap = (span * 19) / Math.max((layout.height || 360) * 0.6, 120)
  let last = Infinity
  for (const it of items) { let y = f(it.y); if (last - y < gap) y = last - gap; last = y; it.ty = log ? 10 ** y : y }
  layout.annotations = (layout.annotations || []).concat(items.map(it => ({
    x: it.x, y: it.ty, xref: 'x', yref: 'y', xanchor: 'left', xshift: 6, showarrow: false, align: 'left',
    text: `<span style="color:${it.c}">━</span> ${it.n}  <b>${fmt(it.y)}</b>`, font: { size: 12, color: L.T.ink, family: L.mono },
  })))
  const xs = traces.filter(t => t.visible === true && t.x?.length).flatMap(t => [t.x[0], t.x[t.x.length - 1]]).sort()
  if (xs.length) layout.xaxis = { ...layout.xaxis, range: [xs[0], xs[xs.length - 1]] }
  layout.margin = { ...layout.margin, r: Math.max(layout.margin?.r || 0, 210) }
}

/* ---------- shared crosshair and zoom across every chart over dates ---------- */
const TIME = new Set<any>()
let syncing = false
export const cursor = { listeners: new Set<(x: string | null) => void>() }

function bind(el: any, L: Look) {
  if (el._bound) return
  el._bound = true
  el.on('plotly_hover', (ev: any) => {
    if (syncing) return
    const x = String(ev.points[0].x).slice(0, 10)
    syncing = true
    cursor.listeners.forEach(f => f(x))
    for (const o of TIME) if (o !== el && o.data) {
      const shapes = (o.layout.shapes || []).filter((s: any) => !s.name?.startsWith('cursor'))
      Plotly.relayout(o, { shapes: [...shapes, { name: 'cursor', type: 'line', xref: 'x', yref: 'paper', x0: x, x1: x, y0: 0, y1: 1, line: { color: L.T.muted, width: 1 } }] } as any)
    }
    syncing = false
  })
  el.on('plotly_relayout', (ev: any) => {
    if (syncing || !('xaxis.range[0]' in ev || 'xaxis.autorange' in ev)) return
    syncing = true
    const upd = ev['xaxis.autorange'] ? { 'xaxis.autorange': true } : { 'xaxis.range': [ev['xaxis.range[0]'], ev['xaxis.range[1]']] }
    for (const o of TIME) if (o !== el && o.data) Plotly.relayout(o, upd as any)
    syncing = false
  })
}

export function Chart({ data, layout, height = 380, time = false, frames }: { data: any[]; layout?: any; height?: number; time?: boolean; frames?: any[] }) {
  const ref = useRef<HTMLDivElement>(null)
  const L = useLook()
  useEffect(() => {
    const el: any = ref.current
    if (!el) return
    const lay = merge(baseLayout(L, height), layout || {})
    if (time) lay.xaxis = { hoverformat: '%d %b %Y', ...lay.xaxis }
    const cfg = { displayModeBar: false, responsive: true, scrollZoom: false }
    const traces = data.map(({ _lab, ...t }) => t)
    if (frames) Plotly.newPlot(el, traces, lay, cfg).then(() => Plotly.addFrames(el, frames)) // animated: frames need a fresh plot
    else Plotly.react(el, traces, lay, cfg)
    if (time) { TIME.add(el); bind(el, L) }
  }, [data, layout, height, time, L, frames])
  useEffect(() => {
    const el: any = ref.current
    return () => { TIME.delete(el); if (el) Plotly.purge(el) }
  }, [])
  return <div ref={ref} style={{ height, width: '100%' }} />
}
