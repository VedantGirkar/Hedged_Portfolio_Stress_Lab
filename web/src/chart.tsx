/* One Plotly chart. Every chart goes through here: theme layout, a list of every visible line's value beside line
   charts, a popup toggle, one round play button for animations, a height that fills its card, and (for charts
   over dates) one crosshair and one zoom shared by all of them. */
import { createContext, useContext, useEffect, useRef, useState } from 'react'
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

// Pins the x range to the data (the value list beside the chart now carries every line's value).
// The extra arguments are kept so the screens' calls stay as they are.
export function endLabels(_L: Look, traces: any[], layout: any, _fmt?: (v: number) => string, _log = false) {
  const xs = traces.filter(t => t.visible === true && t.x?.length).flatMap(t => [t.x[0], t.x[t.x.length - 1]]).sort()
  if (xs.length) layout.xaxis = { ...layout.xaxis, range: [xs[0], xs[xs.length - 1]] }
}

// a value written the way its axis is: $ (tickprefix), % (tickformat, signed if the axis is) or plain
function valueText(v: number, ax: any) {
  const tf = ax?.tickformat || ''
  if (ax?.tickprefix === '$') { const a = Math.abs(v), s = v < 0 ? '−' : ''; return a >= 1e6 ? `${s}$${(a / 1e6).toFixed(2)}M` : `${s}$${Math.round(a).toLocaleString('en-US')}` }
  if (tf.includes('%')) return (v < 0 ? '−' : tf.includes('+') ? '+' : '') + Math.abs(v * 100).toFixed(1) + '%'
  return (v < 0 ? '−' : '') + Math.abs(v).toFixed(2)
}

// index of the last point on or before date x (x sorted), or the last point with a value
function at(xs: any[], ys: any[], x: string | null) {
  let i = xs.length - 1
  if (x) { let lo = 0, hi = xs.length - 1; i = -1; while (lo <= hi) { const m = (lo + hi) >> 1; if (String(xs[m]) <= x) { i = m; lo = m + 1 } else hi = m - 1 } }
  while (i > 0 && ys[i] == null) i--
  return i
}

interface Row { name: string; color: string; dash: string; value: string }

/* ---------- shared crosshair and zoom across every chart over dates ---------- */
const TIME = new Set<any>()
let syncing = false
let range: [string, string] | null = null // a period picked for every chart over dates (Workspace's Period filter)

// the y range of what is visible in [a, b] on the main y axis (null when the chart keeps its own scale)
function fitY(el: any, r: [string, string]) {
  if (el._fixedY) return null
  const log = el.layout.yaxis?.type === 'log'
  let lo = Infinity, hi = -Infinity
  for (const t of el.data) {
    if ((t.yaxis || 'y') !== 'y' || t.visible === 'legendonly' || !t.x || !t.y || t.type === 'bar') continue
    for (let i = 0; i < t.x.length; i++) {
      const x = t.x[i], y = t.y[i]
      if (typeof x !== 'string' || x < r[0] || x > r[1] || y == null || !isFinite(y)) continue
      const v = log ? Math.log10(y) : y
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
  }
  if (!isFinite(lo)) return null
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.06
  return [lo - pad, hi + pad]
}

// a relayout we make ourselves: its plotly_relayout event must not be passed on again (that loops forever)
function quiet(el: any, upd: any) {
  if (!el.data || !el.emit || !el.isConnected) return Promise.resolve() // removed meanwhile (a section switch)
  el._quiet = (el._quiet || 0) + 1
  return Plotly.relayout(el, upd).finally(() => { el._quiet-- })
}

function applyRange(el: any, r: [string, string] | null) {
  if (!r) return quiet(el, { ...(el._baseX ? { 'xaxis.range': el._baseX } : { 'xaxis.autorange': true }), ...(el._fixedY ? {} : { 'yaxis.autorange': true }) })
  const y = fitY(el, r)
  return quiet(el, { 'xaxis.range': r, ...(y ? { 'yaxis.range': y } : {}) })
}

export function setTimeRange(r: [string, string] | null) {
  range = r
  for (const o of TIME) if (o.data) applyRange(o, r)
}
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
      quiet(o, { shapes: [...shapes, { name: 'cursor', type: 'line', xref: 'x', yref: 'paper', x0: x, x1: x, y0: 0, y1: 1, line: { color: L.T.muted, width: 1 } }] } as any)
    }
    syncing = false
  })
  el.on('plotly_unhover', () => cursor.listeners.forEach(f => f(null)))
  el.on('plotly_relayout', (ev: any) => {
    if (syncing || el._quiet || !('xaxis.range[0]' in ev || 'xaxis.autorange' in ev)) return // only a person's zoom
    syncing = true
    const upd = ev['xaxis.autorange'] ? { 'xaxis.autorange': true } : { 'xaxis.range': [ev['xaxis.range[0]'], ev['xaxis.range[1]']] }
    for (const o of TIME) if (o !== el && o.data) quiet(o, upd)
    syncing = false
  })
}

const dashCss = (d: string) => (d === 'dot' ? '2,3' : d === 'dash' ? '6,3' : d === 'dashdot' ? '6,3,2,3' : d === 'longdash' ? '10,3' : d === 'longdashdot' ? '10,3,2,3' : d && d !== 'solid' ? d.replace(/px/g, '') : '')

export function Chart({ data, layout, height = 380, time = false, frames, playMs = 200 }: { data: any[]; layout?: any; height?: number; time?: boolean; frames?: any[]; playMs?: number }) {
  const ref = useRef<HTMLDivElement>(null)
  const L = useLook()
  // the value list: charts over dates with at least one plain line
  const listed = time && data.some(t => (t.mode || 'lines').includes('lines') && t.type !== 'bar' && t.hoverinfo !== 'skip' && t.name && t.showlegend !== false)
  // the popup: off by default where the value list carries the numbers, on elsewhere
  const [popup, setPopup] = useState(!listed)
  const [rows, setRows] = useState<Row[]>([])
  const [playing, setPlaying] = useState(false)
  useEffect(() => {
    const el: any = ref.current
    if (!el) return
    // read before drawing: Plotly writes its computed ranges into the layout it is given
    el._fixedY = !!layout?.yaxis?.range // lanes, stacked shares: keep their scale under a period
    el._baseX = layout?.xaxis?.range // pinned x range; "whole backtest" goes back to it
    const lay = merge(baseLayout(L, height), layout || {})
    delete lay.height // the chart fills its box (at least `height` tall); a card that grows makes it taller
    lay.autosize = true
    if (frames) delete lay.updatemenus // the round play button below replaces Plotly's two buttons
    if (time) lay.xaxis = { hoverformat: '%d %b %Y', ...lay.xaxis }
    if (!popup) lay.hovermode = time ? 'x' : false // no label; hover events still move the crosshair and the list
    else if (time) lay.hovermode = 'closest' // a small popup: only the line under the pointer
    const cfg = { displayModeBar: false, responsive: true, scrollZoom: false }
    const traces = data.map(({ _lab, ...t }) => {
      const out: any = { ...t }
      if (!popup && out.hoverinfo !== 'skip') { out.hoverinfo = 'none'; delete out.hovertemplate }
      if (out.type === 'heatmap' && out.textfont?.color) out.textfont = { ...out.textfont, color: undefined } // Plotly picks a readable colour per cell
      return out
    })
    const drawn = frames ? Plotly.newPlot(el, traces, lay, cfg).then(() => Plotly.addFrames(el, frames)) // animated: frames need a fresh plot
      : Plotly.react(el, traces, lay, cfg)
    el._drawn = drawn
    if (time) {
      TIME.add(el)
      bind(el, L)
      drawn.then(() => { if (range && el.data) applyRange(el, range) })
    }
    if (!listed) return
    let x: string | null = null
    const read = () => {
      if (!el.data) return
      setRows(el.data.filter((t: any) => t.visible !== 'legendonly' && t.visible !== false && (t.mode || 'lines').includes('lines') && t.type !== 'bar'
        && t.hoverinfo !== 'skip' && t.name && t.showlegend !== false && t.x?.length).map((t: any) => {
        const i = at(t.x, t.y, x)
        const ax = el.layout[(t.yaxis || 'y').replace('y', 'yaxis')]
        return { name: t.name, color: t.line?.color || t.marker?.color || L.T.ink, dash: t.line?.dash || 'solid', value: i >= 0 && t.y[i] != null ? valueText(t.y[i], ax) : '–' }
      }))
    }
    const onCursor = (d: string | null) => { x = d; read() }
    drawn.then(() => { read(); el.on?.('plotly_restyle', read) })
    cursor.listeners.add(onCursor)
    return () => { cursor.listeners.delete(onCursor) }
  }, [data, layout, height, time, L, frames, popup, listed])
  useEffect(() => {
    const el: any = ref.current
    const ro = new ResizeObserver(() => { if (el?.data && el.isConnected) Plotly.Plots.resize(el) })
    if (el) ro.observe(el)
    // clear only once a draw in progress has finished: purging mid-draw makes Plotly throw ("emit is not a function")
    return () => { ro.disconnect(); TIME.delete(el); if (el) Promise.resolve(el._drawn).catch(() => {}).finally(() => Plotly.purge(el)) }
  }, [])
  const play = () => {
    const el: any = ref.current
    if (!el?.data) return
    if (playing) { Plotly.animate(el, [null] as any, { mode: 'immediate', frame: { duration: 0, redraw: false } } as any); setPlaying(false); return }
    setPlaying(true)
    Plotly.animate(el, null as any, { frame: { duration: playMs, redraw: true }, transition: { duration: 0 }, fromcurrent: true, mode: 'immediate' } as any)
      .then(() => setPlaying(false), () => setPlaying(false))
  }
  return (
    <div className="chart">
      <div className="chart-bar">
        {frames && <button type="button" className="play" onClick={play} aria-label={playing ? 'Pause' : 'Play'}>{playing ? '❚❚' : '▶'}</button>}
        <label className="popup-toggle"><input type="checkbox" checked={popup} onChange={e => setPopup(e.target.checked)} /><span>Popup</span></label>
      </div>
      <div className="chart-row">
        <div ref={ref} className="chart-plot" style={{ minHeight: height }} />
        {listed && <ul className="vals" aria-label="Values">{rows.map(r => (
          <li key={r.name}><svg width="18" height="8" aria-hidden="true"><line x1="0" y1="4" x2="18" y2="4" stroke={r.color} strokeWidth="2.5" strokeDasharray={dashCss(r.dash)} /></svg>
            <span className="n">{r.name}</span><b>{r.value}</b></li>))}</ul>}
      </div>
    </div>
  )
}
