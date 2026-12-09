/* The play-button replay (Portfolio and Stress), as app.py's replay(): the value line with a moving dot, the sector
   donut and every holding's weight, one frame per day. Bars outlined green were bought that day, red sold. */
import { useMemo } from 'react'
import { Chart, useLook } from './chart'
import { sectors, mix } from './theme'
import { shortDate } from './fmt'

const OFF = new Set(['Cash', 'Puts'])
const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// R: replay_json from api.py. n: index of the stress end on the value line (dashed), or null.
export function Replay({ R, n = null, base = 'injection day', labelEvery = 21, heldOnly = false }: { R: any; n?: number | null; base?: string; labelEvery?: number; heldOnly?: boolean }) {
  const L = useLook(), T = L.T
  const fig = useMemo(() => {
    const days: string[] = R.days
    const rel = new Map<string, number>(R.rel.dates.map((d: string, i: number) => [d, R.rel.y[i]]))
    const H = R.h
    const colors: Record<string, string> = { 'Other sectors': T.muted, Cash: mix(T.card, T.muted, 0.35), Puts: T.B }
    R.top.forEach((g: string, i: number) => (colors[g] = sectors(L.mode)[i]))
    // per day: ticker -> weight (stocks), group -> weight (all rows)
    const wOf = new Map<string, Map<string, number>>(days.map(d => [d, new Map()]))
    const gOf = new Map<string, Map<string, number>>(days.map(d => [d, new Map()]))
    const groupOf = new Map<string, string>(), sectorOf = new Map<string, string>()
    const seen: string[] = []
    for (let i = 0; i < H.d.length; i++) {
      const d = H.d[i], t = H.t[i], w = H.w[i], g = H.g[i]
      gOf.get(d)!.set(g, (gOf.get(d)!.get(g) || 0) + w)
      if (OFF.has(t)) continue
      wOf.get(d)!.set(t, w)
      if (!groupOf.has(t)) { groupOf.set(t, g); sectorOf.set(t, H.s[i]); seen.push(t) }
    }
    const first = [...wOf.get(days[0])!.entries()].sort((a, b) => b[1] - a[1]).map(e => e[0])
    const tickers = [...first, ...seen.filter(t => !first.includes(t))] // fixed rows
    const W = (d: string, t: string) => wOf.get(d)!.get(t) || 0
    const xmax = Math.max(...days.flatMap(d => [...wOf.get(d)!.values()])) * 1.35
    const rows = (i: number) => {
      if (!heldOnly) return tickers
      const now = [...wOf.get(days[i])!.entries()].filter(e => e[1] > 1e-6).sort((a, b) => b[1] - a[1]).map(e => e[0])
      const sold = i ? tickers.filter(t => W(days[i - 1], t) > 1e-6 && !now.includes(t)) : []
      return [...now, ...sold] // sold: a 0 bar, outlined red
    }
    const k = heldOnly ? Math.max(...days.map((_, i) => rows(i).length)) : tickers.length
    const name = (t: string) => R.names[t] || t
    const caption = (d: string) => {
      const { b, s } = R.trades[d] || { b: [], s: [] }
      return `<b>${shortDate(d)}</b>   value ${rel.get(d)!.toFixed(3)}× ${base}` + (b.length ? `   ·   <span style='color:${T.up}'>bought ${b.join(', ')}</span>` : '')
        + (s.length ? `   ·   <span style='color:${T.down}'>sold ${s.join(', ')}</span>` : '')
    }
    const axis = (i: number) => {
      const r = rows(i)
      return heldOnly ? { tickvals: [...Array(k).keys()], ticktext: [...r.map(name), ...Array(k - r.length).fill('')] } : { tickvals: tickers, ticktext: tickers.map(name) }
    }
    const moving = (i: number) => {
      const d = days[i]
      const { b, s } = R.trades[d] || { b: [], s: [] }
      const r = rows(i)
      const gw = R.order.map((g: string) => Math.max(gOf.get(d)!.get(g) || 0, 0))
      return [
        { type: 'scatter', x: [d], y: [rel.get(d)], mode: 'markers', hoverinfo: 'skip', showlegend: false, marker: { size: 12, color: T.F, line: { color: T.card, width: 2 } } },
        { type: 'pie', labels: R.order, values: gw, sort: false, direction: 'clockwise', hole: 0.55, text: gw.map((x: number) => (x >= 0.02 ? `${Math.round(x * 100)}%` : '')),
          textinfo: 'text', textfont: { color: T.ink }, insidetextorientation: 'horizontal', domain: { x: [0, 0.32], y: [0, 0.6992] },
          marker: { colors: R.order.map((g: string) => colors[g]), line: { color: T.card, width: 2 } }, hovertemplate: '%{label}: %{percent}<extra></extra>' },
        { type: 'bar', x: r.map(t => W(d, t)), y: heldOnly ? r.map((_, j) => j) : r, orientation: 'h', showlegend: false, xaxis: 'x2', yaxis: 'y2',
          marker: { color: r.map(t => colors[groupOf.get(t)!]), line: { color: r.map(t => (b.includes(t) ? T.up : s.includes(t) ? T.down : 'rgba(0,0,0,0)')), width: 3 } },
          text: r.map(t => (b.includes(t) ? '▲ bought' : s.includes(t) ? '▼ sold' : '')), textposition: 'outside', textfont: { color: T.muted, size: 11 }, cliponaxis: false,
          customdata: r.map(t => [name(t), sectorOf.get(t)]), hovertemplate: '%{customdata[0]} (%{customdata[1]}): %{x:.1%}<extra></extra>' },
      ]
    }
    const first0 = moving(0)
    const data = [
      { type: 'scatter', mode: 'lines', x: R.rel.dates, y: R.rel.y, line: { color: T.F, width: 2 }, showlegend: false, hovertemplate: '%{x|%d %b %Y}  %{y:.3f}×<extra></extra>' },
      ...first0,
    ]
    const frames = days.map((d, i) => ({ name: String(i), data: moving(i), traces: [1, 2, 3],
      layout: heldOnly ? { title: { text: caption(d) }, yaxis2: { ...axis(i), range: [k - 0.5, -0.5], autorange: false, tickfont: { size: 10 } } } : { title: { text: caption(d) } } }))
    const play = { frame: { duration: 110, redraw: true }, fromcurrent: true, transition: { duration: 0 } }
    const ann = (text: string, x: number, y: number) => ({ text, x, y, xref: 'paper', yref: 'paper', xanchor: 'center', yanchor: 'bottom', showarrow: false, font: { color: T.muted, size: 13 } })
    const shapes = n == null ? [] : [{ type: 'line', xref: 'x', x0: R.rel.dates[Math.min(n, R.rel.dates.length - 1)], x1: R.rel.dates[Math.min(n, R.rel.dates.length - 1)],
      yref: 'paper', y0: 0.7792, y1: 1, line: { color: T.down, dash: 'dash', width: 1 } }]
    const height = Math.max(1000, 300 + 16 * k)
    const layout = {
      hovermode: 'closest', title: { text: caption(days[0]), x: 0, xanchor: 'left', font: { size: 14, color: T.ink } },
      margin: { t: 70, b: 170, l: 8, r: 12 }, showlegend: true, legend: { orientation: 'h', x: 0, y: -0.06, yanchor: 'top' },
      xaxis: { domain: [0, 1], anchor: 'y' }, yaxis: { domain: [0.7792, 1], anchor: 'x' },
      xaxis2: { domain: [0.52, 1], anchor: 'y2', range: [0, xmax], tickformat: '.0%' },
      yaxis2: { domain: [0, 0.6992], anchor: 'x2', tickmode: 'array', tickfont: { size: 10 }, ...axis(0), ...(heldOnly ? { range: [k - 0.5, -0.5], autorange: false } : { autorange: 'reversed' }) },
      annotations: [ann(`Portfolio value, × ${base}`, 0.5, 1), ann('Sectors', 0.16, 0.6992), ann('Holdings, weight', 0.76, 0.6992)], shapes,
      updatemenus: [{ type: 'buttons', direction: 'left', x: 0, y: -0.17, xanchor: 'left', yanchor: 'top', showactive: false, pad: { t: 0, r: 8 },
        bgcolor: T.card, bordercolor: T.rule, font: { color: T.ink, family: L.font },
        buttons: [{ label: '▶ Play', method: 'animate', args: [null, play] }, { label: '❚❚ Pause', method: 'animate', args: [[null], { frame: { duration: 0, redraw: false }, mode: 'immediate' }] }] }],
      sliders: [{ active: 0, x: 0.16, len: 0.84, y: -0.15, yanchor: 'top', pad: { t: 0 }, currentvalue: { visible: false }, font: { color: T.muted, size: 10 },
        bgcolor: T.rule, bordercolor: T.rule, tickcolor: T.rule, activebgcolor: T.F,
        steps: days.map((d, i) => ({ method: 'animate', label: i % labelEvery === 0 ? `${MON[+d.slice(5, 7) - 1]} ${d.slice(2, 4)}` : '',
          args: [[String(i)], { mode: 'immediate', frame: { duration: 0, redraw: true }, transition: { duration: 0 } }] })) }],
    }
    return { data, layout, frames, height }
  }, [R, n, base, labelEvery, heldOnly, L, T])
  return <Chart data={fig.data} layout={fig.layout} frames={fig.frames} height={fig.height} playMs={110} />
}
