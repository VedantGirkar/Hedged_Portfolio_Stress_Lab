/* Frontiers: EF1 (the holdings on a rebalance date, optionally animated over every rebalance) and EF2 (against
   random portfolios), as on the old Frontiers tab. */
import { useMemo, useState } from 'react'
import { Chart, useLook } from '../chart'
import { useData } from '../api'
import { FRONTIER } from '../theme'
import { pct, fixed, monthYear } from '../fmt'
import { Pick, Table, Toggle, type Panel } from '../parts'

export function useFrontiers(run: string | undefined, meta: any): { panels?: Panel[]; error?: string } {
  const { data: E2, error } = useData(run ? `/api/runs/${run}/ef2` : null)
  const panels = useMemo(() => {
    if (!meta || !run) return undefined
    const out: Panel[] = [{ id: 'ef1', title: 'EF1: the holdings on a date', span: 12, body: <Ef1 run={run} meta={meta} /> }]
    if (E2) out.push(...ef2(E2))
    else out.push({ id: 'ef2', title: 'EF2: against random portfolios', span: 12, body: <p className="note">Simulating random portfolios…</p> })
    return out
  }, [run, meta, E2])
  return { panels, error }
}

function Ef1({ run, meta }: { run: string; meta: any }) {
  const L = useLook(), T = L.T
  const [v, setV] = useState(meta.with_weights[0])
  const [fill, setFill] = useState<string | null>(null)
  const [animate, setAnimate] = useState(false)
  const q = `/api/runs/${run}/ef1?name=${encodeURIComponent(v)}`
  const { data: one } = useData(animate ? null : q + (fill ? `&fill=${fill}` : ''))
  const { data: all } = useData(animate ? q + '&all=true' : null)
  const E = animate ? all : one
  const fills: string[] = E?.fills || []
  const traces = (e: any) => {
    const [sv, sr] = e.max_sharpe, far = 3.0 // the capital market line runs far out; the axes clip it
    return [
      { type: 'scatter', mode: 'markers+text', x: e.vol, y: e.ret, text: e.tickers, textposition: 'top center', textfont: { size: 9, color: T.muted },
        marker: { color: T.N, size: 7 }, name: 'Stocks', hovertemplate: '%{text}  vol %{x:.1%}  return %{y:.1%}<extra></extra>' },
      { type: 'scatter', mode: 'lines', x: e.free.vol, y: e.free.ret, name: 'Frontier, no caps', line: { color: T.B, width: 2 } },
      { type: 'scatter', mode: 'lines', x: e.capped.vol, y: e.capped.ret, name: 'Frontier, with caps', line: { color: T.F, width: 2.4 } },
      { type: 'scatter', mode: 'lines', x: [0, far], y: [e.rf, e.rf + ((sr - e.rf) / sv) * far], name: 'Capital market line', line: { color: T.muted, width: 1, dash: 'dot' } },
      { type: 'scatter', mode: 'markers', x: [e.min_var[0]], y: [e.min_var[1]], name: 'Min variance', marker: { color: T.ink, size: 10, symbol: FRONTIER.minvar, line: { width: 2, color: T.ink } } },
      { type: 'scatter', mode: 'markers', x: [sv], y: [sr], name: 'Max Sharpe', marker: { color: T.ink, size: 10, symbol: FRONTIER.maxsharpe, line: { width: 2, color: T.ink } } },
      { type: 'scatter', mode: 'markers', x: [e.actual[0]], y: [e.actual[1]], name: `Actual (${v})`, marker: { color: T.F, size: 16, symbol: FRONTIER.actual } },
    ]
  }
  const fig = useMemo(() => {
    if (!E) return null
    const es = E.frames
    const xmax = Math.max(...es.map((e: any) => Math.max(...e.vol, e.max_sharpe[0]))) * 1.05
    const lo = Math.min(...es.map((e: any) => Math.min(0, ...e.ret)))
    const hi = Math.max(...es.map((e: any) => Math.max(...e.ret, e.max_sharpe[1])))
    const layout: any = { hovermode: 'closest', xaxis: { tickformat: '.0%', title: { text: 'Volatility (annualised)' }, range: [0, xmax] },
      yaxis: { tickformat: '.0%', title: { text: 'Return (annualised, past year)' }, range: [lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)] } }
    let frames
    if (animate) {
      frames = es.map((e: any) => ({ name: monthYear(e.date), data: traces(e) }))
      const anim = (n: any, d: number) => ({ method: 'animate', args: [n, { mode: 'immediate', frame: { duration: d, redraw: true }, transition: { duration: 0 }, fromcurrent: true }] })
      layout.updatemenus = [{ type: 'buttons', x: 0, y: -0.12, xanchor: 'left', showactive: false, bgcolor: T.card, bordercolor: T.rule, font: { color: T.ink },
        buttons: [{ label: 'Play', ...anim(null, 350) }, { label: 'Pause', method: 'animate', args: [[null], { mode: 'immediate', frame: { duration: 0, redraw: false } }] }] }]
      layout.sliders = [{ steps: frames.map((f: any) => ({ label: f.name, ...anim([f.name], 0) })), active: frames.length - 1, x: 0.12, len: 0.88, y: -0.08, pad: { t: 30 },
        currentvalue: { prefix: 'Rebalance: ', font: { color: T.ink } }, font: { color: T.muted }, bgcolor: T.rule, activebgcolor: T.F, bordercolor: T.rule, tickcolor: T.rule }]
      layout.margin = { b: 90 }
    }
    return { data: traces(es[es.length - 1]), layout, frames }
  }, [E, animate, T, v])
  const cur = fill && fills.includes(fill) ? fill : fills[fills.length - 1]
  return <>
    <div className="tools">
      {!animate && fills.length > 0 && <label className="pick"><span>Rebalance</span>
        <select value={cur} onChange={e => setFill(e.target.value)}>{[...fills].reverse().map(d => <option key={d} value={d}>{monthYear(d)}</option>)}</select></label>}
      <Pick label="Actual weights" value={v} options={meta.with_weights} onChange={setV} />
      <Toggle label="Animate over time" on={animate} set={setAnimate} />
      {animate && !all && <span className="count">Computing the frontier at every rebalance (about a minute the first time)…</span>}
    </div>
    {fig && <Chart data={fig.data} layout={fig.layout} frames={fig.frames} height={animate ? 640 : 560} playMs={350} />}
    <p className="note">Returns and covariance from the {E?.cov_window ?? '…'} trading days before each rebalance decision (Ledoit-Wolf, winsorised). Past-year returns are a poor
      forecast, which is why the optimisers ignore them; this chart shows what was possible, not what was knowable. Caps here apply to the stock sleeve. While animating, the
      axes stay fixed across all dates.</p>
  </>
}

function ef2(E: any): Panel[] {
  const full = E.real.find((r: any) => r.name === E.full)
  return [{
    id: 'ef2', title: 'EF2: against random portfolios', span: 12, body: <Ef2 E={E} />,
    lede: <span className="story-line">The <b className="c-F">“{E.full}”</b> beats <b>{pct(full.beats_sharpe, false, 0)}</b> of {E.n.toLocaleString('en-US')} random portfolios on
      Sharpe and <b>{pct(full.beats_dd, false, 0)}</b> on maximum drawdown, with its real costs against randoms that trade for free.</span>,
    note: <>Each random portfolio picks, at every rebalance, as many names as the strategy held from that year’s 100-name universe, with random weights under the same caps and
      the same {pct(E.reserve, false, 0)} cash reserve (seed {E.seed}). Randoms and strategies go through the same frictionless simulator (no costs, no turnover limit), so the
      numbers here differ slightly from Performance. SPY and the hedged strategies (large circles) are engine runs, with costs: their triggers and puts can’t be replayed in the
      frictionless simulator. The diamond holds every name in that year’s universe at equal weight. The universe is sector-balanced, which is why the median random portfolio
      ({pct(E.median_cagr)} CAGR) trails SPY over a period led by large tech.</>,
  }]
}

function Ef2({ E }: { E: any }) {
  const L = useLook(), T = L.T
  const EW = 'Equal-weight universe'
  const s = E.strat
  const data = [
    { type: 'scatter', mode: 'markers', x: E.rand.Volatility, y: E.rand.CAGR, name: 'Random portfolios', hovertemplate: 'vol %{x:.1%}  CAGR %{y:.1%}<extra></extra>',
      marker: { color: E.rand.Sharpe, colorscale: [[0, T.rule], [1, T.N]], size: 4, opacity: 0.7,
        colorbar: { title: { text: 'Sharpe' }, thickness: 10, outlinewidth: 0, tickfont: { color: T.muted } } } },
    { type: 'scatter', mode: 'markers+text', x: s.map((r: any) => r.Volatility), y: s.map((r: any) => r.CAGR), text: s.map((r: any) => r.name), name: 'Strategies', textposition: 'top center',
      marker: { color: s.map((r: any) => (r.name === EW ? T.ink : T.F)), size: 11, symbol: s.map((r: any) => (r.name === EW ? 'diamond' : 'star')) } },
    { type: 'scatter', mode: 'markers+text', x: [E.spy.Volatility], y: [E.spy.CAGR], text: ['SPY'], textposition: 'top center', name: 'SPY', marker: { color: T.ink, size: 10, symbol: FRONTIER.spy } },
    { type: 'scatter', mode: 'markers', x: E.real.map((r: any) => r.Volatility), y: E.real.map((r: any) => r.CAGR), text: E.real.map((r: any) => r.name),
      hovertemplate: '%{text}<br>vol %{x:.1%}  CAGR %{y:.1%}<extra></extra>', name: 'Hedged strategies', marker: { color: E.real.map((r: any) => (r.name === E.full ? T.F : T.F2)), size: 14, symbol: 'circle', line: { color: T.ink, width: 1.5 } } },
  ]
  const row = (r: any, engine: boolean) => [engine ? `${r.name} (engine run)` : r.name, pct(r.CAGR), fixed(r.Sharpe), pct(r['Max drawdown']), pct(r.beats_sharpe, false, 0), pct(r.beats_dd, false, 0)]
  // the hedged strategies sit close together: label each one on a leader line, alternating above and below
  const byVol = [...E.real].sort((a: any, b: any) => a.Volatility - b.Volatility)
  const ann = byVol.map((r: any, i: number) => ({ x: r.Volatility, y: r.CAGR, text: r.name.replace('Hedged: ', ''), showarrow: true, arrowhead: 0, arrowwidth: 1,
    arrowcolor: T.muted, ax: 0, ay: (i % 2 ? 1 : -1) * (26 + 22 * Math.floor(i / 2)), font: { size: 11, color: T.ink }, bgcolor: T.card }))
  return <>
    <Chart data={data} height={560} layout={{ hovermode: 'closest', showlegend: false, annotations: ann, xaxis: { tickformat: '.0%', title: { text: 'Volatility' } }, yaxis: { tickformat: '.0%', title: { text: 'CAGR' } } }} />
    <Table head={['Weights', 'CAGR', 'Sharpe', 'Max drawdown', 'Beats on Sharpe', 'Beats on max DD']} num={[1, 2, 3, 4, 5]}
      rows={[...E.real.map((r: any) => row(r, true)), ...s.map((r: any) => row(r, false))]} />
  </>
}
