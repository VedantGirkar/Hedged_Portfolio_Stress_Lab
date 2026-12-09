/* Performance: every chart and table of the old Performance tab, from /api/runs/{run}/performance and /api/walkforward. */
import { useMemo, useState } from 'react'
import { Chart, endLabels, useLook, baseLayout, merge } from '../chart'
import { lineOf, fam, triggerGlyph, mix, SPY } from '../theme'
import { useData } from '../api'
import { pct, money, fixed, longDate, shortDate, monthYear, millions } from '../fmt'
import { Pick, Table, Toggle, type Panel } from '../parts'

const FMT: Record<string, (x: number) => string> = {
  CAGR: x => pct(x), Volatility: x => pct(x, false), 'Max drawdown': x => pct(x), 'Turnover / yr': x => pct(x, false),
  'Positive months': x => pct(x, false), Sharpe: x => fixed(x), Sortino: x => fixed(x), Calmar: x => fixed(x),
  Beta: x => fixed(x), 'Longest drawdown (days)': x => fixed(x, 0), 'Costs paid': x => money(x), 'Final value': x => money(x),
  'Hedge cost / yr': x => pct(x), 'Hedge P&L / yr': x => pct(x),
}
const fmtOf = (m: string) => FMT[m] || ((x: number) => fixed(x))
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', 'Year']

export function usePerformance(run?: string, start?: string): { panels?: Panel[]; error?: string; meta?: any; data?: any } {
  const { data: P, error } = useData(run ? `/api/runs/${run}/performance` : null)
  const { data: W } = useData(start ? `/api/walkforward?start=${start}` : null)
  const panels = useMemo(() => (P && run ? build(P, W, run) : undefined), [P, W, run])
  return { panels, error, meta: P?.meta, data: P }
}

function build(P: any, W: any, run: string): Panel[] {
  const m = P.meta
  const met = (k: string, c: string) => P.metrics.rows[k][P.metrics.cols.indexOf(c)]
  const order = [...m.strategies.filter((k: string) => k !== m.full), m.full] // the flagship drawn last, on top
  const TT = m.triggers
  const out: Panel[] = [
    {
      id: 'story', title: 'The result', span: 12,
      body: (
        <div className="story">
          <p className="big">
            ${(m.cap / 1e6).toFixed(0)}M invested on <b>{longDate(m.start)}</b> was worth{' '}
            <b className="c-F">{millions(met(m.full, 'Final value'))}</b> with the <b className="c-F">“{m.full}”</b> strategy by{' '}
            <b>{longDate(m.end)}</b> (max drawdown {pct(met(m.full, 'Max drawdown'))}), against <b>{millions(met(SPY, 'Final value'))}</b> in
            SPY (max drawdown {pct(met(SPY, 'Max drawdown'))}) and <b>{millions(met(m.main, 'Final value'))}</b> with plain {m.main.toLowerCase()} weights
            and no triggers or hedges.
          </p>
          <p className="lede">
            The core portfolios hold {pct(1 - m.reserve, false, 0)} in stocks and {pct(m.reserve, false, 0)} in cash earning the 3-month
            T-bill rate (the future hedge reserve); SPY is 100% invested. Trades fill at the close the day after each decision, with{' '}
            {m.slippage_bps} bps slippage ({m.slippage_bps_stress} bps when VIX is above {m.stress_vix}). The five optimisers hold the same
            names each month (up to {m.target_holdings}, with standby swaps and a yearly universe refresh); only the weights differ.{' '}
            <b>{m.trig}</b> adds the triggers: emergency rebalances on sharp falls, cash on a {pct(-TT.drawdown, false, 0)} drawdown, tighter
            caps when VIX or volatility spikes
            {TT.stock_level ? ', and trims of single stocks that break down.' : '. Single-stock trims are switched off: they cost more return than they saved.'}{' '}
            <b>{m.full}</b> adds the hedge book on top: always-on SPY puts, put spreads on triggers and on large risky holdings (see Hedging).
          </p>
        </div>
      ),
    },
    { id: 'growth', title: 'Growth of $1M', span: 12, time: true, body: <Growth P={P} order={order} />,
      note: <>Markers sit on the “{m.full}” line on the day each action filled (decided at the previous close); each onset also buys a SPY put
        spread. Every event is in the trigger log. The other triggered strategies read their own value, so their dates differ a little. The
        earnings trigger needs an earnings-date source.</> },
    { id: 'drawdown', title: 'Drawdown from the previous peak', span: 12, time: true, body: <Drawdown P={P} order={order} /> },
    {
      id: 'defence', title: `When the “${m.full}” was defensive`, span: 12, time: true, body: <Defence P={P} />,
      lede: 'Each lane is one kind of defence, on the days it was in force (fill dates). Tight caps run from a VIX or volatility trigger until both are calm again; the cash lane’s height is the share of the stocks moved to cash after a drawdown, bought back in two halves.',
      note: <>Tight caps on {pct(P.defence.share.tight, false)} of days, some stocks in cash on {pct(P.defence.share.some_cash, false)} (on
        average {pct(P.defence.share.avg_cash, false)} of the stocks over the whole backtest), VIX above {TT.vix} on {pct(P.defence.share.vix_hi, false)}.</>,
    },
    {
      id: 'episodes', title: 'The worst drawdowns, taken apart', span: 12, body: <Episodes P={P} />,
      lede: `The five deepest falls of the “${m.full}”: how long it took to hit bottom and how long to climb back to the old peak, with SPY over the same days.`,
    },
    {
      id: 'metrics', title: 'Metrics', span: 12,
      lede: 'Sharpe and Sortino use returns above the T-bill rate. Turnover is one-way per year, excluding the first purchase. Beta is against SPY on daily returns.',
      body: <Table head={['Metric', ...Object.keys(P.metrics.rows)]} num={Object.keys(P.metrics.rows).map((_, i) => i + 1)}
        rows={P.metrics.cols.map((c: string, j: number) => [c, ...Object.keys(P.metrics.rows).map(k => fmtOf(c)(P.metrics.rows[k][j]))])} />,
    },
    { id: 'monthly', title: 'Monthly returns', span: 6, body: <Monthly P={P} />,
      note: 'The Year column runs from the first day for the first year and to the last price for the latest one.' },
    {
      id: 'turnover', title: 'Where the trading comes from', span: 6, body: <Turnover P={P} />,
      lede: 'Stock value traded each month, by why it was traded, and what trading cost: slippage on stocks, bid-ask and commissions on options. The first purchase is left out.',
    },
    { id: 'triggerlog', title: `Trigger log, “${m.full}” (${P.events.length} portfolio, ${P.stock_events} stock events)`, span: 6,
      body: <Table max={420} head={['Decided', 'Filled', 'Level', 'Trigger', 'Ticker', 'Action']}
        rows={P.trigger_log.map((e: any) => [e.decision, e.fill, e.level, e.trigger, e.ticker ?? '', e.action])} /> },
    { id: 'trades', title: 'Trades', span: 6, body: <Trades P={P} run={run} />,
      note: 'Prices are dividend-adjusted closes, so they sit below the actual trading prices of the time, and returns include dividends. Costs are slippage only: commissions are $0.' },
  ]
  out.push(...walkForward(W, P))
  return out
}

function lines(P: any, order: string[], y: (k: string) => (number | null)[], T: any, ht: string, widthScale = 1) {
  const m = P.meta, who = { full: m.full, trig: m.trig }, shown = new Set(m.shown)
  return order.map(k => {
    const l = lineOf(k, who, T)
    const f = fam(k, who)
    return {
      type: 'scatter', mode: 'lines', x: P.dates, y: y(k), name: k, legendgroup: k,
      visible: shown.has(k) ? true : 'legendonly', line: { ...l, width: l.width * widthScale },
      hovertemplate: `${ht}<extra>${k}</extra>`, _lab: ['F', 'U', 'B'].includes(f) ? k.replace(' buy & hold', '') : null,
    }
  })
}

function Growth({ P, order }: { P: any; order: string[] }) {
  const L = useLook(), T = L.T
  const [log, setLog] = useState(false)
  const fig = useMemo(() => {
    const data: any[] = lines(P, order, k => P.nav[k], T, '%{y:$,.0f}')
    const groups = new Map<string, any[]>()
    for (const e of P.events) groups.set(e.trigger, [...(groups.get(e.trigger) || []), e])
    for (const [name, ev] of groups) {
      const g = triggerGlyph(name)
      data.push({
        type: 'scatter', mode: 'markers', x: ev.map(e => e.fill), y: ev.map(e => e.nav), name, legend: 'legend2',
        marker: { color: T[g.c] || T.muted, symbol: g.symbol, size: 10, line: { width: 1, color: T.ink } },
        customdata: ev.map(e => e.action), hovertemplate: `%{customdata}<extra>${name}</extra>`,
      })
    }
    const layout: any = { height: 540, yaxis: { tickprefix: '$', type: log ? 'log' : 'linear' },
      legend2: { orientation: 'h', x: 0, y: -0.08, yanchor: 'top', font: { color: T.muted, size: 12 } }, margin: { b: 40 } }
    endLabels(L, data, layout, v => `$${(v / 1e6).toFixed(2)}M`, log)
    return { data, layout }
  }, [P, order, T, log, L])
  return <><div className="tools"><Toggle label="Log scale" on={log} set={setLog} /></div><Chart data={fig.data} layout={fig.layout} height={540} time /></>
}

function Drawdown({ P, order }: { P: any; order: string[] }) {
  const L = useLook()
  const fig = useMemo(() => {
    const data = lines(P, order, k => P.dd[k], L.T, '%{y:.1%}', 0.7)
    const layout: any = { height: 380, yaxis: { tickformat: '.0%' } }
    endLabels(L, data, layout, v => pct(v))
    return { data, layout }
  }, [P, order, L])
  return <Chart data={fig.data} layout={fig.layout} height={380} time />
}

function Defence({ P }: { P: any }) {
  const L = useLook(), T = L.T
  const fig = useMemo(() => {
    const d = P.dates, TT = P.meta.triggers
    const lanes = [`VIX above ${TT.vix}`, 'Tight caps', 'Stocks in cash', 'Trigger fires']
    const lane = (mask: number[], y: number, colour: string, h = 0.32) => {
      const xs: any[] = [], ys: any[] = []
      for (let i = 0; i < mask.length; i++) {
        if (!mask[i] || (i > 0 && mask[i - 1])) continue
        let j = i
        while (j + 1 < mask.length && mask[j + 1]) j++
        xs.push(d[i], d[j], d[j], d[i], d[i], null)
        ys.push(y - h, y - h, y + h, y + h, y - h, null)
      }
      return { type: 'scatter', x: xs, y: ys, fill: 'toself', fillcolor: colour, line: { width: 0, color: colour }, mode: 'lines', hoverinfo: 'skip', showlegend: false }
    }
    const base = 2 - 0.32
    const data: any[] = [
      lane(P.defence.vix_hi, 0, T.warn), lane(P.defence.tight, 1, T.N),
      { type: 'scatter', x: d, y: d.map(() => base), mode: 'lines', line: { width: 0 }, showlegend: false, hoverinfo: 'skip' },
      { type: 'scatter', x: d, y: P.defence.derisked.map((v: number) => base + (0.64 * v) / Math.max(TT.derisk, 1e-9)), fill: 'tonexty',
        fillcolor: T.down, mode: 'lines', line: { width: 0, color: T.down, shape: 'hv' }, customdata: P.defence.derisked, showlegend: false,
        hovertemplate: '%{customdata:.0%} of stocks in cash<extra></extra>' },
    ]
    const groups = new Map<string, any[]>()
    for (const e of P.events) groups.set(e.trigger, [...(groups.get(e.trigger) || []), e])
    for (const [name, ev] of groups) {
      const g = triggerGlyph(name)
      data.push({ type: 'scatter', mode: 'markers', x: ev.map(e => e.fill), y: ev.map(() => 3), name,
        marker: { color: T[g.c] || T.muted, symbol: g.symbol, size: 9, line: { width: 1, color: T.ink } },
        customdata: ev.map(e => e.action), hovertemplate: `%{customdata}<extra>${name}</extra>` })
    }
    return { data, layout: { height: 380, hovermode: 'closest', yaxis: { tickvals: [0, 1, 2, 3], ticktext: lanes, range: [3.6, -0.6], showgrid: false },
      legend: { y: -0.12, yanchor: 'top' }, margin: { b: 60 } } }
  }, [P, T])
  return <Chart data={fig.data} layout={fig.layout} height={380} time />
}

function Episodes({ P }: { P: any }) {
  const L = useLook(), T = L.T
  const eps = P.episodes
  const lab = eps.map((e: any) => `${monthYear(e.peak)} (${pct(e.depth)})`)
  const data = [
    { type: 'bar', orientation: 'h', y: lab, x: eps.map((e: any) => e['days down']), name: 'Days to the bottom', marker: { color: T.down }, hovertemplate: '%{y}: %{x} trading days down<extra></extra>' },
    { type: 'bar', orientation: 'h', y: lab, x: eps.map((e: any) => e['days to recover'] ?? 0), name: 'Days back to the peak', marker: { color: T.up }, hovertemplate: '%{y}: %{x} trading days to recover<extra></extra>' },
  ]
  return (
    <div className="split">
      <Chart data={data} height={300} layout={{ barmode: 'stack', hovermode: 'closest', legend: { traceorder: 'normal' }, yaxis: { autorange: 'reversed' }, xaxis: { title: { text: 'Trading days' } } }} />
      <Table head={['Peak', 'Bottom', 'Back at peak', 'Depth', 'SPY, peak to bottom', 'SPY max DD, same days']} num={[3, 4, 5]}
        rows={eps.map((e: any) => [shortDate(e.peak), shortDate(e.trough), e.recovered ? shortDate(e.recovered) : 'not yet', pct(e.depth), pct(e.spy_fall), pct(e.spy_dd)])} />
    </div>
  )
}

function Monthly({ P }: { P: any }) {
  const L = useLook(), T = L.T
  const [pick, setPick] = useState(P.meta.full)
  const g = P.monthly[pick]
  const lim = Math.max(...g.cells.flatMap((r: any[]) => r.slice(0, 12)).filter((v: any) => v != null).map(Math.abs))
  const data = [{
    type: 'heatmap', z: g.cells, x: MONTHS, y: g.years.map(String), zmin: -lim, zmax: lim, zmid: 0,
    colorscale: [[0, T.down], [0.5, T.card], [1, T.up]], showscale: false, xgap: 2, ygap: 2,
    text: g.cells.map((r: any[]) => r.map(v => pct(v))), texttemplate: '%{text}', textfont: { family: L.mono, size: 11, color: T.ink },
    hovertemplate: '%{x} %{y}: %{text}<extra></extra>',
  }]
  const h = 40 + 34 * g.years.length
  return <><div className="tools"><Pick label="Portfolio" value={pick} options={P.meta.strategies} onChange={setPick} /></div>
    <Chart data={data} height={h} layout={{ hovermode: 'closest', yaxis: { autorange: 'reversed', showgrid: false, type: 'category' }, xaxis: { side: 'top', showgrid: false } }} /></>
}

function Turnover({ P }: { P: any }) {
  const L = useLook(), T = L.T
  const [tv, setTv] = useState(P.meta.full)
  const t = P.turnover[tv]
  const COL: Record<string, string> = { 'Monthly rebalance': T.N, Swaps: T.F, Adds: T.up, Exits: T.B, Triggers: T.down, 'Cap trims': T.ink }
  const data: any[] = Object.keys(COL).filter(c => t.traded[c]).map(c => ({
    type: 'bar', x: t.months, y: t.traded[c], name: c, marker: { color: COL[c] }, hovertemplate: `%{x|%b %Y}: $%{y:,.0f}<extra>${c}</extra>` }))
  Object.keys(t.costs).forEach((c, i) => data.push({ type: 'bar', x: t.months, y: t.costs[c], name: c, xaxis: 'x2', yaxis: 'y2',
    marker: { color: [T.B, T.down][i], pattern: { shape: '/' } }, hovertemplate: `%{x|%b %Y}: $%{y:,.0f}<extra>${c}</extra>` }))
  const sum = (o: any) => Object.values(o).flatMap((a: any) => a).reduce((s: number, v: any) => s + (v || 0), 0)
  const total = sum(t.traded)
  const share = Object.entries(t.traded).map(([k, a]: any) => [k, a.reduce((s: number, v: number) => s + (v || 0), 0) / total] as [string, number]).sort((a, b) => b[1] - a[1])
  const layout = merge(baseLayout(L, 560), {
    barmode: 'stack', hovermode: 'closest', margin: { t: 50 },
    yaxis: { domain: [0.42, 1], tickprefix: '$' }, yaxis2: { domain: [0, 0.3], tickprefix: '$', anchor: 'x2' },
    xaxis: { anchor: 'y', showticklabels: false }, xaxis2: { anchor: 'y2', matches: 'x' },
    annotations: [
      { text: 'Stock value traded per month', x: 0, xref: 'paper', y: 1.0, yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, font: { color: T.muted, size: 13 } },
      { text: 'Costs per month', x: 0, xref: 'paper', y: 0.31, yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, font: { color: T.muted, size: 13 } }],
    legend: { y: -0.06, yanchor: 'top' },
  })
  return <>
    <div className="tools"><Pick label="Strategy" value={tv} options={P.meta.with_weights} onChange={setTv} /></div>
    <Chart data={data} layout={layout} height={560} />
    <p className="note">Share of stock value traded: {share.map(([k, v]) => `${k.toLowerCase()} ${pct(v, false)}`).join(', ')}. Costs in all: {money(sum(t.costs))}.</p>
  </>
}

function Trades({ P, run }: { P: any; run: string }) {
  const [pick, setPick] = useState(P.meta.full)
  const { data: rows } = useData<any[]>(`/api/runs/${run}/trades/${encodeURIComponent(pick)}`)
  return <>
    <div className="tools"><Pick label="Portfolio" value={pick} options={P.meta.strategies} onChange={setPick} />
      <span className="count">{rows ? `${rows.length} trades` : 'Loading…'}</span></div>
    {rows && <Table max={420} num={[3, 4, 5, 6, 7, 8, 9]} head={['Date', 'Ticker', 'Side', 'Shares', 'Price', 'Value traded', 'Cost', 'Cost / share', 'Avg buy price', 'Return since bought']}
      rows={rows.map(t => [t.date, t.ticker, t.side, fixed(t.shares), money(t.price, 2), money(t.notional, 2), money(t.cost, 2), money(t.cost_per_share, 4),
        t.avg_cost == null ? '' : money(t.avg_cost, 2), t.return == null ? '' : pct(t.return)])} />}
  </>
}

function walkForward(W: any, P: any): Panel[] {
  if (!W) return []
  if (!W.saved) return [{ id: 'wf', title: 'Walk-forward: out of sample', span: 12,
    body: <p className="note">No walk-forward runs saved for this start date yet. Run <code>uv run validate.py</code> (48 runs of the full strategy, about 40 s each), then reload.</p> }]
  return [
    { id: 'wf', title: 'Walk-forward: out of sample', span: 8, time: true, body: <WfCurves W={W} P={P} />,
      lede: <>Each year from {W.first_test} the strategy is re-chosen from {W.n_settings} settings (optimiser, covariance lookback, drawdown trigger, base
        put size and strike): the one with the best {W.metric} from {longDate(W.from)} to the end of the year before is frozen and run for the next year.
        Chaining those years gives a curve that never saw its own future. The best-in-hindsight line picked its settings knowing the whole period;
        the gap between the two is what the choice of settings is worth after the fact.</> },
    { id: 'wf-oos', title: 'Out of sample, metrics', span: 4,
      body: <Table head={['Metric', ...Object.keys(W.oos.rows)]} num={Object.keys(W.oos.rows).map((_, i) => i + 1)}
        rows={['CAGR', 'Volatility', 'Sharpe', 'Max drawdown', 'Calmar'].map(c => [c, ...Object.keys(W.oos.rows).map(k => fmtOf(c)(W.oos.rows[k][W.oos.cols.indexOf(c)]))])} /> },
    { id: 'wf-picks', title: 'Settings chosen each year', span: 6, body: <WfPicks W={W} />,
      note: <>Each column is one test year, chosen on data up to the end of the year before. Stable rows mean the setting doesn’t depend on which years
        you look at. A change of settings costs a full round trip of the stocks ({pct(Math.max(...W.picks.map((p: any) => p['switch cost'])), false)} of value) on
        the first test day. Test-year returns, after that cost: {W.picks.map((p: any) => `${p['test year']} ${pct(p['test return'])}`).join(', ')}.</> },
    { id: 'wf-sens', title: 'Sensitivity, whole period', span: 6, body: <WfSensitivity W={W} /> },
  ]
}

function WfCurves({ W, P }: { W: any; P: any }) {
  const L = useLook(), T = L.T
  const names = Object.keys(W.curves).filter(k => k !== 'dates')
  const colours = [T.F, T.N, T.F2, T.B]
  const data = names.map((k, i) => ({ type: 'scatter', mode: 'lines', x: W.curves.dates, y: W.curves[k].map((v: number) => v * P.meta.cap), name: k,
    line: { color: k === SPY ? T.B : colours[i % 4], width: i === 0 ? 2.6 : 1.5, dash: k === SPY ? 'dot' : 'solid' }, hovertemplate: `%{y:$,.0f}<extra>${k}</extra>` }))
  return <Chart data={data} height={460} layout={{ yaxis: { tickprefix: '$' } }} time />
}

function WfPicks({ W }: { W: any }) {
  const L = useLook(), T = L.T
  const cols = W.grid_cols
  const z = cols.map((k: string) => W.picks.map((p: any) => W.grid[k].indexOf(p[k]) / Math.max(W.grid[k].length - 1, 1)))
  const text = cols.map((k: string) => W.picks_text[k])
  const data = [{ type: 'heatmap', z, x: W.picks.map((p: any) => String(p['test year'])), y: cols, zmin: 0, zmax: 1, showscale: false, xgap: 3, ygap: 3,
    colorscale: [[0, mix(T.card, T.N, 0.25)], [1, mix(T.card, T.F, 0.6)]], text, texttemplate: '%{text}',
    textfont: { family: L.mono, size: 12, color: T.ink }, hovertemplate: 'Test %{x}: %{y} = %{text}<extra></extra>' }]
  return <Chart data={data} height={60 + 44 * cols.length} layout={{ hovermode: 'closest', yaxis: { autorange: 'reversed', showgrid: false }, xaxis: { side: 'top', showgrid: false, type: 'category' } }} />
}

function WfSensitivity({ W }: { W: any }) {
  const L = useLook(), T = L.T
  const cols: string[] = W.grid_cols
  const [sx, setSx] = useState(cols.includes('base_ratio') ? 'base_ratio' : cols[0])
  const [sy, setSy] = useState(cols.includes('base_moneyness') ? 'base_moneyness' : cols[1])
  const [sm, setSm] = useState('Calmar')
  const body = useMemo(() => {
    if (sx === sy) return <p className="note">Pick two different settings.</p>
    const xs = W.axis[sx].values, ys = W.axis[sy].values
    const z: (number | null)[][] = ys.map((y: any) => xs.map((x: any) => {
      const v = W.full.filter((r: any) => r[sx] === x && r[sy] === y).map((r: any) => r[sm]).filter((v: any) => v != null)
      return v.length ? v.reduce((s: number, a: number) => s + a, 0) / v.length : null
    }))
    const flat = z.flat().filter(v => v != null) as number[]
    const mid = flat.reduce((s, v) => s + v, 0) / flat.length
    const half = Math.max(Math.max(...flat.map(v => Math.abs(v - mid))), 0.1 * Math.abs(mid))
    const data = [{ type: 'heatmap', z, x: W.axis[sx].labels, y: W.axis[sy].labels, showscale: false, zmin: mid - half, zmax: mid + half,
      colorscale: [[0, T.down], [0.5, T.card], [1, T.up]], xgap: 3, ygap: 3, text: z.map(r => r.map(v => (v == null ? '' : fmtOf(sm)(v)))),
      texttemplate: '%{text}', textfont: { family: L.mono, size: 13, color: T.ink }, hovertemplate: `${sx} %{x}, ${sy} %{y}: %{text}<extra></extra>` }]
    return <>
      <Chart data={data} height={320} layout={{ hovermode: 'closest', xaxis: { type: 'category', title: { text: sx }, showgrid: false }, yaxis: { type: 'category', title: { text: sy }, showgrid: false } }} />
      <p className="note">{sm} of the full strategy {longDate(W.from)} to {longDate(W.to)}, averaged over the other settings. In-sample: this is where settings
        look good with hindsight, not what the walk-forward could have known.</p>
    </>
  }, [W, sx, sy, sm, L, T])
  return <>
    <div className="tools">
      <Pick label="Across" value={sx} options={cols} onChange={setSx} />
      <Pick label="Down" value={sy} options={cols} onChange={setSy} />
      <Pick label="Metric" value={sm} options={['Calmar', 'Sharpe', 'CAGR', 'Max drawdown', 'Volatility']} onChange={setSm} />
    </div>
    {body}
  </>
}
