/* Risk: every chart of the old Risk tab, for the strategy picked at the top. */
import { useMemo, useState } from 'react'
import { Chart, useLook, baseLayout, merge } from '../chart'
import { useData } from '../api'
import { pct, fixed, longDate, monthYear, shortDate } from '../fmt'
import { Pick, type Panel } from '../parts'

export function useRisk(run: string | undefined, meta: any): { panels?: Panel[]; error?: string } {
  const [v, setV] = useState<string | null>(null)
  const name = v || meta?.full
  const { data: R, error } = useData(run && name ? `/api/runs/${run}/risk/${encodeURIComponent(name)}` : null)
  const [lv, setLv] = useState('0.95')
  const panels = useMemo(() => {
    if (!R || !meta) return undefined
    const vc = R.var[lv]
    const n = vc.breach.filter(Boolean).length
    const out: Panel[] = [
      { id: 'risk-pick', title: 'Portfolio', span: 12, body: <div className="tools"><Pick label="Portfolio" value={name} options={meta.strategies} onChange={setV} /></div> },
      { id: 'rolling', title: 'Rolling volatility, Sharpe and beta', span: 12, time: true, body: <Rolling R={R} />,
        note: 'EWMA uses λ = 0.94. Sharpe is the past 252 days’ return above the T-bill rate over their volatility, annualised. Beta is against SPY over the past 252 trading days.' },
      { id: 'var', title: 'Value at risk, and the days it was beaten', span: 8, time: true,
        body: <><div className="tools"><Pick label="Confidence" value={lv} options={['0.95', '0.99']} onChange={setLv} fmt={v => pct(+v, false, 0)} /></div><VaR vc={vc} /></>,
        note: <>Each day’s VaR uses the {R.var_window} daily returns up to the day before. {n} breaches in {vc.dates.length} days; {(vc.dates.length * (1 - +lv)).toFixed(0)} expected
          at {pct(+lv, false, 0)}. More than expected means the past year understated the risk, which happens at the start of every crash.</> },
      { id: 'dist', title: 'Return distribution', span: 4, body: <Histogram R={R} vc={vc} name={name} />,
        note: <>Skew {fixed(R.skew)}, excess kurtosis {fixed(R.kurt, 1)}. The line is today’s {pct(+lv, false, 0)} VaR.</> },
    ]
    if (R.fills.length) {
      out.push({ id: 'riskc', title: 'Where the risk comes from', span: 6, body: <RiskC run={run!} name={name} fills={R.fills} />,
        note: 'The stocks actually held after that rebalance’s trades, and each one’s share of the stock sleeve’s variance (risk lookback from the decision day). The puts and cash are left out: for the hedged strategies they cut the total risk but don’t change where the stock risk comes from.' })
      out.push({ id: 'norebal', title: 'With and without rebalancing', span: 6, body: <NoRebal run={run!} name={name} weekly={R.weekly} /> })
    } else {
      out.push({ id: 'riskc', title: 'Where the risk comes from', span: 12, body: <p className="note">Pick a strategy (not a buy & hold baseline) to see where its risk comes from.</p> })
    }
    return out
  }, [R, meta, lv, name, run])
  return { panels, error }
}

function Rolling({ R }: { R: any }) {
  const L = useLook(), T = L.T
  const data: any[] = [
    ...([['20d', T.N, 1], ['EWMA', T.F, 1.6], ['252d', T.ink, 1.6]] as const).map(([k, c, w]) => ({
      type: 'scatter', mode: 'lines', x: R.dates, y: R[k], name: `${k} vol`, line: { color: c, width: w }, hovertemplate: `%{y:.1%}<extra>${k}</extra>` })),
    { type: 'scatter', mode: 'lines', x: R.dates, y: R.sharpe, name: 'Sharpe', showlegend: false, xaxis: 'x2', yaxis: 'y2', line: { color: T.F, width: 1.6 }, hovertemplate: '%{y:.2f}<extra>Sharpe</extra>' },
    { type: 'scatter', mode: 'lines', x: R.dates, y: R.beta, name: 'Beta', showlegend: false, xaxis: 'x3', yaxis: 'y3', line: { color: T.F, width: 1.6 }, hovertemplate: '%{y:.2f}<extra>Beta</extra>' },
  ]
  const title = (text: string, y: number) => ({ text, x: 0, xref: 'paper', y, yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, font: { color: T.muted, size: 13 } })
  const hl = (y: number, yref: string) => ({ type: 'line', xref: 'paper', x0: 0, x1: 1, yref, y0: y, y1: y, line: { color: T.muted, width: 1, dash: 'dot' } })
  const range = [R.dates[0], R.dates[R.dates.length - 1]]
  const layout = merge(baseLayout(L, 720), {
    margin: { t: 60 }, legend: { y: 1.06 },
    yaxis: { domain: [0.6, 1], tickformat: '.0%' }, yaxis2: { domain: [0.31, 0.53], anchor: 'x2' }, yaxis3: { domain: [0, 0.22], anchor: 'x3' },
    xaxis: { anchor: 'y', showticklabels: false, range }, xaxis2: { anchor: 'y2', matches: 'x', showticklabels: false }, xaxis3: { anchor: 'y3', matches: 'x' },
    annotations: [title('Volatility (annualised)', 1.0), title('Sharpe ratio, past 252 days', 0.54), title('Beta to SPY, past 252 days', 0.23)],
    shapes: [hl(0, 'y2'), hl(1, 'y3')],
  })
  return <Chart data={data} layout={layout} height={720} time />
}

function VaR({ vc }: { vc: any }) {
  const L = useLook(), T = L.T
  const neg = (a: (number | null)[]) => a.map(v => (v == null ? null : -v))
  const bi = vc.breach.map((b: boolean, i: number) => (b ? i : -1)).filter((i: number) => i >= 0)
  const data = [
    { type: 'scatter', mode: 'markers', x: vc.dates, y: vc.return, name: 'Daily return', marker: { color: T.N, size: 3 }, hovertemplate: '%{y:.2%}<extra>Daily return</extra>' },
    { type: 'scatter', mode: 'lines', x: vc.dates, y: neg(vc.hist_var), name: 'Historical VaR', line: { color: T.F, width: 1.6 }, hovertemplate: '%{y:.2%}<extra>Historical VaR</extra>' },
    { type: 'scatter', mode: 'lines', x: vc.dates, y: neg(vc.hist_cvar), name: 'Historical CVaR', line: { color: T.F, width: 1, dash: 'dot' }, hovertemplate: '%{y:.2%}<extra>Historical CVaR</extra>' },
    { type: 'scatter', mode: 'lines', x: vc.dates, y: neg(vc.norm_var), name: 'Normal VaR', line: { color: T.muted, width: 1, dash: 'dash' }, hovertemplate: '%{y:.2%}<extra>Normal VaR</extra>' },
    { type: 'scatter', mode: 'markers', x: bi.map((i: number) => vc.dates[i]), y: bi.map((i: number) => vc.return[i]), name: 'Breach',
      marker: { color: T.down, size: 6 }, hovertemplate: '%{y:.2%}<extra>Breach</extra>' },
  ]
  return <Chart data={data} height={420} layout={{ yaxis: { tickformat: '.0%' } }} time />
}

function Histogram({ R, vc, name }: { R: any; vc: any; name: string }) {
  const L = useLook(), T = L.T
  let i = vc.hist_var.length - 1
  while (i > 0 && vc.hist_var[i] == null) i--
  const x = -vc.hist_var[i]
  const data = [{ type: 'histogram', x: R.returns, nbinsx: 120, marker: { color: T.N }, name, hovertemplate: '%{x}: %{y} days<extra></extra>' }]
  return <Chart data={data} height={340} layout={{ hovermode: 'closest', showlegend: false, xaxis: { tickformat: '.0%' },
    shapes: [{ type: 'line', xref: 'x', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1, line: { color: T.F, width: 1.5 } }] }} />
}

function RiskC({ run, name, fills }: { run: string; name: string; fills: string[] }) {
  const L = useLook(), T = L.T
  const [f, setF] = useState(fills[fills.length - 1])
  const fill = fills.includes(f) ? f : fills[fills.length - 1]
  const { data: rc } = useData(`/api/runs/${run}/riskc/${encodeURIComponent(name)}/${fill}`)
  const opts = [...fills].reverse()
  return <>
    <div className="tools"><label className="pick"><span>Rebalance</span>
      <select value={fill} onChange={e => setF(e.target.value)}>{opts.map(d => <option key={d} value={d}>{monthYear(d)}</option>)}</select></label></div>
    {rc && <Chart height={Math.max(340, 22 * rc.names.length)} layout={{ barmode: 'group', hovermode: 'closest', xaxis: { tickformat: '.0%' }, margin: { l: 8 } }} data={[
      { type: 'bar', orientation: 'h', y: rc.names, x: rc.weight, name: 'Share of stocks', marker: { color: T.N }, hovertemplate: '%{y}: %{x:.1%}<extra>Share of stocks</extra>' },
      { type: 'bar', orientation: 'h', y: rc.names, x: rc.risk, name: 'Share of risk', marker: { color: T.F }, hovertemplate: '%{y}: %{x:.1%}<extra>Share of risk</extra>' }]} />}
  </>
}

function NoRebal({ run, name, weekly }: { run: string; name: string; weekly: string[] }) {
  const L = useLook(), T = L.T
  const [d0, setD0] = useState(weekly[0])
  const [d1, setD1] = useState(weekly[weekly.length - 1])
  const ok = weekly.includes(d0) && weekly.includes(d1) && d0 < d1
  const { data: nb } = useData(ok ? `/api/runs/${run}/norebal/${encodeURIComponent(name)}?d0=${d0}&d1=${d1}` : null)
  const sel = (label: string, v: string, set: (s: string) => void) => (
    <label className="pick"><span>{label}</span><select value={v} onChange={e => set(e.target.value)}>{weekly.map(d => <option key={d} value={d}>{shortDate(d)}</option>)}</select></label>)
  return <>
    <div className="tools">{sel('From', d0, setD0)}{sel('To', d1, setD1)}</div>
    {!ok && <p className="note">Pick a start before the end.</p>}
    {ok && nb && <>
      <Chart height={380} time layout={{ yaxis: { tickprefix: '$' } }} data={[
        { type: 'scatter', mode: 'lines', x: nb.dates, y: nb.rebalanced, name: 'Keeps rebalancing', line: { color: T.F, width: 2.2 }, hovertemplate: '%{y:$,.0f}<extra>Keeps rebalancing</extra>' },
        { type: 'scatter', mode: 'lines', x: nb.held_dates, y: nb.held, name: 'Buys the start date’s weights and holds', line: { color: T.N, width: 1.6 }, hovertemplate: '%{y:$,.0f}<extra>Buys and holds</extra>' }]} />
      <p className="note">Both lines start with the portfolio’s value on {longDate(d0)}. The second buys that day’s holdings and never trades again (names that stop trading sit at
        their last price); from 2 January 2018 that is the core 10 held untouched. By {longDate(d1)} rebalancing is {pct(nb.gap)} {nb.gap >= 0 ? 'ahead' : 'behind'}.</p>
    </>}
  </>
}
