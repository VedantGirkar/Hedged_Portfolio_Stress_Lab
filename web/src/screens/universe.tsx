/* Universe: how the stocks are chosen each year, and how they compare with the index (the old Universe tab). */
import { useEffect, useMemo, useRef, useState } from 'react'
import { Chart, useLook } from '../chart'
import { useData } from '../api'
import { pct, fixed, longDate } from '../fmt'
import { Chips, Pick, Signed, Table, type Panel } from '../parts'

export function useUniverse(active: boolean, start?: string): { panels?: Panel[]; error?: string } {
  const { data: Y } = useData(active && start ? `/api/universe?start=${start}` : null)
  const [year, setYear] = useState<string | null>(null)
  const y = year && Y?.years?.map(String).includes(year) ? year : Y?.years?.length ? String(Y.years[0]) : null
  const { data: Unew, error } = useData(active && y && start ? `/api/universe/${y}?start=${start}` : null)
  const last = useRef<any>(null) // while the next year loads, keep showing the last one (no flicker when looping)
  if (Unew) last.current = Unew
  const U = Unew || (last.current?.start === start ? last.current : null)
  const [playing, setPlaying] = useState(false)
  useEffect(() => { // the loop: step through the selection years, back to the first after the last
    if (!playing || !Unew || !Y?.years?.length) return // wait until this year is on screen
    const ys = Y.years.map(String)
    const t = setTimeout(() => setYear(ys[(ys.indexOf(y!) + 1) % ys.length]), 2600)
    return () => clearTimeout(t)
  }, [playing, y, Y, Unew])
  const panels = useMemo(() => {
    if (Y && !Y.years.length) return [{ id: 'uni', title: 'Universe', span: 12 as const,
      body: <p className="note">No universe has been built for this start date yet. Run <code>uv run universe.py</code>, then reload.</p> }]
    if (!U || !Y) return undefined
    return build(U, Y.years.map(String), String(U.year), setYear, playing, setPlaying) // the year on screen, not the one loading
  }, [U, Y, y, playing])
  return { panels, error }
}

const Score = ({ v }: { v: number }) => <><span className="bar"><i style={{ width: `${Math.round(v * 100)}%` }} /></span>{pct(v, false, 0)}</>
const signed = (v: number) => <Signed v={v} text={pct(v)} />

function build(U: any, years: string[], year: string, setYear: (y: string) => void, playing: boolean, setPlaying: (p: boolean) => void): Panel[] {
  const core = U.stocks.filter((s: any) => s.role === 'core'), standby = U.stocks.filter((s: any) => s.role === 'standby')
  const period = `${longDate(U.asof)} to ${longDate(U.end)}`
  const f = U.funnel.n
  const byScore = (a: any[]) => [...a].sort((p, q) => q.score - p.score)
  return [
    {
      id: 'uni-head', title: 'How the stocks are chosen', span: 12,
      body: (
        <div className="split">
          <div>
            <div className="year-row">
              <button type="button" className="play" onClick={() => setPlaying(!playing)} aria-label={playing ? 'Stop the loop through the years' : 'Loop through the years'}>{playing ? '❚❚' : '▶'}</button>
              <Chips label="Selection year" value={year} options={years} onChange={y => { setPlaying(false); setYear(y) }} />
            </div>
            <p className="story big">On <b>{longDate(U.asof)}</b>, <b>{f[0]}</b> stocks were in the S&amp;P 500. <b>{f[1]}</b> passed the data checks,
              the <b>{f[2]}</b> most traded were eligible, <b>{f[3]}</b> were chosen across <b>{U.n_sectors}</b> sectors, and{' '}
              {U.first ? <><b className="c-F">{f[4]}</b> became the core portfolio.</> : <>the <b className="c-F">{f[4]}</b> stocks held that day were kept in.</>}</p>
            <div className="key"><span><i className="sw" style={{ background: 'var(--F)' }} />{U.first ? 'Core, held from day one' : 'Held on the selection date'}</span>
              <span><i className="sw" style={{ background: 'var(--N)' }} />Standby, can rotate in later</span></div>
          </div>
          <Funnel U={U} />
        </div>
      ),
    },
    { id: 'treemap', title: 'The 100 stocks, grouped by sector', span: 12, body: <Treemap U={U} />,
      lede: 'Each sector gets an equal number of slots, filled with its most traded stocks. Box size grows with trading volume (square root, so the smaller names stay readable); teal boxes are the core holdings, one from each group of stocks that tend to move together.' },
    { id: 'core', title: 'The core portfolio', span: 12,
      lede: <>Ten stocks, 10% each. Score ranks risk-adjusted momentum (last year’s return, skipping the latest month, divided by volatility) against the other 99. Beta is
        measured over the year before selection; returns run {period}, with the S&amp;P 500 at {pct(U.spy_ret)}.</>,
      body: <Table head={['Ticker', 'Company', 'Sector', 'Score', '12-1 momentum', 'Volatility', 'Beta', 'Return', 'vs S&P 500']} num={[4, 5, 6, 7, 8]}
        rows={byScore(core).map(r => [<b>{r.ticker}</b>, r.company, r.sector, <Score v={r.score} />, pct(r.momentum), pct(r.vol, false), fixed(r.beta), signed(r.ret), signed(r.ret - U.spy_ret)])} /> },
    { id: 'scoremap', title: 'Where the core sits among the 100', span: 6, body: <ScoreMap U={U} />,
      lede: 'Higher and further left is better: more momentum for each unit of risk. The dashed lines are equal-score lines.' },
    { id: 'mix', title: 'Sector mix against the index', span: 6, body: <Mix U={U} />,
      lede: 'Share of stocks in each sector: the S&P 500 on the selection date, the 100-stock universe, and the core. Equal sector slots make the universe more balanced than the index.' },
    { id: 'uni-growth', title: 'How the picks did against the S&P 500', span: 8, time: true, body: <Growth U={U} />,
      lede: `Growth of $100 from ${period}, equal weight, bought once and held, before costs. This is a check on the selection, not the strategy’s backtest: rebalancing and hedging come later.` },
    { id: 'excess', title: 'Each core stock against the S&P 500', span: 4, body: <Excess U={U} core={core} /> },
    { id: 'one-stock', title: 'One stock against the index', span: 12, body: <OneStock U={U} core={core} standby={standby} />,
      lede: 'Price of the chosen stock and of the S&P 500, both set to 100 on the selection date, from a year before selection to the next one.' },
    { id: 'dendro', title: 'Which stocks move together', span: 12, body: <Dendro U={U} core={core} />,
      lede: 'Stocks are grouped by how closely their daily returns moved over the year before selection. The core takes the best-scoring stock from each of the 10 groups (at most two per sector), so the core holdings don’t all fall together.' },
    { id: 'corr', title: 'Correlation of daily returns, in the same order', span: 12, body: <Corr U={U} />,
      note: 'Squares along the diagonal are the groups. Values above 0.8 share the top colour and the rare negative values share the bottom one.' },
    { id: 'all100', title: 'All 100 stocks', span: 12,
      body: <Table max={520} head={['Ticker', 'Company', 'Sector', 'Role', 'Score', '12-1 momentum', 'Volatility', 'Beta', 'Avg daily traded', 'Return after selection']} num={[5, 6, 7, 8, 9]}
        rows={[...byScore(core), ...byScore(standby)].map(r => [<b className={r.role === 'core' ? 'c-F' : ''}>{r.ticker}</b>, r.company, r.sector, r.role === 'core' ? 'Core' : 'Standby',
          <Score v={r.score} />, pct(r.momentum), pct(r.vol, false), fixed(r.beta), `$${Math.round(r.dollar_vol / 1e6).toLocaleString('en-US')}M`, signed(r.ret)])} /> },
    { id: 'excluded', title: `Index members left out on ${longDate(U.asof)} (${U.excluded.n})`, span: 12,
      body: <Table head={['Reason', 'Stocks', 'Examples']} num={[1]} rows={U.excluded.reasons.map((r: any) => [r.reason, r.n, r.examples.join(', ')])} /> },
  ]
}

function Funnel({ U }: { U: any }) {
  const L = useLook(), T = L.T
  const on = L.mode === 'dark' ? T.page : '#ffffff'
  return <Chart height={300} layout={{ hovermode: 'closest', showlegend: false }} data={[{
    type: 'funnel', y: U.funnel.stage, x: U.funnel.n, textinfo: 'value', textfont: { family: L.mono, size: 14, color: [T.ink, on, on, on, T.F] },
    textposition: ['inside', 'inside', 'inside', 'inside', 'outside'], marker: { color: [T.rule, T.N, T.N, T.N, T.F] },
    connector: { fillcolor: T.page, line: { width: 0 } } }]} />
}

function Treemap({ U }: { U: any }) {
  const L = useLook(), T = L.T
  const on = L.mode === 'dark' ? T.page : '#ffffff'
  const S: any[] = U.stocks
  const sectors = [...new Set(S.map(s => s.sector))].sort()
  const leaf = S.map(r => `<b>${r.ticker}</b>  ${r.company}<br>${r.role === 'core' ? 'Core' : 'Standby'}<br>Score percentile ${pct(r.score, false, 0)}<br>12-1 momentum ${pct(r.momentum)}<br>Volatility ${pct(r.vol, false)}<br>Avg daily traded $${Math.round(r.dollar_vol / 1e6).toLocaleString('en-US')}M<extra></extra>`)
  return <Chart height={560} layout={{ margin: { l: 0, r: 0, t: 0, b: 0 } }} data={[{
    type: 'treemap', ids: [...sectors, ...S.map(s => s.ticker)], labels: [...sectors, ...S.map(s => s.ticker)],
    parents: [...sectors.map(() => ''), ...S.map(s => s.sector)], values: [...sectors.map(() => 0), ...S.map(s => Math.sqrt(s.dollar_vol))], branchvalues: 'remainder',
    marker: { colors: [...sectors.map(() => T.page), ...S.map(s => (s.role === 'core' ? T.F : T.N))], line: { color: T.card, width: 2 } },
    textfont: { family: L.font, size: 13, color: [...sectors.map(() => T.muted), ...S.map(() => on)] },
    hovertemplate: [...sectors.map(s => `<b>${s}</b><extra></extra>`), ...leaf], tiling: { pad: 3 }, pathbar: { visible: false } }]} />
}

function ScoreMap({ U }: { U: any }) {
  const L = useLook(), T = L.T
  const S: any[] = U.stocks
  const xmax = Math.max(...S.map(s => s.vol)) * 1.05, dvmax = Math.max(...S.map(s => s.dollar_vol))
  const moms = S.map(s => s.momentum)
  const data: any[] = [1, 2, 3].map(k => ({ type: 'scatter', mode: 'lines', x: [0, xmax], y: [0, k * xmax], hoverinfo: 'skip', showlegend: false, line: { color: T.rule, dash: 'dash', width: 1 } }))
  for (const [role, colour] of [['standby', T.N], ['core', T.F]]) {
    const g = S.filter(s => s.role === role)
    data.push({ type: 'scatter', mode: role === 'core' ? 'markers+text' : 'markers', name: role === 'core' ? 'Core' : 'Standby', x: g.map(s => s.vol), y: g.map(s => s.momentum),
      text: g.map(s => s.ticker), textposition: 'top center', textfont: { color: T.ink, size: 11 },
      marker: { color: colour, size: g.map(s => 7 + 14 * Math.sqrt(s.dollar_vol / dvmax)), line: { color: T.card, width: 1 } },
      customdata: g.map(s => [s.ticker, s.sector, s.score]),
      hovertemplate: '<b>%{customdata[0]}</b> %{customdata[1]}<br>Volatility %{x:.1%}<br>12-1 momentum %{y:+.1%}<br>Score percentile %{customdata[2]:.0%}<extra></extra>' })
  }
  return <Chart height={460} data={data} layout={{ hovermode: 'closest', xaxis: { title: { text: 'Volatility (annualised)' }, tickformat: '.0%', range: [0, xmax] },
    yaxis: { title: { text: '12-1 momentum' }, tickformat: '.0%', range: [Math.min(...moms) - 0.05, Math.max(...moms) + 0.08] },
    annotations: [1, 2, 3].map(k => ({ x: xmax, y: k * xmax, text: `score ${k}`, showarrow: false, xanchor: 'right', font: { color: T.muted, size: 11 } })) }} />
}

function Growth({ U }: { U: any }) {
  const L = useLook(), T = L.T
  const g = U.growth
  const last = (a: number[]) => a[a.length - 1] / 100 - 1
  const coreName = U.first ? 'Core 10' : `Held on the day (${U.funnel.n[4]})`
  const lines: [string, number[], string, string, number][] = [
    ['S&P 500 (SPY)', g.spy, T.B, 'dot', 1.8], [`Standby ${U.funnel.n[3] - U.funnel.n[4]}`, g.standby, T.N, 'solid', 1.8], [coreName, g.core, T.F, 'solid', 2.4]]
  return <Chart height={400} time layout={{ yaxis: { tickprefix: '$' }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 100, y1: 100, line: { color: T.rule, width: 1 } }] }}
    data={lines.map(([n, y, c, dash, w]) => ({ type: 'scatter', mode: 'lines', x: g.dates, y, name: `${n}  ${pct(last(y))}`, line: { color: c, width: w, dash }, hovertemplate: `$%{y:.1f}<extra>${n}</extra>` }))} />
}

function Excess({ U, core }: { U: any; core: any[] }) {
  const L = useLook(), T = L.T
  const xs = core.map(s => [s.ticker, s.ret - U.spy_ret] as [string, number]).sort((a, b) => a[1] - b[1])
  const v = xs.map(x => x[1]), lo = Math.min(Math.min(...v), 0), pad = 0.25 * (Math.max(...v) - lo)
  return <Chart height={400} layout={{ hovermode: 'closest', showlegend: false, margin: { r: 40 }, xaxis: { tickformat: '+.0%', title: { text: 'Return minus S&P 500, each core stock' }, range: [lo - pad, Math.max(...v) + pad] } }}
    data={[{ type: 'bar', orientation: 'h', x: v, y: xs.map(x => x[0]), marker: { color: v.map(a => (a >= 0 ? T.up : T.down)) }, text: v.map(a => pct(a)),
      textposition: 'outside', cliponaxis: false, textfont: { color: T.ink, family: L.mono }, hovertemplate: '%{y}: %{x:+.1%} vs S&P 500<extra></extra>' }]} />
}

function OneStock({ U, core, standby }: { U: any; core: any[]; standby: any[] }) {
  const L = useLook(), T = L.T
  const byT = (a: any[]) => [...a].sort((p, q) => (p.ticker < q.ticker ? -1 : 1))
  const order = [...byT(core), ...byT(standby)]
  const [pick, setPick] = useState(order[0].ticker)
  const t = order.find(s => s.ticker === pick) || order[0]
  const { data: S } = useData(`/api/universe/${U.year}/stock/${t.ticker}?start=${U.start}`)
  const isCore = t.role === 'core'
  const stats: [string, string][] = [['Company', t.company], ['Role', isCore ? 'Core' : 'Standby'], ['Sector', t.sector], ['Beta to S&P 500', fixed(t.beta)],
    ['Correlation', fixed(t.corr)], ['Score percentile', pct(t.score, false, 0)], ['Return after selection', S ? pct(S.rel) : '…'], ['S&P 500 same period', pct(U.spy_ret)]]
  return <>
    <div className="tools"><Pick label="Stock" value={t.ticker} options={order.map(s => s.ticker)} onChange={setPick}
      fmt={k => { const s = order.find(o => o.ticker === k); return `${k}  ${s.company}${s.role === 'core' ? '  (core)' : ''}` }} /></div>
    {S && <Chart height={380} time data={[
      { type: 'scatter', mode: 'lines', x: S.dates, y: S.spy, name: 'S&P 500 (SPY)', line: { color: T.B, width: 1.8, dash: 'dot' }, hovertemplate: '%{y:.1f}<extra>S&P 500</extra>' },
      { type: 'scatter', mode: 'lines', x: S.dates, y: S.stock, name: t.ticker, line: { color: isCore ? T.F : T.N, width: 2.4 }, hovertemplate: `%{y:.1f}<extra>${t.ticker}</extra>` }]}
      layout={{ shapes: [{ type: 'line', xref: 'x', x0: U.asof, x1: U.asof, yref: 'paper', y0: 0, y1: 1, line: { color: T.muted, width: 1, dash: 'dash' } }],
        annotations: [{ x: U.asof, y: 1, yref: 'paper', text: 'selected', showarrow: false, xanchor: 'left', xshift: 6, font: { color: T.muted, size: 11 } }] }} />}
    <div className="stats">{stats.map(([k, v]) => <div key={k}><b>{v}</b>{k}</div>)}</div>
  </>
}

function Mix({ U }: { U: any }) {
  const L = useLook(), T = L.T
  const m = U.mix
  const bars: [string, any][] = [['Core', { color: T.F }], ['Universe', { color: T.N }], ['S&P 500', { color: 'rgba(0,0,0,0)', line: { color: T.ink, width: 1.2 } }]]
  return <Chart height={520} layout={{ barmode: 'group', bargap: 0.25, bargroupgap: 0.05, hovermode: 'closest', legend: { traceorder: 'reversed' }, xaxis: { tickformat: '.0%' } }}
    data={bars.map(([c, mk]) => ({ type: 'bar', orientation: 'h', y: m.sectors, x: m[c], name: c, marker: mk, hovertemplate: `%{y}: %{x:.0%}<extra>${c}</extra>` }))} />
}

function Dendro({ U, core }: { U: any; core: any[] }) {
  const L = useLook(), T = L.T
  const D = U.dendro, coreSet = new Set(core.map(s => s.ticker))
  const data: any[] = D.lines.map((l: any) => ({ type: 'scatter', mode: 'lines', x: l.x, y: l.y, line: { color: T.N, width: 1.2 }, hoverinfo: 'skip', showlegend: false }))
  const ci = D.ticktext.map((t: string, i: number) => (coreSet.has(t) ? i : -1)).filter((i: number) => i >= 0)
  data.push({ type: 'scatter', mode: 'markers', x: ci.map((i: number) => D.tickvals[i]), y: ci.map(() => 0), showlegend: false, hoverinfo: 'skip', marker: { color: T.F, size: 9, symbol: 'diamond' } })
  return <Chart height={360} data={data} layout={{ hovermode: false, showlegend: false,
    xaxis: { tickvals: D.tickvals, ticktext: D.ticktext.map((t: string) => (coreSet.has(t) ? `<b>${t}</b>` : t)), tickangle: -90, tickfont: { size: 9 }, showgrid: false, showline: false },
    yaxis: { title: { text: 'Distance' }, showgrid: false, showline: false } }} />
}

function Corr({ U }: { U: any }) {
  const L = useLook(), T = L.T
  return <Chart height={720} layout={{ hovermode: 'closest', xaxis: { showticklabels: false, showgrid: false }, yaxis: { tickfont: { size: 8 }, autorange: 'reversed', showgrid: false } }}
    data={[{ type: 'heatmap', z: U.corr.z, x: U.corr.order, y: U.corr.order, zmin: 0, zmax: 0.8, colorscale: [[0, T.card], [0.5, T.N], [1, T.F]],
      colorbar: { thickness: 10, tickfont: { color: T.muted }, outlinewidth: 0 }, hovertemplate: '%{y} / %{x}: %{z:.2f}<extra></extra>' }]} />
}
