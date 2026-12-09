/* Stress: the saved presets and the scenario builder, each with the portfolio day by day, as on the old Stress tab. */
import { useMemo, useState } from 'react'
import { Chart, useLook } from '../chart'
import { useData } from '../api'
import { lineOf, sectors, mix, SPY } from '../theme'
import { pct, money, fixed, shortDate, longDate } from '../fmt'
import { Pick, Table, Toggle, type Panel } from '../parts'
import { Replay } from '../replay'

const OFF = new Set(['Cash', 'Puts'])

export function useStress(run: string | undefined, meta: any, start?: string): { panels?: Panel[]; error?: string } {
  const { data: S, error } = useData(run && start ? `/api/stress?start=${start}` : null)
  const [pick, setPick] = useState<string | null>(null)
  const preset = pick || S?.presets?.[0]
  const { data: P } = useData(S?.saved && preset ? `/api/stress/preset/${encodeURIComponent(preset)}?start=${start}` : null)
  const [pv, setPv] = useState<string | null>(null), [pd, setPd] = useState<string | null>(null)
  const [B, setB] = useState<any>(null), [bv, setBv] = useState<string | null>(null), [bd, setBd] = useState<string | null>(null)
  const panels = useMemo(() => {
    if (!S || !meta || !run) return undefined
    const out: Panel[] = [{ id: 'stress-intro', title: 'Stress tests', span: 12, body: <p className="lede">Each scenario starts on an injection day with the fixed-puts strategy’s real
      holdings, triggers and puts, and runs through the same engine: monthly swaps and adds, risk parity, triggers and the hedge book all keep working on the shocked market. Scenarios
      move SPY, the 11 sector ETFs, semiconductors, the 10-year Treasury yield and the US dollar; every universe name follows its betas to them (504 days before the injection day) plus
      its own noise. Option prices see the shocked market, and the cash and option rates move with the yield. After the stress the market climbs back over {S.recovery} trading days. Max
      drawdown is the worst fall from a previous high during the run; recovery is measured from the value on the injection day; hedge P&amp;L is over the stress days, as a share of
      that value. Stock betas to rates and the dollar are rough (two years of daily data).</p> }]
    if (!S.saved) out.push({ id: 'presets', title: 'Presets', span: 12, body: <p className="note">No saved preset results for this start date yet. Run <code>uv run stress.py</code> (a few minutes; prefix <code>START=&lt;date&gt;</code> for another start date), then reload.</p> })
    else {
      const choose = (p: string) => { setPick(p); setPv(null); setPd(null) }
      out.push({ id: 'presets', title: `Presets, injected on ${longDate(S.day)}`, span: 12,
        lede: 'Click a scenario to see it below.',
        body: <Table head={['Scenario', 'Run', ...S.variants.map((v: string) => `Max DD, ${v}`), 'SPY']} num={[...S.variants.map((_: string, i: number) => i + 2), S.variants.length + 2]}
          onRow={i => choose(S.table[i].scenario)} picked={i => S.table[i].scenario === preset}
          rows={S.table.map((r: any) => [r.scenario, r.kind, ...r.dd.map((x: number) => pct(x)), pct(r.spy)])} /> })
      if (P) out.push({ id: 'preset-info', title: preset, span: 12, body: <>
        <p className="story big">{P.note}</p>
        <p className="note">Moves over the stress days: {P.moves.map((m: any, i: number) => <span key={i}>{i ? ', ' : ''}{m.given ? <b>{m.factor} {m.move}</b> : `${m.factor} ${m.move}`}</span>)}. Bold: set by the scenario; the rest follow from them (or are history).</p>
      </> })
      if (P) out.push(...detail('preset', P, meta, pv, setPv, pd, setPd, true))
    }
    out.push({ id: 'builder', title: 'Scenario builder', span: 12, body: <Builder run={run} S={S} meta={meta} onResult={r => { setB(r); setBv(null); setBd(null) }} /> })
    if (B) {
      out.push({ id: 'b-head', title: `${B.name}, injected on ${longDate(B.day)}`, span: 12, body: <>
        <p className="note">{B.note}</p>
        {B.percentiles && <><h3 className="sub">Across {B.paths_n} paths (5th / median / 95th percentile)</h3>
          <Table head={['Variant', ...['Max drawdown', 'Stress return', 'Hedge P&L'].flatMap(m => ['5th pct', 'median', '95th pct'].map(p => `${m}, ${p}`))]} num={[1, 2, 3, 4, 5, 6, 7, 8, 9]}
            rows={Object.entries(B.percentiles).map(([v, q]: any) => [v, ...['Max drawdown', 'Stress return', 'Hedge P&L'].flatMap(m => ['0.05', '0.5', '0.95'].map(p => pct(q[`${m}|${p}`])))])} /></>}
      </> })
      out.push(...detail('builder', B, meta, bv, setBv, bd, setBd))
    }
    return out
  }, [S, P, B, meta, run, preset, pv, pd, bv, bd])
  return { panels, error }
}

function detail(key: string, D: any, meta: any, v: string | null, setV: (v: string) => void, d: string | null, setD: (d: string) => void, movesAbove = false): Panel[] {
  const variants = Object.keys(D.variants)
  const cur = v && D.variants[v] ? v : variants[0]
  const R = D.variants[cur].replay
  const days: string[] = R.days
  const end = days[Math.min(D.n, days.length - 1)]
  const day = d && days.includes(d) ? d : end
  return [
    { id: `${key}-chart`, title: 'Value from the injection day', span: 12, time: true, body: <>
      <PathChart D={D} meta={meta} />
      <ResultTable rows={D.rows} />
      {!movesAbove && <p className="note">Moves over the stress days: {D.moves.map((m: any, i: number) => <span key={i}>{i ? ', ' : ''}{m.given ? <b>{m.factor} {m.move}</b> : `${m.factor} ${m.move}`}</span>)}. Bold: set by the scenario; the rest follow from them (or are history).</p>}
    </> },
    { id: `${key}-replay`, title: 'The portfolio during the scenario', span: 12, body: <>
      <div className="tools"><Pick label="Variant" value={cur} options={variants} onChange={x => { setV(x); setD(null as any) }} /></div>
      <p className="lede">Press play to watch the stress day by day: the value, the sector mix and every holding. Bars outlined green are bought that day, red sold. The dashed line is the end of the stress; after it the market climbs back.</p>
      <Replay R={R} n={D.n} />
    </> },
    { id: `${key}-sectors`, title: 'Sector weights over the scenario', span: 6, time: true, body: <SectorArea R={R} n={D.n} /> },
    { id: `${key}-bubbles`, title: 'Every trade', span: 6, time: true, body: <Bubbles trades={D.variants[cur].trades} end={end} />,
      lede: 'One bubble per trade, sized by the dollar amount: green buys, red sells. Hover for the stock, shares, price and why.' },
    { id: `${key}-day`, title: 'One day in detail', span: 12, body: <OneDay R={R} trades={D.variants[cur].trades} day={day} days={days} setD={setD} variant={cur} /> },
    { id: `${key}-events`, title: `Triggers and hedge trades during the stress (${D.events_of})`, span: 12,
      body: D.events.length ? <Table max={360} head={Object.keys(D.events[0])} rows={D.events.map((e: any) => Object.values(e).map((x: any) => (typeof x === 'number' ? fixed(x) : x ?? '')))} />
        : <p className="note">No triggers or hedge trades.</p> },
  ]
}

function colorsOf(R: any, L: any) {
  const T = L.T
  const c: Record<string, string> = { 'Other sectors': T.muted, Cash: mix(T.card, T.muted, 0.35), Puts: T.B }
  R.top.forEach((g: string, i: number) => (c[g] = sectors(L.mode)[i]))
  return c
}

function PathChart({ D, meta }: { D: any; meta: any }) {
  const L = useLook(), T = L.T
  const who = { full: meta.full, trig: meta.trig }
  const cols = Object.keys(D.paths).filter(k => k !== 'dates')
  const data: any[] = []
  if (D.fan) for (const [lo, hi, a] of [['0.05', '0.95', 0.15], ['0.25', '0.75', 0.3]] as const)
    data.push({ type: 'scatter', x: [...D.fan.dates, ...[...D.fan.dates].reverse()], y: [...D.fan[hi], ...[...D.fan[lo]].reverse()], fill: 'toself', fillcolor: T.F, opacity: a,
      line: { width: 0 }, hoverinfo: 'skip', name: `${D.fan.name} paths, ${pct(+lo, false, 0)}–${pct(+hi, false, 0)}` })
  for (const c of [...cols.filter(c => c !== 'SPY'), ...cols.filter(c => c === 'SPY')])
    data.push({ type: 'scatter', mode: 'lines', x: D.paths.dates, y: D.paths[c], name: c, line: c === 'SPY' ? lineOf(SPY, who, T) : lineOf(c, who, T), hovertemplate: `%{y:.3f}<extra>${c}</extra>` })
  const x = D.paths.dates[Math.min(D.n, D.paths.dates.length - 1)]
  return <Chart height={420} time data={data} layout={{ shapes: [{ type: 'line', xref: 'x', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1, line: { color: T.down, dash: 'dash', width: 1 } },
    { type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 1, y1: 1, line: { color: T.muted, dash: 'dot', width: 1 } }] }} />
}

function ResultTable({ rows }: { rows: any }) {
  const cols = ['Stress return', 'Max drawdown', 'Recovery (days)', 'SPY', 'Portfolio triggers', 'Hedge P&L']
  const f = (c: string, x: any) => (c === 'Recovery (days)' ? (x == null ? 'not yet' : fixed(x, 0)) : c === 'Portfolio triggers' ? (x == null ? '–' : fixed(x, 0)) : pct(x))
  return <Table head={['Variant', ...cols]} num={[1, 2, 3, 4, 5, 6]} rows={Object.entries(rows).map(([k, r]: any) => [k, ...cols.map(c => f(c, r[c]))])} />
}

function groupWeights(R: any) {
  const out = new Map<string, Record<string, number>>(R.days.map((d: string) => [d, {}]))
  R.h.d.forEach((d: string, i: number) => { const o = out.get(d)!; o[R.h.g[i]] = (o[R.h.g[i]] || 0) + R.h.w[i] })
  return out
}

function SectorArea({ R, n }: { R: any; n: number }) {
  const L = useLook(), T = L.T, C = colorsOf(R, L)
  const gw = groupWeights(R)
  const x = R.days[Math.min(n, R.days.length - 1)]
  return <Chart height={460} time data={R.order.map((g: string) => ({ type: 'scatter', x: R.days, y: R.days.map((d: string) => gw.get(d)![g] || 0), name: g, stackgroup: 'one', mode: 'lines',
    line: { width: 0.5, color: T.card }, fillcolor: C[g], hovertemplate: `%{y:.1%}<extra>${g}</extra>` }))}
    layout={{ yaxis: { tickformat: '.0%', range: [0, 1] }, margin: { t: 10, b: 90 }, legend: { y: -0.12, yanchor: 'top' },
      shapes: [{ type: 'line', xref: 'x', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1, line: { color: T.down, dash: 'dash', width: 1 } }] }} />
}

function Bubbles({ trades, end }: { trades: any[]; end: string }) {
  const T = useLook().T
  const big = Math.max(...trades.map(t => t.notional), 1)
  const data = (['Buy', 'Sell'] as const).map(side => {
    const s = trades.filter(t => t.side === side)
    return { type: 'scatter', mode: 'markers', x: s.map(t => t.date), y: s.map(t => t.sector), name: side,
      marker: { size: s.map(t => t.notional), sizemode: 'area', sizeref: (2 * big) / 38 ** 2, sizemin: 4, color: side === 'Buy' ? T.up : T.down, opacity: 0.75, line: { color: T.card, width: 2 } },
      customdata: s.map(t => [t.ticker, t.shares, t.price, t.notional, t.reason]),
      hovertemplate: `<b>${side} %{customdata[0]}</b><br>%{customdata[1]:,.0f} shares at $%{customdata[2]:,.2f} = $%{customdata[3]:,.0f}<br>%{customdata[4]}<extra></extra>` }
  })
  return <Chart height={420} time data={data} layout={{ hovermode: 'closest', yaxis: { categoryorder: 'category descending' },
    shapes: [{ type: 'line', xref: 'x', x0: end, x1: end, yref: 'paper', y0: 0, y1: 1, line: { color: T.down, dash: 'dash', width: 1 } }] }} />
}

function OneDay({ R, trades, day, days, setD, variant }: { R: any; trades: any[]; day: string; days: string[]; setD: (d: string) => void; variant: string }) {
  const L = useLook(), T = L.T, C = colorsOf(R, L)
  const H = R.h
  const rowsOn = (d: string) => H.d.map((x: string, i: number) => (x === d ? i : -1)).filter((i: number) => i >= 0)
  const now = rowsOn(day), first = rowsOn(days[0])
  const rank = (g: string) => R.order.indexOf(g)
  const stocks = now.filter((i: number) => !OFF.has(H.t[i])).sort((a: number, b: number) => rank(H.g[a]) - rank(H.g[b]) || H.w[b] - H.w[a])
  const rest = now.filter((i: number) => OFF.has(H.t[i]))
  const gw = groupWeights(R).get(day)!
  const pies = [
    { type: 'pie', labels: [...stocks, ...rest].map((i: number) => H.t[i]), values: [...stocks.map((i: number) => H.w[i]), ...rest.map((i: number) => Math.max(H.w[i], 0))], sort: false, direction: 'clockwise',
      hole: 0.5, textposition: 'inside', text: [...stocks, ...rest].map((i: number) => (H.w[i] >= 0.015 ? H.t[i] : '')), textinfo: 'text', insidetextorientation: 'radial', textfont: { size: 11 },
      showlegend: false, marker: { colors: [...stocks, ...rest].map((i: number) => C[H.g[i]]), line: { color: T.card, width: 1.5 } }, domain: { x: [0, 0.46] },
      customdata: [...stocks.map((i: number) => H.s[i]), ...rest.map(() => '')], hovertemplate: '%{label} %{customdata}: %{percent}<extra></extra>' },
    { type: 'pie', labels: R.order, values: R.order.map((g: string) => Math.max(gw[g] || 0, 0)), sort: false, direction: 'clockwise', hole: 0.5, domain: { x: [0.54, 1] },
      text: R.order.map((g: string) => ((gw[g] || 0) >= 0.02 ? `${Math.round((gw[g] || 0) * 100)}%` : '')), textinfo: 'text',
      marker: { colors: R.order.map((g: string) => C[g]), line: { color: T.card, width: 1.5 } }, hovertemplate: '%{label}: %{percent}<extra></extra>' }]
  const ann = (text: string, x: number) => ({ text, x, y: 1, xref: 'paper', yref: 'paper', yanchor: 'bottom', showarrow: false, font: { color: T.muted, size: 13 } })
  const firstShares = new Map<string, number>(first.map((i: number) => [H.t[i], H.shares[i]]))
  const nowTickers = new Set(stocks.map((i: number) => H.t[i]))
  const gone = first.map((i: number) => H.t[i]).filter((t: string) => !OFF.has(t) && !nowTickers.has(t)).sort()
  const side = new Map<string, number>(rest.map((i: number) => [H.t[i], H.w[i]]))
  const total = now.reduce((s: number, i: number) => s + H.value[i], 0)
  const today = trades.filter(t => t.date === day)
  const tcols = (t: any) => [t.date, t.ticker, t.sector, t.side, fixed(t.shares, 1), money(t.price, 2), money(t.notional, 2), t.reason]
  const thead = ['Date', 'Ticker', 'Sector', 'Side', 'Shares', 'Price', 'Amount', 'Why']
  return <>
    <div className="tools"><Pick label="Day" value={day} options={days} onChange={setD} fmt={shortDate} /></div>
    <Chart height={500} data={pies} layout={{ hovermode: 'closest', annotations: [ann('Stocks (coloured by sector)', 0.23), ann('Sectors', 0.77)], legend: { orientation: 'h', x: 0, y: -0.12, yanchor: 'top' }, margin: { t: 40, b: 90 } }} />
    <h3 className="sub">Sector mix: injection day → {shortDate(day)}</h3>
    {day === days[0] ? <p className="note">Pick a later day to see how the mix moved.</p> : <><Flow R={R} d0={days[0]} d={day} C={C} />
      <p className="note">What a sector keeps flows straight across; what it loses is shown spread over the sectors that grew, in proportion (trades don’t pair a sale with a purchase, so the cross flows are indicative).</p></>}
    <p className="note">{shortDate(day)}: {stocks.length} stocks, total value {money(total)}; cash {pct(side.get('Cash') ?? 0, false)}{side.has('Puts') ? `, puts ${pct(side.get('Puts')!, false)}` : ''}{gone.length ? `. Sold since the injection day: ${gone.join(', ')}` : ''}.</p>
    <Table max={360} head={['Ticker', 'Sector', 'Shares', 'Price', 'Return vs day 0', 'Value', 'Weight', 'Shares vs day 0']} num={[2, 3, 4, 5, 6, 7]}
      rows={stocks.map((i: number) => { const dv = H.shares[i] - (firstShares.get(H.t[i]) ?? 0); return [H.t[i], H.s[i], fixed(H.shares[i], 1), money(H.price[i], 2), pct(H['return'][i], false), money(H.value[i], 2), pct(H.w[i], false), `${dv >= 0 ? '+' : '−'}${Math.abs(dv).toFixed(1)}`] })} />
    <h3 className="sub">Trades on {shortDate(day)}</h3>
    {today.length ? <Table head={thead} num={[4, 5, 6]} rows={today.map(tcols)} /> : <p className="note">No stock trades that day. The bubbles above show which days had trades.</p>}
    <AllTrades trades={trades} variant={variant} head={thead} cols={tcols} />
  </>
}

function AllTrades({ trades, variant, head, cols }: { trades: any[]; variant: string; head: string[]; cols: (t: any) => any[] }) {
  const [open, setOpen] = useState(false)
  return <><div className="tools"><Toggle label={`All ${trades.length} stock trades during the scenario (${variant})`} on={open} set={setOpen} /></div>
    {open && <Table max={360} head={head} num={[4, 5, 6]} rows={trades.map(cols)} />}</>
}

// Sankey from the sector mix on the injection day to the mix on day d: what a sector keeps flows to itself; what it
// loses is spread over the growing sectors in proportion to their gains
function Flow({ R, d0, d, C }: { R: any; d0: string; d: string; C: Record<string, string> }) {
  const L = useLook(), T = L.T
  const gw = groupWeights(R)
  const a0 = gw.get(d0)!, b0 = gw.get(d)!
  const A = (g: string) => Math.max(a0[g] || 0, 0), B = (g: string) => Math.max(b0[g] || 0, 0)
  const keep = R.order.filter((g: string) => A(g) > 5e-4 || B(g) > 5e-4)
  const out = (g: string) => Math.max(A(g) - B(g), 0), inn = (g: string) => Math.max(B(g) - A(g), 0)
  const innSum = keep.reduce((s: number, g: string) => s + inn(g), 0)
  const rgba = (hex: string, al: number) => `rgba(${[1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)).join(',')},${al})`
  const src: number[] = [], dst: number[] = [], val: number[] = [], col: string[] = []
  keep.forEach((g: string, i: number) => {
    const flows: [number, number, number][] = Math.min(A(g), B(g)) > 0 ? [[i, Math.min(A(g), B(g)), 0.35]] : []
    keep.forEach((k: string, j: number) => { if (out(g) > 0 && inn(k) > 0) flows.push([j, (out(g) * inn(k)) / innSum, 0.6]) })
    for (const [j, x, al] of flows) { src.push(i); dst.push(keep.length + j); val.push(x); col.push(rgba(C[g], al)) }
  })
  const labels = [...keep.map((g: string) => `${g} ${Math.round(A(g) * 100)}%`), ...keep.map((g: string) => `${g} ${Math.round(B(g) * 100)}%`)]
  return <Chart height={460} layout={{ showlegend: false }} data={[{ type: 'sankey', arrangement: 'fixed',
    node: { label: labels, color: [...keep, ...keep].map((g: string) => C[g]), pad: 10, thickness: 14, line: { color: T.card, width: 1 } },
    link: { source: src, target: dst, value: val, color: col, hovertemplate: '%{source.label} → %{target.label}: %{value:.1%}<extra></extra>' },
    textfont: { family: L.font, color: T.ink, size: 12 } }]} />
}

function Builder({ run, S, meta, onResult }: { run: string; S: any; meta: any; onResult: (r: any) => void }) {
  const choices = [...meta.hedged, meta.trig]
  const [factors, setFactors] = useState<string[]>(['SPY'])
  const [names, setNames] = useState<string[]>([meta.full, meta.trig])
  const [scen, setScen] = useState('Custom (moves below)')
  const [day, setDay] = useState(meta.end)
  const [f, setF] = useState({ paths: S.preview, months: 3, shape: S.shapes[0], rec: Math.floor(S.recovery / 21), seed: S.seed, vol: 1.5, corr: 0.3, iv: 2.0 })
  const [moves, setMoves] = useState<Record<string, number>>({ SPY: -20, USD: 5 })
  const [busy, setBusy] = useState(false), [err, setErr] = useState('')
  const num = (k: keyof typeof f, label: string, min: number, max: number, step: number, show = (v: number) => String(v)) => (
    <label className="slider"><span>{label} <b>{show(f[k] as number)}</b></span>
      <input type="range" min={min} max={max} step={step} value={f[k] as number} onChange={e => setF({ ...f, [k]: +e.target.value })} /></label>)
  const runIt = async () => {
    setErr('')
    if (!names.length) return setErr('Pick at least one strategy to run.')
    const custom = !S.presets.includes(scen)
    const mv = Object.fromEntries(factors.map(k => [k, moves[k] ?? (k === 'RATES' ? 100 : -10)]))
    if (custom && !factors.length) return setErr('Give at least one factor a total move.')
    setBusy(true)
    try {
      const r = await fetch(`/api/runs/${run}/stress`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset: custom ? null : scen, day, names, paths: f.paths, months: f.months, shape: f.shape, recovery_months: f.rec, seed: f.seed, vol: f.vol, corr: f.corr, iv: f.iv, moves: mv }) })
      const j = await r.json()
      if (!r.ok) throw new Error(j.detail || r.statusText)
      onResult(j)
    } catch (e: any) { setErr(String(e.message || e)) } finally { setBusy(false) }
  }
  return <div className="builder">
    <div className="chips" role="group" aria-label="Factors to move (custom scenario)"><span className="muted">Factors to move (custom scenario)</span>
      {S.factors.map((k: string) => <button key={k} type="button" className={factors.includes(k) ? 'chip on' : 'chip'} aria-pressed={factors.includes(k)}
        onClick={() => setFactors(factors.includes(k) ? factors.filter(x => x !== k) : [...factors, k])}>{S.labels[k]}</button>)}</div>
    <div className="chips" role="group" aria-label="Strategies to run"><span className="muted">Strategies to run</span>
      {choices.map((k: string) => <button key={k} type="button" className={names.includes(k) ? 'chip on' : 'chip'} aria-pressed={names.includes(k)}
        onClick={() => setNames(names.includes(k) ? names.filter(x => x !== k) : [...names, k])}>{k}</button>)}</div>
    <div className="tools">
      <Pick label="Scenario" value={scen} options={['Custom (moves below)', ...S.presets]} onChange={setScen} />
      <label className="pick"><span>Injection day</span><input type="date" value={day} max={meta.end} onChange={e => setDay(e.target.value)} /></label>
      <Pick label="Path shape" value={f.shape} options={S.shapes} onChange={x => setF({ ...f, shape: x })} />
      <label className="pick"><span>Seed</span><input type="number" value={f.seed} onChange={e => setF({ ...f, seed: +e.target.value })} style={{ width: 80 }} /></label>
    </div>
    <div className="sliders">
      {num('paths', 'Monte Carlo paths', 0, 100, 1)}{num('months', 'Duration (months)', 1, 6, 1)}{num('rec', 'Recovery (months)', 0, 12, 1)}
      {num('vol', 'Vol multiplier', 1, 3, 0.1, v => v.toFixed(1))}{num('corr', 'Correlation boost', 0, 0.9, 0.1, v => v.toFixed(1))}{num('iv', 'VIX spike (× at the worst point)', 1, 4, 0.1, v => v.toFixed(1))}
      {factors.map(k => { const r = k === 'RATES'; const v = moves[k] ?? (r ? 100 : -10); return <label key={k} className="slider"><span>{S.labels[k]} <b>{r ? `${v} bp` : `${v}%`}</b></span>
        <input type="range" min={r ? -300 : -50} max={r ? 300 : 50} step={r ? 25 : 1} value={v} onChange={e => setMoves({ ...moves, [k]: +e.target.value })} /></label> })}
    </div>
    <p className="note">Pick the factors to move above; each gets a slider for its total move over the stress. The others follow from them through their correlations over the last 504 days. A preset keeps its own settings; only the injection day, recovery and paths apply. Each strategy adds about 2 s per path; the first one gets the Monte Carlo fan and the trigger and hedge log.</p>
    <button type="button" className="run" onClick={runIt} disabled={busy}>{busy ? 'Running the scenario (about a minute the first time)…' : '▶ Run scenario'}</button>
    {err && <p className="note down">{err}</p>}
  </div>
}
