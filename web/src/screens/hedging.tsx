/* Hedging: the hedge book of the hedged strategy picked at the top, and the option pricer, as on the old Hedging tab. */
import { useEffect, useMemo, useState } from 'react'
import { Chart, useLook, baseLayout, merge } from '../chart'
import { useData } from '../api'
import { OUTCOME } from '../theme'
import { pct, fixed, money, shortDate, monthYear } from '../fmt'
import { Chips, Pick, Table, Toggle, type Panel } from '../parts'

const LAYERS = ['base', 'top-up', 'stock', 'sector', 'collar', 'overwrite']
const layerColor = (T: any): Record<string, string> => ({ base: T.F, 'top-up': T.warn, stock: T.N, sector: T.U, collar: T.muted, overwrite: T.B, 'SPY overlay': T.ink })
const moneyK = (v: number) => `${v >= 0 ? '+' : '−'}$${Math.round(Math.abs(v) / 1e3).toLocaleString('en-US')}k`
const k$ = (v: number) => `$${Math.round(v / 1e3).toLocaleString('en-US')}k`
const FMT: Record<string, (x: number) => string> = { CAGR: x => pct(x), Volatility: x => pct(x, false), 'Max drawdown': x => pct(x), Sharpe: x => fixed(x),
  Calmar: x => fixed(x), Beta: x => fixed(x), 'Final value': x => money(x), 'Hedge cost / yr': x => pct(x), 'Hedge P&L / yr': x => pct(x) }
const SYM: Record<string, string> = { ...Object.fromEntries(Object.entries(OUTCOME).map(([k, v]) => [k, v.symbol])), closed: 'square-open', 'cost at expiry': 'diamond-open' }

export function useHedging(run: string | undefined, meta: any): { panels?: Panel[]; error?: string } {
  const [v, setV] = useState<string | null>(null)
  const name = v || meta?.full
  const { data: H, error } = useData(run && name ? `/api/runs/${run}/hedging/${encodeURIComponent(name)}` : null)
  const { data: OM } = useData(run ? '/api/option-model' : null)
  const [day, setDay] = useState<string | null>(null)
  const [per, setPer] = useState('Whole backtest')
  const panels = useMemo(() => {
    if (!H || !meta || !run) return undefined
    const d = day && H.book_days.includes(day) ? day : H.book_days[H.book_days.length - 1]
    const period = H.periods[per] ? per : 'Whole backtest'
    const s = H.summary, c = H.cfg, tw = H.table.rows
    const at = (k: string, col: string) => tw[k][H.table.cols.indexOf(col)]
    const ov = c.overlay === 'delta' ? <> Its SPY overlay (delta hedging to {c.delta_target}× exposure, {pct(c.delta_band, false, 0)} band) made <b>{k$(s['overlay P&L'])}</b> of that.</>
      : c.overlay === 'gamma' ? <> Its SPY overlay (gamma scalping, {pct(c.gamma_band, false, 0)} band) made <b>{k$(s['overlay P&L'])}</b> of that.</> : null
    const reg = Object.keys(H.regime).length ? <> Its base put followed the market regime: {Object.entries(H.regime).map(([k, x]: any) => `${k} ${pct(x, false, 0)}`).join(', ')} of days.</> : null
    const out: Panel[] = [
      { id: 'hedge-book', title: 'Hedge book', span: 12, body: <>
        <Chips label="Strategy" value={name} options={H.hedged} onChange={setV} />
        <p className="story big">Over the backtest the “{name}” strategy’s puts cost <b>{k$(s['premium paid'])}</b> and paid back <b>{k$(s.received)}</b>: a net hedge P&amp;L of{' '}
          <b className="c-F">{pct(s['P&L / yr of avg value'])}</b> a year of average value, after {k$(s.costs)} of bid-ask and commissions on buys and sells.{ov}{reg}{' '}
          Max drawdown {pct(at(H.twin, 'Max drawdown'))} → <b>{pct(at(name, 'Max drawdown'))}</b>, CAGR {pct(at(H.twin, 'CAGR'))} → <b>{pct(at(name, 'CAGR'))}</b> against {H.twin.toLowerCase()}.</p>
        <p className="lede">Puts only, priced with the model below (European, model-priced: real American puts cost a little more). <b>Base:</b> SPY {pct(1 - c.base_moneyness, false, 0)} out-of-the-money
          puts on {pct(c.base_ratio, false, 0)} of beta-adjusted stock exposure, bought at each monthly rebalance into the next monthly expiry. <b>Top-up:</b> a SPY {pct(c.topup_strikes[0], false, 0)}/
          {pct(c.topup_strikes[1], false, 0)} put spread on {pct(c.topup_ratio, false, 0)} of exposure when a portfolio trigger fires, expiry after next. <b>Stock:</b> a{' '}
          {pct(c.stock_strikes[0], false, 0)}/{pct(c.stock_strikes[1], false, 0)} spread on holdings above {pct(c.stock_min_weight, false, 0)} with an at-risk score of {c.stock_min_score} or
          more. Puts more than {pct(c.monetise, false, 0)} in the money are sold and bought again lower. Budget: {pct(c.budget, false, 0)} of total value over any 12 months, payoffs don’t refill it.</p>
        <Table head={['Variant', ...H.table.cols]} num={H.table.cols.map((_: string, i: number) => i + 1)}
          rows={Object.keys(tw).map(k => [k, ...H.table.cols.map((col: string, i: number) => FMT[col](tw[k][i]))])} />
      </> },
      { id: 'hedge-gap', title: 'Hedged minus unhedged, over time', span: 12, time: true, body: <Gaps H={H} />,
        lede: `The “${name}” against ${H.twin.toLowerCase()}: the same portfolio and triggers without the options. Above zero the hedges are earning their keep: a better trailing year (top), or a shallower drawdown (bottom).`,
        note: <>The hedged strategy had the better trailing year on {pct(H.ahead, false)} of days and a shallower drawdown on {pct(H.shallower, false)}. Part of the gap is trigger timing, not
          options: each strategy’s triggers read its own value, so they can fire on different days.</> },
      { id: 'hedge-budget', title: 'Premium budget used', span: 6, time: true, body: <Budget H={H} />,
        note: <>Checked on each purchase day: the highest is {pct(H.budget.max, false)} against the {pct(c.budget, false, 0)} cap. The line can sit above the cap afterwards when the portfolio
          falls. A reading a little over the cap is not a breach: call premium received counts as funding, and it leaves the 12-month window before the puts it paid for do; no single purchase
          used more room than it had. When the budget binds the base layer is bought smaller; top-ups and stock spreads always leave room for the next base roll. Reserve floor ({pct(c.reserve_floor, false)} cash)
          blocked new hedges on {H.budget.blocked} days.</> },
      { id: 'hedge-cost', title: 'Cost vs payoff', span: 6, time: true, body: <Cost H={H} /> },
      { id: 'hedge-pnl', title: 'Where the hedge P&L comes from', span: 12, body: <PnlGroups H={H} />,
        lede: 'Option cash flows plus the change in value of what is still open, per layer. Calm stretches bleed premium; crashes are where the puts pay.' },
      { id: 'ladder', title: 'Every SPY put, against SPY', span: 12, body: <Ladder H={H} period={period} setPer={setPer} />,
        lede: 'Each bar is one position at its strike, from the day it was bought to the day it was closed or expired; a dotted bar is the short leg of a spread. The marker says how it ended, green if it made money and red if it lost. Gaps between SPY and the bars are how far the market had to fall before a put paid.' },
      { id: 'book-anim', title: 'The hedge book, frame by frame', span: 12, body: <BookAnim run={run} name={name} H={H} period={period} />,
        lede: 'Every open option on each day: across, its strike as a share of its underlying’s price (100% = at the money, right of it = in the money for a put); up, the days it has left. Bubble size is contracts, a line joins the two strikes of a spread. Press play to watch puts slide toward the money in a fall, get monetised or rolled, and run down to expiry. Right: the hedge P&L over the same period.' },
      { id: 'down-days', title: 'Does the hedge pay on the days stocks fall?', span: 6, body: <DownDays H={H} />,
        lede: 'Each dot is a day: the stock sleeve’s gain or loss (across) and the hedge book’s (up), both as a share of the previous day’s value. A working hedge slopes down to the left, and steeper the bigger the fall. The teal line is the average hedge gain in each band of stock moves.',
        note: <>On the {H.down.n_bad} days the stocks fell more than 2%, the hedges gave back {pct(H.down.offset, false)} of the stock loss. On the other days they cost {pct(H.down.cost, false)} a year of value on average.</> },
      { id: 'exposure', title: 'Market exposure, all in', span: 6, time: true, body: <Exposure H={H} />,
        lede: 'How much the whole book moves with the market, as a share of total value: the stocks scaled by their betas to SPY, minus the options’ delta, plus any SPY shares from the overlay. The teal line is the net. 100% would move one for one with SPY.' },
      { id: 'greeks', title: 'Greeks of the hedge book', span: 12, time: true, body: <Greeks H={H} />,
        note: <>Delta of −$X means the puts gain about $X/100 for every 1% fall in their underlyings. Stock exposure for comparison: about ${(H.stock_today / 1e6).toFixed(1)}M today.</> },
      { id: 'open-day', title: 'Open puts on one day', span: 12, body: <OpenDay run={run} name={name} H={H} d={d} setDay={setDay} /> },
      { id: 'designs', title: 'Other hedge designs', span: 12, body: <Designs run={run} />,
        lede: <>The same portfolio and triggers with the hedge book changed one way at a time. <b>Old design:</b> no always-on puts; 5% out-of-the-money SPY puts on 100% of exposure only when a trigger fires, plus 5% puts on the top 20% of holdings by at-risk score.{' '}
          <b>Collar:</b> also sells 5% out-of-the-money SPY calls on the base puts’ shares, so the calls pay for the puts. <b>Sector ETF puts:</b> adds 95/85 spreads on the sector ETF of any sector at
          25% or more. <b>Delta / delta-gamma sizing:</b> base puts sized so their delta (or delta plus gamma on a 10% fall) matches the stocks’ beta exposure, instead of their notional.</> },
      { id: 'hedge-log', title: `Hedge log (${H.n_log} trades)`, span: 12, body: <HedgeLog run={run} name={name} /> },
    ]
    out.push(...pricer(OM))
    return out
  }, [H, OM, meta, run, name, day, per])
  return { panels, error }
}

function Gaps({ H }: { H: any }) {
  const L = useLook(), T = L.T
  const clip = (a: (number | null)[], up: boolean) => a.map(v => (v == null ? null : up ? Math.max(v, 0) : Math.min(v, 0)))
  const data: any[] = []
  ;[['gap_r', 'x', 'y'], ['gap_d', 'x2', 'y2']].forEach(([k, xa, ya], row) => {
    for (const [up, colour, name] of [[true, T.up, 'hedges ahead'], [false, T.down, 'hedges behind']] as const)
      data.push({ type: 'scatter', x: H.dates, y: clip(H[k], up), fill: 'tozeroy', fillcolor: colour, line: { width: 0, color: colour }, name, showlegend: row === 0,
        legendgroup: name, xaxis: xa, yaxis: ya, hovertemplate: '%{y:+.1%}<extra></extra>' })
  })
  const title = (text: string, y: number) => ({ text, x: 0, xref: 'paper', y, yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, font: { color: T.muted, size: 13 } })
  const layout = merge(baseLayout(L, 520), { margin: { t: 80 }, legend: { y: 1.12 },
    yaxis: { domain: [0.54, 1], tickformat: '+.0%' }, yaxis2: { domain: [0, 0.46], tickformat: '+.0%', anchor: 'x2' },
    xaxis: { anchor: 'y', showticklabels: false }, xaxis2: { anchor: 'y2', matches: 'x' },
    annotations: [title('Trailing 1-year return, hedged − unhedged', 1.0), title('Drawdown from peak, hedged − unhedged (above zero: shallower)', 0.46)] })
  return <Chart data={data} layout={layout} height={520} time />
}

function Budget({ H }: { H: any }) {
  const T = useLook().T
  return <Chart height={320} time data={[{ type: 'scatter', mode: 'lines', x: H.budget.dates, y: H.budget.used, name: 'Rolling 12-month premium ÷ total value', line: { color: T.F, width: 1.8 }, hovertemplate: '%{y:.2%}<extra></extra>' }]}
    layout={{ yaxis: { tickformat: '.1%' }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: H.cfg.budget, y1: H.cfg.budget, line: { color: T.down, dash: 'dash', width: 1 } }] }} />
}

function Cost({ H }: { H: any }) {
  const T = useLook().T
  const C = H.cost
  return <>
    <Chart height={380} time layout={{ yaxis: { tickprefix: '$' } }} data={[
      { type: 'scatter', mode: 'lines', x: C.dates, y: C.paid, name: 'Premium paid (with costs)', line: { color: T.down, width: 1.8 }, hovertemplate: '%{y:$,.0f}<extra>paid</extra>' },
      { type: 'scatter', mode: 'lines', x: C.dates, y: C.got_book, name: 'Received + open puts', line: { color: T.up, width: 1.8 }, hovertemplate: '%{y:$,.0f}<extra>received + book</extra>' },
      { type: 'scatter', mode: 'lines', x: C.dates, y: C.net, name: 'Net option P&L' + (H.summary['overlay P&L'] ? ' (SPY overlay not included)' : ''), line: { color: T.F, width: 2.4 }, hovertemplate: '%{y:$,.0f}<extra>net</extra>' }]} />
    <Table head={['Layer', 'Trades', 'Paid', 'Received', 'Of which costs']} num={[1, 2, 3, 4]} rows={C.layers.map((r: any) => [r.layer, r.trades, money(r.paid), money(r.received), money(r.costs)])} />
  </>
}

function PnlGroups({ H }: { H: any }) {
  const L = useLook(), T = L.T, LC = layerColor(T)
  const [by, setBy] = useState('Year')
  const g = H.groups[by]
  const data: any[] = Object.keys(g.layers).map(k => ({ type: 'bar', x: g.labels, y: g.layers[k], name: k, marker: { color: LC[k] || T.N }, hovertemplate: `%{x}: %{y:$,.0f}<extra>${k}</extra>` }))
  data.push({ type: 'scatter', mode: 'markers', x: g.labels, y: g.net, name: 'Net', marker: { color: T.ink, symbol: 'diamond', size: 10, line: { color: T.card, width: 1.5 } },
    hovertemplate: '%{x}: net %{y:$,.0f}<extra></extra>' })
  // the net written outside the bars (above the gains, below the losses), so it never sits on a dark bar
  const ks = Object.keys(g.layers)
  const ann = g.labels.map((x: string, i: number) => {
    const up = ks.reduce((s, k) => s + Math.max(g.layers[k][i] || 0, 0), 0), dn = ks.reduce((s, k) => s + Math.min(g.layers[k][i] || 0, 0), 0)
    const pos = g.net[i] >= 0
    return { x, y: pos ? up : dn, text: moneyK(g.net[i]), showarrow: false, yanchor: pos ? 'bottom' : 'top', yshift: pos ? 4 : -4, font: { size: 11, color: T.ink, family: L.mono } }
  })
  return <>
    <div className="tools"><Pick label="Group by" value={by} options={['Year', 'Market episode']} onChange={setBy} /></div>
    <Chart height={420} data={data} layout={{ barmode: 'relative', hovermode: 'closest', annotations: ann, yaxis: { tickprefix: '$' }, xaxis: { type: 'category' } }} />
    {by === 'Market episode' && <p className="note">Episodes run from the first stress day to the trough (the Stress section’s in-sample dates). Everything else is calm markets.</p>}
  </>
}

function Ladder({ H, period, setPer }: { H: any; period: string; setPer: (p: string) => void }) {
  const L = useLook(), T = L.T, LC = layerColor(T)
  const [a, b] = H.periods[period]
  const fig = useMemo(() => {
    const P = H.spy_positions.filter((p: any) => p.closed >= a && p.opened <= b)
    const i0 = H.spy_px.dates.findIndex((x: string) => x >= a), i1 = H.spy_px.dates.findLastIndex((x: string) => x <= b)
    const data: any[] = [{ type: 'scatter', mode: 'lines', x: H.spy_px.dates.slice(i0, i1 + 1), y: H.spy_px.px.slice(i0, i1 + 1), name: 'SPY', line: { color: T.muted, width: 1.4 }, hovertemplate: 'SPY $%{y:,.2f}<extra></extra>' }]
    for (const lay of LAYERS) {
      const g = P.filter((p: any) => p.layer === lay)
      if (!g.length) continue
      for (const [k, dash, w] of [['strike', 'solid', 3], ['short', 'dot', 1.5]] as const) {
        const gg = g.filter((p: any) => p[k] != null)
        if (!gg.length) continue
        data.push({ type: 'scatter', mode: 'lines', name: lay, legendgroup: lay, showlegend: k === 'strike', hoverinfo: 'skip', line: { color: LC[lay], width: w, dash },
          x: gg.flatMap((p: any) => [p.opened, p.closed, null]), y: gg.flatMap((p: any) => [p[k], p[k], null]) })
      }
    }
    const outcomes = [...new Set(P.map((p: any) => p.outcome))].sort() as string[]
    for (const o of outcomes) {
      const g = P.filter((p: any) => p.outcome === o)
      data.push({ type: 'scatter', mode: 'markers', x: g.map((p: any) => p.closed), y: g.map((p: any) => p.strike), name: o,
        marker: { symbol: SYM[o] || 'circle', size: 9, line: { width: 1.5, color: g.map((p: any) => (p.net > 0 ? T.up : T.down)) }, color: g.map((p: any) => (p.net > 0 ? T.up : T.down)) },
        text: g.map((p: any) => `${p.layer} put, strike ${Math.round(p.strike).toLocaleString('en-US')}, ${Math.round(p.contracts)} contracts<br>bought ${shortDate(p.opened)}, ended ${shortDate(p.closed)}<br>paid ${money(p.paid)}, got ${money(p.received + p.value)}, net ${p.net >= 0 ? '+' : '−'}${money(Math.abs(p.net))}`),
        hovertemplate: `%{text}<extra>${o}</extra>` })
    }
    const won = P.filter((p: any) => p.net > 0), lost = P.filter((p: any) => p.net <= 0)
    const sum = (a: any[]) => a.reduce((s, p) => s + p.net, 0)
    return { data, note: `${won.length} of ${P.length} SPY positions in this period made money, for ${k$(sum(won))}; the other ${lost.length} lost ${k$(-sum(lost))}. Single-stock and sector puts are left out here (each is on its own underlying); the animation below shows them.` }
  }, [H, a, b, T])
  return <>
    <div className="tools"><Pick label="Period" value={period} options={Object.keys(H.periods)} onChange={setPer} /></div>
    <Chart height={520} data={fig.data} layout={{ hovermode: 'closest', yaxis: { tickprefix: '$' }, xaxis: { range: [a, b] } }} />
    <p className="note">{fig.note}</p>
  </>
}

// the hedged strategy and its unhedged twin, as gain since day a: { dates, hedged, twin, at(d) } (from /performance)
function useGains(run: string, name: string, twin: string, a: string, b: string) {
  const { data: P } = useData(`/api/runs/${run}/performance`)
  return useMemo(() => {
    if (!P?.nav?.[name] || !P.nav[twin]) return null
    const i0 = P.dates.findIndex((d: string) => d >= a), i1 = P.dates.findLastIndex((d: string) => d <= b)
    if (i0 < 0 || i1 < i0) return null
    const g = (k: string) => P.nav[k].slice(i0, i1 + 1).map((v: number) => v - P.nav[k][i0])
    const dates = P.dates.slice(i0, i1 + 1), hedged = g(name), un = g(twin), pos = new Map<string, number>(dates.map((d: string, i: number) => [d, i]))
    return { dates, hedged, twin: un, at: (d: string) => { const i = pos.get(d); return i == null ? null : { hedged: hedged[i], twin: un[i] } } }
  }, [P, name, twin, a, b])
}

function BookAnim({ run, name, H, period }: { run: string; name: string; H: any; period: string }) {
  const L = useLook(), T = L.T, LC = layerColor(T)
  const [on, setOn] = useState(false)
  const [a, b] = H.periods[period]
  const { data: F } = useData(on ? `/api/runs/${run}/hedging/${encodeURIComponent(name)}/frames?a=${a}&b=${b}` : null)
  const G = useGains(run, name, H.twin, a, b)
  const fig = useMemo(() => {
    if (!F || !F.days.length) return null
    const R = F.rows, idx = new Map<string, number[]>()
    R.d.forEach((d: string, i: number) => idx.set(d, [...(idx.get(d) || []), i]))
    const cmax = Math.max(...R.contracts, 1), size = (c: number) => 8 + 34 * Math.sqrt(c / cmax)
    const yTop = Math.max(Math.max(...R.dte, 60), 30) + 5
    const lo = Math.min(...F.cum.y, ...F.book.y, 0), hi = Math.max(...F.cum.y, ...F.book.y, 0)
    const frame = (d: string) => {
      const ii = idx.get(d) || []
      const tr: any[] = LAYERS.map(lay => {
        const g = ii.filter(i => R.layer[i] === lay)
        return { type: 'scatter', mode: 'markers', x: g.map(i => R.m[i]), y: g.map(i => R.dte[i]), name: lay, legendgroup: lay,
          marker: { size: g.map(i => size(R.contracts[i])), color: LC[lay], opacity: 0.85, line: { color: T.card, width: 1 } },
          text: g.map(i => `${R.ticker[i]} ${lay}, strike ${R.strike[i].toFixed(2)} (${pct(R.m[i], false, 0)})<br>${R.dte[i]} days left, ${Math.round(R.contracts[i])} contracts<br>value ${money(R.value[i])}, delta ${money(R.delta[i])}`),
          hovertemplate: '%{text}<extra></extra>' }
      })
      const sp = ii.filter(i => R.m_short[i] != null)
      tr.push({ type: 'scatter', mode: 'lines', x: sp.flatMap(i => [R.m[i], R.m_short[i], null]), y: sp.flatMap(i => [R.dte[i], R.dte[i], null]), showlegend: false, line: { color: T.muted, width: 2 }, hoverinfo: 'skip' })
      tr.push({ type: 'scatter', mode: 'lines', x: [d, d], y: [lo, hi], xaxis: 'x2', yaxis: 'y2', showlegend: false, line: { color: T.muted, width: 1, dash: 'dot' }, hoverinfo: 'skip' })
      tr.push({ type: 'scatter', mode: 'markers', x: [d], y: [F.cum.at[d]], xaxis: 'x2', yaxis: 'y2', showlegend: false, marker: { color: T.F, size: 10 }, hoverinfo: 'skip' })
      const value = ii.reduce((s, i) => s + R.value[i], 0)
      const g = G?.at(d)
      const port = g ? `<br><span style='font-size:12px'>Portfolio since ${monthYear(a)}: hedged ${moneyK(g.hedged)}, unhedged ${moneyK(g.twin)} (hedge adds ${moneyK(g.hedged - g.twin)})</span>` : ''
      const title = `${shortDate(d)}: ${ii.length} open, book ${k$(value)}, hedge P&L since ${monthYear(a)} ${moneyK(F.cum.at[d] ?? 0)}${port}<br><span style='font-size:12px'>${F.notes[d] || 'no trades'}</span>`
      return { tr, title }
    }
    const f0 = frame(F.days[0])
    const data = [...f0.tr.slice(0, LAYERS.length + 1),
      { type: 'scatter', mode: 'lines', x: F.cum.dates, y: F.cum.y, name: 'Hedge P&L since start of period', xaxis: 'x2', yaxis: 'y2', line: { color: T.F, width: 2 } },
      { type: 'scatter', mode: 'lines', x: F.book.dates, y: F.book.y, name: 'Open book value', xaxis: 'x2', yaxis: 'y2', line: { color: T.up, width: 1.4 } },
      ...f0.tr.slice(LAYERS.length + 1),
      // static, after the moving traces so their indices stay put
      ...(G ? [{ type: 'scatter', mode: 'lines', x: G.dates, y: G.hedged, name: `Portfolio, hedged (${name})`, xaxis: 'x2', yaxis: 'y3', line: { color: T.ink, width: 1.6 }, hovertemplate: '%{y:$,.0f}<extra>hedged</extra>' },
        { type: 'scatter', mode: 'lines', x: G.dates, y: G.twin, name: `Portfolio, unhedged (${H.twin})`, xaxis: 'x2', yaxis: 'y3', line: { color: T.muted, width: 1.4, dash: 'dash' }, hovertemplate: '%{y:$,.0f}<extra>unhedged</extra>' }] : [])]
    const moving = [...Array(LAYERS.length + 1).keys(), LAYERS.length + 3, LAYERS.length + 4]
    const frames = F.days.map((d: string) => { const f = frame(d); return { name: d, data: f.tr, traces: moving, layout: { title: { text: f.title } } } })
    const play = { frame: { duration: F.days.length > 120 ? 140 : 260, redraw: true }, transition: { duration: 0 }, fromcurrent: true, mode: 'immediate' }
    const layout = { hovermode: 'closest', title: { text: f0.title, x: 0, font: { size: 14 } }, margin: { t: G ? 100 : 80, b: 130 }, legend: { y: -0.36, x: 0 },
      xaxis: { domain: [0, 0.52], range: [0.7, 1.15], tickformat: '.0%', title: { text: 'Strike ÷ underlying' } }, yaxis: { range: [0, yTop], title: { text: 'Days to expiry' } },
      xaxis2: { domain: [0.6, G ? 0.93 : 1], anchor: 'y2' }, yaxis2: { anchor: 'x2', range: [lo * 1.1 - 1, hi * 1.1 + 1], tickprefix: '$' },
      // the portfolio is millions against the hedge's thousands: its own axis on the right
      yaxis3: { anchor: 'x2', overlaying: 'y2', side: 'right', tickprefix: '$', showgrid: false, title: { text: 'Portfolio gain' } },
      shapes: [{ type: 'line', xref: 'x', x0: 1, x1: 1, yref: 'y', y0: 0, y1: yTop, line: { color: T.muted, width: 1, dash: 'dash' } }],
      updatemenus: [{ type: 'buttons', direction: 'left', x: 0, y: -0.2, xanchor: 'left', showactive: false, bgcolor: T.card, bordercolor: T.rule, font: { color: T.ink },
        buttons: [{ label: '▶ Play', method: 'animate', args: [null, play] }, { label: '❚❚ Pause', method: 'animate', args: [[null], { frame: { duration: 0, redraw: false }, mode: 'immediate' }] }] }],
      sliders: [{ x: 0.16, len: 0.84, y: -0.14, currentvalue: { visible: false }, font: { color: T.muted }, bgcolor: T.card, bordercolor: T.rule, tickcolor: T.rule,
        steps: F.days.map((d: string) => ({ method: 'animate', label: monthYear(d), args: [[d], { mode: 'immediate', frame: { duration: 0, redraw: true }, transition: { duration: 0 } }] })) }] }
    return { data, layout, frames }
  }, [F, T, a, G, name, H.twin])
  return <>
    <div className="tools"><Toggle label={`Play the hedge book (${period.toLowerCase()}, uses the period above)`} on={on} set={setOn} />{on && !F && <span className="count">Loading frames…</span>}</div>
    {on && fig && <><Chart height={600} data={fig.data} layout={fig.layout} frames={fig.frames} playMs={F.days.length > 120 ? 140 : 260} />
      <p className="note">{F.days.length} frames ({F.days.length <= 260 && period !== 'Whole backtest' ? 'one per day' : 'the last trading day of each week'}). Puts more than 10% in the money (110%) are sold and bought again lower, which is why bubbles vanish there. The text under the date lists what traded since the previous frame. The right chart also shows the whole portfolio’s gain since the start of the period, with the hedge and without it ({H.twin}).</p></>}
  </>
}

function DownDays({ H }: { H: any }) {
  const T = useLook().T
  const D = H.down
  return <Chart height={460} data={[
    { type: 'scatter', mode: 'markers', x: D.x, y: D.y, name: 'Days', marker: { color: T.N, size: 6, opacity: 0.7 }, text: D.dates.map(shortDate), hovertemplate: '%{text}<br>stocks %{x:+.2%}, hedge %{y:+.2%}<extra></extra>' },
    { type: 'scatter', mode: 'lines+markers', x: D.avg_x, y: D.avg_y, name: 'Average per band', line: { color: T.F, width: 2.4 }, marker: { size: 8 }, hovertemplate: 'stocks %{x:+.2%} on average: hedge %{y:+.2%}<extra></extra>' }]}
    layout={{ hovermode: 'closest', xaxis: { tickformat: '+.0%', title: { text: 'Stock sleeve, day’s gain or loss' } }, yaxis: { tickformat: '+.1%', title: { text: 'Hedge book, day’s gain or loss' } },
      shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: T.rule, width: 1 } }, { type: 'line', yref: 'paper', y0: 0, y1: 1, xref: 'x', x0: 0, x1: 0, line: { color: T.rule, width: 1 } }] }} />
}

function Exposure({ H }: { H: any }) {
  const T = useLook().T
  const E = H.exposure
  const mean = (a: number[]) => a.reduce((s, v) => s + (v || 0), 0) / a.length
  const data: any[] = [
    { type: 'scatter', x: E.dates, y: E['Stocks (beta-adjusted)'], name: 'Stocks (beta-adjusted)', fill: 'tozeroy', line: { color: T.N, width: 1 }, hovertemplate: '%{y:.0%}<extra>stocks</extra>' },
    { type: 'scatter', x: E.dates, y: E['Options delta'], name: 'Options delta', fill: 'tozeroy', line: { color: T.down, width: 1 }, hovertemplate: '%{y:.0%}<extra>options</extra>' }]
  if (E['SPY overlay'].some((v: number) => v)) data.push({ type: 'scatter', x: E.dates, y: E['SPY overlay'], name: 'SPY overlay', line: { color: T.ink, width: 1.4, dash: 'dash' }, hovertemplate: '%{y:.0%}<extra>overlay</extra>' })
  data.push({ type: 'scatter', x: E.dates, y: E.Net, name: 'Net', line: { color: T.F, width: 2.2 }, hovertemplate: '%{y:.0%}<extra>net</extra>' })
  return <>
    <Chart height={420} time data={data} layout={{ yaxis: { tickformat: '.0%' }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: T.rule, width: 1 } }] }} />
    <p className="note">On average: stocks {pct(mean(E['Stocks (beta-adjusted)']), false)}, options {pct(mean(E['Options delta']))}, net {pct(mean(E.Net), false)}. Betas are 252-day betas known the day before; a stock put’s delta counts at its stock’s beta, SPY and sector ETF options at 1.</p>
  </>
}

function Greeks({ H }: { H: any }) {
  const L = useLook(), T = L.T
  const G = H.greeks
  const rows: [string, string, string][] = [['delta', T.down, 'Delta, dollar exposure (negative: gains when markets fall)'], ['vega', T.F, 'Vega, $ per vol point'], ['theta', T.N, 'Theta, $ per day']]
  const dom = [[0.7, 1], [0.35, 0.65], [0, 0.3]]
  const data = rows.map(([k, c], i) => ({ type: 'scatter', mode: 'lines', x: G.dates, y: G[k], showlegend: false, xaxis: i ? `x${i + 1}` : 'x', yaxis: i ? `y${i + 1}` : 'y', line: { color: c, width: 1.4 }, hovertemplate: `%{y:$,.0f}<extra>${k}</extra>` }))
  const lay: any = { margin: { t: 40 }, annotations: rows.map(([, , t], i) => ({ text: t, x: 0, xref: 'paper', y: dom[i][1], yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, font: { color: T.muted, size: 13 } })) }
  rows.forEach((_, i) => { const s = i ? String(i + 1) : ''; lay[`yaxis${s}`] = { domain: dom[i], tickprefix: '$', anchor: `x${s}` }; lay[`xaxis${s}`] = { anchor: `y${s}`, ...(i ? { matches: 'x' } : {}), showticklabels: i === 2 } })
  return <Chart height={620} time data={data} layout={merge(baseLayout(L, 620), lay)} />
}

const posKey = (r: any) => `${r.layer}|${r.ticker}|${r.strike}|${r.short}|${r.expiry}`
const STEPS: Record<string, number> = { 'Every day': 1, 'Every week': 5, 'Every month': 21 }

function OpenDay({ run, name, H, d, setDay }: { run: string; name: string; H: any; d: string; setDay: (d: string) => void }) {
  const L = useLook(), T = L.T, LC = layerColor(T)
  const { data: got } = useData(`/api/runs/${run}/hedging/${encodeURIComponent(name)}/book?d=${d}`)
  const opts = [...H.book_days].reverse()
  // keep the last book on screen while the next loads, and the one before it for what changed
  const [view, setView] = useState<{ d: string; B: any; prev?: { d: string; B: any } } | null>(null)
  useEffect(() => { if (got) setView(v => (v?.d === d ? v : { d, B: got, prev: v ? { d: v.d, B: v.B } : undefined })) }, [got, d])
  const B = view?.B
  const [playing, setPlaying] = useState(false), [step, setStep] = useState('Every week')
  const i = H.book_days.indexOf(d), last = H.book_days.length - 1
  useEffect(() => { // next frame once this day's book is on screen
    if (!playing || view?.d !== d) return
    if (i >= last) { setPlaying(false); return }
    const t = setTimeout(() => setDay(H.book_days[Math.min(i + STEPS[step], last)]), 900)
    return () => clearTimeout(t)
  }, [playing, view, d, i, last, step, H.book_days, setDay])
  const play = () => { if (!playing && i >= last) setDay(H.book_days[Math.max(0, last - 252)]); setPlaying(!playing) } // at the end: replay the last year
  const before = new Map<string, any>((view?.prev?.B.open || []).map((r: any) => [posKey(r), r]))
  const now = new Set((B?.open || []).map(posKey))
  const closed = view?.prev ? view.prev.B.open.filter((r: any) => !now.has(posKey(r))) : []
  const change = (r: any) => {
    if (!view?.prev) return ''
    const o = before.get(posKey(r))
    if (!o) return <b className="up">Bought</b>
    const dc = Math.round(r.contracts - o.contracts)
    return dc ? <b className={dc > 0 ? 'up' : 'down'}>{dc > 0 ? `+${dc}` : `−${-dc}`} contracts</b> : ''
  }
  const G = useGains(run, name, H.twin, H.book_days[0], H.book_days[last])
  const g = G?.at(d)
  return <>
    <div className="tools">
      <Pick label="Date" value={d} options={opts} onChange={v => { setPlaying(false); setDay(v) }} fmt={shortDate} />
      <Pick label="Step" value={step} options={Object.keys(STEPS)} onChange={setStep} />
      <button type="button" className="d-btn" onClick={play} aria-pressed={playing}>{playing ? '❚❚ Pause' : '▶ Play'}</button>
      {view && view.d !== d && <span className="count">Loading {shortDate(d)}…</span>}
    </div>
    {g && <div className="stats">
      <div>Portfolio gain to {shortDate(d)}, hedged<b>{k$(g.hedged)}</b></div>
      <div>Without the hedge ({H.twin})<b>{k$(g.twin)}</b></div>
      <div>What the hedge adds<b className={g.hedged - g.twin >= 0 ? 'up' : 'down'}>{moneyK(g.hedged - g.twin)}</b></div>
    </div>}
    {G && <Chart height={200} data={[
      { type: 'scatter', mode: 'lines', x: G.dates, y: G.hedged, name: 'Hedged', line: { color: T.F, width: 2 }, hovertemplate: '%{y:$,.0f}<extra>hedged</extra>' },
      { type: 'scatter', mode: 'lines', x: G.dates, y: G.twin, name: 'Unhedged', line: { color: T.muted, width: 1.4, dash: 'dash' }, hovertemplate: '%{y:$,.0f}<extra>unhedged</extra>' }]}
      layout={{ margin: { t: 10 }, yaxis: { tickprefix: '$', title: { text: 'Gain since start' } }, shapes: [{ type: 'line', xref: 'x', x0: d, x1: d, yref: 'paper', y0: 0, y1: 1, line: { color: T.ink, width: 1, dash: 'dot' } }] }} />}
    {B && <>
      {view?.prev && <p className="note">Since {shortDate(view.prev.d)}: {B.open.filter((r: any) => !before.has(posKey(r))).length} bought, {closed.length} sold or expired.</p>}
      <Table head={['Change', 'Layer', 'Ticker', 'Contracts', 'Strike', 'Short strike', 'Expiry', 'Spot', 'Vol', 'Value', 'Delta $', 'Vega / pt', 'Theta / day']} num={[3, 4, 5, 7, 8, 9, 10, 11, 12]}
        rows={B.open.map((r: any) => [change(r), r.layer, r.ticker, Math.round(r.contracts), fixed(r.strike), r.short == null ? '' : fixed(r.short), r.expiry, fixed(r.spot), pct(r.vol, false), money(r.value), money(r.delta), money(r.vega), money(r.theta)])} />
      {closed.length > 0 && <Table head={[]} num={[3, 4]} rows={closed.map((r: any) => [<b className="down">Sold or expired</b>, r.layer, r.ticker, Math.round(r.contracts), fixed(r.strike), r.expiry])} />}
      <div className="split">
        <div>
          <h3 className="sub">If every underlying moved at once</h3>
          <Chart height={380} data={[{ type: 'heatmap', z: B.grid.z, x: B.grid.moves, y: B.grid.shifts, colorscale: [[0, T.down], [0.5, T.card], [1, T.up]], zmid: 0, showscale: false,
            text: B.grid.z.map((r: number[]) => r.map(v => k$(v))), texttemplate: '%{text}', textfont: { family: L.mono, size: 11, color: T.ink }, xgap: 2, ygap: 2,
            hovertemplate: 'spot %{x}, vol %{y}: %{text}<extra></extra>' }]}
            layout={{ hovermode: 'closest', xaxis: { title: { text: 'Move in every underlying' }, showgrid: false, type: 'category' }, yaxis: { title: { text: 'Vol shift' }, showgrid: false, type: 'category' } }} />
          <p className="note">Change in the hedge book’s value on {shortDate(view?.d || d)} if every underlying moved at once, with the same days to expiry. Shocks are instant: no time decay.</p>
        </div>
        <div>
          <h3 className="sub">Payoff at expiry</h3>
          <Chart height={360} data={[...Object.entries(B.payoff.layers).map(([k, y]: any) => ({ type: 'scatter', mode: 'lines', x: B.payoff.x, y, name: k, line: { width: 1.4, dash: 'dot', color: LC[k] || T.N }, hovertemplate: `%{x:+.0%}  $%{y:,.0f}<extra>${k}</extra>` })),
            { type: 'scatter', mode: 'lines', x: B.payoff.x, y: B.payoff.x.map((_: number, i: number) => Object.values(B.payoff.layers).reduce((s: number, a: any) => s + a[i], 0)), name: 'All open positions', line: { color: T.F, width: 2.6 }, hovertemplate: '%{x:+.0%}  $%{y:,.0f}<extra>all</extra>' }]}
            layout={{ hovermode: 'closest', xaxis: { tickformat: '+.0%', title: { text: 'Move in every underlying by expiry' } }, yaxis: { tickprefix: '$', title: { text: 'Payoff − value today' } },
              shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: T.muted, dash: 'dot', width: 1 } }] }} />
          <p className="note">What the positions open on {shortDate(view?.d || d)} pay at their own expiry, minus their model value that day. Spreads stop paying below their short strike.</p>
        </div>
      </div>
    </>}
  </>
}

function Designs({ run }: { run: string }) {
  const T = useLook().T
  const [on, setOn] = useState(false)
  const { data: C, error } = useData(on ? `/api/runs/${run}/hedge-compare` : null)
  const keys = C ? Object.keys(C.rows) : []
  return <>
    <div className="tools"><Toggle label="Run the comparison (about 3 minutes the first time, then cached)" on={on} set={setOn} />{on && !C && !error && <span className="count">Running five more backtests…</span>}</div>
    {error && <p className="note down">{error}</p>}
    {C && <>
      <Table head={['Variant', ...C.cols, 'Max budget used']} num={[...C.cols.map((_: string, i: number) => i + 1), C.cols.length + 1]}
        rows={keys.map(k => [k, ...C.cols.map((c: string, i: number) => FMT[c](C.rows[k][i])), k in C.budget ? pct(C.budget[k], false) : '–'])} />
      <Chart height={420} time layout={{ yaxis: { tickprefix: '$' } }} data={[
        ...[[keys[0], T.U, 1.6], [keys[1], T.F, 2.4]].map(([k, c, w]: any) => ({ type: 'scatter', mode: 'lines', x: C.navs.dates, y: C.navs[k], name: k, line: { color: c, width: w }, hovertemplate: `%{y:$,.0f}<extra>${k}</extra>` })),
        ...Object.keys(C.comp).filter(k => k !== 'dates').map((k, i) => ({ type: 'scatter', mode: 'lines', x: C.comp.dates, y: C.comp[k], name: k, visible: 'legendonly',
          line: { width: 1.2, dash: 'dash', color: [T.N, T.warn, T.B, T.up, T.down, T.muted][i % 6] }, hovertemplate: `%{y:$,.0f}<extra>${k}</extra>` }))]} />
      <p className="note">Hedge cost is every option payment (with costs) per year of average value; hedge P&amp;L adds back everything received, including the collar’s call premium (the budget counts that premium as funding for the puts).</p>
    </>}
  </>
}

function HedgeLog({ run, name }: { run: string; name: string }) {
  const { data: R } = useData<any[]>(`/api/runs/${run}/hedge-log/${encodeURIComponent(name)}`)
  if (!R) return <p className="note">Loading…</p>
  return <Table max={420} num={[4, 5, 6, 8, 9, 10, 11]} head={['Date', 'Layer', 'Ticker', 'Action', 'Contracts', 'Strike', 'Short strike', 'Expiry', 'Price / share', 'Cash', 'Bid-ask + commission', '12m budget used']}
    rows={R.map(r => [r.date, r.layer, r.ticker, r.action, Math.round(r.contracts), fixed(r.strike), r.short == null ? '' : fixed(r.short), r.expiry, money(r.price, 2), money(r.cash, 2), money(r.cost, 2), r.budget_used == null ? '' : pct(r.budget_used, false)])} />
}

function pricer(OM: any): Panel[] {
  if (!OM) return []
  if (!OM.saved) return [{ id: 'pricer', title: 'Option pricer', span: 12, body: <p className="note">No option chains cached yet. Run <code>uv run options.py</code>, then reload.</p> }]
  return [
    { id: 'pricer', title: 'Option pricer: model vs real put prices', span: 12,
      lede: <>Puts are priced with Black-Scholes. Base vol = GARCH vol × clip(VIX ÷ SPY GARCH vol, 0.8, 2.0); at-the-money vol = premium × base<sup>power</sup>; then a skew with curvature,
        flatter for longer expiries. All four are fitted per bucket on real DoltHub puts from 2020 on.</>,
      body: <Table head={['Bucket', 'Premium', 'Power', 'VIX power', 'Skew', 'Curvature', 'Smiles', 'Median |vol error|', 'Median |price error|', 'Inside bid-ask']} num={[1, 2, 3, 4, 5, 6, 7, 8, 9]}
        rows={OM.buckets.map((b: any) => [b.bucket, <>{fixed(b.premium)} <span className="muted">({b.start.premium})</span></>, <>{fixed(b.power)} <span className="muted">({b.start.power})</span></>,
          <>{fixed(b.vix_power)} <span className="muted">({b.start.vix_power})</span></>, <>{fixed(b.skew)} <span className="muted">({b.start.skew})</span></>,
          <>{fixed(b.curv, 1)} <span className="muted">({b.start.curv})</span></>, b.smiles, `${pct(b.vol_err, false)} pts`, pct(b.price_err, false, 0), pct(b.inside, false, 0)])} />,
      note: 'Config starting values in brackets. Errors compare each put on the expiry nearest 35 days with its DoltHub mid price. Each date is priced with the fit the backtest had on that date (only earlier smiles), so this is an out-of-sample check.' },
    { id: 'smile', title: 'Volatility smile on one day', span: 6, body: <Smile OM={OM} /> },
    { id: 'model-err', title: 'Model error over time', span: 6, time: true, body: <ModelErr OM={OM} /> },
    { id: 'vix-cap', title: 'Does the VIX cap bind?', span: 12, time: true, body: <VixCap OM={OM} /> },
  ]
}

function Smile({ OM }: { OM: any }) {
  const T = useLook().T
  const [t, setT] = useState(OM.names[0])
  const days: string[] = OM.days[t]
  const [d, setD] = useState<string | null>(null)
  const day = d && days.includes(d) ? d : days[days.length - 1]
  const { data: S } = useData(`/api/option-model/smile?t=${encodeURIComponent(t)}&d=${day}`)
  return <>
    <div className="tools"><Pick label="Name" value={t} options={OM.names} onChange={setT} /><Pick label="Date" value={day} options={[...days].reverse()} onChange={setD} fmt={shortDate} /></div>
    {S && <>
      <Chart height={380} data={[
        { type: 'scatter', mode: 'markers', x: S.real.m, y: S.real.vol, name: 'Real (DoltHub)', marker: { color: T.ink, size: 7 }, hovertemplate: '%{x:.0%}  %{y:.1%}<extra>real</extra>' },
        { type: 'scatter', mode: 'lines', x: S.grid, y: S.model, name: 'Model', line: { color: T.F, width: 2 }, hovertemplate: '%{x:.0%}  %{y:.1%}<extra>model</extra>' }]}
        layout={{ hovermode: 'closest', xaxis: { tickformat: '.0%', title: { text: 'Strike ÷ spot' } }, yaxis: { tickformat: '.0%', title: { text: 'Implied vol' } } }} />
      <p className="note">Expiry {shortDate(S.expiry)} ({S.dte} days), spot {S.spot.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}. Puts with a mid price under $0.05 are left out.</p>
    </>}
  </>
}

function ModelErr({ OM }: { OM: any }) {
  const L = useLook(), T = L.T
  const data: any[] = []
  for (const [bk, c] of [['index', T.F], ['stock', T.N]] as const) {
    const s = OM.over_time[bk]
    if (!s) continue
    data.push({ type: 'scatter', mode: 'lines', x: s.dates, y: s.vol_err, name: bk, line: { color: c, width: 1.6 }, hovertemplate: `%{y:+.1%}<extra>${bk}</extra>` })
    data.push({ type: 'scatter', mode: 'lines', x: s.dates, y: s.price_err, showlegend: false, xaxis: 'x2', yaxis: 'y2', line: { color: c, width: 1.6 }, hovertemplate: `%{y:+.0%}<extra>${bk}</extra>` })
  }
  const title = (text: string, y: number) => ({ text, x: 0, xref: 'paper', y, yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, font: { color: T.muted, size: 13 } })
  const zero = (yref: string) => ({ type: 'line', xref: 'paper', x0: 0, x1: 1, yref, y0: 0, y1: 0, line: { color: T.muted, dash: 'dot', width: 1 } })
  return <Chart height={560} time data={data} layout={merge(baseLayout(L, 560), { margin: { t: 60 }, legend: { y: 1.12 },
    yaxis: { domain: [0.55, 1], tickformat: '.0%' }, yaxis2: { domain: [0, 0.45], tickformat: '.0%', anchor: 'x2' }, xaxis: { anchor: 'y', showticklabels: false }, xaxis2: { anchor: 'y2', matches: 'x' },
    annotations: [title('Vol error, model − real (median per day)', 1.0), title('Price error, model ÷ mid − 1', 0.45)], shapes: [zero('y'), zero('y2')] })} />
}

function VixCap({ OM }: { OM: any }) {
  const T = useLook().T
  const V = OM.vix
  const [lo, hi] = V.clip
  return <>
    <Chart height={320} time data={[{ type: 'scatter', mode: 'lines', x: V.dates, y: V.ratio, name: 'VIX ÷ SPY GARCH vol', line: { color: T.F, width: 1.6 }, hovertemplate: '%{y:.2f}<extra></extra>' }]}
      layout={{ shapes: V.clip.map((y: number) => ({ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: y, y1: y, line: { color: T.down, dash: 'dash', width: 1 } })) }} />
    <p className="note">Outside the {lo}–{hi} band the model ignores part of the VIX. Above the cap (panic) hedges come out too cheap; below the floor (VIX already calm, GARCH still remembering
      the crash) they come out too dear. {V.outside.map((o: any) => `${o.name[0].toUpperCase() + o.name.slice(1)} on ${o.days} of ${V.n} days, median SPY vol error ${pct(o.err)} pts.`).join(' ')} Prices
      are European and model-based: real American puts cost a little more.</p>
  </>
}

