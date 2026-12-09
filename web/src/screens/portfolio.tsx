/* Portfolio: the holdings of the strategy picked at the top, as on the old Portfolio tab. */
import { useMemo, useState } from 'react'
import { Chart, useLook } from '../chart'
import { useData } from '../api'
import { sectors, mix } from '../theme'
import { pct, fixed, money } from '../fmt'
import { Pick, Table, type Panel } from '../parts'
import { Replay } from '../replay'

export function usePortfolio(run: string | undefined, meta: any): { panels?: Panel[]; error?: string } {
  const [v, setV] = useState<string | null>(null)
  const name = v || meta?.full
  const { data: P, error } = useData(run && name ? `/api/runs/${run}/portfolio/${encodeURIComponent(name)}` : null)
  const panels = useMemo(() => {
    if (!P || !meta) return undefined
    const r = P.rules, s = P.stats
    const stats: [string, string | number][] = [['Names held now', `${s.names_now} of ${s.held_last}`], ['Swaps', s.swaps],
      ['Largest stock weight, any day', pct(s.max_stock, false)], ['Largest sector weight, any day', pct(s.max_sector, false)], ['Days over a cap', s.days_over]]
    const out: Panel[] = [
      { id: 'port-head', title: 'How the names are held', span: 12,
        body: <>
          <div className="tools"><Pick label="Strategy" value={name} options={meta.with_weights} onChange={setV} /></div>
          <p className="lede">Every optimiser holds the same names: the core 10 at the start, then each month names that left the index are sold, up to {r.max_swaps} holdings
            are swapped for a standby scoring at least {pct(r.swap_margin, false, 0)} higher (percentile points), and up to {r.adds_per_month} standbys are added until
            there are {r.target_holdings}. Caps are on total value: {pct(r.max_weight, false, 0)} per stock, {pct(r.max_sector, false, 0)} per sector, checked every day;
            one-way turnover is limited to {pct(r.turnover, false, 0)} per rebalance, swaps included (a swap that does not fit is phased in over the next months); index
            exits, adds and cap trims are exempt.</p>
          <div className="stats">{stats.map(([k, x]) => <div key={k}>{k}<b>{x}</b></div>)}</div>
        </> },
      { id: 'weights', title: 'Weights over time', span: 12, time: true, body: <Weights P={P} /> },
      { id: 'replay', title: 'Holdings, rebalance by rebalance', span: 12, body: <Replay R={P.replay} base="start" labelEvery={12} heldOnly />,
        lede: 'Press play to watch the portfolio from the start to today, one frame per monthly rebalance: the value, the sector mix and every holding. Bars outlined green are bought that day, red sold. Cash includes the puts for the hedged strategies.' },
      { id: 'sector-exp', title: 'Sector exposure', span: 12, time: true, body: <Sectors P={P} />,
        note: 'Sectors are point-in-time. The September 2018 GICS change moved Alphabet, Meta, Disney, Netflix and others into Communication Services, and March 2023 moved Visa, Mastercard and others into Financials, so some bands jump on those dates. The dotted line is the sector cap; a single sector stays under it, the stacked total does not.' },
      { id: 'namelog', title: 'Name changes', span: 6, body: <Table max={320} head={['Fill date', 'Ticker', 'Action', 'Why']} rows={P.log.map((e: any) => [e.date, e.ticker, e.action, e.reason])} /> },
      { id: 'port-trades', title: `All trades, ${name}`, span: 6, body: <AllTrades run={run!} name={name} />,
        note: 'Trades between rebalance dates are cap trims: a stock or sector that drifted above its cap is sold back to it and the money waits in cash until the next rebalance.' },
    ]
    return out
  }, [P, meta, name, run])
  return { panels, error }
}

function Weights({ P }: { P: any }) {
  const L = useLook(), T = L.T
  const W = P.weights, pal = sectors(L.mode).slice(0, 7)
  const data = [...W.order.map((t: string, i: number) => ({ type: 'scatter', x: W.dates, y: W.w[t], name: t, stackgroup: 'w', mode: 'none', fillcolor: pal[i % pal.length],
    hovertemplate: `%{y:.1%}<extra>${t}</extra>` })),
    { type: 'scatter', x: W.dates, y: W.cash, name: 'Cash', stackgroup: 'w', mode: 'none', fillcolor: T.rule, hovertemplate: '%{y:.1%}<extra>Cash</extra>' }]
  return <Chart height={480} time data={data} layout={{ showlegend: false, hovermode: 'closest', yaxis: { tickformat: '.0%', range: [0, 1] } }} />
}

function Sectors({ P }: { P: any }) {
  const L = useLook(), T = L.T
  const S = P.sectors, pal = sectors(L.mode).slice(0, 7)
  // seven sector colours; any further sectors are grey with their own hatching, so no colour is reused
  const HATCH = ['/', '\\', 'x', '.', '+', '|', '-']
  const data = S.order.map((k: string, i: number) => ({ type: 'scatter', x: S.dates, y: S.w[k], name: k, stackgroup: 's', mode: 'none',
    fillcolor: i < pal.length ? pal[i] : mix(T.card, T.muted, 0.45),
    ...(i < pal.length ? {} : { fillpattern: { shape: HATCH[(i - pal.length) % HATCH.length], fgcolor: T.ink, fgopacity: 0.55, size: 7, solidity: 0.25 } }),
    hovertemplate: `%{y:.1%}<extra>${k}</extra>` }))
  return <Chart height={420} time data={data} layout={{ yaxis: { tickformat: '.0%', range: [0, 1] },
    shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: P.rules.max_sector, y1: P.rules.max_sector, line: { color: T.muted, dash: 'dot', width: 1 } }] }} />
}

function AllTrades({ run, name }: { run: string; name: string }) {
  const { data: rows } = useData<any[]>(`/api/runs/${run}/trades/${encodeURIComponent(name)}`)
  if (!rows) return <p className="note">Loading…</p>
  return <>
    <p className="count">{rows.length} trades</p>
    <Table max={320} num={[3, 4, 5, 6, 7, 8, 9]} head={['Date', 'Ticker', 'Side', 'Shares', 'Price', 'Value traded', 'Cost', 'Cost / share', 'Avg buy price', 'Return since bought']}
      rows={rows.map(t => [t.date, t.ticker, t.side, fixed(t.shares), money(t.price, 2), money(t.notional, 2), money(t.cost, 2), money(t.cost_per_share, 4),
        t.avg_cost == null ? '' : money(t.avg_cost, 2), t.return == null ? '' : pct(t.return)])} />
  </>
}
