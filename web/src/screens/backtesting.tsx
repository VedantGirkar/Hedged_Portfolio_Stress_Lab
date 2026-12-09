/* Backtesting: the backtest method in plain words, for investors; every number comes from the same run as Performance. */
import { useMemo } from 'react'
import { Chart, useLook } from '../chart'
import { useData } from '../api'
import { pct, fixed, longDate, shortDate } from '../fmt'
import { Table, type Panel } from '../parts'

const k$ = (v: number) => `$${Math.round(v / 1e3).toLocaleString('en-US')}k`

export function useBacktesting(run: string | undefined, start?: string): { panels?: Panel[]; error?: string } {
  const { data: B, error } = useData(run ? `/api/runs/${run}/backtesting` : null)
  const { data: W } = useData(run && start ? `/api/walkforward?start=${start}` : null)
  const panels = useMemo(() => (B ? build(B, W) : undefined), [B, W])
  return { panels, error }
}

function build(B: any, W: any): Panel[] {
  const C = B.costs, hs = B.hs
  const row = (k: string) => B.ladder.find((r: any) => r.name === k)
  const lift = (a: string, b: string) => row(a).CAGR - row(b).CAGR
  const why: Record<string, any> = {
    'SPY buy & hold': 'The market: 100% SPY, bought once', 'Core 10 buy & hold': 'The 10 starting stocks, equal weight, never traded',
    [B.main]: `Up to ${B.target_holdings} stocks, chosen monthly, weighted by ${B.main.toLowerCase()}`,
    [B.twin]: '+ emergency rules: rebalance on sharp falls, cash on a drawdown, tighter caps when VIX spikes',
    [B.full]: <>+ insurance: SPY puts always on, more bought when a warning fires.<br /><span className="muted">Premium paid {k$(hs['premium paid'])}, got back {k$(hs.received)}, still held {k$(B.held_end)}: net cost {k$(-hs['hedge P&L'])} ({pct(-hs['P&L / yr of avg value'], false)} a year)</span></>,
  }
  const ck = B.checks
  const checks: [string, string, boolean | null][] = [
    ['Prices are right', `SPY rebuilt independently from closes and dividends matches the engine within ${pct(Math.abs(ck.spy_gap), false, 3)} a year`, Math.abs(ck.spy_gap) < 0.001],
    ['Caps hold every day', `Largest stock ${pct(ck.max_stock, false)}, largest sector ${pct(ck.max_sector, false)}, against caps of ${pct(ck.max_weight, false, 0)} / ${pct(ck.max_sector_cap, false, 0)}`, ck.days_over === 0],
    ['No peeking ahead', 'A run stopped at the end of a year gives exactly the values of the full run up to that point (uv run validate.py --check)', null]]
  const out: Panel[] = [
    { id: 'bt-head', title: 'How the backtest works', span: 12, body: <>
      <p className="story big">We replayed <b>${(B.cap / 1e6).toFixed(0)}M</b> through every trading day from <b>{longDate(B.d0)}</b> to <b>{longDate(B.d1)}</b>, as if the strategy had been run live: rules fixed in advance, <b className="c-F">only what was known on each day</b>, and every cost paid.</p>
      <p className="lede">A backtest is a simulation, not a track record. This page shows how the simulation works, what stops it from cheating with hindsight, the checks it passes, and what it cannot tell you. The results themselves are on Performance.</p>
      {B.custom && <p className="note">Custom settings are on, so the numbers on this page use them, not the config defaults.</p>}
    </> },
    { id: 'bt-day', title: 'One day in the simulation', span: 12, body: <ol className="steps">
      <li><b>Cash earns interest</b> at the 3-month T-bill rate published the day before. {pct(B.reserve, false, 0)} of the portfolio is always kept in cash to pay for insurance.</li>
      <li><b>The insurance (SPY put options) is valued</b> at the day’s close; anything expiring pays out what it is worth.</li>
      <li><b>The rules are checked on yesterday’s close</b>: is it a monthly rebalance day (after the 2nd Friday)? Did a warning signal fire (a sharp fall, a 10% drawdown, VIX above 30)? Has a stock or sector grown past its cap?</li>
      <li><b>Trades fill at today’s close</b>, never at the price that triggered them, and pay {C.slippage_bps} bps slippage ({C.slippage_bps_stress} bps when VIX is above {C.stress_vix}). Changes under {pct(C.min_trade, false)} of the portfolio are skipped, as a real manager would.</li>
      <li><b>The insurance is rolled or topped up</b> after the stock trades, within a premium budget of {pct(B.budget, false, 0)} of value per year, at a bid-ask spread plus ${B.commission.toFixed(2)} per contract.</li>
      <li><b>The day’s value is recorded</b>: cash + stocks + options. Repeat for the next day.</li></ol> },
    { id: 'bt-covid', title: 'The rules in action: the COVID crash', span: 12, time: true, body: <Covid B={B} />,
      note: `$1M in each on ${longDate(B.covid.dates[0])}. Each diamond is a day the “${B.full}” strategy acted on a warning signal; hover for the signal (seen at the previous close) and the trade (made the next close). The puts paid out as the market fell, which is why the hedged line falls less.` },
    { id: 'bt-known', title: 'No hindsight: what was known, when', span: 12, body: <Table head={['What', 'How the simulation sees it']} rows={[
      ['Which stocks could be bought', 'Each year’s candidate list is built from data before its selection date and frozen to file; companies that later collapsed or left the index stay in it'],
      ['Index membership', 'The S&P 500 member list as it was on each decision day'], ['Sectors', 'The classification as of the 1st of each month (the 2018 and 2023 reshuffles included)'],
      ['Weights', 'Risk estimated only from prices up to the decision day'], ['Timing', 'Decide at the close, trade at the next day’s close'],
      ['Option prices', 'The pricing model is refitted each month on option data from before that month'], ['Delisted stocks', 'Held at their last price and sold at the next rebalance, losses included'],
    ].map(([a, b]) => [a, <span style={{ whiteSpace: 'normal' }}>{b}</span>])} /> },
    { id: 'bt-ladder', title: 'Building the strategy one layer at a time', span: 12,
      lede: 'Every row is the same engine on the same days. Each layer adds one idea, so you can see what it adds and what it costs.',
      body: <><Table head={['Strategy', 'What it adds', 'CAGR', 'Max drawdown', 'Sharpe', 'Final value']} num={[2, 3, 4, 5]}
        rows={B.ladder.map((r: any) => [<b className={r.name === B.full ? 'c-F' : ''}>{r.name}</b>, <span style={{ whiteSpace: 'normal' }}>{why[r.name]}</span>, pct(r.CAGR), pct(r['Max drawdown']), fixed(r.Sharpe), `$${(r['Final value'] / 1e6).toFixed(2)}M`])} />
        <p className="note">{longDate(B.d0)} to {longDate(B.d1)}. Costs already taken out: ${Math.round(B.costs_paid).toLocaleString('en-US')} of trading and option costs for “{B.full}”, and the premium above.</p>
        <LadderChart B={B} /><p className="note">Up is more return, right is a smaller worst fall. Picking and weighting the stocks moves up and right; the rules and the insurance then give back some return to move further right.</p></> },
    { id: 'bt-why', title: 'Why the protected versions earn less', span: 12, body: <>
      <p className="lede">Protection is paid for every year but only pays out in a fall. The <b>emergency rules</b> gave up {(lift(B.main, B.twin) * 100).toFixed(1)} points a year of return (selling into falls, cash
        waiting to buy back) to cut the worst fall from {pct(-row(B.main)['Max drawdown'], false)} to {pct(-row(B.twin)['Max drawdown'], false)}. The <b>puts</b> gave up another {(lift(B.twin, B.full) * 100).toFixed(1)} points a
        year, close to their net cost of {pct(-hs['P&L / yr of avg value'], false)} a year, to cut it further to {pct(-row(B.full)['Max drawdown'], false)}. Like home insurance, most years the premium is simply spent; the chart shows the year it paid back.</p>
      <Years B={B} />
      <p className="note">Option cash flows of “{B.full}” each calendar year, after bid-ask spreads and commissions{+B.d1.slice(5, 7) < 12 ? `, to ${longDate(B.d1)}` : ''}. Puts still open at the end are worth ${Math.round(B.held_end).toLocaleString('en-US')}.</p>
    </> },
    { id: 'bt-checks', title: 'Checks the engine passes', span: 6, body: <ul className="checks">{checks.map(([n, w, ok]) => <li key={n} className={ok === true ? 'ok' : ok === false ? 'bad' : 'info'}>
      <span aria-hidden="true">{ok === true ? '✓' : ok === false ? '✕' : '◇'}</span><span><b>{n}</b>: {w}</span></li>)}</ul> },
    { id: 'bt-limits', title: 'What this backtest cannot tell you', span: 6, body: <ul className="limits">
      <li><b>It is not a live record.</b> No money has been traded on it yet.</li>
      <li><b>Option prices are modelled</b>, calibrated on real quotes from 2020–26; before 2020 the same model is used without real prices to check it.</li>
      <li><b>No taxes, fees beyond slippage and option commissions, or market impact</b>; fractional shares are assumed.</li>
      <li><b>Free data sources</b>, with some gaps in older price histories.</li>
      <li><b>Eight-odd years hold only a few crises</b> (Q4 2018, COVID, 2022, April 2025). Stress replays older ones on today’s portfolio.</li>
      <li>Hypothetical results; past simulated performance does not predict future returns.</li></ul> },
  ]
  if (W) out.splice(out.length - 2, 0, { id: 'bt-oos', title: 'The honest test: out of sample', span: 12, time: W.saved, body: W.saved ? <Oos W={W} cap={B.cap} /> : <p className="note">No walk-forward runs saved for this start date yet (uv run validate.py).</p> })
  return out
}

function Covid({ B }: { B: any }) {
  const T = useLook().T
  const V = B.covid
  const lines: [string, string, number, string][] = [['SPY buy & hold', T.B, 1.6, 'dot'], [B.main, T.N, 1.6, 'solid'], [B.full, T.F, 2.8, 'solid']]
  const data: any[] = lines.filter(([k]) => V[k]).map(([k, c, w, dash]) => ({ type: 'scatter', mode: 'lines', x: V.dates, y: V[k], name: k, line: { color: c, width: w, dash }, hovertemplate: `%{y:$,.0f}<extra>${k}</extra>` }))
  if (V.events.length) data.push({ type: 'scatter', mode: 'markers', x: V.events.map((e: any) => e.fill), y: V.events.map((e: any) => e.y), name: 'Rule fired (trade day)',
    marker: { color: T.down, size: 10, symbol: 'diamond', line: { width: 1, color: T.ink } }, customdata: V.events.map((e: any) => [shortDate(e.decision).slice(0, 6), e.trigger, e.action]),
    hovertemplate: 'Signal on %{customdata[0]} close: %{customdata[1]}<br>Traded %{x|%d %b}: %{customdata[2]}<extra></extra>' })
  return <Chart height={400} time data={data} layout={{ yaxis: { tickprefix: '$' } }} />
}

function LadderChart({ B }: { B: any }) {
  const L = useLook(), T = L.T
  const lad = B.ladder.filter((r: any) => r.name !== 'SPY buy & hold'), spy = B.ladder.find((r: any) => r.name === 'SPY buy & hold')
  const dots = (rs: any[], mode: string, colours: string[], pos: string[] | string, line?: any) => ({ type: 'scatter', x: rs.map(r => -r['Max drawdown']), y: rs.map(r => r.CAGR), mode, text: rs.map(r => r.name),
    textposition: pos, line, showlegend: false, textfont: { color: T.ink, size: 12 }, marker: { size: 14, color: colours, line: { width: 1, color: T.ink } },
    hovertemplate: '%{text}<br>%{y:.1%} a year, worst fall -%{x:.1%}<extra></extra>' })
  const dd = [...lad, spy].map((r: any) => -r['Max drawdown'])
  return <Chart height={420} data={[dots(lad, 'lines+markers+text', lad.map((r: any) => (r.name === B.full ? T.F : T.N)), ['bottom center', 'top center', 'top center', 'bottom center'].slice(0, lad.length), { color: T.rule, width: 1.5, dash: 'dot' }),
    dots([spy], 'markers+text', [T.B], 'top center')]}
    layout={{ hovermode: 'closest', xaxis: { title: { text: 'Worst fall from a peak (smaller is better →)' }, tickformat: '.0%', range: [Math.max(...dd) + 0.025, Math.min(...dd) - 0.025] }, yaxis: { title: { text: 'Return a year' }, tickformat: '.0%' } }} />
}

function Years({ B }: { B: any }) {
  const T = useLook().T
  const Y = B.years
  return <Chart height={340} data={[
    { type: 'bar', x: Y.year.map(String), y: Y.paid, name: 'Premium paid', marker: { color: T.down }, hovertemplate: '%{x}: paid $%{y:,.0f}<extra></extra>' },
    { type: 'bar', x: Y.year.map(String), y: Y.got, name: 'Got back (puts sold or paid out)', marker: { color: T.up }, hovertemplate: '%{x}: got back $%{y:,.0f}<extra></extra>' }]}
    layout={{ barmode: 'group', hovermode: 'closest', xaxis: { type: 'category' }, yaxis: { tickprefix: '$' } }} />
}

function Oos({ W, cap }: { W: any; cap: number }) {
  const T = useLook().T
  const wfk = 'Walk-forward (out of sample)', spy = 'SPY buy & hold'
  const at = (k: string, c: string) => W.oos.rows[k][W.oos.cols.indexOf(c)]
  return <>
    <p className="lede">Settings that look good on 2018–2026 were chosen knowing 2018–2026. So each year from {W.first_test}, the settings were re-picked from {W.n_settings} candidates using only the
      years before, then run on the next year they had never seen. Chained together: <b>{pct(at(wfk, 'CAGR'), false)}</b> a year with a worst fall of <b>{pct(at(wfk, 'Max drawdown'))}</b>, against{' '}
      {pct(at(spy, 'CAGR'), false)} and {pct(at(spy, 'Max drawdown'))} for SPY over the same years. Details are on Performance.</p>
    <Chart height={380} time layout={{ yaxis: { tickprefix: '$' } }} data={[[spy, T.B, 1.6, 'dot'], [wfk, T.F, 2.6, 'solid']].map(([k, c, w, dash]: any) => ({
      type: 'scatter', mode: 'lines', x: W.curves.dates, y: W.curves[k].map((v: number) => v * cap), name: k, line: { color: c, width: w, dash }, hovertemplate: `%{y:$,.0f}<extra>${k}</extra>` }))} />
  </>
}
