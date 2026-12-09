/* Options Sandbox: build an option position from a template, see what it pays, and run it as "Hedged: sandbox". */
import { useEffect, useMemo, useState } from 'react'
import { Chart, useLook } from '../chart'
import { useData } from '../api'
import { pct, money, fixed, longDate } from '../fmt'
import { Pick, Table, Toggle, type Panel } from '../parts'

interface Leg { side: number; kind: string; strike: number; months: number; size: number; id: number }
let nextId = 0
const withIds = (legs: any[]) => legs.map(l => ({ ...l, id: nextId++ }))
const signedMoney = (v: number) => `${v >= 0 ? '+' : '−'}$${Math.round(Math.abs(v)).toLocaleString('en-US')}`

export function useSandbox(run: string | undefined, sandboxLegs: any[] | undefined, setSandboxLegs: (l: any[] | null) => void): { panels?: Panel[]; error?: string } {
  const { data: M, error } = useData(run ? `/api/runs/${run}/sandbox` : null)
  const panels = useMemo(() => (M && run ? [{ id: 'sandbox', title: 'Options Sandbox', span: 12 as const,
    lede: 'Pick what you want to do, start from a ready-made strategy, then change any leg. Everything is priced with the same model the backtest uses. When you like it, run it as a strategy and compare it with the others on every section.',
    body: <Sandbox M={M} saved={sandboxLegs} setSaved={setSandboxLegs} /> }] : undefined), [M, run, sandboxLegs, setSandboxLegs])
  return { panels, error }
}

// what the sandbox was last set to, kept in this browser until Reset
interface Kept { goal: string; tpl: string; legs: Omit<Leg, 'id'>[]; und: string; day: string; withPort: boolean; used?: string }
function kept(M: any): Kept {
  const goal = Object.keys(M.goals)[0], tpl = M.goals[goal][0]
  const fresh = { goal, tpl, legs: M.templates[tpl].legs, und: 'SPY', day: M.last, withPort: M.templates[tpl].with_port }
  try {
    const k = JSON.parse(localStorage.getItem('sandbox') || 'null')
    // a stored state from other data (a template or underlying gone, a day out of range) starts fresh
    if (k && M.goals[k.goal]?.includes(k.tpl) && M.underlyings.includes(k.und) && k.day >= M.first && k.day <= M.last && Array.isArray(k.legs)) return k
  } catch { /* damaged: start fresh */ }
  return fresh
}

function Sandbox({ M, saved, setSaved }: { M: any; saved?: any[]; setSaved: (l: any[] | null) => void }) {
  const goals = Object.keys(M.goals)
  const [k0] = useState(() => kept(M))
  const [goal, setGoal] = useState(k0.goal)
  const [tpl, setTpl] = useState(k0.tpl)
  const [legs, setLegs] = useState<Leg[]>(() => withIds(k0.legs))
  const [und, setUnd] = useState(k0.und)
  const [day, setDay] = useState(k0.day)
  const [withPort, setWithPort] = useState(k0.withPort)
  const [used, setUsed] = useState(k0.used) // the template the running "Hedged: sandbox" came from
  useEffect(() => localStorage.setItem('sandbox', JSON.stringify({ goal, tpl, legs: legs.map(({ id, ...l }) => l), und, day, withPort, used })),
    [goal, tpl, legs, und, day, withPort, used])
  const reset = () => { localStorage.removeItem('sandbox'); const f = kept(M); setGoal(f.goal); setTpl(f.tpl); setLegs(withIds(f.legs)); setUnd(f.und); setDay(f.day); setWithPort(f.withPort); setUsed(undefined) }
  const [P, setP] = useState<any>(null), [err, setErr] = useState('')
  const pickTpl = (t: string) => { setTpl(t); setLegs(withIds(M.templates[t].legs)); setWithPort(M.templates[t].with_port) }
  const setLeg = (id: number, o: Partial<Leg>) => setLegs(legs.map(l => (l.id === id ? { ...l, ...o } : l)))
  useEffect(() => { // reprice a moment after the last change
    if (!legs.length) { setP(null); return }
    const t = setTimeout(async () => {
      const r = await fetch('/api/sandbox/price', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ und, day, with_port: withPort, legs: legs.map(({ id, ...l }) => l) }) })
      const j = await r.json()
      if (r.ok) { setP(j); setErr('') } else setErr(j.detail || r.statusText)
    }, 250)
    return () => clearTimeout(t)
  }, [legs, und, day, withPort])
  const engine = P?.engine ? JSON.stringify(P.engine) : ''
  const same = saved && JSON.stringify(saved) === engine
  const [more, setMore] = useState(false)
  return <>
    {P && legs.length > 0 && <div className="stats big">
      <div>{P.summary.cost > 0 ? 'You pay today' : 'You receive today'}<b>{money(Math.abs(P.summary.cost))}</b></div>
      <div>Worst case<b>{P.summary.max_loss == null ? 'No cap' : `−${money(-P.summary.max_loss)}`}</b></div>
      <div>Best case<b>{P.summary.max_gain == null ? 'No cap' : `+${money(P.summary.max_gain)}`}</b></div>
      <div>Yearly premium if repeated<b>{pct(P.yearly)}</b></div>
    </div>}
    <div className="chips" role="group" aria-label="What do you want to do?"><span className="muted">What do you want to do?</span>
      {goals.map(g => <button key={g} type="button" className={g === goal ? 'chip on' : 'chip'} aria-pressed={g === goal} onClick={() => { setGoal(g); pickTpl(M.goals[g][0]) }}>{g}</button>)}</div>
    <div className="chips" role="group" aria-label="Start from"><span className="muted">Start from</span>
      {M.goals[goal].map((t: string) => <button key={t} type="button" className={t === tpl ? 'chip on' : 'chip'} aria-pressed={t === tpl} onClick={() => pickTpl(t)}>{t}</button>)}</div>
    <p className="note"><b>{tpl}:</b> {M.templates[tpl].about}</p>
    <div className="tools">
      <Pick label="Underlying" value={und} options={M.underlyings} onChange={setUnd} />
      <label className="pick"><span>Priced on</span><input type="date" value={day} min={M.first} max={M.last} onChange={e => setDay(e.target.value)} /></label>
      <Toggle label="Include the portfolio’s stocks" on={withPort} set={setWithPort} />
      <button type="button" className="d-btn" onClick={reset} title="Back to the first template; a running sandbox strategy keeps running">Reset</button>
    </div>
    <h3 className="sub">Legs</h3>
    <div className="legs">
      {legs.map(l => {
        const off = l.strike - 100
        return <div key={l.id} className="leg">
          <div className="seg" role="group" aria-label="Side">{[1, -1].map(s => <button key={s} type="button" className={l.side === s ? 'on' : ''} aria-pressed={l.side === s} onClick={() => setLeg(l.id, { side: s })}>{s > 0 ? 'Buy' : 'Sell'}</button>)}</div>
          <div className="seg" role="group" aria-label="Type">{['put', 'call'].map(k => <button key={k} type="button" className={l.kind === k ? 'on' : ''} aria-pressed={l.kind === k} onClick={() => setLeg(l.id, { kind: k })}>{k === 'put' ? 'Put' : 'Call'}</button>)}</div>
          <label className="slider"><span>Strike <b>{l.strike}%</b></span><input type="range" min={50} max={150} step={1} value={l.strike} onChange={e => setLeg(l.id, { strike: +e.target.value })} />
            <small className="muted">{P ? `$${(P.S0 * l.strike / 100).toFixed(2)} · ` : ''}{off === 0 ? 'today’s price' : `${Math.abs(off)}% ${off < 0 ? 'below' : 'above'} today`}</small></label>
          <label className="pick"><span>Expiry</span><select value={l.months} onChange={e => setLeg(l.id, { months: +e.target.value })}>{[1, 2, 3, 6, 12].map(m => <option key={m} value={m}>{m} month{m > 1 ? 's' : ''}</option>)}</select></label>
          <label className="slider"><span>Size <b>{l.size}%</b></span><input type="range" min={5} max={200} step={5} value={l.size} onChange={e => setLeg(l.id, { size: +e.target.value })} />
            <small className="muted">{money(l.size / 100 * M.portfolio)} of {und}</small></label>
          <button type="button" className="d-btn" aria-label="Remove this leg" onClick={() => setLegs(legs.filter(x => x.id !== l.id))}>Remove</button>
        </div>
      })}
      <button type="button" className="d-btn" onClick={() => setLegs([...legs, ...withIds([{ side: 1, kind: 'put', strike: 90, months: 1, size: 100 }])])}>+ Add a leg</button>
    </div>
    {!legs.length && <p className="note">Add at least one leg.</p>}
    {err && <p className="note down">{err}</p>}
    {P && legs.length > 0 && <>
      {P.too_small && <p className="note down">A leg is too small for one contract (100 shares) and counts as nothing. Raise its size.</p>}
      <p className="story big">{und} at <b>${P.S0.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</b> on {longDate(P.day)}. {P.describe}</p>
      <div className="sbx-grid">
      <Payoff P={P} und={und} withPort={withPort} />
      <div>
        <div><h3 className="sub">In plain words</h3>
          <Table head={[]} num={[1]} rows={P.plain.map(([k, v]: any) => [k, <b className={v >= 0 ? 'up' : 'down'}>{signedMoney(v)}</b>])} />
          <p className="note">“Each day that passes” is the time decay: negative means the position loses value just by waiting, positive means it earns it.</p></div>
        <div><h3 className="sub">What if, in {P.first_m} month{P.first_m > 1 ? 's' : ''}</h3>
          <Table head={[`${und} moves`, 'You make']} num={[1]} rows={P.what_if.map(([m, v]: any) => [pct(m, true, 0), <b className={v >= 0 ? 'up' : 'down'}>{signedMoney(v)}</b>])} /></div>
      </div>
      </div>
      <div className="tools"><Toggle label="Show each leg’s price and risk numbers, and what the words mean" on={more} set={setMore} /></div>
      {more && <><h3 className="sub">Each leg’s price and risk numbers</h3>
      <Table head={['Side (+1 buy, −1 sell)', 'Type', 'Strike %', 'Months', 'Contracts', 'Strike $', 'Model vol', 'Price / share', 'Cost (− = received)', 'Market exposure $', 'Fear sensitivity $', 'Time decay $ / day']}
        num={[0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]} rows={P.priced.map((r: any) => [r.side, r.kind, `${fixed(r.strike, 0)}%`, r.months, r.contracts, money(r['strike $'], 2), pct(r.vol, false), money(r.price, 2), money(r.cost, 2), money(r['delta $'], 2), money(r.vega, 2), money(r.theta, 2)])} />
      <p className="note">Prices are model mids (Black-Scholes on the backtest’s fitted smile), before the bid-ask spread and commission.{P.has_call && <> <b>Calls are less checked:</b> the smile was fitted on put prices only, so call prices may be off.</>}</p>
      <h3 className="sub">What the words mean</h3>
      <Table head={[]} rows={M.glossary.map(([t, x]: any) => [<b>{t}</b>, <span style={{ whiteSpace: 'normal' }}>{x}</span>])} /></>}
      <h3 className="sub">Run it as a strategy</h3>
      <p className="lede">“Hedged: sandbox” is the fixed-puts strategy with these legs in place of its always-on SPY put. The same stocks, triggers, top-ups and budget. Each month, legs with no open position are bought again at the same % strikes, sized on the portfolio’s market exposure. Longer legs are sold with about 3 months left (or at half their life). It then shows on every section next to the other strategies.</p>
      {und !== 'SPY' && <p className="note">The strategy puts these legs on <b>SPY</b>, not {und}.</p>}
      <div className="tools">
        <button type="button" className="run" disabled={same} onClick={() => { setSaved(P.engine); setUsed(tpl) }}>▶ Use these legs as “Hedged: sandbox”</button>
        {saved && <button type="button" className="d-btn" onClick={() => { setSaved(null); setUsed(undefined) }}>Remove the sandbox strategy</button>}
      </div>
      {saved && <p className="note">Running now{used ? <> (from <b>{used}</b>)</> : ''}: {saved.map(([s, k, m, n, r]: any) => `${s > 0 ? 'buy' : 'sell'} ${pct(m, false, 0)} ${k} ${n} mo on ${pct(r, false, 0)}`).join(', ')}. Every section reruns once with it (about a minute), then loads from the disk cache.{!same && ' The legs above differ: use them to run those instead.'}</p>}
    </>}
  </>
}

function Payoff({ P, und, withPort }: { P: any; und: string; withPort: boolean }) {
  const L = useLook(), T = L.T
  const g = P.grid
  const data: any[] = [
    { type: 'scatter', x: g, y: P.at_exp.map((v: number) => Math.max(v, 0)), fill: 'tozeroy', fillcolor: T.up + '33', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
    { type: 'scatter', x: g, y: P.at_exp.map((v: number) => Math.min(v, 0)), fill: 'tozeroy', fillcolor: T.down + '33', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
    { type: 'scatter', mode: 'lines', x: g, y: P.now, name: 'If the price moved today', line: { color: T.N, width: 1.6, dash: 'dash' }, hovertemplate: '$%{x:,.2f}  $%{y:,.0f}<extra>today</extra>' },
    { type: 'scatter', mode: 'lines', x: g, y: P.at_exp, name: `In ${P.first_m} month${P.first_m > 1 ? 's' : ''} (first expiry)`, line: { color: T.F, width: 2.6 }, hovertemplate: '$%{x:,.2f}  $%{y:,.0f}<extra>first expiry</extra>' }]
  if (P.options_only) data.push({ type: 'scatter', mode: 'lines', x: g, y: P.options_only, name: 'Options only (first expiry)', line: { color: T.muted, width: 1.4, dash: 'dot' }, hovertemplate: '$%{x:,.2f}  $%{y:,.0f}<extra>options only</extra>' })
  for (const [nm, y] of Object.entries(P.legs_alone)) data.push({ type: 'scatter', mode: 'lines', x: g, y, name: nm, line: { width: 1, dash: 'dot' }, opacity: 0.6, hovertemplate: `$%{x:,.2f}  $%{y:,.0f}<extra>${nm}</extra>` })
  const shapes: any[] = [{ type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0, y1: 0, line: { color: T.muted, dash: 'dot', width: 1 } },
    { type: 'line', xref: 'x', x0: P.S0, x1: P.S0, yref: 'paper', y0: 0, y1: 1, line: { color: T.ink, width: 1 } }]
  const ann: any[] = [{ x: P.S0, y: 0, yref: 'paper', text: 'today', showarrow: false, xanchor: 'left', yanchor: 'bottom', font: { color: T.muted, size: 11 } }]
  P.priced.forEach((l: any, n: number) => { // labels at the top, away from today, stepped down per leg
    shapes.push({ type: 'line', xref: 'x', x0: l['strike $'], x1: l['strike $'], yref: 'paper', y0: 0, y1: 1, line: { color: T.muted, dash: 'dot', width: 1 } })
    ann.push({ x: l['strike $'], y: 1, yref: 'paper', yshift: -18 * n, text: `${l.side > 0 ? 'Buy' : 'Sell'} ${l.kind} ${fixed(l.strike, 0)}%`, showarrow: false,
      xanchor: l['strike $'] < P.S0 ? 'right' : 'left', yanchor: 'top', font: { color: T.muted, size: 11 } })
  })
  return <Chart height={400} data={data} layout={{ hovermode: 'closest', shapes, annotations: ann, xaxis: { tickprefix: '$', title: { text: `${und} price` } },
    yaxis: { tickprefix: '$', title: { text: 'Profit / loss' + (withPort ? ' (stocks + options)' : '') } } }} />
}
