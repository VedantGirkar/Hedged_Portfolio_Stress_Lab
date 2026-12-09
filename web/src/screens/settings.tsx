/* Settings: the interface choice, the start date, and the portfolio / trigger / hedge overrides every run uses,
   as on the old Settings tab. Changing them starts a new run; config.toml is never changed. */
import { useEffect, useMemo, useState } from 'react'
import { useData } from '../api'
import { pct, fixed } from '../fmt'
import { Pick, Table, Toggle, type Panel } from '../parts'
import { uiPanel } from './uiSettings'
import type { UI } from '../sections'

const fromForm = (kind: any, v: any) => (kind === 'pct' ? v / 100 : kind === 'int' ? Math.trunc(v) : v)
const toForm = (kind: any, v: any) => (kind === 'pct' ? Math.round(v * 1e6) / 1e4 : v)

export function useSettings(active: boolean, run: string | undefined, ui: UI, setUi: (u: UI) => void, settings: any, setSettings: (s: any) => void): { panels?: Panel[]; error?: string } {
  const { data: F, error } = useData(active ? '/api/settings' : null)
  const custom = Object.keys(settings.port || {}).length + Object.keys(settings.trig || {}).length + Object.keys(settings.hedge || {}).filter(k => k !== 'sandbox_legs').length > 0
  const [tick, setTick] = useState(0)
  const { data: V } = useData(active && run && custom ? `/api/runs/${run}/vs-defaults?t=${tick}` : null)
  useEffect(() => { // the defaults run may still be computing: ask again until it is done
    if (!active || !custom || V?.status === 'done') return
    const t = setTimeout(() => setTick(n => n + 1), 3000)
    return () => clearTimeout(t)
  }, [active, custom, V, tick])
  const panels = useMemo(() => {
    const out: Panel[] = [uiPanel(ui, setUi)]
    if (!F) return out
    out.push({ id: 'settings', title: 'Settings', span: 12,
      lede: 'Change the portfolio rules, triggers and hedges, then run. Every strategy is recomputed with them, and every section (Performance, Portfolio, Risk, Frontiers, Hedging and the stress builder) shows the new results. The first run of a new combination takes about 75 s, then it is cached. config.toml is not changed; Reset goes back to the defaults. Settings tuned by trying them on 2018–2026 are in-sample: the walk-forward is the honest test.',
      body: <Form F={F} settings={settings} setSettings={setSettings} /> })
    if (custom) out.push({ id: 'vs-defaults', title: 'Your settings vs Defaults', span: 12,
      body: !V || V.status !== 'done' ? <p className="note">Running the defaults to compare (about 75 s the first time)…</p>
        : <Table head={['Strategy', 'Settings', ...V.cols]} num={V.cols.map((_: string, i: number) => i + 2)}
          rows={V.rows.flatMap((r: any) => [['defaults', r.defaults], ['yours', r.yours]].map(([lab, vals]: any, j) => [j ? '' : r.name, lab === 'defaults' ? 'Defaults' : 'Your settings',
            ...vals.map((x: number, i: number) => (['Sharpe', 'Calmar'].includes(V.cols[i]) ? fixed(x) : pct(x)))]))} /> })
    return out
  }, [F, V, ui, setUi, settings, setSettings, custom])
  return { panels, error }
}

function Form({ F, settings, setSettings }: { F: any; settings: any; setSettings: (s: any) => void }) {
  // the form starts from the defaults with the current overrides on top
  const current = () => Object.fromEntries(F.fields.map((f: any) => [f.key, f.key in (settings[f.part] || {}) ? toForm(f.kind, settings[f.part][f.key]) : F.defaults[f.key]]))
  const [vals, setVals] = useState<Record<string, any>>(current)
  const [start, setStart] = useState(settings.start || F.start)
  const [cleared, setCleared] = useState('')
  useEffect(() => setVals(current()), [settings]) // eslint-disable-line react-hooks/exhaustive-deps
  const run = () => {
    const next: any = { start, port: {}, trig: {}, hedge: {} }
    for (const f of F.fields) {
      const v = fromForm(f.kind, vals[f.key]), base = fromForm(f.kind, F.defaults[f.key])
      if (v !== base && !(typeof v === 'number' && Math.abs(v - base) < 1e-9)) next[f.part][f.key] = v
    }
    if (settings.hedge?.sandbox_legs) next.hedge.sandbox_legs = settings.hedge.sandbox_legs // the sandbox strategy stays
    setSettings(next)
  }
  // the server drops its runs too, so reload: the page starts the run again (computed from scratch)
  const clear = async () => { setCleared('Clearing saved results; the page reloads and every strategy is computed again.'); await fetch('/api/cache/clear', { method: 'POST' }); location.reload() }
  const field = (f: any) => {
    const v = vals[f.key], set = (x: any) => setVals({ ...vals, [f.key]: x })
    if (f.kind === 'bool') return <Toggle key={f.key} label={f.label} on={!!v} set={set} />
    if (Array.isArray(f.kind)) return <Pick key={f.key} label={f.label} value={v} options={f.kind} onChange={set} fmt={x => F.optimisers[x] || x} />
    return <label key={f.key} className="pick field" title={f.help || undefined}><span>{f.label}</span>
      <input type="number" value={v} step={f.kind === 'int' ? 1 : f.kind === 'pct' ? 0.5 : 0.05} min={f.kind === 'int' ? 0 : undefined} onChange={e => set(+e.target.value)} />
      {f.help && <small className="muted">{f.help}</small>}</label>
  }
  return <>
    <div className="tools">
      <Pick label="Start date" value={start} options={F.starts} onChange={setStart} />
      <button type="button" className="d-btn" onClick={() => setVals({ ...F.defaults })} title="Fill the form with config.toml">Defaults</button>
      <button type="button" className="d-btn" onClick={() => setVals({ ...F.sensitive })} title="3-day −3%, drawdown −7%, VIX 25, vol 1.5×, cooldown 3, SPY below its 200-day average">Sensitive triggers</button>
      <button type="button" className="d-btn" onClick={() => setSettings({ start: settings.start, hedge: settings.hedge?.sandbox_legs ? { sandbox_legs: settings.hedge.sandbox_legs } : {} })} title="Back to the defaults and rerun">Reset</button>
      <button type="button" className="d-btn" onClick={clear} title={`Engine results are saved on disk so a restart doesn’t rerun everything (${F.cache.n} saved, ${F.cache.mb} MB, at most ${F.cache.max_gb} GB). They refresh by themselves when the code, config, data or settings change; clear them only to force a full rerun.`}>Clear saved results</button>
    </div>
    {cleared && <p className="note">{cleared}</p>}
    <p className="note">Restart the whole backtest on another start date. Build a new one with <code>START=YYYY-MM-DD uv run backtest.py</code>, then reload.</p>
    {F.sections.map((s: any) => <section key={s.sec} className="form-sec">
      <h3 className="sub">{s.title}</h3>{s.note && <p className="note">{s.note}</p>}
      <div className="form-grid">{F.fields.filter((f: any) => f.sec === s.sec).map(field)}</div>
    </section>)}
    <button type="button" className="run" onClick={run}>▶ Run with these settings</button>
  </>
}
