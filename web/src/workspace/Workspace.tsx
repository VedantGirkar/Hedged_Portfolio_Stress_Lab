/* Workspace: an analytics product. A sidebar of sections and saved views, one Period filter for every chart over
   dates, cards that expand to full screen, and an inspector with how each chart is read. */
import { useEffect, useState, type ReactNode } from 'react'
import { setTimeRange } from '../chart'
import { SECTIONS, slug, type Section } from '../sections'
import type { Panel } from '../parts'
import { Palette } from '../desk/Desk'
import { fixed, pct, shortDate } from '../fmt'
import { useData } from '../api'
import './workspace.css'

const ICON: Record<string, string> = {
  Settings: '<circle cx="10" cy="10" r="2.6"/><path d="M10 2.5v2.2M10 15.3v2.2M2.5 10h2.2M15.3 10h2.2M4.7 4.7l1.6 1.6M13.7 13.7l1.6 1.6M4.7 15.3l1.6-1.6M13.7 6.3l1.6-1.6"/>',
  Universe: '<circle cx="6" cy="6" r="2"/><circle cx="14" cy="6" r="2"/><circle cx="6" cy="14" r="2"/><circle cx="14" cy="14" r="2"/>',
  Portfolio: '<path d="M10 3a7 7 0 1 0 7 7h-7z"/><path d="M12.5 2.5v5h5a5 5 0 0 0-5-5z"/>',
  Backtesting: '<path d="M3 16h14M5 13l3-4 3 2 4-6"/>', Performance: '<path d="M3 15l4-5 3 3 7-8"/><path d="M13 5h4v4"/>',
  Risk: '<path d="M10 3l7 13H3z"/><path d="M10 8v4M10 14v.01"/>', Frontiers: '<path d="M3 17c2-8 6-12 14-13"/><circle cx="9" cy="9" r="1.4"/>',
  Hedging: '<path d="M10 2.5l6 2.5v4.5c0 4-2.7 6.6-6 8-3.3-1.4-6-4-6-8V5z"/>', 'Options Sandbox': '<path d="M3 13l4 0 6-8 4 0"/><path d="M3 7h4l2 3"/>',
  Stress: '<path d="M2 10h3l2-5 3 10 2-6 2 3h4"/>', 'Market data': '<path d="M4 16V9M8 16V5M12 16v-5M16 16V7"/>',
}
const Icon = ({ name }: { name: string }) => <svg viewBox="0 0 20 20" width="17" height="17" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6"
  strokeLinecap="round" strokeLinejoin="round" dangerouslySetInnerHTML={{ __html: ICON[name] || '' }} />

// the Period filter: one window for every chart over dates
const PERIODS: [string, (end: string) => [string, string] | null][] = [
  ['Whole backtest', () => null], ['2018 Q4 sell-off', () => ['2018-09-01', '2019-04-30']], ['COVID crash', () => ['2020-01-15', '2020-08-31']],
  ['2022 bear market', () => ['2021-12-01', '2023-03-31']], ['April 2025 tariffs', () => ['2025-01-15', '2025-07-31']],
  ['Last 12 months', end => { const d = new Date(end + 'T12:00:00'); d.setFullYear(d.getFullYear() - 1); return [d.toISOString().slice(0, 10), end] }],
]

// saved views: a guided order of charts across sections, optionally with a period
interface Step { section: Section; panel: string }
interface View { name: string; period?: string; steps: Step[]; mine?: boolean }
const VIEWS: View[] = [
  { name: 'Investor walkthrough', steps: [
    { section: 'Performance', panel: 'story' }, { section: 'Performance', panel: 'growth' }, { section: 'Hedging', panel: 'hedge-book' },
    { section: 'Hedging', panel: 'hedge-gap' }, { section: 'Stress', panel: 'presets' }, { section: 'Risk', panel: 'var' }, { section: 'Frontiers', panel: 'ef2' },
    { section: 'Backtesting', panel: 'bt-limits' }] },
  { name: 'COVID deep dive', period: 'COVID crash', steps: [
    { section: 'Performance', panel: 'growth' }, { section: 'Performance', panel: 'defence' }, { section: 'Hedging', panel: 'ladder' },
    { section: 'Hedging', panel: 'exposure' }, { section: 'Backtesting', panel: 'bt-covid' }, { section: 'Risk', panel: 'var' }] },
  { name: 'Hedge cost review', steps: [
    { section: 'Hedging', panel: 'hedge-book' }, { section: 'Hedging', panel: 'hedge-cost' }, { section: 'Hedging', panel: 'hedge-pnl' },
    { section: 'Hedging', panel: 'hedge-budget' }, { section: 'Backtesting', panel: 'bt-why' }, { section: 'Options Sandbox', panel: 'sandbox' }] },
]

interface Props {
  section: Section
  go: (s: Section) => void
  panels?: Panel[]
  status?: ReactNode
  meta?: any
  run?: string // the finished run, for the holdings in the sector strip
  dark: boolean
  setDark: (d: boolean) => void
}

export function Workspace({ section, go, panels, status, meta, run, dark, setDark }: Props) {
  const [palette, setPalette] = useState(false)
  const [period, setPeriod] = useState('Whole backtest')
  const [menu, setMenu] = useState(false)
  const [inspect, setInspect] = useState<Panel | null>(null)
  const [expanded, setExpanded] = useState<Panel | null>(null)
  const [tour, setTour] = useState<{ view: number; step: number } | null>(null)
  // views saved from the app, kept in this browser only
  const [mine, setMineRaw] = useState<View[]>(() => { try { return JSON.parse(localStorage.getItem('views') || '[]') } catch { return [] } })
  const setMine = (v: View[]) => { localStorage.setItem('views', JSON.stringify(v)); setMineRaw(v) }
  const views = [...VIEWS, ...mine]
  const [slim, setSlimRaw] = useState(() => localStorage.getItem('sidebar') === 'slim') // the sidebar as an icon rail
  const setSlim = (v: boolean) => { localStorage.setItem('sidebar', v ? 'slim' : 'wide'); setSlimRaw(v) }
  const end = meta?.end || new Date().toISOString().slice(0, 10)

  const pickPeriod = (p: string) => { setPeriod(p); setMenu(false); setTimeRange(PERIODS.find(x => x[0] === p)![1](end)) }
  useEffect(() => () => setTimeRange(null), []) // leaving Workspace: charts back to the whole backtest
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setPalette(p => !p) }
      else if (e.key === 'Escape') { setExpanded(null); setInspect(null); setMenu(false) }
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [])

  // a saved view: open each step's section and bring its card into view
  const step = tour ? views[tour.view]?.steps[tour.step] : null
  useEffect(() => {
    if (!step) return
    if (section !== step.section) { go(step.section); return }
    let n = 0
    const t = setInterval(() => {
      const el = document.getElementById(step.panel)
      if (el || ++n > 60) { clearInterval(t); el?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }
    }, 250)
    return () => clearInterval(t)
  }, [step, section, go])
  const startTour = (i: number) => { setTour({ view: i, step: 0 }); const p = views[i].period; pickPeriod(p || 'Whole backtest') }
  // save what is on screen: this section's charts in order, with the current period
  const saveView = () => {
    const name = prompt('Name this view', `${section}${period === 'Whole backtest' ? '' : ` · ${period}`}`)?.trim()
    if (!name || !panels?.length) return
    setMine([...mine, { name, period: period === 'Whole backtest' ? undefined : period, mine: true, steps: panels.map(p => ({ section, panel: p.id })) }])
  }
  const deleteView = (v: View) => { if (confirm(`Delete the view "${v.name}"?`)) { setTour(null); setMine(mine.filter(x => x !== v)) } }

  return (
    <div className={slim ? 'w-app slim' : 'w-app'}>
      <nav className="w-side" aria-label="Sections">
        <div className="w-brand-row"><b className="w-brand">Stress Lab</b>
          <button type="button" className="w-collapse" onClick={() => setSlim(!slim)} aria-label={slim ? 'Expand the sidebar' : 'Collapse the sidebar'} title={slim ? 'Expand' : 'Collapse'}>{slim ? '»' : '«'}</button></div>
        <button type="button" className="w-search" onClick={() => setPalette(true)} aria-label="Search"><span className="w-label">Search</span><kbd>⌘K</kbd></button>
        {SECTIONS.map(s => <a key={s} href={`#${slug(s)}`} className={s === section ? 'on' : ''} aria-current={s === section ? 'page' : undefined} title={s}><Icon name={s} /><span className="w-label">{s}</span></a>)}
        <p className="w-h">Saved views</p>
        {views.map((v, i) => <div key={i} className="w-view-row">
          <button type="button" className={tour?.view === i ? 'w-view on' : 'w-view'} onClick={() => startTour(i)}>{v.name}<span>{v.steps.length} charts</span></button>
          {v.mine && <button type="button" className="w-x" aria-label={`Delete the view ${v.name}`} title="Delete" onClick={() => deleteView(v)}>×</button>}</div>)}
        <button type="button" className="w-view w-save" disabled={!panels?.length} onClick={saveView}>+ Save current view<span>{section}, {period}</span></button>
        <div className="w-foot"><button type="button" className="w-btn" onClick={() => setDark(!dark)}>{dark ? 'Light mode' : 'Dark mode'}</button></div>
      </nav>
      <div className="w-main">
        <header className="w-top">
          <p className="w-crumb">Stress Lab / <b>{section}</b></p>
          <div className="w-chips">
            <div className="w-chip-wrap">
              <button type="button" className={period === 'Whole backtest' ? 'w-chip' : 'w-chip on'} aria-haspopup="listbox" aria-expanded={menu} onClick={() => setMenu(!menu)}>
                <span>Period</span>{period}<svg viewBox="0 0 10 10" width="10" aria-hidden="true"><path d="M2 4l3 3 3-3" fill="none" stroke="currentColor" strokeWidth="1.4" /></svg></button>
              {menu && <ul className="w-menu" role="listbox" aria-label="Period">{PERIODS.map(([p, f]) => { const r = f(end); return (
                <li key={p} role="option" aria-selected={p === period} className={p === period ? 'on' : ''} onClick={() => pickPeriod(p)}>{p}<span>{r ? `${shortDate(r[0])} – ${shortDate(r[1])}` : 'every day'}</span></li>) })}</ul>}
            </div>
            {meta && <span className="w-meta">Backtest {shortDate(meta.start)} – {shortDate(meta.end)}</span>}
          </div>
          <Sectors run={run} name={meta?.full} />
        </header>
        {tour && step && <div className="w-tour" role="region" aria-label="Saved view">
          <b>{views[tour.view].name}</b><span>Step {tour.step + 1} of {views[tour.view].steps.length}: {panels?.find(p => p.id === step.panel)?.title || step.section}</span>
          <button type="button" className="w-btn" disabled={tour.step === 0} onClick={() => setTour({ ...tour, step: tour.step - 1 })}>‹ Previous</button>
          <button type="button" className="w-btn" disabled={tour.step === views[tour.view].steps.length - 1} onClick={() => setTour({ ...tour, step: tour.step + 1 })}>Next ›</button>
          <button type="button" className="w-btn" onClick={() => { setTour(null); pickPeriod('Whole backtest') }}>End</button>
        </div>}
        {status && <div className="w-banner">{status}</div>}
        <main className="w-cards">
          {panels?.map(p => <Card key={p.id} p={p} focus={step?.panel === p.id} onInspect={() => setInspect(p)} onExpand={() => setExpanded(p)} />)}
        </main>
      </div>
      {inspect && <aside className="w-inspector" aria-label="About this chart">
        <header><h2>{inspect.title}</h2><button type="button" className="w-x" aria-label="Close" onClick={() => setInspect(null)}>×</button></header>
        {inspect.lede ? <div className="lede">{inspect.lede}</div> : <p className="note">No further notes for this chart.</p>}
        {inspect.note && <div className="note">{inspect.note}</div>}
      </aside>}
      {expanded && <div className="w-overlay" role="dialog" aria-label={expanded.title} onMouseDown={e => e.target === e.currentTarget && setExpanded(null)}>
        <section className="w-card w-big">
          <header className="w-ch"><h2>{expanded.title}</h2><button type="button" className="w-x" aria-label="Close" onClick={() => setExpanded(null)}>×</button></header>
          {expanded.lede && <div className="lede">{expanded.lede}</div>}
          <div className="w-cb">{expanded.body}</div>
          {expanded.note && <div className="note">{expanded.note}</div>}
        </section>
      </div>}
      {palette && <Palette panels={panels || []} go={go} close={() => setPalette(false)} />}
    </div>
  )
}

// the header strip: last close of SPY and VIX, each sector's change on the day (sector SPDR ETFs), best first, and
// under each sector the main strategy's holdings on the last day with their own change
function Sectors({ run, name }: { run?: string; name?: string }) {
  const { data: m } = useData<any>(run && name ? `/api/market/today?run=${run}&name=${encodeURIComponent(name)}` : '/api/market/today')
  if (!m) return null
  const tone = (c: number) => ({ background: `color-mix(in srgb, var(${c < 0 ? '--down' : '--up'}) ${Math.round(8 + Math.min(Math.abs(c) / 0.012, 1) * 30)}%, var(--card))` })
  return (
    <div className="w-sectors" role="region" aria-label={`Sector moves on ${shortDate(m.date)}`}>
      <p className="w-mkt">
        <span>S&amp;P 500 <b>{fixed(m.spy)}</b> <span className={m.spy_change < 0 ? 'down' : 'up'}>{pct(m.spy_change, true, 2)}</span></span>
        <span>VIX <b>{fixed(m.vix)}</b> <span className={m.vix_change > 0 ? 'down' : 'up'}>{pct(m.vix_change, true, 2)}</span></span>
        <span className="w-meta">Close {shortDate(m.date)}</span>
      </p>
      {/* a ticker: the sectors twice in a row, scrolled left by one copy's width on a loop (paused on hover) */}
      <div className="w-strip"><ul style={{ animationDuration: `${m.sectors.length * 6}s` }}>{[0, 1].map(copy => m.sectors.map((x: any) =>
        <li key={`${copy}-${x.name}`} style={tone(x.change)} aria-hidden={copy === 1 || undefined}>
          <p><span>{x.name}</span><b className={x.change < 0 ? 'down' : 'up'}>{pct(x.change, true, 2)}</b></p>
          {x.holdings?.length > 0 && <p className="w-held">{x.holdings.map((h: any) =>
            <span key={h.ticker}>{h.ticker} <b className={h.change < 0 ? 'down' : 'up'}>{pct(h.change, true, 2)}</b></span>)}</p>}</li>))}</ul></div>
    </div>
  )
}

function Card({ p, focus, onInspect, onExpand }: { p: Panel; focus: boolean; onInspect: () => void; onExpand: () => void }) {
  const wide = (p.span || 12) >= 8
  return (
    <section id={p.id} className={`w-card${wide ? ' wide' : ''}${focus ? ' focus' : ''}`} aria-labelledby={`${p.id}-t`}>
      <header className="w-ch">
        <h2 id={`${p.id}-t`}>{p.title}</h2>
        <div className="w-acts">
          {(p.lede || p.note) && <button type="button" className="w-icon" aria-label={`About ${p.title}`} title="How to read this" onClick={onInspect}>i</button>}
          <button type="button" className="w-icon" aria-label={`Open ${p.title} full screen`} title="Open full screen" onClick={onExpand}>⤢</button>
        </div>
      </header>
      <div className="w-cb">{p.body}</div>
      {p.note && <div className="note">{p.note}</div>}
    </section>
  )
}
