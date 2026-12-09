/* Desk: a trading-desk terminal. Panels tile a 12-column grid, number keys and ⌘K jump anywhere, and the status
   bar reads the flagship, the twin and SPY on whatever day the crosshair is on. */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { cursor } from '../chart'
import { SECTIONS, slug, type Section } from '../sections'
import type { Panel } from '../parts'
import { money, shortDate } from '../fmt'
import { SPY } from '../theme'
import './desk.css'

interface Props {
  section: Section
  go: (s: Section) => void
  panels?: Panel[]
  status?: ReactNode // run progress or an error, shown under the keys
  meta?: any // Performance meta: names and dates for the status bar
  nav?: { dates: string[]; nav: Record<string, number[]> }
  dark: boolean
  setDark: (d: boolean) => void
}

export function Desk({ section, go, panels, status, meta, nav, dark, setDark }: Props) {
  const [palette, setPalette] = useState(false)
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setPalette(p => !p); return }
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.metaKey || e.ctrlKey || e.altKey) return
      const i = '1234567890-'.indexOf(e.key)
      if (i >= 0) go(SECTIONS[i])
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [go])

  return (
    <div className="d-app">
      <header className="d-top">
        <b className="d-brand">Stress Lab</b>
        <button type="button" className="d-cmd" onClick={() => setPalette(true)}><span>Go to a section or chart</span><kbd>⌘K</kbd></button>
        {meta && <span className="d-meta">Backtest {shortDate(meta.start)} to {shortDate(meta.end)}</span>}
        <button type="button" className="d-btn" onClick={() => setDark(!dark)} aria-label="Switch light or dark">{dark ? 'Light' : 'Dark'}</button>
      </header>
      <nav className="d-keys" aria-label="Sections">
        {SECTIONS.map((s, i) => (
          <a key={s} href={`#${slug(s)}`} className={`d-key${s === section ? ' on' : ''}`} aria-current={s === section ? 'page' : undefined}>
            <kbd>{'1234567890-'[i]}</kbd>{s}
          </a>
        ))}
      </nav>
      {status && <div className="d-banner">{status}</div>}
      <main className="d-grid">
        {panels?.map(p => (
          <section key={p.id} id={p.id} className={`d-panel s${p.span || 12}`} aria-labelledby={`${p.id}-t`}>
            <header className="d-ph"><h2 id={`${p.id}-t`}>{p.title}</h2>{p.tools}</header>
            {p.lede && <p className="lede">{p.lede}</p>}
            <div className="d-pb">{p.body}</div>
            {p.note && <p className="note">{p.note}</p>}
          </section>
        ))}
      </main>
      <Status meta={meta} nav={nav} />
      {palette && <Palette panels={panels || []} go={go} close={() => setPalette(false)} />}
    </div>
  )
}

function Status({ meta, nav }: { meta?: any; nav?: Props['nav'] }) {
  const [x, setX] = useState<string | null>(null)
  useEffect(() => { cursor.listeners.add(setX); return () => { cursor.listeners.delete(setX) } }, [])
  let text: ReactNode = 'Hover a time chart to read every series on that day'
  if (x && meta && nav) {
    let i = nav.dates.findIndex(d => d >= x)
    if (i < 0) i = nav.dates.length - 1
    const v = (k: string) => nav.nav[k]?.[i]
    text = <>{shortDate(nav.dates[i])} <span className="c-F">■</span> {meta.full} <b>{money(v(meta.full))}</b>{'  '}
      <span className="c-U">■</span> {meta.trig} <b>{money(v(meta.trig))}</b>{'  '}<span className="c-B">■</span> SPY <b>{money(v(SPY))}</b></>
  }
  return <footer className="d-status" aria-live="polite">{text}</footer>
}

export function Palette({ panels, go, close }: { panels: Panel[]; go: (s: Section) => void; close: () => void }) {
  const [q, setQ] = useState('')
  const [i, setI] = useState(0)
  const inp = useRef<HTMLInputElement>(null)
  useEffect(() => inp.current?.focus(), [])
  const items = useMemo(() => {
    const all = [...SECTIONS.map(s => ({ label: s, kind: 'Section', run: () => go(s) })),
      ...panels.map(p => ({ label: p.title, kind: 'Chart', run: () => document.getElementById(p.id)?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }))]
    const w = q.toLowerCase().trim()
    return w ? all.filter(a => a.label.toLowerCase().includes(w)) : all
  }, [q, panels, go])
  const pick = (n: number) => { items[n]?.run(); close() }
  return (
    <div className="d-scrim" onMouseDown={close}>
      <div className="d-palette" role="dialog" aria-label="Go to" onMouseDown={e => e.stopPropagation()}>
        <input ref={inp} value={q} placeholder="Type a section or chart name" aria-label="Search"
          onChange={e => { setQ(e.target.value); setI(0) }}
          onKeyDown={e => {
            if (e.key === 'Escape') close()
            else if (e.key === 'ArrowDown') { e.preventDefault(); setI(n => Math.min(n + 1, items.length - 1)) }
            else if (e.key === 'ArrowUp') { e.preventDefault(); setI(n => Math.max(n - 1, 0)) }
            else if (e.key === 'Enter') pick(i)
          }} />
        <ul role="listbox">
          {items.map((it, n) => (
            <li key={it.kind + it.label} role="option" aria-selected={n === i} className={n === i ? 'on' : ''} onMouseEnter={() => setI(n)} onClick={() => pick(n)}>
              {it.label}<span>{it.kind}</span>
            </li>
          ))}
          {!items.length && <li className="empty">Nothing matches. Try a section name such as Hedging.</li>}
        </ul>
      </div>
    </div>
  )
}
