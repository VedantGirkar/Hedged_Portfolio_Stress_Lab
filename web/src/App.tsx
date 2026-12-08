/* Starts (or finds) the run for the current settings, loads the open section's panels and hands them to the
   chosen interface. */
import { useEffect, useMemo } from 'react'
import { LookCtx, type Look } from './chart'
import { TOKENS, applyTheme, type Mode } from './theme'
import { useRun } from './api'
import { useSection, useStored, CLASSIC_URL, type UI } from './sections'
import { usePerformance } from './screens/performance'
import { uiPanel } from './screens/uiSettings'
import { Desk } from './desk/Desk'
import type { Panel } from './parts'

const FONTS: Record<Exclude<UI, 'classic'>, [string, string]> = {
  desk: ['IBM Plex Sans Condensed, system-ui, sans-serif', 'IBM Plex Mono, ui-monospace, monospace'],
  workspace: ['Geist, system-ui, sans-serif', 'Geist Mono, ui-monospace, monospace'],
}

export default function App() {
  const [ui, setUi] = useStored<UI>('ui', 'desk')
  const [mode, setMode] = useStored<Mode>('mode', 'dark')
  const [section, go] = useSection()
  const run = useRun({})
  const shell = 'desk' // shortcut: Workspace is not built yet, so every choice shows Desk
  useEffect(() => applyTheme(mode), [mode])
  useEffect(() => { document.documentElement.dataset.ui = shell }, [shell])
  const look: Look = useMemo(() => ({ mode, T: TOKENS[mode], font: FONTS[shell][0], mono: FONTS[shell][1] }), [mode, shell])

  const rid = run.status === 'done' ? run.run : undefined
  const perf = usePerformance(rid)

  let panels: Panel[] | undefined
  if (section === 'Settings') panels = [uiPanel(ui, setUi)]
  else if (section === 'Performance') panels = perf.panels
  else panels = [{ id: 'todo', title: section, span: 12,
    body: <p className="note">This section is not built in the new interface yet. Every chart is in <a href={CLASSIC_URL}>Classic</a> for now.</p> }]

  const status = run.status === 'error' ? <span className="down">The run failed: {run.error}</span>
    : run.status !== 'done' ? 'Running every strategy with these settings (about 75 s the first time, then instant)…'
    : perf.error ? <span className="down">{perf.error}</span>
    : section === 'Performance' && !perf.panels ? 'Loading…' : null

  return (
    <LookCtx.Provider value={look}>
      <Desk section={section} go={go} panels={panels} status={status} meta={perf.meta} nav={perf.data} dark={mode === 'dark'}
        setDark={d => setMode(d ? 'dark' : 'light')} />
    </LookCtx.Provider>
  )
}
