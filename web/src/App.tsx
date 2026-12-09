/* Starts (or finds) the run for the current settings, loads the open section's panels and hands them to the
   chosen interface. */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { LookCtx, type Look } from './chart'
import { TOKENS, applyTheme, type Mode } from './theme'
import { useRun } from './api'
import { useSection, useStored, type UI } from './sections'
import { usePerformance } from './screens/performance'
import { useRisk } from './screens/risk'
import { useFrontiers } from './screens/frontiers'
import { useUniverse } from './screens/universe'
import { usePortfolio } from './screens/portfolio'
import { useHedging } from './screens/hedging'
import { useStress } from './screens/stress'
import { useSandbox } from './screens/sandbox'
import { useBacktesting } from './screens/backtesting'
import { useMarket } from './screens/market'
import { useSettings } from './screens/settings'
import { Desk } from './desk/Desk'
import { Workspace } from './workspace/Workspace'

const FONTS: Record<Exclude<UI, 'classic'>, [string, string]> = {
  desk: ['IBM Plex Sans Condensed, system-ui, sans-serif', 'IBM Plex Mono, ui-monospace, monospace'],
  workspace: ['Geist, system-ui, sans-serif', 'Geist Mono, ui-monospace, monospace'],
}

export default function App() {
  const [ui, setUi] = useStored<UI>('ui', 'desk')
  const [mode, setMode] = useStored<Mode>('mode', 'dark')
  const [section, go] = useSection()
  // the run's settings ({port, trig, hedge} overrides, as the Classic Settings tab keeps them), kept across visits
  const [settings, setSettingsRaw] = useState<any>(() => JSON.parse(localStorage.getItem('settings') || '{}'))
  const setSettings = useCallback((s: any) => { localStorage.setItem('settings', JSON.stringify(s)); setSettingsRaw(s) }, [])
  const setSandboxLegs = useCallback((legs: any[] | null) => {
    const hedge = { ...(settings.hedge || {}) }
    if (legs) hedge.sandbox_legs = legs
    else delete hedge.sandbox_legs
    setSettings({ ...settings, hedge })
  }, [settings, setSettings])
  const run = useRun(settings)
  const shell = ui === 'workspace' ? 'workspace' : 'desk'
  useEffect(() => applyTheme(mode), [mode])
  useEffect(() => { document.documentElement.dataset.ui = shell }, [shell])
  const look: Look = useMemo(() => ({ mode, T: TOKENS[mode], font: FONTS[shell][0], mono: FONTS[shell][1] }), [mode, shell])

  const rid = run.status === 'done' ? run.run : undefined
  const start = run.start // the run's start date: Universe, the walk-forward and the stress presets follow it
  const perf = usePerformance(rid, start)
  const risk = useRisk(section === 'Risk' ? rid : undefined, perf.meta)
  const front = useFrontiers(section === 'Frontiers' ? rid : undefined, perf.meta)
  const uni = useUniverse(section === 'Universe', start)
  const port = usePortfolio(section === 'Portfolio' ? rid : undefined, perf.meta)
  const hedge = useHedging(section === 'Hedging' ? rid : undefined, perf.meta)
  const stressS = useStress(section === 'Stress' ? rid : undefined, perf.meta, start)
  const sand = useSandbox(section === 'Options Sandbox' ? rid : undefined, settings.hedge?.sandbox_legs, setSandboxLegs)
  const sett = useSettings(section === 'Settings', rid, ui, setUi, settings, setSettings)
  const bt = useBacktesting(section === 'Backtesting' ? rid : undefined, start)
  const market = useMarket(section === 'Market data')
  const screen = { Settings: sett, Universe: uni, Portfolio: port, Backtesting: bt, Performance: perf, Risk: risk, Frontiers: front,
    Hedging: hedge, 'Options Sandbox': sand, Stress: stressS, 'Market data': market }[section]

  const overrides = [...Object.entries(settings.port || {}), ...Object.entries(settings.trig || {}), ...Object.entries(settings.hedge || {}).filter(([k]) => k !== 'sandbox_legs')]
  const notice = overrides.length ? <>Custom settings are on: {overrides.map(([k, v]) => `${k} = ${v}`).join(', ')}. Every strategy and section uses them, except the saved stress presets and the walk-forward. Change or reset them in <a href="#settings">Settings</a>.</> : null
  const runStatus = run.status === 'error' ? <span className="down">The run failed: {run.error}</span>
    : run.status !== 'done' ? 'Running every strategy with these settings (about 75 s the first time, then instant)…'
    : screen.error ? <span className="down">{screen.error}</span>
    : !screen.panels ? 'Loading…' : null
  const status = notice || runStatus ? <>{notice}{notice && runStatus ? <br /> : null}{runStatus}</> : null

  return (
    <LookCtx.Provider value={look}>
      {shell === 'workspace'
        ? <Workspace section={section} go={go} panels={screen.panels} status={status} meta={perf.meta} run={rid} dark={mode === 'dark'} setDark={d => setMode(d ? 'dark' : 'light')} />
        : <Desk section={section} go={go} panels={screen.panels} status={status} meta={perf.meta} nav={perf.data} dark={mode === 'dark'}
          setDark={d => setMode(d ? 'dark' : 'light')} />}
    </LookCtx.Provider>
  )
}
