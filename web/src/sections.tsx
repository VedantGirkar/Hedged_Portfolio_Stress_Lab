/* The 11 sections of the old UI's tabs, and which UI is in use (Desk, Workspace, or the Streamlit Classic). */
import { useEffect, useState } from 'react'
import type { Panel } from './parts'

export const SECTIONS = ['Settings', 'Universe', 'Portfolio', 'Backtesting', 'Performance', 'Risk', 'Frontiers', 'Hedging',
  'Options Sandbox', 'Stress', 'Market data'] as const
export type Section = (typeof SECTIONS)[number]
export const slug = (s: string) => s.toLowerCase().replace(/\s+/g, '-')
export const fromSlug = (h: string) => SECTIONS.find(s => slug(s) === h)

export type UI = 'desk' | 'workspace' | 'classic'
// the Streamlit app (uv run streamlit run app.py); set VITE_CLASSIC_URL when it runs elsewhere
export const CLASSIC_URL = import.meta.env.VITE_CLASSIC_URL || 'http://localhost:8501'

export function useStored<T extends string>(key: string, initial: T): [T, (v: T) => void] {
  // ?ui=desk in the address (the Classic app's Interface buttons) wins, and is remembered
  const [v, setV] = useState<T>(() => {
    const q = new URLSearchParams(location.search).get(key)
    if (q) localStorage.setItem(key, q)
    return (localStorage.getItem(key) as T) || initial
  })
  return [v, (x: T) => { localStorage.setItem(key, x); setV(x) }]
}

// the section in the address bar (#performance)
export function useSection(): [Section, (s: Section) => void] {
  const read = () => fromSlug(location.hash.slice(1)) || 'Performance'
  const [s, setS] = useState<Section>(read)
  useEffect(() => {
    const f = () => setS(read())
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  return [s, (x: Section) => { location.hash = slug(x) }]
}

// what a UI needs to show a section
export interface ScreenProps {
  section: Section
  panels?: Panel[]
  loading?: string
  error?: string
}
