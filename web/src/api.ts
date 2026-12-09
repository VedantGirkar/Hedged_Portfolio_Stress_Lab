/* Talks to api.py. A run (every strategy for one set of settings) is started once and polled until done;
   each screen then loads its own data for that run. */
import { useEffect, useState } from 'react'

export interface Settings { start?: string; port?: object; trig?: object; hedge?: object }

async function json(url: string, init?: RequestInit) {
  const r = await fetch(url, init)
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `${r.status} ${r.statusText}`)
  return r.json()
}

export type RunState = { run?: string; start?: string; status: 'starting' | 'running' | 'done' | 'error'; error?: string }

export function useRun(settings: Settings): RunState {
  const [st, setSt] = useState<RunState>({ status: 'starting' })
  const key = JSON.stringify(settings)
  useEffect(() => {
    let live = true, timer = 0
    const poll = async (run: string) => {
      const s = await json(`/api/runs/${run}`)
      if (!live) return
      setSt(s)
      if (s.status === 'running') timer = window.setTimeout(() => poll(run), 1500)
    }
    json('/api/runs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: key })
      .then(r => { if (!live) return; setSt(r); if (r.status === 'running') poll(r.run) })
      .catch(e => { if (live) setSt({ status: 'error', error: String(e.message || e) }) })
    return () => { live = false; clearTimeout(timer) }
  }, [key])
  return st
}

// GET a JSON payload; re-fetches when the url changes. null url = wait.
export function useData<T = any>(url: string | null): { data?: T; error?: string } {
  const [st, setSt] = useState<{ data?: T; error?: string; url?: string }>({})
  useEffect(() => {
    if (!url) return
    let live = true
    json(url).then(data => live && setSt({ data, url })).catch(e => live && setSt({ error: String(e.message || e), url }))
    return () => { live = false }
  }, [url])
  return st.url === url ? st : {}
}
