/* Market data: any cached price series, VIX, the T-bill rate, price coverage and the config file, as on the old tab. */
import { useMemo, useState } from 'react'
import { Chart, useLook } from '../chart'
import { useData } from '../api'
import { Pick, Table, type Panel } from '../parts'

export function useMarket(active: boolean): { panels?: Panel[]; error?: string } {
  const { data: M, error } = useData(active ? '/api/market' : null)
  const panels = useMemo(() => {
    if (!M) return undefined
    if (!M.tickers.length) return [{ id: 'market', title: 'Market data', span: 12 as const, body: <p className="note">No market data cached yet. Run <code>uv run data.py</code>, then reload.</p> }]
    const out: Panel[] = [
      { id: 'market', title: 'Prices', span: 12, time: true, body: <Prices M={M} /> },
      { id: 'vix', title: 'VIX', span: 6, time: true, body: M.vix ? <Line x={M.vix.dates} y={M.vix.y} /> : <p className="note">No VIX cached.</p> },
      { id: 'tbill', title: '3-month T-bill rate (%)', span: 6, time: true, body: <Line x={M.rf.dates} y={M.rf.y} /> },
    ]
    if (M.coverage) out.push({ id: 'coverage', title: 'Price coverage', span: 12, lede: `${M.coverage.ok} of ${M.coverage.n} index members since the start date have full price history. Gaps:`,
      body: <Table max={420} head={M.coverage.cols} rows={M.coverage.rows} /> })
    out.push({ id: 'config', title: 'Settings from config.toml', span: 12, body: <pre className="code">{M.config}</pre> })
    return out
  }, [M])
  return { panels, error }
}

function Prices({ M }: { M: any }) {
  const T = useLook().T
  const [t, setT] = useState(M.tickers.includes('SPY') ? 'SPY' : M.tickers[0])
  const [col, setCol] = useState('adj_close')
  const { data: P } = useData(`/api/market/${encodeURIComponent(t)}`)
  return <>
    <div className="tools"><Pick label="Ticker" value={t} options={M.tickers} onChange={setT} />
      <Pick label="Series" value={col} options={['adj_close', 'close']} onChange={setCol} fmt={v => (v === 'adj_close' ? 'Total return (dividends in)' : 'Price (split-adjusted only)')} /></div>
    {P && <Chart height={380} time data={[{ type: 'scatter', mode: 'lines', x: P.dates, y: P[col], name: t, line: { color: T.F, width: 1.6 } }]} layout={{ showlegend: false }} />}
  </>
}

function Line({ x, y }: { x: string[]; y: number[] }) {
  const T = useLook().T
  return <Chart height={300} time data={[{ type: 'scatter', mode: 'lines', x, y, line: { color: T.N, width: 1.2 } }]} layout={{ showlegend: false }} />
}
