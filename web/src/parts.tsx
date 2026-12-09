/* Pieces every screen uses, laid out by whichever UI shows them (Desk or Workspace). */
import type { ReactNode } from 'react'

// One chart or table with its words. span: columns of a 12-column grid the panel wants on a wide screen.
export interface Panel {
  id: string
  title: string
  lede?: ReactNode
  note?: ReactNode
  span?: 12 | 8 | 6 | 4
  tools?: ReactNode
  body: ReactNode
  time?: boolean // a chart over dates: shares the crosshair
}

export function Table({ head, rows, num = [], max, onRow, picked }: { head: ReactNode[]; rows: ReactNode[][]; num?: number[]; max?: number; onRow?: (i: number) => void; picked?: (i: number) => boolean }) {
  const n = new Set(num)
  return (
    <div className="tbl-wrap" style={max ? { maxHeight: max } : undefined}>
      <table className="tbl">
        {head.length > 0 && <thead><tr>{head.map((h, i) => <th key={i} className={n.has(i) ? 'num' : ''}>{h}</th>)}</tr></thead>}
        <tbody>{rows.map((r, i) => <tr key={i} className={`${onRow ? 'pickable' : ''}${picked?.(i) ? ' picked' : ''}`} onClick={onRow ? () => onRow(i) : undefined}
          tabIndex={onRow ? 0 : undefined} onKeyDown={onRow ? e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onRow(i) } } : undefined}>
          {r.map((c, j) => <td key={j} className={n.has(j) ? 'num' : ''}>{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

export function Pick({ label, value, options, onChange, fmt }: { label: string; value: string; options: string[]; onChange: (v: string) => void; fmt?: (v: string) => string }) {
  return (
    <label className="pick">
      <span>{label}</span>
      <select value={value} onChange={e => onChange(e.target.value)}>
        {options.map(o => <option key={o} value={o}>{fmt ? fmt(o) : o}</option>)}
      </select>
    </label>
  )
}

// a picker shown as a row of buttons (wraps onto more lines when long), instead of a dropdown
export function Chips({ label, value, options, onChange, fmt }: { label: string; value: string; options: string[]; onChange: (v: string) => void; fmt?: (v: string) => string }) {
  return (
    <div className="chips" role="radiogroup" aria-label={label}>
      <span className="muted">{label}</span>
      {options.map(o => <button key={o} type="button" role="radio" aria-checked={o === value} className={o === value ? 'chip on' : 'chip'} onClick={() => onChange(o)}>{fmt ? fmt(o) : o}</button>)}
    </div>
  )
}

export function Toggle({ label, on, set }: { label: string; on: boolean; set: (v: boolean) => void }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={on} onChange={e => set(e.target.checked)} />
      <span>{label}</span>
    </label>
  )
}

// a signed number coloured by sign (text shades of the gain / loss colours)
export const Signed = ({ v, text }: { v: number | null; text: string }) => <span className={v == null ? '' : v >= 0 ? 'up' : 'down'}>{text}</span>
