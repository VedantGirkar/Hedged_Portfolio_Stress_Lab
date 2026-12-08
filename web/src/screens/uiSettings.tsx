/* The part of Settings that picks the interface: Desk, Workspace or Classic (the Streamlit app). */
import { CLASSIC_URL, type UI } from '../sections'
import type { Panel } from '../parts'

const CHOICES: [UI, string, string][] = [
  ['desk', 'Desk', 'Every panel on one screen, one crosshair across all time charts, ⌘K to jump anywhere.'],
  ['workspace', 'Workspace', 'Being built. Sidebar, filter chips, cards that expand, an inspector for definitions.'],
  ['classic', 'Classic', 'The original Streamlit dashboard, unchanged.'],
]

export function uiPanel(ui: UI, setUi: (u: UI) => void): Panel {
  return {
    id: 'interface', title: 'Interface', span: 12,
    lede: 'Pick how the dashboard looks. Every interface shows the same numbers from the same runs.',
    body: (
      <div className="ui-choice" role="radiogroup" aria-label="Interface">
        {CHOICES.map(([k, name, line]) => (
          <button key={k} type="button" role="radio" aria-checked={ui === k} className={ui === k ? 'on' : ''} disabled={k === 'workspace'}
            onClick={() => (k === 'classic' ? (location.href = CLASSIC_URL) : setUi(k))}>
            <b>{name}</b><span>{line}</span>
          </button>
        ))}
      </div>
    ),
  }
}
