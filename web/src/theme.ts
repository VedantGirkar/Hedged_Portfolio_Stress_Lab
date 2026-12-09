/* Mirror's palette (light and dark) and the fixed chart grammar: one colour, width, dash and marker per meaning,
   the same in every UI and on every chart. Nothing else defines these. */

export type Mode = 'light' | 'dark'
export type Tokens = Record<string, string>

// sector colours (validated categorical slots), then grey for "Other"
const SECTORS = {
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#9aa0a6'],
  dark: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#80868d'],
}

export const TOKENS: Record<Mode, Tokens> = {
  light: {
    page: '#f4f5f7', card: '#ffffff', ink: '#15171c', muted: '#585e69', rule: '#dfe2e7', grid: '#eceef1',
    F: '#00808f', U: '#b4532a', B: '#a2a7af', N: '#6a4ce2', up: '#0b6b4a', down: '#e5675e', warn: '#946200',
  },
  dark: {
    page: '#1f2026', card: '#272830', ink: '#eef0f4', muted: '#a5aab4', rule: '#383a44', grid: '#2e3038',
    F: '#2fb3bd', U: '#e58050', B: '#6a717c', N: '#9887ef', up: '#7fe0b0', down: '#d4453b', warn: '#e6b94c',
  },
}
export const sectors = (m: Mode) => SECTORS[m]
// twelve sector colours (the 7 above + 5), validated as a set in light and dark: every sector its own plain colour
const SECTORS12 = {
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#a3a300', '#c026d3', '#0891b2', '#d92626', '#2f4fb5'],
  dark: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#a0a000', '#d946ef', '#22a8c8', '#ef4444', '#5b7be0'],
}
export const sectors12 = (m: Mode) => SECTORS12[m]

// a share t of the way from colour a to colour b
export function mix(a: string, b: string, t: number) {
  const p = (h: string) => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))
  const [x, y] = [p(a), p(b)]
  return '#' + x.map((v, i) => Math.round(v + (y[i] - v) * t).toString(16).padStart(2, '0')).join('')
}
// the other hedged strategies: the flagship's hue, 40% of the way to the chart surface
for (const m of ['light', 'dark'] as Mode[]) TOKENS[m].F2 = mix(TOKENS[m].F, TOKENS[m].card, 0.4)

export const SPY = 'SPY buy & hold'

// families: F the flagship hedged strategy, F2 the other hedged ones, U the unhedged twin (triggers, no puts),
// B the benchmark, N the optimisers and core-10 baselines
export type Fam = 'F' | 'F2' | 'U' | 'B' | 'N'
export const WIDTH: Record<Fam, number> = { F: 2.6, U: 2.0, B: 1.8, F2: 1.4, N: 1.2 }
export const DASH: Record<string, string> = {
  'Hedged: fixed puts': 'solid', 'Risk parity + triggers': 'solid', [SPY]: 'dot',
  'Hedged: fixed puts + delta hedge': 'dash', 'Hedged: fixed puts + gamma scalp': 'dashdot',
  'Hedged: regime puts': 'longdash', 'Hedged: long-dated puts': 'longdashdot',
  'Hedged: diagonal puts': '8px,3px,2px,3px', 'Hedged: long-dated puts + call overwrite': '12px,4px',
  'Hedged: sandbox': '2px,2px',
  'Equal weight': 'solid', 'Inverse vol': 'dash', 'Risk parity': 'dashdot', 'Min variance': 'longdash',
  HRP: 'longdashdot', 'Max Sharpe': '4px,2px', 'Core 10 buy & hold': '8px,3px,2px,3px', 'Core 10 monthly rebalance': '12px,4px',
}

export interface Who { full: string; trig: string }
export function fam(name: string, w: Who): Fam {
  if (name === w.full) return 'F'
  if (name === w.trig) return 'U'
  if (name === SPY) return 'B'
  return name.startsWith('Hedged') ? 'F2' : 'N'
}
// every strategy its own colour: the flagship teal and thickest, SPY dotted grey, the rest from six colours, then the
// same six again with a dash, then dash-dot. Fixed by name, so a strategy keeps its colour on every chart.
const CAT: Record<Mode, string[]> = {
  light: ['#257de0', '#f47230', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2'],
  dark: ['#338ced', '#e76624', '#d28e05', '#e24d8b', '#0aac23', '#9887ef'],
}
const ORDER = Object.keys(DASH)
export function lineOf(name: string, w: Who, T: Tokens) {
  const f = fam(name, w)
  if (f === 'F' || f === 'B') return { color: T[f], width: WIDTH[f], dash: f === 'B' ? 'dot' : 'solid' }
  const rest = ORDER.filter(k => k !== w.full && k !== SPY)
  let i = rest.indexOf(name)
  if (i < 0) i = rest.length + [...name].reduce((h, c) => h + c.charCodeAt(0), 0) % 6 // a strategy not in the list
  const mode: Mode = T.card === TOKENS.dark.card ? 'dark' : 'light'
  return { color: CAT[mode][i % 6], width: f === 'U' ? 2.0 : 1.4, dash: ['solid', 'dash', 'dashdot'][Math.floor(i / 6) % 3] }
}

// portfolio trigger glyphs, matched on the start of the trigger's name: defensive actions point down,
// releases point up or are open shapes
const TRIGGER_GLYPHS: [string, string, string][] = [
  ['drawdown', 'triangle-down', 'down'], ['re-entry', 'triangle-up', 'up'], ['VIX', 'diamond', 'warn'],
  ['20d vol', 'diamond-wide', 'warn'], ['calm again', 'diamond-open', 'warn'], ['3-day', 'x', 'down'],
  ['SPY <', 'triangle-down-open', 'down'],
]
export function triggerGlyph(trigger: string) {
  const g = TRIGGER_GLYPHS.find(([k]) => trigger.startsWith(k))
  return g ? { symbol: g[1], c: g[2] } : { symbol: 'circle', c: 'muted' }
}

// how each put position ended
export const OUTCOME: Record<string, { symbol: string; c: string }> = {
  rolled: { symbol: 'circle-open', c: 'N' }, monetised: { symbol: 'star', c: 'up' },
  'paid at expiry': { symbol: 'diamond', c: 'up' }, 'expired worthless': { symbol: 'x-thin', c: 'muted' },
  open: { symbol: 'circle-dot', c: 'F' },
}

// efficient-frontier markers
export const FRONTIER = { minvar: 'circle-open', maxsharpe: 'diamond-open', actual: 'star', spy: 'square' }

export function applyTheme(m: Mode) {
  const T = TOKENS[m]
  const r = document.documentElement
  r.dataset.theme = m
  for (const [k, v] of Object.entries(T)) r.style.setProperty(`--${k}`, v)
}
