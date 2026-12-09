/* Number and date formats, written the way app.py writes them. */
const isNum = (x: unknown): x is number => typeof x === 'number' && isFinite(x)
// x.toFixed rounds the exact value of x, as Python's format does; x * 100 first would round 0.965 up to 97%
const pctDigits = (x: number, d: number) => (+Math.abs(x).toFixed(d + 2) * 100).toFixed(d)
export const pct = (x: number | null | undefined, sign = true, d = 1) =>
  !isNum(x) ? '–' : (x < 0 || Object.is(x, -0) ? '−' : sign ? '+' : '') + pctDigits(x, d) + '%' // like Python's {:+.1%}: zero is +0.0%
export const money = (x: number | null | undefined, d = 0) =>
  !isNum(x) ? '–' : (x < 0 ? '−$' : '$') + Math.abs(x).toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d })
export const millions = (x: number) => `$${(x / 1e6).toFixed(2)}M`
export const fixed = (x: number | null | undefined, d = 2) => (!isNum(x) ? '–' : (x < 0 ? '−' : '') + Math.abs(x).toFixed(d))
const M = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
// 2 January 2018
export const longDate = (s: string) => { const [y, m, d] = s.split('-').map(Number); return `${d} ${M[m - 1]} ${y}` }
// 02 Jan 2018
export const shortDate = (s: string) => { const [y, m, d] = s.split('-'); return `${d} ${M[+m - 1].slice(0, 3)} ${y}` }
export const monthYear = (s: string) => { const [y, m] = s.split('-'); return `${M[+m - 1].slice(0, 3)} ${y}` }
