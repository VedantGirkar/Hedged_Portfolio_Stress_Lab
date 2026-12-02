"""Phase 7 — hedging (PLAN.md §1, §6, §16).

    uv run hedging.py   # hedge log summary, premium budget check, hedged vs unhedged, comparison variants (~3 min)

Puts only, model-priced with options.py (European Black-Scholes, fitted smile). Three layers:
    base      SPY put 10% OTM on 100% of beta-adjusted equity exposure, bought at every monthly rebalance into the
              next monthly expiry (the old one is sold the same day: the roll)
    top-up    SPY 95/90 put spread on 50% of exposure when a portfolio trigger fires, expiry after next; not rolled
    stock     95/85 put spread on the full position for a holding with weight >= 7% and at-risk score >= 0.25,
              checked at each monthly rebalance
Optional call overwrite (`overwrite_ratio` > 0; comparison variant "Call overwrite", on long-dated puts):
    overwrite  at each monthly rebalance, for every holding at >= overwrite_min_weight: sell the next-monthly call
              nearest overwrite_delta (~0.25) and buy one overwrite_cap (10%) higher (a call spread, so the short
              gamma and the loss in a rally are capped) on overwrite_ratio of the shares, whole contracts. The
              credit counts against the premium budget (it pays for puts). Bought back: at the roll; if the stock
              is within overwrite_pin_band of the short strike with overwrite_pin_days or fewer left (pin risk);
              if a trim or sale leaves fewer shares than the calls cover. Bid-ask: overwrite_half_spread of premium
              per side (real 103–115% stock calls, DoltHub 2020–26: median bid-ask 23% of mid), not half_spread.
    shortcut: European, cash-settled at expiry (no early assignment before ex-dividend dates).
Any long put more than 10% in the money is sold and a new one bought at the layer's moneyness (same expiry).
Budget: rolling 12-month premium + costs <= 3% of total value on the purchase day (single stocks <= 1%); payoffs
do not refill it. Top-ups and stock spreads leave room for the next base roll, so the base layer is cut last.
Strikes and spots are traded prices (options.spot), not the dividend-adjusted closes the stock engine uses.

Comparison variants (VARIANTS) change a few [hedging] settings: the old design, a collar (short calls fund the
base puts), sector ETF puts, the base sized by delta or delta-gamma instead of notional, more sensitive
triggers, and the call overwrite.

Optional SPY overlay (`overlay`; backtest.FULL_STRATEGIES runs both as strategies of their own), traded at each
close when it is more than its band (delta_band / gamma_band) of the stock value away from its target:
    delta   delta hedging: SPY shares keep the whole book's market exposure (beta-adjusted stocks + SPY puts' delta
            + the shares) at delta_target × the stocks' beta-adjusted exposure
    gamma   gamma scalping: SPY shares undo the drift of the SPY puts' delta since each was bought (buy SPY as the
            puts gain delta in a fall, sell as they lose it), banking the swings; stock exposure is left alone

Regime puts (`regime = true`; backtest.FULL_STRATEGIES "Hedged: regime puts"): at each monthly roll the base layer
is reshaped by the market regime, read on the decision day's close (REGIMES):
    down      SPY below its regime_dma-day average by more than regime_band: the plain base put (as fixed puts)
    sideways  SPY within ±regime_band of the average: base put + a 105% call sold on the same shares (collar)
    up fear   SPY above the band and VIX > regime_vix: collar, as sideways (puts are dear, the call pays for them)
    up calm   SPY above the band, VIX <= regime_vix: a 90/80 put spread on half the exposure (cheap, lighter cover)
Top-ups and single-stock spreads are unchanged.
shortcut: the regime is read once a month at the roll, with no confirmation days; that is the only whipsaw filter.

Custom base legs (`base_legs`, or `sandbox_legs` when `use_sandbox`: the Options Sandbox's saved strategy) replace
the base put: each leg [sign, kind, moneyness, months, ratio] is its own SPY position (+1 bought, -1 sold; put or
call; strike = moneyness × spot; the n-th monthly expiry; ratio × base_ratio × beta-adjusted exposure). A leg is
bought at a monthly rebalance when it has no open position and is sold at the rebalance when its days left fall to
roll_at = min(roll_left, half its life), so a 6-month put is held ~3 months, skipping its steepest decay.
shortcut: a leg keeps the size it was bought at until it rolls (exposure drift between rolls is not re-hedged).
"""
import numpy as np
import pandas as pd

import data
import options
import portfolio

H, COSTS = data.CFG["hedging"], data.CFG["costs"]
TOPUP_TRIGGERS = ("3-day", "drawdown", "VIX", "20d vol", "SPY <")  # portfolio trigger onsets that buy a top-up spread
LOG_COLS = ["date", "id", "layer", "ticker", "action", "contracts", "strike", "short", "expiry", "price", "cash", "cost",
            "budget_used"]
SECTOR_ETF = {"Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV", "Energy": "XLE",
              "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Industrials": "XLI", "Materials": "XLB",
              "Utilities": "XLU", "Real Estate": "XLRE", "Communication Services": "XLC"}
VARIANTS = {  # setting overrides on top of [hedging]; "Hedged: fixed puts" is the defaults
    "Old design": {"base_ratio": 0.0, "topup_strikes": [0.95], "topup_ratio": 1.0, "stock_min_weight": 0.0,
                   "stock_top": 0.2, "stock_strikes": [0.95]},
    "Collar": {"collar_call": 1.05},
    "Sector ETF puts": {"sector_near": 0.25},
    "Delta sizing": {"sizing": "delta"},
    "Delta-gamma sizing": {"sizing": "delta_gamma"},
    "Sensitive triggers": {"triggers": {"port_3d": -0.03, "drawdown": -0.07, "vix": 25, "rv_ratio": 1.5,
                                        "cooldown": 3, "spy_dma": 200}},
    # long-dated puts partly paid for by capped calls on the 7%+ holdings; rejected 2026-12-02 (PLAN.md)
    "Call overwrite": {"base_legs": [[1, "put", 0.90, 6, 1.0]], "overwrite_ratio": 0.5},
}
REGIMES = {"down": {}, "sideways": {"collar_call": 1.05}, "up fear": {"collar_call": 1.05},
           "up calm": {"base_ratio": 0.5, "base_strikes": [0.90, 0.80]}}  # base-layer overrides per regime


def legs_of(h):
    """The custom base legs in use ([] = the classic base put)."""
    return h.get("sandbox_legs", []) if h.get("use_sandbox") else h["base_legs"]


def roll_at(months, h):
    """Days left at which a leg of `months` is rolled: roll_left, but never before half its life."""
    return min(h["roll_left"], months * 30.4 / 2)


def regime(spy, vix_close, h):
    """Market regime from SPY closes up to the decision day (a Series) and that day's VIX close. -> REGIMES key."""
    gap = spy.iloc[-1] / spy.iloc[-h["regime_dma"]:].mean() - 1
    if gap < -h["regime_band"]:
        return "down"
    if gap <= h["regime_band"]:
        return "sideways"
    return "up fear" if vix_close > h["regime_vix"] else "up calm"


# ---------- calendar, sizing, costs ----------

def expiries(days):
    """Monthly expiries: 3rd Friday, or the trading day before it when that Friday is a holiday. Past the last
    trading day the Friday is kept."""
    fridays = pd.date_range(days[0], days[-1] + pd.Timedelta(days=400), freq="WOM-3FRI")  # room for 12-month legs
    return pd.DatetimeIndex([days[days <= f][-1] if f <= days[-1] else f for f in fridays])


def expiry_after(exps, d, n=1):
    """The n-th monthly expiry with more than roll_dte days left after d (n=2: 'expiry after next')."""
    return exps[(exps - d).days > H["roll_dte"]][n - 1]


def contracts(shares, cost_per_contract, room):
    """Whole contracts of 100 shares, rounded down, cut to what the budget room pays for (a credit is never cut)."""
    n = np.floor(shares / 100)
    if cost_per_contract > 0:
        n = min(n, np.floor(max(room, 0.0) / cost_per_contract))
    return int(max(n, 0))


def half_spread(price, vix_close, pct=None):
    """Half the bid-ask per share and leg: a share of premium (pct, default half_spread), wider by
    half_spread_stress / half_spread when VIX is above costs.stress_vix."""
    pct = H["half_spread"] if pct is None else pct
    if vix_close > COSTS["stress_vix"]:
        pct *= H["half_spread_stress"] / H["half_spread"]
    return np.maximum(np.asarray(price) * pct, H["min_spread"])


def overwrite_strike(m, target):
    """Moneyness (strike / spot) of the call whose delta is nearest `target`, from a mark over a strike grid."""
    return float(m["strike_grid"][np.abs(np.asarray(m["delta"]) - target).argmin()])


def signs(strikes):
    """+1 long put, -1 the short put of a spread."""
    return np.array([1.0, -1.0][:len(strikes)])


def mark(ticker, d, strikes, expiry, kind="put"):
    """Per-share model prices and Greeks of options at `strikes` (traded units) on close d. On expiry: intrinsic."""
    S, K = options.spot(ticker, d), np.asarray(strikes, float)
    days = (expiry - d).days
    if days <= 0:
        z = np.zeros_like(K)
        itm = (K > S) if kind == "put" else (S > K)
        return {"spot": S, "price": np.maximum(K - S if kind == "put" else S - K, 0.0), "vol": z,
                "delta": np.where(itm, -1.0 if kind == "put" else 1.0, 0.0), "gamma": z, "vega": z, "theta": z}
    return options.price(ticker, d, K / S, days, kind)


def base_shares(exposure, m, h):
    """Underlying shares of the base put. notional: ratio × exposure ÷ spot. delta: the puts' dollar delta matches
    ratio × exposure. delta_gamma: their gain on a `shock` fall (delta + ½ gamma) matches the stocks' loss."""
    S, dl, g = m["spot"], abs(float(m["delta"][0])), float(m["gamma"][0])
    if h["sizing"] == "delta":
        return h["base_ratio"] * exposure / (dl * S)
    if h["sizing"] == "delta_gamma":
        k = h["shock"]
        return h["base_ratio"] * exposure * k / (dl * S * k + 0.5 * g * (S * k) ** 2)
    return h["base_ratio"] * exposure / S


# ---------- signals (read on the decision day's close) ----------

def betas(px, d, names):
    """252d beta vs SPY of each name, daily returns up to d."""
    r = px.loc[:d, list(names) + ["SPY"]].iloc[-(H["beta_window"] + 1):].pct_change().iloc[1:]
    m = r.pop("SPY")
    v = m.var()
    return r.apply(lambda s: s.cov(m) / v) if v > 0 else pd.Series(np.nan, index=r.columns)  # flat SPY: no beta


def at_risk(px, d, universe_names, held):
    """At-risk score per holding: average of 4 z-scores. Beta, 20d/252d vol ratio and the distance below the 50DMA
    are z-scored vs the universe; share of portfolio variance (parametric VaR share) only exists for names held,
    so it is z-scored across the holdings. held: weights. Earnings in window: no source yet."""
    names = [t for t in universe_names if t in px.columns and px.loc[:d, t].iloc[-253:].notna().all()]
    w = px.loc[:d, names].iloc[-253:]
    r = w.pct_change().iloc[1:]
    z = lambda s: (s - s.mean()) / s.std()
    uni = z(betas(px, d, names)) + z(r.iloc[-20:].std() / r.std()) + z(1 - w.iloc[-1] / w.iloc[-50:].mean())
    h = [t for t in held.index if t in uni.index]
    rc = portfolio.risk_contributions(held[h], portfolio.covariance(portfolio.returns_window(px, d, h)))
    return (uni[h] + z(rc)) / 4


def priced(ticker, d):
    """True if `ticker` has a year of prices before d (sector ETFs start later: XLC 2018-06, XLRE 2015-10)."""
    try:
        return options.frame(ticker).index[0] <= d - pd.Timedelta(days=365)
    except KeyError:
        return False


# ---------- the book ----------

def keeper(days, px, unis, tlog, vix, cfg=None, sectors_at=None):
    """Hedge book for backtest.run(hedge=...). px: adj_close of every universe name + SPY (ffilled), unis:
    {asof: universe table}, tlog: the trigger log that this variant's trigger_keeper writes (read for top-ups),
    cfg: [hedging] overrides (VARIANTS), sectors_at: d -> sectors (needed for sector ETF puts).
    -> (mark(d) -> (cash, book value), trade(d, cash, values, rebalance) -> (cash, book value), out).
    mark runs before the day's stock trades (settles expiries, applies splits, marks to close d); trade after them
    (rolls, monetises, buys). out holds the hedge log, the daily book per position and the daily budget.
    A position is a long put, a put spread (long + short put) or a short call (collar), all on one underlying."""
    h = H | (cfg or {})
    exps = expiries(days)
    s = {"pos": [], "spent": [], "blocked": False, "base_cost": 0.0, "id": 0, "q": 0.0,  # q: overlay SPY shares
         "regime": None}  # regime: set at each roll when h["regime"] is on
    out = {"log": [], "book": [], "daily": [], "state": s}  # state: saved and restored for stress runs

    def spent(d, layer=None):
        return sum(a for t, lay, a in s["spent"] if t > d - pd.Timedelta(days=365) and layer in (None, lay))

    def note(d, p, action, n, price, cash, cost, total):
        out["log"].append({"date": d, "id": p["id"], "layer": p["layer"], "ticker": p["ticker"], "action": action, "contracts": n,
                           "strike": p["strikes"][0], "short": p["strikes"][1] if len(p["strikes"]) > 1 else np.nan,
                           "expiry": p["expiry"], "price": price, "cash": cash, "cost": cost,
                           "budget_used": spent(d) / total if total else np.nan})

    def value(p, m):
        return p["shares"] * float(p["sg"] @ m["price"])

    def close(d, p, action, total):
        """Trade out at model price less the half-spread on each leg, plus commission. -> cash received. A position
        whose value is no more than the cost of closing it is left to expire (flagged `left`, no longer open)."""
        m = p["m"]
        mid = float(p["sg"] @ m["price"])
        cost = p["shares"] * half_spread(m["price"], vix[d], p.get("spread")).sum() + p["n"] * len(p["strikes"]) * h["commission"]
        if abs(mid) * p["shares"] <= cost:
            p["left"] = True
            return 0.0
        cash = p["shares"] * mid - cost
        s["pos"].remove(p)
        note(d, p, action, p["n"], mid, cash, cost, total)
        return cash

    def buy(d, layer, ticker, mny, expiry, shares, room, total, action="Buy", kind="put", sg=None, tag=None, spread=None):
        """Open a put (one moneyness), put spread (two) or, with sg=[-1], a short call on `shares` of underlying
        (or shares(mark) for Greek-based sizing), cut to the budget room. -> cash paid (negative: a credit)."""
        m = mark(ticker, d, np.array(mny) * options.spot(ticker, d), expiry, kind)
        sg = signs(mny) if sg is None else np.array(sg, float)
        mid = float(sg @ m["price"])
        per_share = mid + half_spread(m["price"], vix[d], spread).sum()
        shares = shares(m) if callable(shares) else shares
        if layer == "overwrite" and per_share >= 0:  # bid-ask eats the whole credit: not worth the risk
            return 0.0
        n = contracts(shares, 100 * per_share + len(mny) * h["commission"], room)
        if n == 0:
            return 0.0
        s["id"] += 1
        p = {"id": s["id"], "layer": layer, "ticker": ticker, "strikes": list(m["spot"] * np.array(mny)), "sg": sg,
             "kind": kind, "expiry": expiry, "n": n, "shares": 100.0 * n, "opened": d, "m": m,
             "d0": float(sg @ m["delta"]), "spread": spread} | (tag or {})  # d0: delta per share when bought (gamma overlay)
        cost = p["shares"] * (per_share - mid) + n * len(mny) * h["commission"]
        paid = p["shares"] * mid + cost
        s["pos"].append(p)
        s["spent"].append((d, layer, paid))
        note(d, p, action, n, mid, -paid, cost, total)
        return paid

    def is_open(layer, ticker=None):
        return any(p["layer"] == layer and ticker in (None, p["ticker"]) and not p.get("left") for p in s["pos"])

    def mark_book(d):
        """Settle what expires today at intrinsic, apply splits, mark the rest to close d. -> (cash, book)."""
        cash = 0.0
        for p in list(s["pos"]):
            sp = options.frame(p["ticker"])["splits"].get(d, 0.0)
            if sp > 0:  # strikes and contracts adjust with the stock
                p["strikes"], p["shares"] = [k / sp for k in p["strikes"]], p["shares"] * sp
            p["m"] = mark(p["ticker"], d, p["strikes"], p["expiry"], p["kind"])
            if d >= p["expiry"]:
                v = value(p, p["m"])
                s["pos"].remove(p)
                note(d, p, "Expire", p["n"], v / p["shares"], v, 0.0, None)
                cash += v
        return cash, sum(value(p, p["m"]) for p in s["pos"]) + s["q"] * px.at[d, "SPY"]

    def overlay(d, prev, held, exposure, cash):
        """SPY shares for the delta / gamma overlay, valued on adj_close (dividends included). -> cash flow, shares
        traded. shortcut: reads the close it trades at (a market-on-close hedge); a one-day lag would cost a little.
        Buys are capped at the cash on hand (no borrowing); shorts' proceeds stay in cash."""
        S = px.at[d, "SPY"]
        spy = [p for p in s["pos"] if p["ticker"] == "SPY"]
        dollar = lambda p, dl: p["shares"] * dl * p["m"]["spot"]  # traded-price dollars ~ adj dollars for SPY
        if h["overlay"] == "delta":
            puts = sum(dollar(p, float(p["sg"] @ p["m"]["delta"])) for p in spy)
            want = (h["delta_target"] * exposure - exposure - puts) / S
        else:
            want = sum(dollar(p, p.get("d0", float(p["sg"] @ p["m"]["delta"])) - float(p["sg"] @ p["m"]["delta"]))
                       for p in spy) / S
        trade_ = want - s["q"]
        if abs(trade_) * S <= h[f"{h['overlay']}_band"] * held.sum():
            return 0.0, 0.0
        if trade_ > 0:
            trade_ = min(trade_, max(cash, 0.0) / S)
        bps = COSTS["slippage_bps_stress"] if vix[d] > COSTS["stress_vix"] else COSTS["slippage_bps"]
        s["q"] += trade_
        return -trade_ * S - abs(trade_) * S * bps / 1e4, trade_

    def trade(d, cash, values, rebalance):
        i = days.get_loc(d)
        prev = days[i - 1] if i else d  # decision day: signals use its close
        book = sum(value(p, p["m"]) for p in s["pos"]) + s["q"] * px.at[d, "SPY"]
        total = cash + values.sum() + book
        flow = 0.0
        held = values[values > 0]
        nxt = expiry_after(exps, d)
        exposure = None

        # 1. closes: stock puts on names sold, the roll, monetisation (long puts only)
        rebuy = []
        for p in [p for p in s["pos"] if not p.get("left")]:
            if p["layer"] in ("stock", "overwrite") and p["ticker"] not in held.index:
                flow += close(d, p, "Close (stock sold)", total)
            elif p["layer"] == "overwrite" and p["shares"] > held[p["ticker"]] / options.spot(p["ticker"], d):
                flow += close(d, p, "Close (stock trimmed)", total)  # never short more calls than shares held
            elif p["layer"] == "overwrite" and (p["expiry"] - d).days <= h["overwrite_pin_days"] \
                    and options.spot(p["ticker"], prev) >= p["strikes"][0] * (1 - h["overwrite_pin_band"]):
                flow += close(d, p, "Close (pin risk)", total)
            elif rebalance and (p["expiry"] < nxt or (p["expiry"] - d).days <= p.get("roll_at", -1)):
                flow += close(d, p, "Roll" if p["layer"] != "top-up" else "Close (roll date)", total)
            elif p["kind"] == "put" and p["sg"][0] > 0 \
                    and p["strikes"][0] > options.spot(p["ticker"], prev) * (1 + h["monetise"]):
                flow += close(d, p, "Monetise", total)  # decided on prev's close
                rebuy.append(p)

        # 2. reserve floor: below it between resets -> no new hedges until the next monthly reset
        # shortcut: the floor reads all cash, including the drawdown de-risk cash, so it rarely binds while de-risked
        s["blocked"] = (s["blocked"] and not rebalance) or (cash + flow) / total < h["reserve_floor"]
        if len(held) and (not s["blocked"] or h["overlay"] != "none"):
            beta = betas(px, prev, held.index)
            exposure = float((held * beta.reindex(held.index).fillna(1.0)).sum())
        if not s["blocked"] and len(held):
            spy = options.spot("SPY", d)
            room = h["budget"] * total - spent(d)

            # 3a. call overwrite first: its credits fund this month's puts
            if rebalance and h["overwrite_ratio"] > 0:
                for t in held.index[held / total >= h["overwrite_min_weight"]]:
                    if is_open("overwrite", t):
                        continue
                    grid = np.linspace(1.0, 1.5, 51)
                    m = options.price(t, d, grid, (nxt - d).days, "call") | {"strike_grid": grid}
                    k = overwrite_strike(m, h["overwrite_delta"])
                    paid = buy(d, "overwrite", t, [k, k * (1 + h["overwrite_cap"])], nxt,
                               h["overwrite_ratio"] * held[t] / options.spot(t, d), room, total, kind="call",
                               sg=[-1.0, 1.0], spread=h["overwrite_half_spread"])
                    flow, room = flow - paid, room - paid

            # 3. buys, base first: top-ups and stock spreads leave room for the next base roll
            if h["regime"] and rebalance:
                s["regime"] = regime(px.loc[:prev, "SPY"], vix[prev], h)
            hb = h | REGIMES.get(s["regime"], {}) if h["regime"] else h  # base-layer settings this month
            legs = legs_of(h)
            if rebalance and legs:
                s["base_cost"] = 0.0  # what this month's leg purchases cost (room kept for the next roll)
            for i, (sg_, kind, mny, months, ratio) in enumerate(legs if hb["base_ratio"] > 0 else []):
                if any(p.get("leg") == i and not p.get("left") for p in s["pos"]):
                    continue
                old = next((p for p in rebuy if p.get("leg") == i), None)
                if rebalance or old:
                    exp = old["expiry"] if old else expiry_after(exps, d, int(months))
                    paid = buy(d, "base", "SPY", [mny], exp, ratio * hb["base_ratio"] * exposure / spy, room, total,
                               "Rebuy" if old else "Buy", kind=kind, sg=[float(sg_)],
                               tag={"leg": i, "roll_at": roll_at(months, h)})
                    flow, room = flow - paid, room - paid
                    if rebalance:
                        s["base_cost"] += paid
            if not legs and hb["base_ratio"] > 0 and (rebalance or any(p["layer"] == "base" for p in rebuy)):
                exp = next((p["expiry"] for p in rebuy if p["layer"] == "base"), nxt)
                paid = buy(d, "base", "SPY", hb.get("base_strikes", [hb["base_moneyness"]]), exp,
                           lambda m: base_shares(exposure, m, hb), room, total, "Buy" if rebalance else "Rebuy")
                flow, room = flow - paid, room - paid
                if rebalance:
                    s["base_cost"] = paid
                    if paid > 0 and hb["collar_call"] > 0:  # collar: sell calls on the same shares to fund the puts
                        credit = buy(d, "collar", "SPY", [hb["collar_call"]], exp, s["pos"][-1]["shares"], room, total,
                                     kind="call", sg=[-1.0])
                        flow, room = flow - credit, room - credit
            free = room - (0.0 if rebalance else s["base_cost"])  # after a roll the base is paid for this month

            stock_room = min(free, h["stock_budget"] * total - spent(d, "stock") - spent(d, "sector"))
            want = [p["ticker"] for p in rebuy if p["layer"] == "stock"]
            if rebalance:
                big = held[held / total >= h["stock_min_weight"]]
                if len(big):
                    uni = unis[max(a for a in unis if a <= d)]["ticker"].tolist()
                    score = at_risk(px, prev, uni, held / total).reindex(big.index)
                    pick = (score.rank(pct=True, ascending=False) <= h["stock_top"]) if h["stock_top"] > 0 \
                        else score >= h["stock_min_score"]  # old design: top share of holdings; now: absolute score
                    want += list(score.index[pick])
            for t in dict.fromkeys(want):
                if is_open("stock", t):
                    continue
                exp = next((p["expiry"] for p in rebuy if p["ticker"] == t), nxt)
                paid = buy(d, "stock", t, h["stock_strikes"], exp, held[t] / options.spot(t, d), stock_room, total,
                           "Buy" if t not in [p["ticker"] for p in rebuy] else "Rebuy")
                flow, free, stock_room = flow - paid, free - paid, stock_room - paid

            if rebalance and h["sector_near"] > 0:  # sector ETF puts: sectors near the cap, from the same slice
                sec = held.groupby(sectors_at(prev).reindex(held.index).fillna("Unknown")).sum()
                for name, v in sec[sec / total >= h["sector_near"]].items():
                    etf = SECTOR_ETF.get(name)
                    if etf and priced(etf, d) and not is_open("sector", etf):
                        paid = buy(d, "sector", etf, h["stock_strikes"], nxt, v / options.spot(etf, d), stock_room, total)
                        flow, free, stock_room = flow - paid, free - paid, stock_room - paid

            fired = [e for e in tlog if e["fill"] == d and e["level"] == "Portfolio"
                     and e["trigger"].startswith(TOPUP_TRIGGERS)]
            old = next((p for p in rebuy if p["layer"] == "top-up"), None)
            if (fired or old) and not is_open("top-up"):
                exp = old["expiry"] if old else expiry_after(exps, d, 2)
                flow -= buy(d, "top-up", "SPY", h["topup_strikes"], exp, h["topup_ratio"] * exposure / spy, free,
                            total, "Rebuy" if old else "Buy")

        ov_flow = ov_traded = 0.0
        if h["overlay"] != "none" and len(held):  # 4. SPY overlay, after the options so it sees today's book
            ov_flow, ov_traded = overlay(d, prev, held, exposure, cash + flow)
            flow += ov_flow

        book = 0.0
        for p in s["pos"]:
            m, sg = p["m"], p["sg"]
            v = value(p, m)
            book += v
            out["book"].append({"date": d, "id": p["id"], "layer": p["layer"], "ticker": p["ticker"], "kind": p["kind"],
                                "sign": sg[0], "strike": p["strikes"][0],
                                "short": p["strikes"][1] if len(sg) > 1 else np.nan,
                                "expiry": p["expiry"], "contracts": p["n"], "shares": p["shares"], "spot": m["spot"],
                                "vol": m["vol"][0], "short_vol": m["vol"][1] if len(sg) > 1 else np.nan,
                                "value": v, "delta": p["shares"] * float(sg @ m["delta"]) * m["spot"],
                                "gamma": p["shares"] * float(sg @ m["gamma"]),
                                "vega": p["shares"] * float(sg @ m["vega"]) / 100,
                                "theta": p["shares"] * float(sg @ m["theta"]) / 365})
        ov = s["q"] * px.at[d, "SPY"]
        out["daily"].append({"date": d, "book": book, "spent_12m": spent(d),
                             "total": cash + flow + values.sum() + book + ov, "cash": cash + flow,
                             "blocked": s["blocked"], "overlay_shares": s["q"], "overlay_value": ov,
                             "overlay_flow": ov_flow, "overlay_traded": ov_traded, "regime": s["regime"]})
        return flow, book + ov

    return mark_book, trade, out


def frames(out):
    """The keeper's lists as DataFrames: (log, book, daily)."""
    log = pd.DataFrame(out["log"], columns=LOG_COLS)
    book = pd.DataFrame(out["book"])
    daily = pd.DataFrame(out["daily"]).set_index("date")
    return log, book, daily


def summary(log, daily, nav):
    """Premium paid (net of call credits), payoffs received, net hedge P&L (option cash flows + book value at the
    end, plus the SPY overlay's), and both per year as a share of average value."""
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    paid = -log.loc[log["cash"] < 0, "cash"].sum()
    got = log.loc[log["cash"] > 0, "cash"].sum()
    ov = daily["overlay_flow"].sum() + daily["overlay_value"].iloc[-1] if "overlay_flow" in daily else 0.0
    pnl = log["cash"].sum() + daily["book"].iloc[-1] + ov
    return {"premium paid": paid, "received": got, "costs": log["cost"].sum(), "hedge P&L": pnl, "overlay P&L": ov,
            "cost / yr of avg value": paid / nav.mean() / years, "P&L / yr of avg value": pnl / nav.mean() / years}


def overwrite_summary(log, book, nav):
    """Call overwrite layer: credit taken, cash paid to buy back or settle, net P&L (cash + open value), each per
    year of average value; and its short gamma as dollars lost per 1% stock move squared (½·Γ·(1%·S)²·...) on days
    with <= 10 days left. -> dict (empty layer: zeros)."""
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    lg = log[log["layer"] == "overwrite"]
    bk = book[book["layer"] == "overwrite"] if len(book) else book
    credit = lg.loc[lg["cash"] > 0, "cash"].sum()
    paid = -lg.loc[lg["cash"] < 0, "cash"].sum()
    end = bk.loc[bk["date"] == book["date"].max(), "value"].sum() if len(bk) else 0.0
    late = bk[(bk["expiry"] - bk["date"]).dt.days <= 10] if len(bk) else bk
    # dollar loss on a 1% move from gamma alone: ½·Γ·(0.01·S)² per position, summed per day
    g1 = (0.5 * late["gamma"] * (0.01 * late["spot"]) ** 2).groupby(late["date"]).sum() if len(late) else pd.Series([0.0])
    avg = nav.mean()
    return {"positions": lg["id"].nunique(), "credit / yr": credit / avg / years, "buyback / yr": paid / avg / years,
            "net P&L / yr": (credit - paid + end) / avg / years,
            "worst late short gamma, $ per 1% move": float(g1.min()) if len(g1) else 0.0}


def budget_check(log):
    """Budget is checked on purchase days: rolling 12-month spend after each buy vs the cap."""
    buys = log[log["action"].isin(["Buy", "Rebuy"])]
    return float(buys["budget_used"].max()) if len(buys) else 0.0


OUTCOMES = {"Monetise": "monetised", "Roll": "rolled", "Close (roll date)": "rolled",
            "Close (stock sold)": "closed: stock sold"}


def positions(log, book):
    """One row per position (log id): layer, ticker, kind, opened, closed (last book day while open), strike, short,
    expiry, contracts, paid, received, value (still open: its last mark), net (received + value - paid), exit (last
    action, "" while open) and outcome: rolled, monetised, paid at expiry, expired worthless, closed, or open."""
    if log.empty:
        return pd.DataFrame(columns=["id", "layer", "ticker", "kind", "opened", "closed", "strike", "short", "expiry",
                                     "contracts", "paid", "received", "value", "net", "exit", "outcome"])
    g = log.sort_values("date", kind="stable").groupby("id")
    first, last, n = g.first(), g.last(), g.size()
    kind = book.groupby("id")["kind"].first() if len(book) else pd.Series(dtype=object)
    end = book.groupby("id")["date"].max() if len(book) else pd.Series(dtype="datetime64[ns]")
    final = book[book["date"] == book["date"].max()].set_index("id")["value"] if len(book) else pd.Series(dtype=float)
    out = pd.DataFrame({
        "layer": first["layer"], "ticker": first["ticker"], "kind": kind.reindex(first.index).fillna("put"),
        "opened": first["date"], "strike": first["strike"], "short": first["short"], "expiry": first["expiry"],
        "contracts": first["contracts"], "paid": g["cash"].apply(lambda c: -c[c < 0].sum()),
        "received": g["cash"].apply(lambda c: c[c > 0].sum()),
        "exit": last["action"].where(n > 1, "")})
    is_open = out["exit"] == ""
    out["closed"] = last["date"].where(~is_open, end.reindex(out.index))
    out["value"] = final.reindex(out.index).fillna(0.0).where(is_open, 0.0)
    out["net"] = out["received"] + out["value"] - out["paid"]
    exp_cash = last["cash"]
    out["outcome"] = np.select(
        [is_open, out["exit"] == "Expire"],
        ["open", np.where(exp_cash > 0, "paid at expiry", np.where(exp_cash < 0, "cost at expiry", "expired worthless"))],
        default=out["exit"].map(OUTCOMES).fillna("closed"))
    return out.reset_index()


def daily_pnl(log, book, daily):
    """Hedge P&L per day and layer on daily's days: option cash flows that day plus the change in the layer's open
    book value, and the SPY overlay (its trades' cash plus the change in its value) as layer "SPY overlay". The
    columns sum to summary()["hedge P&L"] over the whole run."""
    days = daily.index
    cash = log.pivot_table(index="date", columns="layer", values="cash", aggfunc="sum") if len(log) else None
    cash = pd.DataFrame(index=days) if cash is None else cash.reindex(days).fillna(0.0)
    val = book.pivot_table(index="date", columns="layer", values="value", aggfunc="sum") if len(book) else None
    val = pd.DataFrame(index=days) if val is None else val.reindex(days).fillna(0.0)  # no rows = nothing open
    pnl = cash.add(val.diff().fillna(val), fill_value=0.0)
    if "overlay_flow" in daily and (daily["overlay_flow"].abs().sum() or daily["overlay_value"].abs().sum()):
        ov = daily["overlay_value"]
        pnl["SPY overlay"] = daily["overlay_flow"] + ov.diff().fillna(ov)
    pnl.columns.name = None
    return pnl.fillna(0.0)


def exposures(weights, nav, hist, book, daily, window=None):
    """Market exposure every day as a share of total value: the stocks beta-adjusted (betas to SPY over `window`
    days, known the day before), the options' dollar delta (a stock option's times its stock's beta; SPY and sector
    ETFs count at beta 1), the SPY overlay, and their sum. -> DataFrame."""
    r = hist.pct_change()
    w = window or H["beta_window"]
    beta = r.rolling(w).cov(r["SPY"]).div(r["SPY"].rolling(w).var(), axis=0).shift()
    stocks = (weights * beta.reindex(index=weights.index, columns=weights.columns).fillna(1.0)).sum(axis=1)
    if len(book):
        b = beta.stack().rename("beta")
        key = pd.MultiIndex.from_arrays([book["date"], book["ticker"]])
        opt = (book["delta"] * b.reindex(key).fillna(1.0).to_numpy()).groupby(book["date"]).sum()
    else:
        opt = pd.Series(dtype=float)
    out = pd.DataFrame({"Stocks (beta-adjusted)": stocks,
                        "Options delta": opt.reindex(weights.index, fill_value=0.0) / nav,
                        "SPY overlay": daily["overlay_value"].reindex(weights.index, fill_value=0.0) / nav
                        if "overlay_value" in daily else 0.0})
    return out.assign(Net=out.sum(axis=1))


def main():
    import backtest  # backtest imports this module
    runs, table, extra = backtest.variants()
    log, daily = extra["hedge_log"], extra["hedge_daily"]
    full, trig = extra["full_variant"], extra["trigger_variant"]
    pd.set_option("display.width", 160)
    print(f"\nHedge log, {full}: {len(log)} trades")
    print(pd.crosstab(log["date"].dt.year, [log["layer"], log["action"]]).to_string())
    s = summary(log, daily, runs[full][0])
    print("\n" + "  ".join(f"{k} ${v:,.0f}" if "yr" not in k else f"{k} {v:+.2%}" for k, v in s.items()))
    used = budget_check(log)
    print(f"\nCheck: max rolling 12-month premium after a purchase {used:.2%} of total value, cap {H['budget']:.0%} -> "
          f"{'OK' if used <= H['budget'] + 1e-9 else 'FAIL'}")
    print(f"       (highest on any day, after the portfolio moved: {(daily['spent_12m'] / daily['total']).max():.2%})")
    stock = log[(log["layer"] == "stock") & log["action"].isin(["Buy", "Rebuy"])]
    print(f"Single-stock spreads: {len(stock)} bought on {stock['ticker'].nunique()} names; "
          f"days the reserve floor blocked new hedges: {int(daily['blocked'].sum())}")
    cols = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar", "Beta", "Hedge cost / yr", "Hedge P&L / yr",
            "Final value"]
    print("\nHedged vs unhedged:")
    main_opt = portfolio.main()
    print(table.loc[[main_opt, trig, full], cols].T.to_string(float_format=lambda x: f"{x:,.3f}"))
    print(f"\nComparison variants ({len(VARIANTS)} more runs of the full strategy, ~30 s each):")
    comp, _ = backtest.hedge_variants(extra)
    print(pd.concat([table.loc[[full], cols], comp[cols]]).T.to_string(float_format=lambda x: f"{x:,.3f}"))
    print("Budget check per variant (max after a purchase): " +
          ", ".join(f"{k} {v:.2%}" for k, v in comp["Budget used (max)"].items()))


if __name__ == "__main__":
    main()
