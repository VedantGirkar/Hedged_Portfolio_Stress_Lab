"""Options Sandbox: build an options strategy leg by leg, price it with the backtest's model and see what it pays
(dashboard Options Sandbox tab). The same legs can run as the "Hedged: sandbox" strategy (hedging.py custom legs).

A leg: side (+1 buy, -1 sell), kind (put / call), strike (% of today's price), months (to expiry) and size (% of the
stock portfolio's value it covers). Prices are options.price model mids (Black-Scholes on the fitted GARCH/VIX smile),
before spreads and commission. Calls use the same smile, but it was fitted on puts only, so calls are less checked.
"""
import numpy as np
import pandas as pd

import options

COLS = ["side", "kind", "strike", "months", "size"]
# name -> (legs, include the portfolio in the picture, one line on what it is for)
TEMPLATES = {
    "Protective put": ([(1, "put", 90, 1, 100)], True,
                       "Insurance on the whole portfolio: losses stop about 10% down. You pay every month."),
    "Long-dated put": ([(1, "put", 90, 6, 100)], True,
                       "The same insurance bought 6 months out and sold with ~3 months left, skipping the fastest decay."),
    "Diagonal put": ([(1, "put", 90, 6, 100), (-1, "put", 85, 1, 100)], True,
                     "A 6-month put for protection, with a 1-month put sold below it each month to pay part of the rent."),
    "Put spread": ([(1, "put", 95, 1, 100), (-1, "put", 90, 1, 100)], True,
                   "Cheaper insurance: covers a fall from −5% to −10%, nothing below that."),
    "Collar": ([(1, "put", 90, 1, 100), (-1, "call", 105, 1, 100)], True,
               "Near-free insurance: the call you sell pays for the put, but gains stop at +5%."),
    "Covered call": ([(-1, "call", 105, 1, 100)], True,
                     "Income on stocks you own: paid now, but gains above +5% go to the buyer."),
    "Cash-secured put": ([(-1, "put", 95, 1, 10)], False,
                         "Paid to wait: you collect cash now and must buy if the price falls below 95%."),
    "Bull call spread": ([(1, "call", 100, 1, 10), (-1, "call", 110, 1, 10)], False,
                         "A cheap bet on a rise of up to 10%."),
    "Bear put spread": ([(1, "put", 100, 1, 10), (-1, "put", 90, 1, 10)], False,
                        "A cheap bet on a fall of up to 10%."),
    "Long straddle": ([(1, "call", 100, 1, 10), (1, "put", 100, 1, 10)], False,
                      "A bet on a big move either way. Loses if the price sits still."),
    "Long strangle": ([(1, "call", 105, 1, 10), (1, "put", 95, 1, 10)], False,
                      "Like a straddle but cheaper; it needs a bigger move."),
    "Iron condor": ([(1, "put", 90, 1, 10), (-1, "put", 95, 1, 10), (-1, "call", 105, 1, 10), (1, "call", 110, 1, 10)],
                    False, "A bet on a quiet month: paid if the price stays between 95% and 105%, losses capped outside."),
    "Butterfly": ([(1, "call", 95, 1, 10), (-1, "call", 100, 1, 20), (1, "call", 105, 1, 10)], False,
                  "A cheap bet that the price ends near today's."),
}
GOALS = {"Protect against a fall": ["Protective put", "Long-dated put", "Diagonal put", "Put spread", "Collar"],
         "Earn income": ["Covered call", "Cash-secured put", "Diagonal put", "Collar"],
         "Bet on a rise": ["Bull call spread"],
         "Bet on a fall": ["Bear put spread"],
         "Bet on a big move": ["Long straddle", "Long strangle"],
         "Bet on a quiet market": ["Iron condor", "Butterfly"]}
GLOSSARY = [
    ("Buy / Sell", "Buying an option: you pay now and get the right to use it. Selling: you are paid now and take on "
                   "the duty if the buyer uses it."),
    ("Put", "Pays when the price falls below the strike: insurance against a fall."),
    ("Call", "Pays when the price rises above the strike: a bet on a rise. Selling one caps your gains."),
    ("Strike", "The price where the option starts to pay, shown as % of today's price (90% = 10% below today)."),
    ("Expiry (months)", "When the option ends. Longer options cost more upfront but lose value more slowly per day."),
    ("Size (% of portfolio)", "How much of the stock portfolio's value the leg covers. 100% = the whole portfolio."),
    ("Premium", "The price of an option. You pay it when buying and receive it when selling."),
    ("Break-even", "The price where the whole position ends at $0."),
    ("Time decay (theta)", "What one day of waiting costs. Bought options lose it, sold options earn it."),
    ("Market exposure (delta)", "How much stock the position acts like: −$100k gains like being $100k short."),
    ("Fear sensitivity (vega)", "What the position gains if expected swings (implied volatility) rise one point."),
    ("Model vol", "The swing the model expects for that option; higher means a dearer option."),
]


def legs_frame(name):
    return pd.DataFrame(TEMPLATES[name][0], columns=COLS)


def days_of(months):
    return int(round(months * 30.4))


def price_legs(ticker, d, legs, value):
    """Model price and Greeks per leg on close d. value: the stock portfolio's $ value that size % refers to.
    -> (DataFrame of legs + days, strike $, contracts, vol, price per share, cost (− = received), delta $, gamma,
    vega $ per vol point, theta $ per day), spot)."""
    S, rows = options.spot(ticker, d), []
    for _, l in legs.iterrows():
        n = 100.0 * np.floor(l["size"] / 100 * value / S / 100)  # whole contracts
        m = options.price(ticker, d, l["strike"] / 100, days_of(l["months"]), l["kind"])
        g = lambda k: l["side"] * n * float(np.atleast_1d(m[k])[0])
        rows.append(l.to_dict() | {"days": days_of(l["months"]), "strike $": float(np.atleast_1d(m["strike"])[0]),
                                   "contracts": int(n / 100), "vol": float(np.atleast_1d(m["vol"])[0]),
                                   "price": float(np.atleast_1d(m["price"])[0]), "cost": g("price"),
                                   "delta $": g("delta") * S, "gamma": g("gamma"), "vega": g("vega") / 100,
                                   "theta": g("theta") / 365})
    return pd.DataFrame(rows), S


def curves(priced, S, r, q, grid, stocks=0.0):
    """Profit across spot prices `grid` -> (at the first expiry, today). At the first expiry the legs that end then
    pay intrinsic; longer legs are valued with time left at their own vol. Today = an instant move. stocks: $ of the
    portfolio's stocks drawn with it (moving one for one with the underlying, i.e. beta 1)."""
    first = priced["days"].min()
    at, now = np.full_like(grid, -priced["cost"].sum()), np.full_like(grid, -priced["cost"].sum())
    for _, l in priced.iterrows():
        n, K, kind = l["side"] * 100 * l["contracts"], l["strike $"], l["kind"]
        left = (l["days"] - first) / 365
        at += n * (options.bs(grid, K, left, r, q, l["vol"], kind) if left > 0 else
                   np.maximum(K - grid, 0.0) if kind == "put" else np.maximum(grid - K, 0.0))
        now += n * options.bs(grid, K, l["days"] / 365, r, q, l["vol"], kind)
    move = stocks * (grid / S - 1)
    return at + move, now + move


def summarise(priced, grid, profit):
    """Net cost, max gain / loss on the grid (None = keeps growing past the grid's top) and break-even prices.
    The grid should run from near 0 to far above the strikes."""
    edge = (profit[-1] - profit[-2]) / (grid[-1] - grid[-2])  # $ per $1 far above every strike
    cross = np.where(np.sign(profit[:-1]) * np.sign(profit[1:]) < 0)[0]
    be = [grid[i] - profit[i] * (grid[i + 1] - grid[i]) / (profit[i + 1] - profit[i]) for i in cross]
    zero = list(grid[1:-1][(profit[1:-1] == 0) & (np.sign(profit[:-2]) != np.sign(profit[2:]))])
    return {"cost": float(priced["cost"].sum()),
            "max gain": None if edge > 1e-6 else float(profit.max()),
            "max loss": None if edge < -1e-6 else float(profit.min()),
            "breakevens": sorted(be + zero)}


def describe(s, S):
    """One plain-English line from summarise()."""
    c = s["cost"]
    cost = f"Costs ${c:,.0f} today" if c > 0 else f"Pays you ${-c:,.0f} today"
    gain = "no cap on the gain if the price rises" if s["max gain"] is None else f"at most ${s['max gain']:,.0f} gain"
    loss = "no cap on the loss if the price rises" if s["max loss"] is None else f"at most ${-s['max loss']:,.0f} loss"
    be = ", ".join(f"${b:,.0f} ({b / S - 1:+.1%})" for b in s["breakevens"]) or "none in range"
    return f"{cost}. By the first expiry: {gain}, {loss}. Breaks even at {be}."


def what_if(priced, S, r, q, moves, stocks=0.0):
    """Profit at the first expiry for each price move in `moves` (fractions). -> Series indexed by move."""
    return pd.Series(curves(priced, S, r, q, S * (1 + np.asarray(moves, float)), stocks)[0], index=moves)


def plain(priced, S, stocks=0.0):
    """The Greeks as sentences: (label, $ amount) for a 1% fall today, a day passing and fear rising one point."""
    fall = -(priced["delta $"].sum() + stocks) * 0.01 + 0.5 * priced["gamma"].sum() * (0.01 * S) ** 2
    return [("If the price falls 1% today", fall), ("Each day that passes", priced["theta"].sum()),
            ("If fear (implied volatility) rises 1 point", priced["vega"].sum())]


def to_engine(legs):
    """Legs as hedging.py custom base legs: ((sign, kind, moneyness, months, ratio), ...), hashable for caching."""
    return tuple((int(l.side), str(l.kind), float(l.strike) / 100, int(l.months), float(l.size) / 100)
                 for l in legs.itertuples())
