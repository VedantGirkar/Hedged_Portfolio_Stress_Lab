"""Tables behind the dashboard's charts, shared by the Streamlit app (app.py) and the API (api.py), so every UI
shows the same numbers. Pure pandas on backtest.variants() output: no Streamlit, no plotting."""
import numpy as np
import pandas as pd

import backtest
import portfolio


def strategies(extra):
    """Every strategy with daily weights, the fixed-puts strategy first: the hedged ones, the triggered one, the optimisers."""
    return [*extra["full_strategies"], extra["trigger_variant"], *portfolio.OPTIMISERS]


def defence(navs, extra):
    """The flagship's defences per fill day: VIX above its trigger, tight caps, share of stocks in cash.
    -> (DataFrame vix_hi / tight / derisked, trigger settings TT)."""
    TT = backtest.TRIG | extra["trig"]
    spans = backtest.trigger_spans(extra["full_triggers"].to_dict("records"), navs.index, TT["derisk"])
    vix_hi = extra["vix"].shift().reindex(navs.index) > TT["vix"]  # the caps on a fill day read the decision day's VIX
    return pd.DataFrame({"vix_hi": vix_hi, "tight": spans["tight"], "derisked": spans["derisked"]}), TT


def episodes(navs, full):
    """The five deepest drawdowns of `full`, with SPY over the same days (peak to bottom, and its own max drawdown)."""
    eps = backtest.drawdown_episodes(navs[full])
    spy = navs["SPY buy & hold"]
    eps["spy_fall"] = [spy[t] / spy[p] - 1 for p, t in zip(eps["peak"], eps["trough"])]
    eps["spy_dd"] = [backtest.drawdown(spy.loc[p:(r if pd.notna(r) else spy.index[-1])]).min()
                     for p, r in zip(eps["peak"], eps["recovered"])]
    return eps


def monthly_grid(nav):
    """Monthly returns as year x month (1-12), plus a Year column from the first day / to the last price."""
    mr = backtest.monthly_returns(nav)
    grid = mr.groupby([mr.index.year, mr.index.month]).first().unstack()
    yearly = nav.resample("YE").last()
    grid["Year"] = (yearly / yearly.shift(fill_value=nav.iloc[0]) - 1).values
    return grid


def turnover(navs, trades, extra, name):
    """Stock value traded per month by reason, and costs per month (stock slippage, option bid-ask + commissions),
    first purchase left out. -> (traded, costs) DataFrames indexed by month start."""
    tt = trades[name][trades[name]["date"] > navs.index[0]]
    flog = (extra["full_trigger_logs"][name].to_dict("records") if name in extra["full_trigger_logs"]
            else extra["triggers"].to_dict("records") if name == extra["trigger_variant"] else [])
    why = pd.Series(backtest.trade_reasons(tt, extra["log"].to_dict("records"), flog, set(extra["path"])), index=tt.index)
    bucket = np.select([why.str.startswith("swapped"), why.str.startswith("added"),
                        why.isin(["left the index", "stopped trading"]), why == "monthly rebalance", why == "cap trim"],
                       ["Swaps", "Adds", "Exits", "Monthly rebalance", "Cap trims"], default="Triggers")
    month = tt["date"].dt.to_period("M").dt.to_timestamp()
    traded = tt.groupby([month, bucket])["notional"].sum().unstack(fill_value=0.0)
    costs = pd.DataFrame({"Stock slippage": tt.groupby(month)["cost"].sum()})
    if name in extra["hedge_runs"]:
        hl = extra["hedge_runs"][name][0]
        costs["Option bid-ask + commissions"] = hl.groupby(hl["date"].dt.to_period("M").dt.to_timestamp())["cost"].sum()
    return traded, costs.fillna(0.0)
