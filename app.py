"""Dashboard. Run: uv run streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

import backtest
import cache
import data
import hedging
import options
import portfolio
import risk
import sandbox
import stress
import universe
import validate

st.set_page_config(page_title="Portfolio Stress Testing lab", layout="wide")

THEMES = {
    "dark": dict(bg="#0F1A2B", panel="#16233A", ink="#E9EDF3", muted="#8D9AB0", rule="#24324C",
                 core="#E0AC4A", standby="#6B7FA3", up="#3DB38F", down="#E5706B",
                 on_core="#13203A", on_standby="#FFFFFF"),
    "light": dict(bg="#F4F6F9", panel="#FFFFFF", ink="#13203A", muted="#5B6A82", rule="#DCE2EB",
                  core="#A8740F", standby="#B9C3D3", up="#178A68", down="#C2413B",
                  on_core="#FFFFFF", on_standby="#13203A"),
}
FONT = "Schibsted Grotesk, system-ui, sans-serif"
CHART = {"displayModeBar": False}

# ---------- header + theme ----------
left, mid, right = st.columns([5, 1.5, 1.3], vertical_alignment="bottom")
dark = right.toggle("Dark mode", value=True)
# Restart: every start date with a built universe (`START=<date> uv run backtest.py` builds one)
built = sorted(p.name for p in universe.SELECTIONS.iterdir() if (p / "keep_" f"{p.name[:4]}.txt").exists())
if built:
    start_ = data.CFG["dates"]["start"]
    data.CFG["dates"]["start"] = mid.selectbox(  # shortcut: module-wide, so two browser tabs share one start
        "Start date", built, index=built.index(start_) if start_ in built else 0,
        help="Restart the whole backtest on another date. Build a new one with "
             "`START=YYYY-MM-DD uv run backtest.py`, then reload.")


def saved_for_start(folder):
    """Saved script results (stress, walk-forward) belong to the start date they were run on (start.txt)."""
    p = folder / "start.txt"
    return p.exists() and p.read_text().strip() == data.CFG["dates"]["start"]
T = THEMES["dark" if dark else "light"]
css = (data.ROOT / "app.css").read_text()
st.markdown("<style>:root{" + "".join(f"--{k}:{v};" for k, v in T.items()) + "}" + css + "</style>",
            unsafe_allow_html=True)
left.markdown("<h1>Portfolio Stress Testing lab</h1>"
              "<p class='subtitle'>How the stocks are chosen, and how they compare with the index</p>",
              unsafe_allow_html=True)


def style(fig, height=380):
    """Apply the current theme to a Plotly figure."""
    fig.update_layout(
        template="none", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=T["ink"], size=13), margin=dict(l=8, r=8, t=30, b=8),
        hoverlabel=dict(bgcolor=T["panel"], bordercolor=T["rule"], font=dict(family=FONT, color=T["ink"])),
        legend=dict(orientation="h", x=0, y=1.08, bgcolor="rgba(0,0,0,0)", font=dict(color=T["muted"])),
    )
    axis = dict(gridcolor=T["rule"], linecolor=T["rule"], zeroline=False, tickfont=dict(color=T["muted"]),
                title_font=dict(color=T["muted"], size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def value_text(v, ax):
    """A y value written the way its axis is: $ (tickprefix), % (tickformat, signed if the axis is) or plain."""
    tf = ax.tickformat or ""
    if ax.tickprefix == "$":
        sign = "-" if v < 0 else ""
        return f"{sign}${abs(v) / 1e6:,.2f}M" if abs(v) >= 1e6 else f"{sign}${abs(v):,.0f}"
    if "%" in tf:
        return f"{v:+.1%}" if "+" in tf else f"{v:.1%}"
    return f"{v:,.2f}"


def spread(ys, gap):
    """Smallest upward shifts so sorted label heights are at least `gap` apart (keeps the order)."""
    out, prev = [], None
    for y in ys:
        prev = y if prev is None else max(y, prev + gap)
        out.append(prev)
    return out


def end_labels(fig):
    """The final value at the end of every line drawn over dates: a dot on the last point and a label beside it, in
    the line's colour and legend group, so both hide and show with the line. Labels of the lines shown at first are
    spread apart on each axis so they don't overlap. Skips markers, filled and stacked areas, hoverinfo="skip" guides
    and animated figures."""
    if fig.frames:
        return
    items = []
    for tr in list(fig.data):
        if (tr.type != "scatter" or tr.x is None or len(tr.x) < 2 or (tr.mode and "lines" not in tr.mode)
                or tr.fill not in (None, "none") or tr.stackgroup or tr.hoverinfo == "skip"):  # skip: decoration
            continue
        x = pd.Index(tr.x)
        y = pd.Series(tr.y, dtype=float).reset_index(drop=True)
        last = y.last_valid_index()
        if not pd.api.types.is_datetime64_any_dtype(x) or last is None:
            continue
        tr.legendgroup = tr.legendgroup or tr.name or f"line{len(fig.data)}"
        items.append({"tr": tr, "x": x[last], "y": y[last], "all": y.dropna(), "ax": tr.yaxis or "y"})
    for ax_name in {it["ax"] for it in items}:
        ax = fig.layout["yaxis" + ax_name[1:]]
        mine = [it for it in items if it["ax"] == ax_name]
        log = ax.type == "log"
        f = (lambda v: np.log10(max(v, 1e-12))) if log else (lambda v: v)
        on = sorted([it for it in mine if it["tr"].visible in (None, True)], key=lambda it: it["y"])
        vals = [f(v) for it in on for v in it["all"]]
        if vals:
            gap = (max(vals) - min(vals)) * 0.045
            for it, h in zip(on, spread([f(it["y"]) for it in on], gap)):
                it["text_y"] = 10 ** h if log else h
        for it in mine:
            tr, color = it["tr"], it["tr"].line.color or T["ink"]
            common = dict(legendgroup=tr.legendgroup, showlegend=False, visible=tr.visible, hoverinfo="skip",
                          xaxis=tr.xaxis, yaxis=tr.yaxis, cliponaxis=False)
            fig.add_trace(go.Scatter(x=[it["x"]], y=[it["y"]], mode="markers", marker=dict(color=color, size=5),
                                     **common))
            fig.add_trace(go.Scatter(x=[it["x"]], y=[it.get("text_y", it["y"])], mode="text",
                                     text=["  " + value_text(it["y"], ax)], textposition="middle right",
                                     textfont=dict(color=color, size=11), **common))
    if items:
        fig.update_layout(margin=dict(r=max(fig.layout.margin.r or 0, 76)))


def render(fig):
    """Every chart goes out through here: end-of-line value labels, then the theme's chart config."""
    end_labels(fig)
    st.plotly_chart(fig, width="stretch", config=CHART)


def show(fig, height=380):
    render(style(fig, height))


def pct(x, sign=True):
    return "–" if pd.isna(x) else f"{x:+.1%}" if sign else f"{x:.1%}"


def money_k(v):
    """$ thousands with a real sign: +$44k, −$28k."""
    return f"{'+' if v >= 0 else '−'}${abs(v) / 1e3:,.0f}k"


def signed(x):
    return f"<span class='{'up' if x >= 0 else 'down'}'>{pct(x)}</span>"


def long_date(d):
    return f"{d.day} {d:%B %Y}"


# ---------- cached data ----------

@st.cache_data
def full_names(tickers):
    """Chart labels: 'Coca-Cola Company [KO]', the snapshot name without its bracketed part; the ticker alone when there's no name."""
    names = data.company_names().str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()
    names["LLY"] = "Eli Lilly"  # snapshot says "Lilly (Eli)"
    return [f"{names[t]} [{t}]" if names.get(t) else t for t in tickers]


@st.cache_data
def frozen_universes(start, files):
    """Reads the frozen CSVs only; building them is `uv run universe.py`. files: FILES, so a rebuild shows."""
    out, names = {}, data.company_names()
    for p in sorted((universe.SELECTIONS / start).glob("universe_*.csv")):
        df = pd.read_csv(p)
        out[int(p.stem[-4:])] = df.assign(asof=pd.to_datetime(df["asof"]), company=df["ticker"].map(names).fillna(""))
    return out


@st.cache_data
def excluded(start, year):
    p = universe.SELECTIONS / start / f"excluded_{year}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["ticker", "reason"])


@st.cache_data
def index_members(asof):
    """Index members on `asof` with their sector then."""
    m = pd.DataFrame({"ticker": universe.members_on(asof)})
    return m.assign(sector=m["ticker"].map(data.sectors_on(asof)).fillna("Unknown"))


@st.cache_data
def daily_prices(tickers, start, end):
    """adj_close per index ticker on SPY trading days in [start, end]; a name that stops trading keeps its last
    price (cashed out). Returns (stocks, spy)."""
    px_ = backtest.prices(list(tickers) + ["SPY"], start, end).ffill()
    return px_.drop(columns="SPY"), px_["SPY"]


# Settings tab: dashboard overrides of config.toml, as ((portfolio items), (triggers items), (hedging items)). Part of
# VERSION, so every cached result (performance, risk, frontiers, hedging comparisons, stress) is recomputed for them.
SETTINGS = st.session_state.get("settings", ((), (), ()))
# shortcut: prices are not in it (thousands of files, and data.py only adds missing ones); restart after a re-download
INPUTS = ["backtest.py", "portfolio.py", "risk.py", "hedging.py", "options.py", "stress.py", "universe.py", "data.py",
          "config.toml", "data/option_fit.parquet", "data/membership.parquet", "data/sector_snapshots.parquet"]
FILES = tuple((data.ROOT / f).stat().st_mtime if (data.ROOT / f).exists() else 0.0 for f in INPUTS) + (
    max((p.stat().st_mtime for p in (universe.SELECTIONS / data.CFG["dates"]["start"]).glob("*")), default=0.0),)
SANDBOX_LEGS = st.session_state.get("sandbox", ())  # Options Sandbox legs run as "Hedged: sandbox"; () = off
VERSION = (FILES, SETTINGS, SANDBOX_LEGS)
if getattr(options, "files_seen", None) != FILES:  # new fit or inputs on disk: drop the pricer's process-wide caches
    for f in (options.cached_frame, options._month_fit, options.returns, options.garch_params, options.garch,
              options.term_curve, options.real_series):
        f.cache_clear()
    options.files_seen = FILES


@st.cache_data(show_spinner="Running every strategy with these settings (about 75 s)...")
def backtest_runs(start, version):
    """`version` (file times of the engine and config, and the Settings tab's overrides) makes the cache recompute
    after any of them changes."""
    port, trig, hedge = (dict(x) for x in version[1])
    if len(version) > 2 and version[2]:
        hedge["sandbox_legs"] = version[2]
    runs, table, extra = backtest.variants(start, trig=trig, hedge=hedge, port=port)
    navs = pd.DataFrame({k: nav for k, (nav, _, _) in runs.items()})
    trades = {k: t for k, (_, _, t) in runs.items()}
    return navs, table, trades, extra


@st.cache_data
def walk_forward_report(saved_at):
    """validate.report_data on the saved runs; saved_at (file time) recomputes after a new `uv run validate.py`."""
    return validate.report_data(*validate.load())


@st.cache_data
def random_portfolios(start, version):
    extra = backtest_runs(start, version)[3]
    with backtest.portfolio_settings(extra["port"]):  # the Settings tab's caps
        return risk.ef2(extra)


@st.cache_data
def frontier_on(start, version, date):
    extra = backtest_runs(start, version)[3]
    with backtest.portfolio_settings(extra["port"]):  # the Settings tab's caps and risk lookback
        return risk.ef1(extra["hist"], extra["path"], backtest.sector_lookup(), date)


@st.cache_data
def sector_weights(start, version, variant):
    """Daily weight per point-in-time sector."""
    w = backtest_runs(start, version)[3]["weights"][variant]
    at, out = backtest.sector_lookup(), []
    for _, g in w.groupby([w.index.year, w.index.month]):
        out.append(g.T.groupby(at(g.index[0]).reindex(g.columns).fillna("Unknown")).sum().T)
    return pd.concat(out).fillna(0.0)


@st.cache_data
def rebalance_holdings(start, version, variant):
    """Holdings on each rebalance fill day and the last day, for the Portfolio tab's replay: stocks with their
    point-in-time sector, and the rest of the value (cash, and puts for the hedged strategies) as Cash."""
    extra = backtest_runs(start, version)[3]
    w, at, rows = extra["weights"][variant], backtest.sector_lookup(), []
    for d in sorted((set(extra["path"]) & set(w.index)) | {w.index[-1]}):
        s_ = w.loc[d]
        s_ = s_[s_ > 1e-6]
        rows.append(pd.DataFrame({"date": d, "ticker": [*s_.index, "Cash"], "weight": [*s_, 1 - s_.sum()],
                                  "sector": [*at(d).reindex(s_.index).fillna("Unknown"), ""]}))
    return pd.concat(rows, ignore_index=True)


@st.cache_data
def betas(asof, tickers):
    """Beta and correlation vs SPY over the 252 trading days before selection."""
    p = universe.window_prices(asof, list(tickers) + ["SPY"], universe.load_frames(list(tickers)) |
                               {"SPY": data.load_prices("SPY")})
    r = np.log(p).diff().dropna(how="all")
    m = r.pop("SPY")
    return pd.DataFrame({"beta": r.apply(lambda s: s.cov(m) / m.var()), "corr": r.corrwith(m)})


@st.cache_data
def clustering(asof, tickers):
    r = np.log(universe.window_prices(asof, list(tickers))).diff().dropna()
    _, z, dist = universe.cluster(r, universe.U["core_size"])
    return z, dist


@st.cache_data
def cached_tickers():
    return sorted(p.stem for p in data.PRICES.glob("*.parquet"))


@st.cache_data
def hedge_comparison(start, version):
    """hedging.VARIANTS run through the full strategy: (metrics, navs). Minutes the first time."""
    return backtest.hedge_variants(backtest_runs(start, version)[3])


@st.cache_data
def hedge_views(start, version, strategy):
    """One hedged strategy: positions (one row per option position), daily hedge P&L per layer, market exposure,
    and the stock sleeve's daily P&L (yesterday's holdings × today's returns)."""
    navs, _, _, extra = backtest_runs(start, version)
    hlog, hbook, hdaily = extra["hedge_runs"][strategy]
    nav, w = navs[strategy], extra["weights"][strategy]
    stock_pnl = (w.shift().mul(nav.shift(), axis=0) * extra["px"][w.columns].pct_change()).sum(axis=1)
    return {"positions": hedging.positions(hlog, hbook), "pnl": hedging.daily_pnl(hlog, hbook, hdaily),
            "exposure": hedging.exposures(w, nav, extra["uhist"], hbook, hdaily), "stock_pnl": stock_pnl}


VERBS = {"Buy": "bought", "Rebuy": "re-bought", "Roll": "rolled", "Close (roll date)": "closed",
         "Close (stock sold)": "closed", "Monetise": "monetised", "Expire": "expired"}


@st.cache_data
def book_frames(start, version, strategy, a, b):
    """The hedge book on each animation frame in [a, b]: the last trading day of each week, or every day when the
    range is under a year. -> (book rows with frame, moneyness and days left; {frame: what traded since the last})."""
    hlog, hbook, hdaily = backtest_runs(start, version)[3]["hedge_runs"][strategy]
    days = hdaily.index[(hdaily.index >= a) & (hdaily.index <= b)]
    if len(days) > 260:
        days = pd.DatetimeIndex(days.to_series().groupby(days.to_period("W")).max().to_numpy())
    rows = hbook[hbook["date"].isin(days)].assign(
        m=lambda x: x["strike"] / x["spot"], m_short=lambda x: x["short"] / x["spot"],
        dte=lambda x: (x["expiry"] - x["date"]).dt.days)
    notes, prev = {}, days[0] - pd.Timedelta(days=1)
    for d in days:
        t = hlog[(hlog["date"] > prev) & (hlog["date"] <= d)]
        verb = t["action"].map(VERBS) + np.where((t["action"] == "Expire") & (t["cash"] > 0), " paying", "")
        notes[d] = ", ".join(f"{v} {n} {lay}" for (v, lay), n in t.groupby([verb, t["layer"]]).size().items())
        prev = d
    return rows, notes, days


@st.cache_data(show_spinner="Running the full strategy up to the injection day (about a minute)...")
def stress_base(start, version, day, names):
    return stress.saved(backtest_runs(start, version)[3], day, names)


@st.cache_data(show_spinner="Running the scenario through the chosen strategies (about 2 s a path each)...")
def stress_run(start, version, day, sp, paths, names):
    """One scenario for the strategies in `names`: (stress.scenario result, fans {variant: percentiles} or None,
    path summaries or None)."""
    extra, base = backtest_runs(start, version)[3], stress_base(start, version, day, names)
    res = stress.scenario(extra, base, sp)
    if not paths:
        return res, None, None
    mc, summ = stress.monte_carlo(extra, base, sp, paths)
    return res, {v: stress.fan(p) for v, p in mc.items()}, summ


def stress_days(sp):
    return len(stress.factor_returns().loc[slice(*sp["window"])]) if sp["kind"] == "history" else sp["days"]


@st.cache_data
def option_model(version):
    """Cached chains -> (fit, per-smile fit, per-put model errors). `version` = options.py / config / chain count.
    Saved on disk too (cache.py, ~30 s to compute), keyed by the engine inputs and the chain files.
    shortcut: cache.inputs also covers backtest-only code, so an edit there recomputes this once; fine as is."""
    files = sorted(options.CHAINS.glob("*.parquet")) if options.CHAINS.exists() else []
    k = cache.key(cache.inputs(data.CFG["dates"]["start"]),
                  [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files])
    return cache.load_or_run("option_model", k, _option_model)


def _option_model():
    df = options.chains()
    if df.empty:
        return None
    obs = options.observations(df)
    f = options.load_fit()  # the saved fit the pricer uses (puts + calls), not a refit on puts only
    return f, pd.read_parquet(options.FIT_PATH), options.errors_asof(obs)


banner = st.empty()  # always there, so the tabs below keep their place (and the open tab) when it fills
if any(SETTINGS):
    banner.info("Custom settings are on: " + ", ".join(f"{k} = {v}" for part in SETTINGS for k, v in part) +
            ". Every strategy and tab uses them, except the saved stress presets and the walk-forward. Change or reset them on the "
            "Settings tab.", icon=":material/tune:")
tab_set, tab_uni, tab_port, tab_bt, tab_perf, tab_risk, tab_front, tab_hedge, tab_sand, tab_stress, tab_data = st.tabs(
    ["Settings", "Universe", "Portfolio", "Backtesting", "Performance", "Risk", "Frontiers", "Hedging",
     "Options Sandbox", "Stress", "Market data"])
START = data.CFG["dates"]["start"]
with backtest.portfolio_settings(dict(SETTINGS[0])):
    MAIN = portfolio.main()  # the main optimiser, as set on the Settings tab


# Lines drawn at first on the multi-line charts; the rest start hidden and show when clicked in the legend
MAIN_LINES = set(backtest.ALL_STRATEGIES) | {"SPY buy & hold"}


def shown(name, main=MAIN_LINES):
    return True if name in main else "legendonly"


def strategies(extra):
    """Every strategy with daily weights, the fixed-puts strategy first: the hedged ones, the triggered one, the optimisers."""
    return [*extra["full_strategies"], extra["trigger_variant"], *OPTS]


# ---------- Settings tab ----------
# (section, key, label, kind, help). kind: pct (shown ×100), num, int, bool, or a list of choices.
OPT_KEYS = {k.lower().replace(" ", "_"): k for k in portfolio.OPTIMISERS}  # config value -> display name
SETTING_FIELDS = [
    ("portfolio", "optimiser", "Optimiser (main strategy and the strategies built on it)", list(OPT_KEYS), None),
    ("portfolio", "max_weight", "Max weight per stock (%)", "pct", "On total value"),
    ("portfolio", "max_sector", "Max weight per sector (%)", "pct", None),
    ("portfolio", "min_weight", "Min weight per stock (%)", "pct", "Below this a name gets no weight"),
    ("portfolio", "turnover", "Max one-way turnover per monthly rebalance (%)", "pct", "Swaps count; exits and adds don't"),
    ("portfolio", "cov_window", "Risk lookback (trading days)", "int", "Covariance window for the weights"),
    ("triggers", "port_3d", "3-day portfolio return at or below (%)", "pct",
     "Emergency rebalance on recent volatility, and a SPY put spread in the hedged strategies"),
    ("triggers", "drawdown", "Drawdown from peak at or beyond (%)", "pct",
     "Same as the 3-day trigger, plus part of the stocks moved to cash"),
    ("triggers", "vix", "VIX above", "num", "Tighter caps while on, and a SPY put spread when it starts"),
    ("triggers", "rv_ratio", "20-day vol above × its 1-year vol", "num", "Same as the VIX trigger"),
    ("triggers", "spy_dma", "SPY below its N-day average (0 = off)", "int",
     "Catches slow falls: buys a SPY put spread when SPY first closes below the average"),
    ("triggers", "cooldown", "Cooldown between portfolio fires (trading days)", "int", None),
    ("triggers", "derisk", "Stocks moved to cash on the drawdown trigger (%)", "pct", None),
    ("triggers", "reentry_vix", "Buy back from cash only when VIX is below", "num", None),
    ("triggers", "tight_max_weight", "Tight cap per stock while VIX / vol is on (%)", "pct", None),
    ("triggers", "tight_max_sector", "Tight cap per sector while VIX / vol is on (%)", "pct", None),
    ("triggers", "stock_level", "Single-stock trims", "bool", "Off by default: they cost a lot of return"),
    ("triggers", "stock_3d", "Stock 3-day return at or below (%)", "pct", "Only with single-stock trims on"),
    ("hedging", "base_moneyness", "Base put strike (% of SPY)", "pct", "90 = 10% out of the money"),
    ("hedging", "base_ratio", "Base put size (× beta-adjusted stocks)", "num", "0 = no base puts"),
    ("hedging", "topup_ratio", "Trigger put spread size (× beta-adjusted stocks)", "num", "0 = no top-ups"),
    ("hedging", "budget", "Premium budget (% of value per 12 months)", "pct", None),
    ("hedging", "monetise", "Sell puts this far in the money (%)", "pct", None),
    ("hedging", "stock_min_score", "Single-stock put spread: at-risk score at least", "num", None),
    ("delta", "delta_target", "Target market exposure (× beta-adjusted stocks)", "num",
     "SPY shares keep stocks + puts + shares at this; 1.0 = only offset the puts"),
    ("delta", "delta_band", "Re-hedge band (% of stock value)", "pct", "Trade only when this far off target"),
    ("gamma", "gamma_band", "Re-hedge band (% of stock value)", "pct", "Trade only when the puts' delta drifted this far"),
    ("regime", "regime_dma", "Trend: SPY vs its N-day average", "int", "Above = up, below = down"),
    ("regime", "regime_band", "Sideways band around the average (%)", "pct", "Within ± this = sideways (collar)"),
    ("regime", "regime_vix", "Up market is 'fearful' when VIX is above", "num",
     "Up + fearful = collar; up + calm = a 90/80 put spread on half the exposure"),
]
SECTIONS = [("Portfolio", "portfolio", "Every strategy: the optimisers, triggers and hedged ones. Which names are "
             "held each month is fixed by the saved yearly universes (target holdings, swaps and adds can't change "
             "here)."),
            ("Triggers", "triggers", "Risk parity + triggers and the hedged strategies."),
            ("Hedge", "hedging", "The hedged strategies. Regime puts reshape the base put each month (below)."),
            ("Hedged: fixed puts + delta hedge", "delta", None), ("Hedged: fixed puts + gamma scalp", "gamma", None),
            ("Hedged: regime puts", "regime", "Each monthly roll reads the market: down = the plain base put, "
             "sideways or up with high VIX = base put + a 105% call sold to pay for it (collar), up and calm = a cheap "
             "90/80 put spread on half the exposure.")]
CONFIG = {"portfolio": portfolio.P, "triggers": backtest.TRIG, "hedging": hedging.H}
SECTION_OF = {"portfolio": "portfolio", "triggers": "triggers", "hedging": "hedging", "delta": "hedging",
              "gamma": "hedging", "regime": "hedging"}  # form section -> config section


def to_widget(kind, v):
    return round(v * 100, 4) if kind == "pct" else float(v) if kind == "num" else v


def from_widget(kind, v):
    v = v / 100 if kind == "pct" else v
    return int(v) if kind == "int" else v  # not by the config's type: vix = 30 would turn 27.5 into 27


def load_settings(values):
    """Preset buttons: put `values` ({config section: {key: value}}) into the form's widgets (runs before they render)."""
    for sec, key, _, kind, _ in SETTING_FIELDS:
        st.session_state[f"set_{key}"] = to_widget(kind, values[SECTION_OF[sec]][key])


def defaults():
    return {k: dict(v) for k, v in CONFIG.items()}


def reset_settings():
    load_settings(defaults())
    st.session_state["settings"] = ((), (), ())


def clear_saved():
    """Delete the engine results saved on disk (cache.py) and this dashboard's in-memory caches."""
    cache.clear()
    st.cache_data.clear()


with tab_set:
    st.markdown("<h2>Settings</h2><p class='lede'>Change the portfolio rules, triggers and hedges, then run. Every "
                "strategy is recomputed with them, and every tab (Performance, Portfolio, Risk, Frontiers, Hedging and "
                "the stress builder) shows the new results. The first run of a new combination takes about 75 s, then "
                "it is cached. config.toml is not changed; Reset goes back to the defaults. Settings tuned by trying "
                "them on 2018–2026 are in-sample: the walk-forward is the honest test.</p>", unsafe_allow_html=True)
    now = {sec: dict(CONFIG[sec]) | dict(over) for sec, over in zip(CONFIG, SETTINGS)}
    sensitive = defaults()
    sensitive["triggers"] |= hedging.VARIANTS["Sensitive triggers"]["triggers"]
    a, b, c, d_, _ = st.columns([1, 1.6, 1, 1.8, 1.2])
    a.button("Defaults", on_click=load_settings, args=(defaults(),), help="Fill the form with config.toml")
    b.button("Sensitive triggers", on_click=load_settings, args=(sensitive,),
             help="3-day −3%, drawdown −7%, VIX 25, vol 1.5×, cooldown 3, SPY below its 200-day average")
    c.button("Reset", on_click=reset_settings, help="Back to the defaults and rerun")
    used_, n_ = cache.size()
    d_.button("Clear saved results", on_click=clear_saved, icon=":material/delete_sweep:",
              help=f"Engine results are saved on disk so a restart doesn't rerun everything ({n_} saved, "
                   f"{used_ / 1e6:,.0f} MB, at most {data.CFG['cache']['max_gb']} GB). They refresh by themselves "
                   f"when the code, config, data or settings change; clear them only to force a full rerun.")
    with st.form("settings_form"):
        for title, sec, note in SECTIONS:
            st.markdown(f"<h3>{title}</h3>" + (f"<p class='note'>{note}</p>" if note else ""), unsafe_allow_html=True)
            cols = st.columns(3)
            for i, (_, key, label, kind, help_) in enumerate(f for f in SETTING_FIELDS if f[0] == sec):
                k = f"set_{key}"
                if k not in st.session_state:
                    st.session_state[k] = to_widget(kind, now[SECTION_OF[sec]][key])
                col = cols[i % 3]
                if kind == "bool":
                    col.toggle(label, key=k, help=help_)
                elif isinstance(kind, list):
                    col.selectbox(label, kind, key=k, help=help_, format_func=lambda x: OPT_KEYS.get(x, x))
                elif kind == "int":
                    col.number_input(label, min_value=0, step=1, key=k, help=help_)
                else:
                    col.number_input(label, step=0.5 if kind == "pct" else 0.05, format="%.2f", key=k, help=help_)
        run_settings = st.form_submit_button("Run with these settings", icon=":material/play_arrow:")
    if run_settings:
        new = {sec: {} for sec in CONFIG}
        for sec, key, _, kind, _ in SETTING_FIELDS:
            base_v = CONFIG[SECTION_OF[sec]][key]
            v = from_widget(kind, st.session_state[f"set_{key}"])
            if v != base_v and not (isinstance(v, float) and abs(v - base_v) < 1e-9):
                new[SECTION_OF[sec]][key] = v
        st.session_state["settings"] = tuple(tuple(sorted(new[sec].items())) for sec in CONFIG)
        st.rerun()

OPTS = list(portfolio.OPTIMISERS)

# ---------- Universe tab ----------
@st.fragment  # changing the year reruns only this tab, not the whole dashboard
def universe_tab():
    start = data.CFG["dates"]["start"]
    unis = frozen_universes(start, FILES)
    if not unis:
        st.info("No universe has been built for this start date yet. Run `uv run universe.py`, then reload.")
        return

    years = list(unis)
    year = st.segmented_control("Selection year", years, default=years[0], key="year") or years[0]
    uni = unis[year]
    asof = uni["asof"].iloc[0]
    later = [unis[y]["asof"].iloc[0] for y in years if y > year]
    end = later[0] if later else data.load_prices("SPY").index[-1]
    core, standby = uni[uni["role"] == "core"], uni[uni["role"] == "standby"]

    # selection funnel
    members = index_members(asof)
    ex = excluded(start, year)
    n_illiquid = int((ex["reason"] == "illiquid").sum())
    n_checked = len(members) - (len(ex) - n_illiquid)
    stages = pd.DataFrame({
        "stage": ["In the S&P 500", "Pass data checks", "Most traded", "Universe", "Core"],
        "n": [len(members), n_checked, n_checked - n_illiquid, len(uni), len(core)],
    })
    a, b = st.columns([1.15, 1], gap="large")
    a.markdown(
        f"<p class='story'>On <b>{long_date(asof)}</b>, <b>{len(members)}</b> stocks were in the S&P 500. "
        f"<b>{n_checked}</b> passed the data checks, the <b>{n_checked - n_illiquid}</b> most traded were eligible, "
        f"<b>{len(uni)}</b> were chosen across <b>{uni['sector'].nunique()}</b> sectors, and "
        + (f"<b class='core'>{len(core)}</b> became the core portfolio.</p>" if year == years[0] else
           f"the <b class='core'>{len(core)}</b> stocks held that day were kept in.</p>")
        + f"<div class='key'><span><i class='swatch' style='background:{T['core']}'></i>"
        f"{'Core, held from day one' if year == years[0] else 'Held on the selection date'}</span>"
        f"<span><i class='swatch' style='background:{T['standby']}'></i>Standby, can rotate in later</span></div>",
        unsafe_allow_html=True)
    with b:
        fig = go.Figure(go.Funnel(
            y=stages["stage"], x=stages["n"], textinfo="value", textfont=dict(family=FONT, size=14),
            marker=dict(color=[T["rule"], T["standby"], T["standby"], T["standby"], T["core"]]),
            connector=dict(fillcolor=T["panel"], line=dict(width=0))))
        fig.update_traces(textfont_color=[T["ink"]] + [T["on_standby"]] * 3 + [T["core"]],
                          textposition=["inside"] * 4 + ["outside"])
        show(fig, 300)

    # treemap of the 100
    st.markdown("<h2>The 100 stocks, grouped by sector</h2><p class='lede'>Each sector gets an equal number of "
                "slots, filled with its most traded stocks. Box size grows with trading volume (square root, so the smaller "
                "names stay readable); gold boxes are the "
                "core holdings, one from each group of stocks that tend to move together.</p>",
                unsafe_allow_html=True)
    sectors = sorted(uni["sector"].unique())
    is_core = uni["role"] == "core"
    leaf_hover = [f"<b>{r.ticker}</b>  {r.company}<br>{r.role.title()}<br>Score percentile {r.score:.0%}<br>12-1 momentum "
                  f"{r.momentum:+.1%}<br>Volatility {r.vol:.1%}<br>Avg daily traded ${r.dollar_vol / 1e6:,.0f}M"
                  f"<extra></extra>" for r in uni.itertuples()]
    fig = go.Figure(go.Treemap(
        ids=sectors + list(uni["ticker"]), labels=sectors + list(uni["ticker"]),
        parents=[""] * len(sectors) + list(uni["sector"]),
        values=[0] * len(sectors) + list(np.sqrt(uni["dollar_vol"])), branchvalues="remainder",
        marker=dict(colors=[T["panel"]] * len(sectors) + list(np.where(is_core, T["core"], T["standby"])),
                    line=dict(color=T["bg"], width=2)),
        textfont=dict(family=FONT, size=13,
                      color=[T["muted"]] * len(sectors) + list(np.where(is_core, T["on_core"], T["on_standby"]))),
        hovertemplate=[f"<b>{s}</b><extra></extra>" for s in sectors] + leaf_hover,
        tiling=dict(pad=3), pathbar=dict(visible=False)))
    show(fig, 560)

    # core table + score map
    prices, spy = daily_prices(tuple(uni["ticker"]), asof, end)
    growth = prices / prices.iloc[0]
    spy_ret = spy.iloc[-1] / spy.iloc[0] - 1
    ret = growth.iloc[-1] - 1
    bt = betas(asof, tuple(uni["ticker"]))
    period = f"{long_date(asof)} to {long_date(end)}"

    st.markdown(f"<h2>The core portfolio</h2><p class='lede'>Ten stocks, 10% each. Score ranks risk-adjusted "
                f"momentum (last year's return, skipping the latest month, divided by volatility) against the other "
                f"99. Beta is measured over the year before selection; returns run {period}, with the S&P 500 "
                f"at {pct(spy_ret)}.</p>", unsafe_allow_html=True)
    rows = "".join(
        f"<tr class='core'><td class='tk'>{r.ticker}</td><td>{r.company}</td><td>{r.sector}</td>"
        f"<td><span class='bar'><i style='width:{r.score:.0%}'></i></span>{r.score:.0%}</td>"
        f"<td class='num'>{pct(r.momentum)}</td><td class='num'>{pct(r.vol, False)}</td>"
        f"<td class='num'>{bt.at[r.ticker, 'beta']:.2f}</td><td class='num'>{signed(ret[r.ticker])}</td>"
        f"<td class='num'>{signed(ret[r.ticker] - spy_ret)}</td></tr>"
        for r in core.sort_values("score", ascending=False).itertuples())
    st.html("<div class='scroll'><table class='tbl'><tr><th>Ticker</th><th>Company</th><th>Sector</th><th>Score</th><th class='num'>12-1 momentum</th>"
            "<th class='num'>Volatility</th><th class='num'>Beta</th><th class='num'>Return</th>"
            f"<th class='num'>vs S&P 500</th></tr>{rows}</table></div>")

    st.markdown("<h3>Where the core sits among the 100</h3><p class='lede'>Higher and further left is better: "
                "more momentum for each unit of risk. The dashed lines are equal-score lines.</p>",
                unsafe_allow_html=True)
    fig = go.Figure()
    xmax = uni["vol"].max() * 1.05
    for k in [1, 2, 3]:
        fig.add_trace(go.Scatter(x=[0, xmax], y=[0, k * xmax], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=T["rule"], dash="dash", width=1)))
        fig.add_annotation(x=xmax, y=k * xmax, text=f"score {k}", showarrow=False, xanchor="right",
                           font=dict(color=T["muted"], size=11))
    for role, g, color in [("Standby", standby, T["standby"]), ("Core", core, T["core"])]:
        fig.add_trace(go.Scatter(
            x=g["vol"], y=g["momentum"], mode="markers+text" if role == "Core" else "markers", name=role,
            text=g["ticker"], textposition="top center", textfont=dict(color=T["ink"], size=11),
            marker=dict(color=color, size=7 + 14 * np.sqrt(g["dollar_vol"] / uni["dollar_vol"].max()),
                        line=dict(color=T["bg"], width=1)),
            customdata=g[["ticker", "sector", "score"]],
            hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>Volatility %{x:.1%}<br>"
                          "12-1 momentum %{y:+.1%}<br>Score percentile %{customdata[2]:.0%}<extra></extra>"))
    fig.update_xaxes(title="Volatility (annualised)", tickformat=".0%", range=[0, xmax])
    ylo, yhi = uni["momentum"].min(), uni["momentum"].max()
    fig.update_yaxes(title="12-1 momentum", tickformat=".0%", range=[ylo - 0.05, yhi + 0.08])
    show(fig, 460)

    # after selection vs the index
    st.markdown(f"<h2>How the picks did against the S&P 500</h2><p class='lede'>Growth of $100 from "
                f"{period}, equal weight, bought once and held, before costs. This is a check on the selection, "
                f"not the strategy's backtest: rebalancing and hedging come later.</p>", unsafe_allow_html=True)
    core_name = "Core 10" if year == years[0] else f"Held on the day ({len(core)})"
    a, b = st.columns([1.35, 1], gap="large")
    with a:
        fig = go.Figure()
        lines = [("S&P 500 (SPY)", spy / spy.iloc[0], T["muted"], "dot"),
                 (f"Standby {len(standby)}", growth[standby["ticker"]].mean(axis=1), T["standby"], "solid"),
                 (core_name, growth[core["ticker"]].mean(axis=1), T["core"], "solid")]
        for name, s, color, dash in lines:
            fig.add_trace(go.Scatter(x=s.index, y=100 * s, name=f"{name}  {pct(s.iloc[-1] - 1)}",
                                     line=dict(color=color, width=2.4 if name == core_name else 1.8, dash=dash),
                                     hovertemplate="%{x|%d %b %Y}  $%{y:.1f}<extra>" + name + "</extra>"))
        fig.add_hline(y=100, line=dict(color=T["rule"], width=1))
        fig.update_yaxes(tickprefix="$")
        show(fig, 400)
    with b:
        xs = (ret[core["ticker"]] - spy_ret).sort_values()
        fig = go.Figure(go.Bar(x=xs.values, y=xs.index, orientation="h",
                               marker=dict(color=[T["up"] if v >= 0 else T["down"] for v in xs]),
                               text=[pct(v) for v in xs], textposition="outside", cliponaxis=False,
                               textfont=dict(color=T["ink"]),
                               hovertemplate="%{y}: %{x:+.1%} vs S&P 500<extra></extra>"))
        pad = 0.25 * (xs.max() - min(xs.min(), 0))
        fig.update_xaxes(tickformat="+.0%", title="Return minus S&P 500, each core stock",
                         range=[min(xs.min(), 0) - pad, xs.max() + pad])
        fig.update_layout(margin=dict(l=8, r=40, t=30, b=8))
        show(fig, 400)

    # one stock vs the index
    st.markdown("<h2>One stock against the index</h2><p class='lede'>Price of the chosen stock and of the S&P "
                "500, both set to 100 on the selection date, from a year before selection to the next one.</p>",
                unsafe_allow_html=True)
    order = list(core.sort_values("ticker")["ticker"]) + list(standby.sort_values("ticker")["ticker"])
    company = uni.set_index("ticker")["company"]
    pick = st.selectbox("Stock", order, format_func=lambda t: f"{t}  {company[t]}" + ("  (core)" if t in set(core["ticker"]) else ""))
    row = uni.set_index("ticker").loc[pick]
    lp, ls = daily_prices((pick,), asof - pd.DateOffset(years=1), end)
    s, m = lp[pick] / lp[pick].loc[asof] * 100, ls / ls.loc[asof] * 100
    color = T["core"] if row["role"] == "core" else T["standby"]
    fig = go.Figure([
        go.Scatter(x=m.index, y=m, name="S&P 500 (SPY)", line=dict(color=T["muted"], width=1.8, dash="dot")),
        go.Scatter(x=s.index, y=s, name=pick, line=dict(color=color, width=2.4)),
    ])
    fig.add_vline(x=asof, line=dict(color=T["muted"], width=1, dash="dash"))
    fig.add_annotation(x=asof, y=1, yref="paper", text="selected", showarrow=False, xanchor="left", xshift=6,
                       font=dict(color=T["muted"], size=11))
    show(fig, 380)
    rel = s.iloc[-1] / 100 - 1
    stats = [("Company", row["company"]), ("Role", row["role"].title()), ("Sector", row["sector"]),
             ("Beta to S&P 500", f"{bt.at[pick, 'beta']:.2f}"), ("Correlation", f"{bt.at[pick, 'corr']:.2f}"),
             ("Score percentile", f"{row['score']:.0%}"), ("Return after selection", pct(rel)),
             ("S&P 500 same period", pct(spy_ret))]
    st.html("<div class='stats'>" + "".join(f"<div><b>{v}</b>{k}</div>" for k, v in stats) + "</div>")

    # sector mix vs index
    st.markdown("<h2>Sector mix against the index</h2><p class='lede'>Share of stocks in each sector: the S&P 500 "
                "on the selection date, the 100-stock universe, and the core. Equal sector slots make the "
                "universe more balanced than the index.</p>", unsafe_allow_html=True)
    mix = pd.DataFrame({
        "S&P 500": members["sector"].value_counts(normalize=True),
        "Universe": uni["sector"].value_counts(normalize=True),
        "Core": core["sector"].value_counts(normalize=True),
    }).fillna(0).sort_values("S&P 500")
    fig = go.Figure([go.Bar(y=mix.index, x=mix[c], name=c, orientation="h", marker=mk,
                            hovertemplate="%{y}: %{x:.0%}<extra>" + c + "</extra>")
                     for c, mk in [("Core", dict(color=T["core"])), ("Universe", dict(color=T["standby"])),
                                   ("S&P 500", dict(color="rgba(0,0,0,0)", line=dict(color=T["ink"], width=1.2)))]])
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05,
                      legend=dict(traceorder="reversed"))
    fig.update_xaxes(tickformat=".0%")
    show(fig, 520)

    # clustering
    st.markdown("<h2>Which stocks move together</h2><p class='lede'>Stocks are grouped by how closely their daily "
                "returns moved over the year before selection. The core takes the best-scoring stock from each of "
                "the 10 groups (at most two per sector), so the core holdings don't all fall together.</p>",
                unsafe_allow_html=True)
    z, dist = clustering(asof, tuple(uni["ticker"]))
    labels = list(dist.index)
    core_set = set(core["ticker"])
    fig = ff.create_dendrogram(dist.values, labels=labels, distfun=lambda x: squareform(x, checks=False),
                               linkagefun=lambda d: linkage(d, "ward"),
                               colorscale=[T["standby"]] * 8, color_threshold=0)
    fig.update_traces(line=dict(width=1.2), hoverinfo="skip")
    ticks = fig.layout.xaxis.ticktext
    fig.update_xaxes(ticktext=[f"<b>{t}</b>" if t in core_set else t for t in ticks], tickangle=-90,
                     tickfont=dict(size=9), showgrid=False, mirror=False, ticks="", showline=False)
    fig.update_yaxes(title="Distance", showgrid=False, mirror=False, ticks="", showline=False)
    for t, x in zip(ticks, fig.layout.xaxis.tickvals):
        if t in core_set:
            fig.add_trace(go.Scatter(x=[x], y=[0], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(color=T["core"], size=9, symbol="diamond")))
    show(fig, 360)
    leaf = dendrogram(z, no_plot=True, labels=labels)["ivl"]
    corr = 1 - 2 * dist.loc[leaf, leaf] ** 2  # back from distance to correlation
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=leaf, y=leaf, zmin=0, zmax=0.8,
        colorscale=[[0, T["panel"]], [0.5, T["standby"]], [1, T["core"]]],
        colorbar=dict(thickness=10, tickfont=dict(color=T["muted"]), outlinewidth=0),
        hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    fig.update_xaxes(showticklabels=False, showgrid=False, ticks="")
    fig.update_yaxes(tickfont=dict(size=8), autorange="reversed", showgrid=False, ticks="")
    st.markdown("<h3>Correlation of daily returns, in the same order</h3>", unsafe_allow_html=True)
    show(fig, 720)
    st.html("<p class='note'>Squares along the diagonal are the groups. Values above 0.8 "
            "share the top colour and the rare negative values share the bottom one.</p>")

    # full list
    st.markdown("<h2>All 100 stocks</h2>", unsafe_allow_html=True)
    rows = "".join(
        f"<tr class='{r.role}'><td class='tk'>{r.ticker}</td><td>{r.company}</td><td>{r.sector}</td>"
        f"<td>{r.role.title()}</td>"
        f"<td><span class='bar'><i style='width:{r.score:.0%}'></i></span>{r.score:.0%}</td>"
        f"<td class='num'>{pct(r.momentum)}</td><td class='num'>{pct(r.vol, False)}</td>"
        f"<td class='num'>{bt.at[r.ticker, 'beta']:.2f}</td><td class='num'>${r.dollar_vol / 1e6:,.0f}M</td>"
        f"<td class='num'>{signed(ret[r.ticker])}</td></tr>"
        for r in uni.sort_values(["role", "score"], ascending=[True, False]).itertuples())
    st.html("<div class='scroll'><table class='tbl'><tr><th>Ticker</th><th>Company</th><th>Sector</th><th>Role</th>"
            "<th>Score</th>"
            "<th class='num'>12-1 momentum</th><th class='num'>Volatility</th><th class='num'>Beta</th>"
            "<th class='num'>Avg daily traded</th><th class='num'>Return after selection</th></tr>"
            f"{rows}</table></div>")
    with st.expander(f"Index members left out on {long_date(asof)} ({len(ex)})"):
        counts = ex["reason"].value_counts()
        st.html("<table class='tbl'><tr><th>Reason</th><th class='num'>Stocks</th><th>Examples</th></tr>" + "".join(
            f"<tr><td>{reason}</td><td class='num'>{n}</td>"
            f"<td>{', '.join(ex.loc[ex['reason'] == reason, 'ticker'].head(8))}</td></tr>"
            for reason, n in counts.items()) + "</table>")

# ---------- Performance tab ----------
with tab_uni:
    universe_tab()


with tab_bt:  # the backtest method in plain words, for investors; every number is read from the same runs as Performance
    navs, table, trades, extra = backtest_runs(START, VERSION)
    FULL, TRIG_V, SPY = extra["full_variant"], extra["trigger_variant"], "SPY buy & hold"
    C, Tg, H_ = backtest.COSTS, backtest.TRIG | extra["trig"], hedging.H | extra["hedge_cfg"]
    d0, d1 = navs.index[0], navs.index[-1]
    st.markdown(
        f"<p class='story'>We replayed <b>${backtest.CAP['total'] / 1e6:.0f}M</b> through every trading day from "
        f"<b>{long_date(d0)}</b> to <b>{long_date(d1)}</b>, as if the strategy had been run live: rules fixed in "
        "advance, <b class='core'>only what was known on each day</b>, and every cost paid.</p>"
        "<p class='lede'>A backtest is a simulation, not a track record. This page shows how the simulation works, "
        "what stops it from cheating with hindsight, the checks it passes, and what it cannot tell you. The results "
        "themselves are on the Performance tab.</p>", unsafe_allow_html=True)

    st.markdown("<h2>One day in the simulation</h2>", unsafe_allow_html=True)
    st.markdown(
        f"1. **Cash earns interest** at the 3-month T-bill rate published the day before. "
        f"{backtest.CAP['reserve']:.0%} of the portfolio is always kept in cash to pay for insurance.\n"
        "2. **The insurance (SPY put options) is valued** at the day's close; anything expiring pays out what it is worth.\n"
        "3. **The rules are checked on yesterday's close**: is it a monthly rebalance day (after the 2nd Friday)? Did a "
        "warning signal fire (a sharp fall, a 10% drawdown, VIX above 30)? Has a stock or sector grown past its cap?\n"
        f"4. **Trades fill at today's close**, never at the price that triggered them, and pay {C['slippage_bps']} bps "
        f"slippage ({C['slippage_bps_stress']} bps when VIX is above {C['stress_vix']}). Changes under "
        f"{C['min_trade']:.1%} of the portfolio are skipped, as a real manager would.\n"
        "5. **The insurance is rolled or topped up** after the stock trades, within a premium budget of "
        f"{H_['budget']:.0%} of value per year, at a bid-ask spread plus ${H_['commission']:.2f} per contract.\n"
        "6. **The day's value is recorded**: cash + stocks + options. Repeat for the next day.")

    st.markdown("<h3>The rules in action: the COVID crash</h3>", unsafe_allow_html=True)
    a, b = pd.Timestamp("2020-02-14"), pd.Timestamp("2020-06-30")
    win = navs.loc[a:b]
    fig = go.Figure([go.Scatter(x=win.index, y=win[k] / win[k].iloc[0] * 1e6, name=k, line=dict(color=c, width=w, dash=dash),
                                hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>" + k + "</extra>")
                     for k, c, w, dash in [(SPY, T["muted"], 1.6, "dot"), (MAIN, T["standby"], 1.6, "solid"),
                                           (FULL, T["core"], 2.8, "solid")] if k in win])
    ev = extra["full_triggers"]
    ev = ev[(ev["level"] == "Portfolio") & ev["fill"].between(a, b)]
    if len(ev):
        fig.add_trace(go.Scatter(x=ev["fill"], y=win[FULL][ev["fill"]] / win[FULL].iloc[0] * 1e6, mode="markers",
                                 name="Rule fired (trade day)", marker=dict(color=T["down"], size=10, symbol="diamond",
                                                                            line=dict(width=1, color=T["ink"])),
                                 customdata=np.c_[ev["decision"].dt.strftime("%d %b"), ev["trigger"], ev["action"]],
                                 hovertemplate="Signal on %{customdata[0]} close: %{customdata[1]}<br>"
                                               "Traded %{x|%d %b}: %{customdata[2]}<extra></extra>"))
    fig.update_yaxes(tickprefix="$")
    show(fig, 400)
    st.html(f"<p class='note'>$1M in each on {long_date(win.index[0])}. Each diamond is a day the “{FULL}” strategy "
            "acted on a warning signal; hover for the signal (seen at the previous close) and the trade (made the next "
            "close). The puts paid out as the market fell, which is why the hedged line falls less.</p>")

    st.markdown("<h2>No hindsight: what was known, when</h2>", unsafe_allow_html=True)
    rows = [("Which stocks could be bought", "Each year's candidate list is built from data before its selection date "
             "and frozen to file; companies that later collapsed or left the index stay in it"),
            ("Index membership", "The S&P 500 member list as it was on each decision day"),
            ("Sectors", "The classification as of the 1st of each month (the 2018 and 2023 reshuffles included)"),
            ("Weights", "Risk estimated only from prices up to the decision day"),
            ("Timing", "Decide at the close, trade at the next day's close"),
            ("Option prices", "The pricing model is refitted each month on option data from before that month"),
            ("Delisted stocks", "Held at their last price and sold at the next rebalance, losses included")]
    st.html("<table class='tbl'><tr><th>What</th><th>How the simulation sees it</th></tr>"
            + "".join(f"<tr><td>{a}</td><td style='white-space:normal'>{b}</td></tr>" for a, b in rows) + "</table>")

    st.markdown("<h2>Building the strategy one layer at a time</h2>", unsafe_allow_html=True)
    st.markdown("<p class='lede'>Every row is the same engine on the same days. Each layer adds one idea, so you can "
                "see what it adds and what it costs.</p>", unsafe_allow_html=True)
    hlog_, _, hdaily_ = extra["hedge_runs"][FULL]
    hs = hedging.summary(hlog_, hdaily_, navs[FULL])
    held_end = hs["hedge P&L"] - hs["received"] + hs["premium paid"] - hs["overlay P&L"]  # puts still open at the end
    ladder = [(SPY, "The market: 100% SPY, bought once"),
              ("Core 10 buy & hold", "The 10 starting stocks, equal weight, never traded"),
              (MAIN, f"Up to {portfolio.P['target_holdings']} stocks, chosen monthly, weighted by {MAIN.lower()}"),
              (TRIG_V, "+ emergency rules: rebalance on sharp falls, cash on a drawdown, tighter caps when VIX spikes"),
              (FULL, "+ insurance: SPY puts always on, more bought when a warning fires.<br>"
                     f"<span class='muted'>Premium paid ${hs['premium paid'] / 1e3:,.0f}k, got back "
                     f"${hs['received'] / 1e3:,.0f}k, still held ${held_end / 1e3:,.0f}k: net cost "
                     f"${-hs['hedge P&L'] / 1e3:,.0f}k ({pct(-hs['P&L / yr of avg value'], False)} a year)</span>")]
    cols = {"CAGR": pct, "Max drawdown": pct, "Sharpe": lambda x: f"{x:.2f}", "Final value": lambda x: f"${x / 1e6:.2f}M"}
    st.html("<table class='tbl'><tr><th>Strategy</th><th>What it adds</th>"
            + "".join(f"<th class='num'>{c}</th>" for c in cols) + "</tr>"
            + "".join(f"<tr{' class=core' if k == FULL else ''}><td class='tk'>{k}</td><td style='white-space:normal'>{why}"
                      "</td>" + "".join(f"<td class='num'>{f(table.at[k, c])}</td>" for c, f in cols.items()) + "</tr>"
                      for k, why in ladder if k in table.index) + "</table>")
    st.html(f"<p class='note'>{long_date(d0)} to {long_date(d1)}. Costs already taken out: "
            f"${table.at[FULL, 'Costs paid']:,.0f} of trading and option costs for “{FULL}”, and the premium above.</p>")

    lad = [k for k, _ in ladder if k in table.index and k != SPY]  # the layers; SPY is a lone reference point

    def dots(ks, mode, colours, pos, line=None):
        return go.Scatter(x=-table.loc[ks, "Max drawdown"], y=table.loc[ks, "CAGR"], mode=mode, text=ks,
                          textposition=pos, line=line, showlegend=False, textfont=dict(color=T["ink"], size=12),
                          marker=dict(size=14, color=colours, line=dict(width=1, color=T["ink"])),
                          hovertemplate="%{text}<br>%{y:.1%} a year, worst fall -%{x:.1%}<extra></extra>")
    fig = go.Figure([dots(lad, "lines+markers+text", [T["core"] if k == FULL else T["standby"] for k in lad],
                          ["bottom center", "top center", "top center", "bottom center"][:len(lad)],
                          dict(color=T["rule"], width=1.5, dash="dot")),
                     dots([SPY], "markers+text", [T["muted"]], "top center")])
    dd = -table.loc[[*lad, SPY], "Max drawdown"]
    fig.update_xaxes(title="Worst fall from a peak (smaller is better →)", tickformat=".0%",
                     range=[dd.max() + 0.025, dd.min() - 0.025])  # reversed, padded so the end labels fit
    fig.update_yaxes(title="Return a year", tickformat=".0%")
    show(fig, 420)
    st.html("<p class='note'>Up is more return, right is a smaller worst fall. Picking and weighting the stocks moves up "
            "and right; the rules and the insurance then give back some return to move further right.</p>")

    st.markdown("<h3>Why the protected versions earn less</h3>", unsafe_allow_html=True)
    lift = lambda a, b, c: table.at[a, c] - table.at[b, c]  # noqa: E731
    st.markdown(
        f"<p class='lede'>Protection is paid for every year but only pays out in a fall. The <b>emergency rules</b> "
        f"gave up {lift(MAIN, TRIG_V, 'CAGR') * 100:.1f} points a year of return (selling into falls, cash waiting to buy "
        f"back) to cut the worst fall from {pct(-table.at[MAIN, 'Max drawdown'], False)} to "
        f"{pct(-table.at[TRIG_V, 'Max drawdown'], False)}. The <b>puts</b> gave up "
        f"another {lift(TRIG_V, FULL, 'CAGR') * 100:.1f} points a year, close to their net cost of "
        f"{pct(-hs['P&L / yr of avg value'], False)} a year, to cut it further to "
        f"{pct(-table.at[FULL, 'Max drawdown'], False)}. Like home insurance, most years the premium is simply "
        "spent; the chart shows the year it paid back.</p>", unsafe_allow_html=True)
    yr = hlog_.assign(year=pd.to_datetime(hlog_["date"]).dt.year).groupby("year")["cash"]
    paid_y, got_y = yr.apply(lambda c: -c[c < 0].sum()), yr.apply(lambda c: c[c > 0].sum())
    fig = go.Figure([go.Bar(x=paid_y.index, y=paid_y, name="Premium paid", marker=dict(color=T["down"]),
                            hovertemplate="%{x}: paid $%{y:,.0f}<extra></extra>"),
                     go.Bar(x=got_y.index, y=got_y, name="Got back (puts sold or paid out)", marker=dict(color=T["up"]),
                            hovertemplate="%{x}: got back $%{y:,.0f}<extra></extra>")])
    fig.update_layout(barmode="group")
    fig.update_xaxes(type="category")
    fig.update_yaxes(tickprefix="$")
    show(fig, 340)
    st.html(f"<p class='note'>Option cash flows of “{FULL}” each calendar year, after bid-ask spreads and commissions"
            f"{f', to {long_date(d1)}' if d1.month < 12 else ''}. Puts still open at the end are worth "
            f"${held_end:,.0f}.</p>")

    st.markdown("<h2>Checks the engine passes</h2>", unsafe_allow_html=True)
    ref = backtest.spy_from_dividends(navs.index)
    years = (d1 - d0).days / 365.25
    gap = table.at[SPY, "CAGR"] - ((ref.iloc[-1] / ref.iloc[0]) ** (1 / years) - 1)
    cap = extra["caps"].loc[FULL]
    checks = [("Prices are right", f"SPY rebuilt independently from closes and dividends matches the engine within "
               f"{abs(gap):.3%} a year", abs(gap) < 0.001),
              ("Caps hold every day", f"Largest stock {cap['max stock']:.1%}, largest sector {cap['max sector']:.1%}, "
               f"against caps of {portfolio.P['max_weight']:.0%} / {portfolio.P['max_sector']:.0%}",
               cap["stock days over"] == 0 and cap["sector days over"] == 0),
              ("No peeking ahead", "A run stopped at the end of a year gives exactly the values of the full run up to "
               "that point (`uv run validate.py --check`)", None)]
    for name, what, ok in checks:
        icon = ":material/check_circle:" if ok else ":material/cancel:" if ok is False else ":material/science:"
        st.markdown(f"{icon} **{name}**: {what}")

    st.markdown("<h2>The honest test: out of sample</h2>", unsafe_allow_html=True)
    wf_saved = validate.load() if saved_for_start(validate.OUT) else None
    if wf_saved is None:
        st.info("No walk-forward runs saved for this start date yet (`uv run validate.py`).")
    else:
        wfr = walk_forward_report((validate.OUT / "navs.parquet").stat().st_mtime)
        o, wfk = wfr["oos"], "Walk-forward (out of sample)"
        st.markdown(
            f"<p class='lede'>Settings that look good on 2018–2026 were chosen knowing 2018–2026. So each year from "
            f"{validate.V['first_test']}, the settings were re-picked from {len(wf_saved[1])} candidates using only "
            f"the years before, then run on the next year they had never seen. Chained together: "
            f"<b>{pct(o.at[wfk, 'CAGR'], False)}</b> a year with a worst fall of <b>{pct(o.at[wfk, 'Max drawdown'])}</b>, "
            f"against {pct(o.at[SPY, 'CAGR'], False)} and {pct(o.at[SPY, 'Max drawdown'])} for SPY over the same "
            "years. Details are on the Performance tab.</p>", unsafe_allow_html=True)
        cv = wfr["curves"][[wfk, SPY]] * backtest.CAP["total"]
        fig = go.Figure([go.Scatter(x=cv.index, y=cv[k], name=k, line=dict(color=c, width=w, dash=dash),
                                    hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>" + k + "</extra>")
                         for k, c, w, dash in [(SPY, T["muted"], 1.6, "dot"), (wfk, T["core"], 2.6, "solid")]])
        fig.update_yaxes(tickprefix="$")
        show(fig, 380)

    st.markdown("<h2>What this backtest cannot tell you</h2>", unsafe_allow_html=True)
    st.markdown(
        "- **It is not a live record.** No money has been traded on it yet.\n"
        "- **Option prices are modelled**, calibrated on real quotes from 2020–26; before 2020 the same model is used "
        "without real prices to check it.\n"
        "- **No taxes, fees beyond slippage and option commissions, or market impact**; fractional shares are assumed.\n"
        "- **Free data sources**, with some gaps in older price histories.\n"
        f"- **Eight-odd years hold only a few crises** (Q4 2018, COVID, 2022, April 2025). The Stress tab replays "
        "older ones on today's portfolio.\n"
        "- Hypothetical results; past simulated performance does not predict future returns.")
    if any(SETTINGS):
        st.html("<p class='note'>Custom settings are on, so the numbers above use them, not the config defaults.</p>")

with tab_perf:
    navs, table, trades, extra = backtest_runs(START, VERSION)
    LINES = {"SPY buy & hold": (T["muted"], "dot", 1.8), "Core 10 buy & hold": (T["rule"], "solid", 1.4),
             "Core 10 monthly rebalance": (T["standby"], "solid", 1.6)}
    LINES |= {k: (T["standby"], "solid" if k == MAIN else "dash", 1.6 if k == MAIN else 1.0) for k in OPTS}
    TRIG_V, FULL = extra["trigger_variant"], extra["full_variant"]
    tl = extra["full_triggers"]  # the fixed-puts strategy's own trigger log (it reads its own value)
    LINES[TRIG_V] = (T["up"], "solid", 1.8)
    LINES |= {"Hedged: fixed puts + delta hedge": (T["ink"], "solid", 1.6), "Hedged: fixed puts + gamma scalp": (T["ink"], "dash", 1.6),
              "Hedged: regime puts": (T["core"], "dash", 2.2), "Hedged: long-dated puts": (T["down"], "solid", 1.6),
              "Hedged: diagonal puts": (T["down"], "dash", 1.6),
              "Hedged: long-dated puts + call overwrite": (T["down"], "dot", 1.6), backtest.SANDBOX: (T["up"], "dot", 2.4)}
    LINES[FULL] = (T["core"], "solid", 2.8)  # the strategy this dashboard is about: drawn last, on top
    LINES = {k: v for k, v in LINES.items() if k in navs}  # the sandbox line only once its legs are saved
    cap, reserve = backtest.CAP["total"], backtest.CAP["reserve"]
    fv = table["Final value"] / 1e6
    st.markdown(
        f"<p class='story'>${cap / 1e6:.0f}M invested on <b>{long_date(navs.index[0])}</b> was worth "
        f"<b class='core'>${fv[FULL]:.2f}M</b> with the <b class='core'>“{FULL}”</b> strategy by "
        f"<b>{long_date(navs.index[-1])}</b> (max drawdown {pct(table.at[FULL, 'Max drawdown'])}), against "
        f"<b>${fv['SPY buy & hold']:.2f}M</b> in SPY (max drawdown {pct(table.at['SPY buy & hold', 'Max drawdown'])}) "
        f"and <b>${fv[MAIN]:.2f}M</b> with plain {MAIN.lower()} weights and no triggers or hedges.</p>"
        f"<p class='lede'>The core portfolios hold {1 - reserve:.0%} in stocks and {reserve:.0%} in cash earning the "
        f"3-month T-bill rate (the future hedge reserve); SPY is 100% invested. Trades fill at the close the day after "
        f"each decision, with {backtest.COSTS['slippage_bps']} bps slippage ({backtest.COSTS['slippage_bps_stress']} bps "
        f"when VIX is above {backtest.COSTS['stress_vix']}). The five optimisers hold the same names each month (up to "
        f"{portfolio.P['target_holdings']}, with standby swaps and a yearly universe refresh); only the weights differ. "
        f"<b>{TRIG_V}</b> adds the triggers: emergency rebalances on sharp falls, cash on a "
        f"{-(backtest.TRIG | extra['trig'])['drawdown']:.0%} drawdown, tighter caps "
        f"when VIX or volatility spikes" + (", and trims of single stocks that break down." if (backtest.TRIG | extra["trig"])["stock_level"]
                                            else ". Single-stock trims are switched off: they cost more return than they saved.")
        + f" <b>{FULL}</b> adds the hedge book on top: always-on SPY puts, put spreads on triggers and on large risky "
        "holdings (see the Hedging tab).</p>",
        unsafe_allow_html=True)

    st.markdown("<h2>Growth of $1M</h2>", unsafe_allow_html=True)
    log = st.toggle("Log scale", value=False)
    fig = go.Figure([go.Scatter(x=navs.index, y=navs[k], name=k, line=dict(color=c, dash=dash, width=w),
                                visible=shown(k), hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>" + k + "</extra>")
                     for k, (c, dash, w) in LINES.items()])
    port_ev = tl[tl["level"] == "Portfolio"]
    MARK = {"3-day": (T["down"], "triangle-down"), "drawdown": (T["down"], "x"), "VIX": (T["core"], "diamond"),
            "20d vol": (T["core"], "diamond-open"), "SPY <": (T["down"], "triangle-down-open"),
            "re-entry": (T["up"], "triangle-up")}
    for key, (c, sym) in MARK.items():
        ev = port_ev[port_ev["trigger"].str.startswith(key)]
        if len(ev):
            fig.add_trace(go.Scatter(x=ev["fill"], y=navs[FULL][ev["fill"]], mode="markers", name=ev["trigger"].iloc[0],
                                     marker=dict(color=c, symbol=sym, size=9, line=dict(width=1, color=T["ink"])),
                                     customdata=ev[["action"]], legendgroup="triggers",
                                     hovertemplate="%{x|%d %b %Y}  %{customdata[0]}<extra>" + ev["trigger"].iloc[0] + "</extra>"))
    fig.update_yaxes(tickprefix="$", type="log" if log else "linear")
    show(fig, 540)
    st.html(f"<p class='note'>Markers sit on the “{FULL}” line on the day each action filled (decided at the "
            f"previous close); each onset also buys a SPY put spread. Every event is in the trigger log below. The other "
            f"triggered strategies read their own value, so their dates differ a little. The earnings trigger needs an "
            f"earnings-date source.</p>")

    st.markdown("<h2>Drawdown from the previous peak</h2>", unsafe_allow_html=True)
    fig = go.Figure([go.Scatter(x=navs.index, y=backtest.drawdown(navs[k]), name=k, visible=shown(k),
                                line=dict(color=c, dash=dash, width=w * 0.7),
                                hovertemplate="%{x|%d %b %Y}  %{y:.1%}<extra>" + k + "</extra>")
                     for k, (c, dash, w) in LINES.items()])
    fig.update_yaxes(tickformat=".0%")
    show(fig, 380)

    # trigger timeline
    TT = backtest.TRIG | extra["trig"]
    spans_ = backtest.trigger_spans(tl.to_dict("records"), navs.index, TT["derisk"])
    vix_hi = extra["vix"].shift().reindex(navs.index) > TT["vix"]  # the caps on a fill day read the decision day's VIX
    st.markdown(f"<h2>When the “{FULL}” was defensive</h2><p class='lede'>Each lane is one kind of defence, on the "
                "days it was in force (fill dates). Tight caps run from a VIX or volatility trigger until both are calm "
                "again; the cash lane's height is the share of the stocks moved to cash after a drawdown, bought back in "
                "two halves.</p>", unsafe_allow_html=True)

    def runs_of(mask):
        g = (mask != mask.shift()).cumsum()
        return [(s.index[0], s.index[-1]) for _, s in mask.groupby(g) if s.iloc[0]]

    def lane_trace(mask, y, colour, name, h=0.32):
        xs_, ys_ = [], []
        for a_, b_ in runs_of(mask):
            xs_ += [a_, b_, b_, a_, a_, None]
            ys_ += [y - h, y - h, y + h, y + h, y - h, None]
        return go.Scatter(x=xs_, y=ys_, fill="toself", fillcolor=colour, line=dict(width=0, color=colour), mode="lines",
                          name=name, hoverinfo="skip", showlegend=False)

    lanes = [f"VIX above {TT['vix']:g}", "Tight caps", "Stocks in cash", "Trigger fires"]
    fig = go.Figure([lane_trace(vix_hi, 0, T["core"], lanes[0]), lane_trace(spans_["tight"], 1, T["standby"], lanes[1])])
    base_y = 2 - 0.32
    fig.add_trace(go.Scatter(x=navs.index, y=[base_y] * len(navs), mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=navs.index, y=base_y + 0.64 * spans_["derisked"] / max(TT["derisk"], 1e-9),
                             fill="tonexty", fillcolor=T["down"], mode="lines", line=dict(width=0, color=T["down"],
                             shape="hv"), customdata=spans_["derisked"], showlegend=False,
                             hovertemplate="%{x|%d %b %Y}  %{customdata:.0%} of stocks in cash<extra></extra>"))
    for key, (c, sym) in MARK.items():
        ev = port_ev[port_ev["trigger"].str.startswith(key)]
        if len(ev):
            fig.add_trace(go.Scatter(x=ev["fill"], y=[3] * len(ev), mode="markers", name=ev["trigger"].iloc[0],
                                     marker=dict(color=c, symbol=sym, size=9, line=dict(width=1, color=T["ink"])),
                                     customdata=ev[["action"]],
                                     hovertemplate="%{x|%d %b %Y}  %{customdata[0]}<extra>" + ev["trigger"].iloc[0] + "</extra>"))
    style(fig, 340)
    fig.update_yaxes(tickvals=list(range(len(lanes))), ticktext=lanes, range=[3.6, -0.6], showgrid=False)
    fig.update_layout(legend=dict(y=-0.22), margin=dict(b=60))
    render(fig)
    st.html(f"<p class='note'>Tight caps on {pct(spans_['tight'].mean(), False)} of days, some stocks in cash on "
            f"{pct((spans_['derisked'] > 0).mean(), False)} (on average {pct(spans_['derisked'].mean(), False)} of the "
            f"stocks over the whole backtest), VIX above {TT['vix']:g} on {pct(vix_hi.mean(), False)}.</p>")

    # drawdown anatomy
    st.markdown(f"<h2>The worst drawdowns, taken apart</h2><p class='lede'>The five deepest falls of the "
                f"“{FULL}”: how long it took to hit bottom and how long to climb back to the old peak, with SPY over "
                "the same days.</p>", unsafe_allow_html=True)
    eps = backtest.drawdown_episodes(navs[FULL])
    spy_nav = navs["SPY buy & hold"]
    eps["spy_fall"] = [spy_nav[t_] / spy_nav[p_] - 1 for p_, t_ in zip(eps["peak"], eps["trough"])]
    eps["spy_dd"] = [backtest.drawdown(spy_nav.loc[p_:(r_ if pd.notna(r_) else spy_nav.index[-1])]).min()
                     for p_, r_ in zip(eps["peak"], eps["recovered"])]
    ep_lab = [f"{p_:%b %Y} ({pct(d_)})" for p_, d_ in zip(eps["peak"], eps["depth"])]
    fig = go.Figure([
        go.Bar(y=ep_lab, x=eps["days down"], orientation="h", name="Days to the bottom", marker_color=T["down"],
               hovertemplate="%{y}: %{x} trading days down<extra></extra>"),
        go.Bar(y=ep_lab, x=eps["days to recover"].fillna(0), orientation="h", name="Days back to the peak",
               marker_color=T["up"], hovertemplate="%{y}: %{x} trading days to recover<extra></extra>")])
    fig.update_layout(barmode="stack", legend=dict(traceorder="normal"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Trading days")
    a, b = st.columns([1, 1.2], gap="large")
    with a:
        show(fig, 300)
    b.html("<table class='tbl'><tr><th>Peak</th><th>Bottom</th><th>Back at peak</th><th class='num'>Depth</th>"
           "<th class='num'>SPY, peak to bottom</th><th class='num'>SPY max DD, same days</th></tr>" + "".join(
               f"<tr><td>{r.peak:%d %b %Y}</td><td>{r.trough:%d %b %Y}</td>"
               f"<td>{'not yet' if pd.isna(r.recovered) else f'{r.recovered:%d %b %Y}'}</td>"
               f"<td class='num'>{pct(r.depth)}</td><td class='num'>{pct(r.spy_fall)}</td>"
               f"<td class='num'>{pct(r.spy_dd)}</td></tr>" for r in eps.itertuples()) + "</table>")

    st.markdown("<h2>Metrics</h2><p class='lede'>Sharpe and Sortino use returns above the T-bill rate. Turnover is "
                "one-way per year, excluding the first purchase. Beta is against SPY on daily returns.</p>",
                unsafe_allow_html=True)
    fmt = {"CAGR": pct, "Volatility": lambda x: pct(x, False), "Max drawdown": pct,
           "Turnover / yr": lambda x: pct(x, False), "Positive months": lambda x: pct(x, False),
           "Sharpe": "{:.2f}".format, "Sortino": "{:.2f}".format, "Calmar": "{:.2f}".format, "Beta": "{:.2f}".format,
           "Longest drawdown (days)": "{:.0f}".format, "Costs paid": "${:,.0f}".format,
           "Final value": "${:,.0f}".format, "Hedge cost / yr": pct, "Hedge P&L / yr": pct}
    st.html("<table class='tbl'><tr><th>Metric</th>" + "".join(f"<th class='num'>{k}</th>" for k in table.index)
            + "</tr>" + "".join(f"<tr><td>{m}</td>" + "".join(f"<td class='num'>{fmt[m](table.at[k, m])}</td>"
                                                              for k in table.index) + "</tr>" for m in table.columns)
            + "</table>")

    st.markdown("<h2>Monthly returns</h2>", unsafe_allow_html=True)
    pick = st.segmented_control("Portfolio", list(navs), default=FULL, key="heat") or FULL
    mr = backtest.monthly_returns(navs[pick])
    grid = mr.groupby([mr.index.year, mr.index.month]).first().unstack()
    yearly = navs[pick].resample("YE").last()
    yearly = yearly / yearly.shift(fill_value=navs[pick].iloc[0]) - 1
    grid["Year"] = yearly.values
    months = [pd.Timestamp(2000, m, 1).strftime("%b") for m in range(1, 13)] + ["Year"]
    lim = float(np.nanmax(np.abs(grid.iloc[:, :12].values)))
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=months, y=[str(y) for y in grid.index], zmin=-lim, zmax=lim, zmid=0,
        colorscale=[[0, T["down"]], [0.5, T["panel"]], [1, T["up"]]], showscale=False, xgap=2, ygap=2,
        text=[[pct(v) for v in row] for row in grid.values], texttemplate="%{text}",
        textfont=dict(family=FONT, size=11, color=T["ink"]),
        hovertemplate="%{x} %{y}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category", tickmode="linear", dtick=1)
    fig.update_xaxes(side="top", showgrid=False)
    show(fig, 40 + 34 * len(grid))
    st.html("<p class='note'>The Year column runs from the first day for the first year and to the last price for "
            "the latest one.</p>")

    # turnover and costs
    st.markdown("<h2>Where the trading comes from</h2><p class='lede'>Stock value traded each month, by why it was "
                "traded, and what trading cost: slippage on stocks, bid-ask and commissions on options. The first "
                "purchase is left out.</p>", unsafe_allow_html=True)
    tv = st.segmented_control("Strategy", strategies(extra), default=FULL, key="turn_v") or FULL
    tt_ = trades[tv][trades[tv]["date"] > navs.index[0]]
    flog_v = (extra["full_trigger_logs"][tv].to_dict("records") if tv in extra["full_trigger_logs"]
              else extra["triggers"].to_dict("records") if tv == TRIG_V else [])
    why = pd.Series(backtest.trade_reasons(tt_, extra["log"].to_dict("records"), flog_v, set(extra["path"])),
                    index=tt_.index)
    bucket = np.select([why.str.startswith("swapped"), why.str.startswith("added"),
                        why.isin(["left the index", "stopped trading"]), why == "monthly rebalance", why == "cap trim"],
                       ["Swaps", "Adds", "Exits", "Monthly rebalance", "Cap trims"], default="Triggers")
    month = tt_["date"].dt.to_period("M").dt.to_timestamp()
    traded = tt_.groupby([month, bucket])["notional"].sum().unstack(fill_value=0.0)
    costs = pd.DataFrame({"Stock slippage": tt_.groupby(month)["cost"].sum()})
    if tv in extra["hedge_runs"]:
        hl_ = extra["hedge_runs"][tv][0]
        costs["Option bid-ask + commissions"] = hl_.groupby(hl_["date"].dt.to_period("M").dt.to_timestamp())["cost"].sum()
    costs = costs.fillna(0.0)
    BUCKET_COLOR = {"Monthly rebalance": T["standby"], "Swaps": T["core"], "Adds": T["up"], "Exits": T["muted"],
                    "Triggers": T["down"], "Cap trims": T["ink"]}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.65, 0.35],
                        subplot_titles=["Stock value traded per month", "Costs per month"])
    for c in [k for k in BUCKET_COLOR if k in traded]:
        fig.add_trace(go.Bar(x=traded.index, y=traded[c], name=c, marker_color=BUCKET_COLOR[c],
                             hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra>" + c + "</extra>"), row=1, col=1)
    for c, colour in zip(costs, [T["standby"], T["down"]]):
        fig.add_trace(go.Bar(x=costs.index, y=costs[c], name=c, marker_color=colour, marker_pattern_shape="/",
                             hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra>" + c + "</extra>"), row=2, col=1)
    style(fig, 560)
    fig.update_layout(barmode="stack", margin=dict(t=50))
    fig.update_yaxes(tickprefix="$")
    fig.update_annotations(font=dict(family=FONT, color=T["muted"], size=13), x=0, xanchor="left")
    render(fig)
    share = traded.sum() / traded.values.sum()
    st.html("<p class='note'>Share of stock value traded: " + ", ".join(f"{k.lower()} {pct(v, False)}" for k, v in
            share.sort_values(ascending=False).items()) + f". Costs in all: ${costs.values.sum():,.0f}.</p>")

    with st.expander(f"Trigger log, “{FULL}” ({len(port_ev)} portfolio, {len(tl) - len(port_ev)} stock events)"):
        st.dataframe(tl.assign(decision=tl["decision"].dt.date, fill=tl["fill"].dt.date), hide_index=True,
                     width="stretch", column_config={"decision": "Decided", "fill": "Filled", "level": "Level",
                                                     "trigger": "Trigger", "ticker": "Ticker", "action": "Action"})

    t = trades[pick]
    with st.expander(f"Trades, {pick} ({len(t)})"):
        num = st.column_config.NumberColumn
        st.dataframe(t.assign(date=t["date"].dt.date, **{"return": t["return"] * 100}), hide_index=True,
                     width="stretch", column_config={
                         "date": "Date", "ticker": "Ticker", "side": "Side",
                         "shares": num("Shares", format="%.2f"), "price": num("Price", format="dollar"),
                         "notional": num("Value traded", format="dollar"), "cost": num("Cost", format="dollar"),
                         "cost_per_share": num("Cost / share", format="$%.4f"),
                         "avg_cost": num("Avg buy price", format="dollar",
                                         help="Average price paid per share of the position before this trade"),
                         "return": num("Return since bought", format="%+.1f%%",
                                       help="Sell price vs average buy price, dividends included; blank for buys")})
        st.html("<p class='note'>Prices are dividend-adjusted closes, so they sit below the actual trading prices "
                "of the time, and returns include dividends. Costs are slippage only: commissions are $0.</p>")

    # Phase 9: walk-forward, read from data/walkforward/ (uv run validate.py)
    st.markdown("<h2>Walk-forward: out of sample</h2>", unsafe_allow_html=True)
    wf_saved = validate.load() if saved_for_start(validate.OUT) else None
    if wf_saved is None:
        st.info("No walk-forward runs saved for this start date yet. Run `uv run validate.py` (48 runs of the full strategy, about "
                "40 s each), then reload.")
    else:
        wf = walk_forward_report((validate.OUT / "navs.parquet").stat().st_mtime)
        grid_cols, m = list(wf_saved[1].columns), wf["metric"]
        st.markdown(
            f"<p class='lede'>Each year from {validate.V['first_test']} the strategy is re-chosen from "
            f"{len(wf_saved[1])} settings (optimiser, covariance lookback, drawdown trigger, base put size and "
            f"strike): the one with the best {m} from {long_date(wf_saved[0].index[0])} to the end of the year "
            "before is frozen and run for the next year. Chaining those years gives a curve that never saw its own "
            "future. The best-in-hindsight line picked its settings knowing the whole period; the gap between the "
            "two is what the choice of settings is worth after the fact.</p>", unsafe_allow_html=True)
        curves = wf["curves"]
        colours = [T["core"], T["standby"], T["up"], T["muted"]]
        fig = go.Figure([go.Scatter(x=curves.index, y=curves[k] * cap, name=k,
                                    line=dict(color=colours[i % 4], width=2.6 if i == 0 else 1.5,
                                              dash="dot" if k == "SPY buy & hold" else "solid"),
                                    hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>" + k + "</extra>")
                         for i, k in enumerate(curves)])
        fig.update_yaxes(tickprefix="$")
        show(fig, 460)
        o = wf["oos"]
        st.html("<table class='tbl'><tr><th>Metric</th>" + "".join(f"<th class='num'>{k}</th>" for k in o.index)
                + "</tr>" + "".join(f"<tr><td>{c}</td>" + "".join(f"<td class='num'>{fmt[c](o.at[k, c])}</td>"
                                                                  for k in o.index) + "</tr>"
                                    for c in ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar"]) + "</table>")

        st.markdown("<h3>Settings chosen each year</h3>", unsafe_allow_html=True)
        p = wf["picks"]
        # one row per setting, colour = position of the chosen value in its grid list
        z = [[validate.V["grid"][k].index(v) / max(len(validate.V["grid"][k]) - 1, 1) for v in p[k]] for k in grid_cols]
        fig = go.Figure(go.Heatmap(
            z=z, x=[str(y) for y in p.index], y=grid_cols, zmin=0, zmax=1, showscale=False, xgap=3, ygap=3,
            colorscale=[[0, T["standby"]], [1, T["core"]]],
            text=[[f"{v:.0%}" if isinstance(v, float) else str(v) for v in p[k]] for k in grid_cols],
            texttemplate="%{text}", textfont=dict(family=FONT, size=12, color=T["ink"]),
            hovertemplate="Test %{x}: %{y} = %{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(side="top", showgrid=False, type="category")
        show(fig, 60 + 44 * len(grid_cols))
        st.html("<p class='note'>Each column is one test year, chosen on data up to the end of the year before. "
                "Stable rows mean the setting doesn't depend on which years you look at. A change of settings costs a "
                f"full round trip of the stocks ({pct(p['switch cost'].max(), sign=False)} of value) on the first "
                "test day. Test-year returns, after that cost: "
                + ", ".join(f"{y} {pct(r)}" for y, r in p["test return"].items()) + ".</p>")

        st.markdown("<h3>Sensitivity, whole period</h3>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        sx = c1.selectbox("Across", grid_cols, index=grid_cols.index("base_ratio"))
        sy = c2.selectbox("Down", grid_cols, index=grid_cols.index("base_moneyness"))
        sm = c3.selectbox("Metric", ["Calmar", "Sharpe", "CAGR", "Max drawdown", "Volatility"])
        if sx == sy:
            st.info("Pick two different settings.")
        else:
            piv = wf["full"].pivot_table(index=sy, columns=sx, values=sm, aggfunc="mean")
            txt = [[fmt[sm](v) for v in row] for row in piv.values]
            # colour range at least ±10% of the mean, so near-equal cells don't show as red vs green
            mid = float(np.nanmean(piv.values))
            half = max(float(np.nanmax(np.abs(piv.values - mid))), 0.1 * abs(mid))
            fig = go.Figure(go.Heatmap(
                z=piv.values, x=[str(v) for v in piv.columns], y=[str(v) for v in piv.index], showscale=False,
                zmin=mid - half, zmax=mid + half,
                colorscale=[[0, T["down"]], [0.5, T["panel"]], [1, T["up"]]], xgap=3, ygap=3,
                text=txt, texttemplate="%{text}", textfont=dict(family=FONT, size=13, color=T["ink"]),
                hovertemplate=f"{sx} %{{x}}, {sy} %{{y}}: %{{text}}<extra></extra>"))
            fig.update_xaxes(type="category", title=sx, showgrid=False)
            fig.update_yaxes(type="category", title=sy, showgrid=False)
            show(fig, 320)
            st.html(f"<p class='note'>{sm} of the full strategy {long_date(wf_saved[0].index[0])} to "
                    f"{long_date(wf_saved[0].index[-1])}, averaged over the other settings. In-sample: this is where "
                    "settings look good with hindsight, not what the walk-forward could have known.</p>")

# ---------- Portfolio tab ----------
# dataviz reference palette, categorical slots 1-7 (validated light / dark); more sectors fold into "Other sectors"
SERIES = {"light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"],
          "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9"]}
NEUTRAL = {"Other sectors": T["muted"], "Cash": "#33415C" if dark else "#C9D1DD", "Puts": T["standby"]}
OFF_BOOK = ["Cash", "Puts"]


def rgba(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def sector_groups(h):
    """Colour key for one scenario: the 7 sectors with the most weight on any day keep their own colour (fixed for
    the whole scenario, so a sector never changes colour), the rest fold into "Other sectors"; cash and puts grey.
    -> (holdings with a `group` column, {group: colour}, group order)."""
    stocks = h[~h["ticker"].isin(OFF_BOOK)]
    peak = stocks.groupby(["date", "sector"])["weight"].sum().groupby(level="sector").max().sort_values(ascending=False)
    top = list(peak.index[:7])
    group = h["sector"].where(h["sector"].isin(top), "Other sectors")
    group = group.mask(h["ticker"] == "Cash", "Cash").mask(h["ticker"] == "Puts", "Puts")
    order = top + [g for g in ["Other sectors", *OFF_BOOK] if g in set(group)]
    return h.assign(group=group), dict(zip(top, SERIES["dark" if dark else "light"])) | NEUTRAL, order


def slice_text(w, floor=0.02):
    """Pie labels for slices of at least `floor` only, so empty and tiny slices aren't labelled "0%"."""
    return [f"{x:.0%}" if x >= floor else "" for x in w]


def group_weights(h, order):
    return h.pivot_table(index="date", columns="group", values="weight", aggfunc="sum").reindex(columns=order).fillna(0.0)


def traded_on(trades, d):
    t = trades[trades["date"] == d]
    return list(dict.fromkeys(t.loc[t["side"] == "Buy", "ticker"])), list(dict.fromkeys(t.loc[t["side"] == "Sell", "ticker"]))


def replay(h, nav, trades, n, colors, order, base="injection day", label_every=21, held_only=False):
    """Play-button replay: the value line with a moving dot, the sector donut and every holding's weight, one frame
    per day in `h`. Bars outlined green were bought that day, red sold. n: the stress end (dashed line), or None.
    held_only: rows are that frame's holdings (plus names just sold), largest first, instead of one fixed row for
    every name ever held; for long runs where most names come and go."""
    days = list(h["date"].drop_duplicates().sort_values())
    rel = nav / nav.iloc[0]
    stocks = h[~h["ticker"].isin(OFF_BOOK)]
    first = stocks[stocks["date"] == days[0]].sort_values("weight", ascending=False)["ticker"].tolist()
    tickers = first + [t for t in stocks.sort_values("date")["ticker"].unique() if t not in first]  # fixed rows
    group_of = stocks.drop_duplicates("ticker").set_index("ticker")["group"]
    sector_of = stocks.drop_duplicates("ticker").set_index("ticker")["sector"]
    gw = group_weights(h, order)
    w = stocks.pivot_table(index="date", columns="ticker", values="weight").reindex(index=days, columns=tickers).fillna(0.0)
    xmax = float(w.max().max()) * 1.35

    def rows(i):
        if not held_only:
            return tickers
        now = w.loc[days[i]]
        now = list(now[now > 1e-6].sort_values(ascending=False).index)
        before = w.loc[days[i - 1]] if i else now
        return now + [t for t in w.columns if i and before[t] > 1e-6 and t not in now]  # sold: a 0 bar, outlined red

    k = max(len(rows(i)) for i in range(len(days))) if held_only else len(tickers)

    def caption(d):
        b, s = traded_on(trades, d)
        return (f"<b>{pd.Timestamp(d):%d %b %Y}</b>   value {rel[d]:.3f}× {base}"
                + (f"   ·   <span style='color:{T['up']}'>bought {', '.join(b)}</span>" if b else "")
                + (f"   ·   <span style='color:{T['down']}'>sold {', '.join(s)}</span>" if s else ""))

    def axis(i):
        r = rows(i)
        return dict(tickvals=list(range(k)), ticktext=full_names(r) + [""] * (k - len(r))) if held_only else \
            dict(tickvals=tickers, ticktext=full_names(tickers))

    def moving(i):
        d = days[i]
        b, s = traded_on(trades, d)
        r = rows(i)
        y = list(range(len(r))) if held_only else r
        edge = [T["up"] if t in b else T["down"] if t in s else "rgba(0,0,0,0)" for t in r]
        return [
            go.Scatter(x=[d], y=[rel[d]], mode="markers", hoverinfo="skip", showlegend=False,
                       marker=dict(size=12, color=T["core"], line=dict(color=T["bg"], width=2))),
            go.Pie(labels=order, values=gw.loc[d].clip(lower=0).to_numpy(), sort=False, direction="clockwise",
                   hole=0.55, text=slice_text(gw.loc[d]), textinfo="text", textfont=dict(color=T["ink"]),
                   insidetextorientation="horizontal",
                   marker=dict(colors=[colors[g] for g in order], line=dict(color=T["bg"], width=2)),
                   hovertemplate="%{label}: %{percent}<extra></extra>"),
            go.Bar(x=w.loc[d, r].to_numpy(), y=y, orientation="h", showlegend=False,
                   marker=dict(color=[colors[group_of[t]] for t in r], line=dict(color=edge, width=3)),
                   text=["▲ bought" if t in b else "▼ sold" if t in s else "" for t in r], textposition="outside",
                   textfont=dict(color=T["muted"], size=11), cliponaxis=False,
                   customdata=[[f, sector_of[t]] for f, t in zip(full_names(r), r)],
                   hovertemplate="%{customdata[0]} (%{customdata[1]}): %{x:.1%}<extra></extra>")]

    fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{"type": "domain"}, {}]],
                        row_heights=[0.24, 0.76], column_widths=[0.4, 0.6], vertical_spacing=0.08, horizontal_spacing=0.2,
                        subplot_titles=[f"Portfolio value, × {base}", "Sectors", "Holdings, weight"])
    fig.add_trace(go.Scatter(x=rel.index, y=rel, line=dict(color=T["core"], width=2), showlegend=False,
                             hovertemplate="%{x|%d %b %Y}  %{y:.3f}×<extra></extra>"), 1, 1)
    first_data = moving(0)
    fig.add_trace(first_data[0], 1, 1)
    fig.add_trace(first_data[1], 2, 1)
    fig.add_trace(first_data[2], 2, 2)
    if n is not None:
        fig.add_vline(x=rel.index[min(n, len(rel) - 1)], line=dict(color=T["down"], dash="dash", width=1), row=1, col=1)
    fig.frames = [go.Frame(data=moving(i), traces=[1, 2, 3], name=str(i),
                           layout=dict(title_text=caption(d), yaxis2=axis(i)) if held_only else dict(title_text=caption(d)))
                  for i, d in enumerate(days)]
    play = dict(frame=dict(duration=110, redraw=True), fromcurrent=True, transition=dict(duration=0))
    btn = dict(bgcolor=T["panel"], bordercolor=T["rule"], font=dict(color=T["ink"], family=FONT))
    style(fig, max(1000, 300 + 16 * k))  # taller when there are many rows of names
    fig.update_layout(
        title=dict(text=caption(days[0]), x=0, xanchor="left", font=dict(size=14, color=T["ink"])),
        margin=dict(t=70, b=170), legend=dict(orientation="h", x=0, y=-0.06, yanchor="top"),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.17, xanchor="left", yanchor="top",
                          showactive=False, pad=dict(t=0, r=8), **btn, buttons=[
                              dict(label="▶ Play", method="animate", args=[None, play]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.16, len=0.84, y=-0.15, yanchor="top", pad=dict(t=0),
                      currentvalue=dict(visible=False), font=dict(color=T["muted"], size=10), bgcolor=T["rule"],
                      bordercolor=T["rule"], tickcolor=T["rule"], activebgcolor=T["core"],
                      steps=[dict(method="animate", label=f"{pd.Timestamp(d):%b %y}" if i % label_every == 0 else "",
                                  args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                       transition=dict(duration=0))]) for i, d in enumerate(days)])])
    fig.update_xaxes(range=[0, xmax], tickformat=".0%", row=2, col=2)
    fig.update_yaxes(autorange="reversed", tickmode="array", tickfont=dict(size=10), row=2, col=2, **axis(0))
    if held_only:
        fig.update_yaxes(range=[k - 0.5, -0.5], autorange=False, row=2, col=2)  # same rows every frame
    fig.update_annotations(font=dict(family=FONT, color=T["muted"], size=13))
    render(fig)


with tab_port:
    navs, table, trades, extra = backtest_runs(START, VERSION)
    FULL = extra["full_variant"]
    v = st.segmented_control("Strategy", strategies(extra), default=FULL, key="port_v") or FULL
    w = extra["weights"][v]
    held = pd.Series({f: len(h) for f, (_, h) in extra["path"].items()})
    log = extra["log"]
    P_ = portfolio.P | extra["port"]  # with the Settings tab's overrides
    st.markdown(
        f"<p class='lede'>Every optimiser holds the same names: the core 10 at the start, then each month names that "
        f"left the index are sold, up to {P_['max_swaps']} holdings are swapped for a standby scoring at least "
        f"{P_['swap_margin']:.0%} higher (percentile points), and up to {P_['adds_per_month']} standbys are added until "
        f"there are {P_['target_holdings']}. Caps are on total value: {P_['max_weight']:.0%} per stock, "
        f"{P_['max_sector']:.0%} per sector, checked every day; one-way turnover is limited to {P_['turnover']:.0%} per "
        f"rebalance, swaps included (a swap that does not fit is phased in over the next months); index exits, adds and "
        f"cap trims are exempt.</p>", unsafe_allow_html=True)
    c = extra["caps"].loc[v]
    st.html("<div class='stats'>" + "".join(f"<div>{k}<b>{val}</b></div>" for k, val in [
        ("Names held now", f"{int((w.iloc[-1] > 1e-6).sum())} of {held.iloc[-1]}"),("Swaps", int(log["reason"].str.startswith("swapped for").sum())),
        ("Largest stock weight, any day", pct(c["max stock"], False)),
        ("Largest sector weight, any day", pct(c["max sector"], False)),
        ("Days over a cap", int(c["stock days over"] + c["sector days over"]))]) + "</div>")

    st.markdown("<h2>Weights over time</h2>", unsafe_allow_html=True)
    order = w.mean().sort_values(ascending=False).index
    order = [t for t in order if w[t].max() > 0]
    cash = 1 - w.sum(axis=1)
    fig = go.Figure([go.Scatter(x=w.index, y=w[t], name=t, stackgroup="w", mode="none",
                                hovertemplate="%{x|%d %b %Y}  %{y:.1%}<extra>" + t + "</extra>") for t in order]
                    + [go.Scatter(x=cash.index, y=cash, name="Cash", stackgroup="w", mode="none",
                                  fillcolor=T["rule"], hovertemplate="%{x|%d %b %Y}  %{y:.1%}<extra>Cash</extra>")])
    fig.update_layout(showlegend=False)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    show(fig, 480)

    st.markdown("<h2>Holdings, rebalance by rebalance</h2>", unsafe_allow_html=True)
    st.html("<p class='lede'>Press play to watch the portfolio from the start to today, one frame per monthly "
            "rebalance: the value, the sector mix and every holding. Bars outlined green are bought that day, red "
            "sold. Cash includes the puts for the hedged strategies.</p>")
    hp, colors_, order_ = sector_groups(rebalance_holdings(START, VERSION, v))
    replay(hp, navs[v], trades[v], None, colors_, order_, base="start", label_every=12, held_only=True)

    st.markdown("<h2>Sector exposure</h2>", unsafe_allow_html=True)
    sw = sector_weights(START, VERSION, v)
    fig = go.Figure([go.Scatter(x=sw.index, y=sw[s_], name=s_, stackgroup="s", mode="none",
                                hovertemplate="%{x|%d %b %Y}  %{y:.1%}<extra>" + s_ + "</extra>")
                     for s_ in sw.mean().sort_values(ascending=False).index])
    fig.add_hline(y=P_["max_sector"], line=dict(color=T["muted"], dash="dot", width=1))
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    show(fig, 420)
    st.html("<p class='note'>Sectors are point-in-time. The September 2018 GICS change moved Alphabet, Meta, Disney, "
            "Netflix and others into Communication Services, and March 2023 moved Visa, Mastercard and others into "
            "Financials, so some bands jump on those dates. The dotted line is the sector cap; a single sector stays "
            "under it, the stacked total does not.</p>")

    st.markdown("<h2>Name changes</h2>", unsafe_allow_html=True)
    st.dataframe(log.assign(date=log["date"].dt.date).iloc[::-1], hide_index=True, width="stretch", height=320,
                 column_config={"date": "Fill date", "ticker": "Ticker", "action": "Action", "reason": "Why"})
    t = trades[v]
    with st.expander(f"All trades, {v} ({len(t)})"):
        st.dataframe(t.assign(date=t["date"].dt.date), hide_index=True, width="stretch")
        st.html("<p class='note'>Trades between rebalance dates are cap trims: a stock or sector that drifted above "
                "its cap is sold back to it and the money waits in cash until the next rebalance.</p>")

# ---------- Risk tab ----------
with tab_risk:
    navs, table, trades, extra = backtest_runs(START, VERSION)
    v = st.segmented_control("Portfolio", list(navs), default=extra["full_variant"], key="risk_v") or extra["full_variant"]
    nav = navs[v]

    st.markdown("<h2>Rolling volatility, Sharpe and beta</h2>", unsafe_allow_html=True)
    rv = risk.rolling_vol(nav)
    spy_r = navs["SPY buy & hold"].pct_change()
    beta = nav.pct_change().rolling(252).cov(spy_r) / spy_r.rolling(252).var()
    ex_r = nav.pct_change() - extra["rf"]
    sharpe = ex_r.rolling(252).mean() / nav.pct_change().rolling(252).std() * np.sqrt(252)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.44, 0.28, 0.28],
                        subplot_titles=["Volatility (annualised)", "Sharpe ratio, past 252 days", "Beta to SPY, past 252 days"])
    for c_, col, wd in [("20d", T["standby"], 1), ("EWMA", T["core"], 1.6), ("252d", T["ink"], 1.6)]:
        fig.add_trace(go.Scatter(x=rv.index, y=rv[c_], name=f"{c_} vol", line=dict(color=col, width=wd),
                                 hovertemplate="%{x|%d %b %Y}  %{y:.1%}<extra>" + c_ + "</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sharpe.index, y=sharpe, showlegend=False, line=dict(color=T["core"], width=1.6),
                             hovertemplate="%{x|%d %b %Y}  %{y:.2f}<extra>Sharpe</extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=beta.index, y=beta, showlegend=False, line=dict(color=T["core"], width=1.6),
                             hovertemplate="%{x|%d %b %Y}  %{y:.2f}<extra>Beta</extra>"), row=3, col=1)
    fig.add_hline(y=0, line=dict(color=T["muted"], dash="dot", width=1), row=2, col=1)
    fig.add_hline(y=1, line=dict(color=T["muted"], dash="dot", width=1), row=3, col=1)
    style(fig, 720)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_xaxes(range=[nav.index[0], nav.index[-1]])
    fig.update_annotations(font=dict(family=FONT, color=T["muted"], size=13), x=0, xanchor="left")
    fig.update_layout(margin=dict(t=60), legend=dict(y=1.1))
    render(fig)
    st.html("<p class='note'>EWMA uses λ = 0.94. Sharpe is the past 252 days' return above the T-bill rate over their "
            "volatility, annualised. Beta is against SPY over the past 252 trading days.</p>")

    st.markdown("<h2>Value at risk, and the days it was beaten</h2>", unsafe_allow_html=True)
    lv = st.radio("Confidence", [0.95, 0.99], horizontal=True, format_func="{:.0%}".format, key="var_lv")
    vc = risk.var_cvar(nav, lv)
    br = vc[vc["breach"]]
    fig = go.Figure([
        go.Scatter(x=vc.index, y=vc["return"], mode="markers", name="Daily return",
                   marker=dict(color=T["standby"], size=3), hovertemplate="%{x|%d %b %Y}  %{y:.2%}<extra></extra>"),
        go.Scatter(x=vc.index, y=-vc["hist_var"], name="Historical VaR", line=dict(color=T["core"], width=1.6)),
        go.Scatter(x=vc.index, y=-vc["hist_cvar"], name="Historical CVaR", line=dict(color=T["core"], width=1, dash="dot")),
        go.Scatter(x=vc.index, y=-vc["norm_var"], name="Normal VaR", line=dict(color=T["muted"], width=1, dash="dash")),
        go.Scatter(x=br.index, y=br["return"], mode="markers", name="Breach", marker=dict(color=T["down"], size=6)),
    ])
    fig.update_yaxes(tickformat=".0%")
    show(fig, 420)
    exp = len(vc) * (1 - lv)
    st.html(f"<p class='note'>Each day's VaR uses the {risk.R['var_window']} daily returns up to the day before. "
            f"{len(br)} breaches in {len(vc)} days; {exp:.0f} expected at {lv:.0%}. More than expected means the "
            f"past year understated the risk, which happens at the start of every crash.</p>")

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("<h2>Return distribution</h2>", unsafe_allow_html=True)
        r = nav.pct_change().dropna()
        fig = go.Figure(go.Histogram(x=r, nbinsx=120, marker=dict(color=T["standby"]), name=v))
        fig.add_vline(x=-vc["hist_var"].iloc[-1], line=dict(color=T["core"], width=1.5))
        fig.update_xaxes(tickformat=".0%")
        show(fig, 340)
        st.html(f"<p class='note'>Skew {r.skew():.2f}, excess kurtosis {r.kurt():.1f}. The line is today's "
                f"{lv:.0%} VaR.</p>")
    with b:
        st.markdown("<h2>Where the risk comes from</h2>", unsafe_allow_html=True)
        if v in extra["weights"]:
            fills = list(extra["path"])
            f = st.select_slider("Rebalance", fills, value=fills[-1], format_func=lambda d: f"{d:%b %Y}", key="rc_d")
            d, held_ = extra["path"][f]
            wt = extra["weights"][v].loc[:f].iloc[-1]  # stocks held after that day's trades (puts and cash left out)
            wt = wt[wt > 1e-6]
            with backtest.portfolio_settings(extra["port"]):  # the Settings tab's risk lookback
                cov = portfolio.covariance(portfolio.returns_window(extra["hist"], d, list(wt.index)))
            rc = portfolio.risk_contributions(wt, cov).sort_values()
            fig = go.Figure([go.Bar(y=full_names(list(rc.index)), x=wt[rc.index] / wt.sum(), orientation="h", name="Share of stocks",
                                    marker=dict(color=T["standby"])),
                             go.Bar(y=full_names(list(rc.index)), x=rc, orientation="h", name="Share of risk", marker=dict(color=T["core"]))])
            fig.update_layout(barmode="group")
            fig.update_xaxes(tickformat=".0%")
            show(fig, max(340, 22 * len(rc)))
            st.html("<p class='note'>The stocks actually held after that rebalance's trades, and each one's share of "
                    "the stock sleeve's variance (risk lookback from the decision day). The puts and cash are left out: "
                    "for the hedged strategies they cut the total risk but don't change where the stock risk comes "
                    "from.</p>")
        else:
            st.info("Pick a strategy (not a buy & hold baseline) to see where its risk comes from.")

    if v in extra["weights"]:
        st.markdown("<h2>With and without rebalancing</h2>", unsafe_allow_html=True)
        opts = list(nav.index[::5]) + ([nav.index[-1]] if (len(nav) - 1) % 5 else [])
        d0, d1 = st.select_slider("Compare from / to", opts, value=(opts[0], opts[-1]),
                                  format_func=lambda d: f"{d:%d %b %Y}", key="norebal")
        w0 = extra["weights"][v].loc[d0]
        w0 = w0[w0 > 0]
        px_ = extra["px"].loc[d0:d1]
        drift, _, _ = backtest.run(px_[w0.index], {d0: w0}, extra["rf"][px_.index], extra["vix"][px_.index],
                                   capital=float(nav[d0]))
        reb = nav.loc[d0:d1]
        fig = go.Figure([go.Scatter(x=reb.index, y=reb, name="Keeps rebalancing", line=dict(color=T["core"], width=2.2)),
                         go.Scatter(x=drift.index, y=drift, name="Buys the start date's weights and holds",
                                    line=dict(color=T["standby"], width=1.6))])
        fig.update_yaxes(tickprefix="$")
        show(fig, 380)
        gap = reb.iloc[-1] / drift.iloc[-1] - 1
        st.html(f"<p class='note'>Both lines start with the portfolio's value on {long_date(d0)}. The second buys that "
                f"day's holdings and never trades again (names that stop trading sit at their last price); from "
                f"2 January 2018 that is the core 10 held untouched. By {long_date(d1)} rebalancing is {pct(gap)} "
                f"{'ahead' if gap >= 0 else 'behind'}.</p>")

# ---------- Frontiers tab ----------
with tab_front:
    navs, table, trades, extra = backtest_runs(START, VERSION)
    st.markdown("<h2>EF1: the holdings on a date</h2>", unsafe_allow_html=True)
    a, b, c = st.columns([3, 1, 1], vertical_alignment="bottom")
    fills = list(extra["path"])
    v = b.selectbox("Actual weights", strategies(extra), key="ef1_v")
    animate = c.toggle("Animate over time", value=False, key="ef1_anim",
                       help="Computes the frontier at every rebalance (about a minute the first time, then cached)")

    def ef1_traces(e):
        """The seven EF1 traces for one rebalance, same order every time (animation frames swap them)."""
        stocks, (sh_vol, sh_ret) = e["stocks"], e["max_sharpe"]
        act = risk.actual_point(e, extra["weights"][v].loc[e["date"]])
        far = 3.0  # capital market line drawn far out; the axes clip it
        return [
            go.Scatter(x=stocks["vol"], y=stocks["ret"], mode="markers+text", text=list(stocks.index),
                       textposition="top center", textfont=dict(size=9, color=T["muted"]),
                       marker=dict(color=T["standby"], size=7), name="Stocks",
                       hovertemplate="%{text}  vol %{x:.1%}  return %{y:.1%}<extra></extra>"),
            go.Scatter(x=e["free"]["vol"], y=e["free"]["ret"], name="Frontier, no caps", line=dict(color=T["rule"], width=2)),
            go.Scatter(x=e["capped"]["vol"], y=e["capped"]["ret"], name="Frontier, with caps",
                       line=dict(color=T["core"], width=2.4)),
            go.Scatter(x=[0, far], y=[e["rf"], e["rf"] + (sh_ret - e["rf"]) / sh_vol * far], name="Capital market line",
                       line=dict(color=T["muted"], width=1, dash="dot")),
            go.Scatter(x=[e["min_var"][0]], y=[e["min_var"][1]], mode="markers", name="Min variance",
                       marker=dict(color=T["ink"], size=10, symbol="circle-open", line=dict(width=2))),
            go.Scatter(x=[sh_vol], y=[sh_ret], mode="markers", name="Max Sharpe",
                       marker=dict(color=T["ink"], size=10, symbol="diamond-open", line=dict(width=2))),
            go.Scatter(x=[act[0]], y=[act[1]], mode="markers", name=f"Actual ({v})",
                       marker=dict(color=T["core"], size=16, symbol="star")),
        ]

    def ranges(es):
        xmax = max(max(e["stocks"]["vol"].max(), e["max_sharpe"][0]) for e in es) * 1.05
        lo = min(min(0.0, e["stocks"]["ret"].min()) for e in es)
        hi = max(max(e["stocks"]["ret"].max(), e["max_sharpe"][1]) for e in es)
        return [0, xmax], [lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)]

    if animate:
        with st.spinner("Computing the frontier at every rebalance..."):
            es = [frontier_on(START, VERSION, f) | {"date": f} for f in fills]
        fig = go.Figure(ef1_traces(es[-1]),
                        frames=[go.Frame(data=ef1_traces(e), name=f"{e['date']:%b %Y}") for e in es])
        steps = [dict(method="animate", label=fr.name,
                      args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
                 for fr in fig.frames]
        fig.update_layout(
            updatemenus=[dict(type="buttons", x=0, y=-0.12, xanchor="left", showactive=False,
                              bgcolor=T["panel"], bordercolor=T["rule"], font=dict(color=T["ink"]),
                              buttons=[dict(label="Play", method="animate",
                                            args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True,
                                                             transition=dict(duration=0))]),
                                       dict(label="Pause", method="animate",
                                            args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
            sliders=[dict(steps=steps, active=len(steps) - 1, x=0.12, len=0.88, y=-0.08, pad=dict(t=30),
                          currentvalue=dict(prefix="Rebalance: ", font=dict(color=T["ink"])),
                          font=dict(color=T["muted"]), bgcolor=T["rule"], activebgcolor=T["core"],
                          bordercolor=T["rule"], tickcolor=T["rule"])])
        xr, yr = ranges(es)
        e = es[-1]
    else:
        f = a.select_slider("Rebalance", fills, value=fills[-1], format_func=lambda d: f"{d:%b %Y}", key="ef1_d")
        e = frontier_on(START, VERSION, f) | {"date": f}
        fig = go.Figure(ef1_traces(e))
        xr, yr = ranges([e])
    fig.update_xaxes(tickformat=".0%", title="Volatility (annualised)", range=xr)
    fig.update_yaxes(tickformat=".0%", title="Return (annualised, past year)", range=yr)
    show(fig, 640 if animate else 560)
    st.html(f"<p class='note'>Returns and covariance from the {portfolio.P['cov_window']} trading days before each "
            f"rebalance decision (Ledoit-Wolf, winsorised). Past-year returns are a poor forecast, "
            f"which is why the optimisers ignore them; this chart shows what was possible, not what was knowable. "
            f"Caps here apply to the stock sleeve. While animating, the axes stay fixed across all dates.</p>")

    st.markdown("<h2>EF2: against random portfolios</h2>", unsafe_allow_html=True)
    with st.spinner("Simulating random portfolios..."):
        rand, strat, pctl = random_portfolios(START, VERSION)
    real = table.loc[extra["full_strategies"]]  # the engine runs, with costs, triggers and hedges
    FULL = extra["full_variant"]
    st.markdown(f"<p class='story'>The <b class='core'>“{FULL}”</b> beats "
                f"<b>{(rand['Sharpe'] < real.at[FULL, 'Sharpe']).mean():.0%}</b> of {len(rand):,} random portfolios on "
                f"Sharpe and <b>{(rand['Max drawdown'] < real.at[FULL, 'Max drawdown']).mean():.0%}</b> on maximum "
                f"drawdown, with its real costs against randoms that trade for free.</p>", unsafe_allow_html=True)
    spy = table.loc["SPY buy & hold"]
    fig = go.Figure([
        go.Scatter(x=rand["Volatility"], y=rand["CAGR"], mode="markers", name="Random portfolios",
                   marker=dict(color=rand["Sharpe"], colorscale=[[0, T["rule"]], [1, T["standby"]]], size=4, opacity=0.7,
                               colorbar=dict(title="Sharpe", thickness=10, outlinewidth=0, tickfont=dict(color=T["muted"]))),
                   hovertemplate="vol %{x:.1%}  CAGR %{y:.1%}<extra></extra>"),
        go.Scatter(x=strat["Volatility"], y=strat["CAGR"], mode="markers+text", text=strat.index, name="Strategies",
                   textposition="top center",
                   marker=dict(color=[T["ink"] if k == "Equal-weight universe" else T["core"] for k in strat.index],
                               size=11, symbol=["diamond" if k == "Equal-weight universe" else "star" for k in strat.index])),
        go.Scatter(x=[spy["Volatility"]], y=[spy["CAGR"]], mode="markers+text", text=["SPY"], textposition="top center",
                   name="SPY", marker=dict(color=T["ink"], size=10, symbol="square")),
        go.Scatter(x=real["Volatility"], y=real["CAGR"], mode="markers+text", text=real.index, name="Hedged strategies",
                   textposition="bottom center",
                   marker=dict(color=T["core"], size=14, symbol="circle", line=dict(color=T["ink"], width=1.5))),
    ])
    fig.update_xaxes(tickformat=".0%", title="Volatility")
    fig.update_yaxes(tickformat=".0%", title="CAGR")
    fig.update_layout(showlegend=False)
    show(fig, 520)
    st.html("<table class='tbl'><tr><th>Weights</th><th class='num'>CAGR</th><th class='num'>Sharpe</th>"
            "<th class='num'>Max drawdown</th><th class='num'>Beats on Sharpe</th><th class='num'>Beats on max DD</th></tr>"
            + "".join(f"<tr><td>{k} (engine run)</td><td class='num'>{pct(real.at[k, 'CAGR'])}</td>"
                      f"<td class='num'>{real.at[k, 'Sharpe']:.2f}</td><td class='num'>{pct(real.at[k, 'Max drawdown'])}</td>"
                      f"<td class='num'>{(rand['Sharpe'] < real.at[k, 'Sharpe']).mean():.0%}</td>"
                      f"<td class='num'>{(rand['Max drawdown'] < real.at[k, 'Max drawdown']).mean():.0%}</td></tr>"
                      for k in real.index)
            + "".join(f"<tr><td>{k}</td><td class='num'>{pct(strat.at[k, 'CAGR'])}</td>"
                      f"<td class='num'>{strat.at[k, 'Sharpe']:.2f}</td><td class='num'>{pct(strat.at[k, 'Max drawdown'])}</td>"
                      f"<td class='num'>{pctl.at[k, 'Sharpe beats']:.0%}</td><td class='num'>{pctl.at[k, 'Max DD beats']:.0%}</td></tr>"
                      for k in strat.index) + "</table>")
    st.html(f"<p class='note'>Each random portfolio picks, at every rebalance, as many names as the strategy held "
            f"from that year's 100-name universe, with random weights under the same caps and the same "
            f"{backtest.CAP['reserve']:.0%} cash reserve (seed {data.CFG['seed']}). Randoms and strategies go through the "
            f"same frictionless simulator (no costs, no turnover limit), so the numbers here differ slightly from the "
            f"Performance tab. SPY and the hedged strategies (large circles) are engine runs, with costs: their triggers "
            f"and puts can't be replayed in the frictionless simulator. The diamond holds every name in that year's universe at equal weight. The universe is sector-balanced, which is why the median random "
            f"portfolio ({pct(rand['CAGR'].median())} CAGR) trails SPY over a period led by large tech.</p>")

# ---------- Hedging tab ----------
with tab_hedge:
    HS = st.segmented_control("Strategy", extra["full_strategies"], default=FULL, key="hedge_s") or FULL
    HG = hedging.H | extra["hedge_cfg"] | backtest.ALL_STRATEGIES[HS]
    hlog, hbook, hdaily = extra["hedge_runs"][HS]
    hs = hedging.summary(hlog, hdaily, navs[HS])
    ov = {"delta": f" Its SPY overlay (delta hedging to {HG['delta_target']:g}× exposure, {HG['delta_band']:.0%} band) "
                   f"made <b>${hs['overlay P&L'] / 1e3:,.0f}k</b> of that.",
          "gamma": f" Its SPY overlay (gamma scalping, {HG['gamma_band']:.0%} band) made "
                   f"<b>${hs['overlay P&L'] / 1e3:,.0f}k</b> of that."}.get(HG["overlay"], "")
    if HG["regime"] and "regime" in hdaily:  # share of days spent in each regime's base layer
        rs = hdaily["regime"].dropna().value_counts(normalize=True)
        ov += " Its base put followed the market regime: " + ", ".join(
            f"{k} {v:.0%}" for k, v in rs.reindex(list(hedging.REGIMES)).dropna().items()) + " of days."
    st.markdown(
        f"<h2>Hedge book</h2><p class='story'>Over the backtest the “{HS}” strategy's puts cost "
        f"<b>${hs['premium paid'] / 1e3:,.0f}k</b> and paid back <b>${hs['received'] / 1e3:,.0f}k</b>: "
        f"a net hedge P&L of <b class='core'>{pct(hs['P&L / yr of avg value'])}</b> a year of average value, after "
        f"${hs['costs'] / 1e3:,.0f}k of bid-ask and commissions on buys and sells.{ov} "
        f"Max drawdown {pct(table.at[TRIG_V, 'Max drawdown'])} → <b>{pct(table.at[HS, 'Max drawdown'])}</b>, "
        f"CAGR {pct(table.at[TRIG_V, 'CAGR'])} → <b>{pct(table.at[HS, 'CAGR'])}</b> against {TRIG_V.lower()}.</p>"
        f"<p class='lede'>Puts only, priced with the model below (European, model-priced: real American puts cost a "
        f"little more). <b>Base:</b> SPY {1 - HG['base_moneyness']:.0%} out-of-the-money puts on {HG['base_ratio']:.0%} of "
        f"beta-adjusted stock exposure, bought at each monthly rebalance into the next monthly expiry. <b>Top-up:</b> a SPY "
        f"{HG['topup_strikes'][0]:.0%}/{HG['topup_strikes'][1]:.0%} put spread on {HG['topup_ratio']:.0%} of exposure when a "
        f"portfolio trigger fires, expiry after next. <b>Stock:</b> a {HG['stock_strikes'][0]:.0%}/{HG['stock_strikes'][1]:.0%} "
        f"spread on holdings above {HG['stock_min_weight']:.0%} with an at-risk score of {HG['stock_min_score']:g} or more. "
        f"Puts more than {HG['monetise']:.0%} in the money are sold and bought again lower. Budget: "
        f"{HG['budget']:.0%} of total value over any 12 months, payoffs don't refill it.</p>", unsafe_allow_html=True)
    cols = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar", "Beta", "Hedge cost / yr", "Hedge P&L / yr",
            "Final value"]
    hfmt = {"CAGR": pct, "Volatility": lambda x: pct(x, False), "Max drawdown": pct, "Sharpe": "{:.2f}".format,
            "Calmar": "{:.2f}".format, "Beta": "{:.2f}".format, "Final value": "${:,.0f}".format,
            "Hedge cost / yr": pct, "Hedge P&L / yr": pct}
    st.html("<table class='tbl'><tr><th>Variant</th>" + "".join(f"<th class='num'>{c}</th>" for c in cols) + "</tr>"
            + "".join(f"<tr><td>{k}</td>" + "".join(f"<td class='num'>{hfmt[c](table.at[k, c])}</td>" for c in cols)
                      + "</tr>" for k in [MAIN, TRIG_V, *extra["full_strategies"]]) + "</table>")
    hv = hedge_views(START, VERSION, HS)

    # 1. hedged minus unhedged, rolling
    st.markdown(f"<h2>Hedged minus unhedged, over time</h2><p class='lede'>The “{HS}” against {TRIG_V.lower()}: "
                "the same portfolio and triggers without the options. Above zero the hedges are earning their keep: a "
                "better trailing year (top), or a shallower drawdown (bottom).</p>", unsafe_allow_html=True)
    gap_r = navs[HS].pct_change(252) - navs[TRIG_V].pct_change(252)
    gap_d = backtest.drawdown(navs[HS]) - backtest.drawdown(navs[TRIG_V])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=["Trailing 1-year return, hedged − unhedged",
                                        "Drawdown from peak, hedged − unhedged (above zero: shallower)"])
    for row, s in [(1, gap_r), (2, gap_d)]:
        for part, colour, name in [(s.clip(lower=0), T["up"], "hedges ahead"), (s.clip(upper=0), T["down"], "hedges behind")]:
            fig.add_trace(go.Scatter(x=s.index, y=part, fill="tozeroy", fillcolor=colour, line=dict(width=0, color=colour),
                                     name=name, showlegend=row == 1, legendgroup=name,
                                     hovertemplate="%{x|%d %b %Y}  %{y:+.1%}<extra></extra>"), row=row, col=1)
    style(fig, 520)
    fig.update_yaxes(tickformat="+.0%")
    fig.update_annotations(font=dict(family=FONT, color=T["muted"], size=13), x=0, xanchor="left")
    fig.update_layout(margin=dict(t=80), legend=dict(y=1.14))
    render(fig)
    ahead = (gap_r.dropna() > 0).mean()
    st.html(f"<p class='note'>The hedged strategy had the better trailing year on {pct(ahead, False)} of days and a "
            f"shallower drawdown on {pct((gap_d > 1e-9).mean(), False)}. Part of the gap is trigger timing, not options: "
            "each strategy's triggers read its own value, so they can fire on different days.</p>")

    st.markdown("<h2>Premium budget used</h2>", unsafe_allow_html=True)
    used = hdaily["spent_12m"] / hdaily["total"]
    fig = go.Figure(go.Scatter(x=used.index, y=used, name="Rolling 12-month premium ÷ total value",
                               line=dict(color=T["core"], width=1.8), hovertemplate="%{x|%d %b %Y}  %{y:.2%}<extra></extra>"))
    fig.add_hline(y=HG["budget"], line=dict(color=T["down"], dash="dash", width=1))
    fig.update_yaxes(tickformat=".1%")
    show(fig, 320)
    st.html(f"<p class='note'>Checked on each purchase day: the highest is {pct(hedging.budget_check(hlog), False)} "
            f"against the {HG['budget']:.0%} cap. The line can sit above the cap afterwards when the portfolio falls. "
            f"A reading a little over the cap is not a breach: call premium received counts as funding, and it leaves "
            f"the 12-month window before the puts it paid for do; no single purchase used more room than it had. "
            f"When the budget binds the base layer is bought smaller; top-ups and stock spreads always leave room for "
            f"the next base roll. Reserve floor ({HG['reserve_floor']:.1%} cash) blocked new hedges on "
            f"{int(hdaily['blocked'].sum())} days.</p>")

    st.markdown("<h2>Cost vs payoff</h2>", unsafe_allow_html=True)
    paid = (-hlog["cash"].clip(upper=0)).groupby(hlog["date"]).sum().reindex(hdaily.index, fill_value=0).cumsum()
    got = hlog["cash"].clip(lower=0).groupby(hlog["date"]).sum().reindex(hdaily.index, fill_value=0).cumsum()
    fig = go.Figure([
        go.Scatter(x=paid.index, y=paid, name="Premium paid (with costs)", line=dict(color=T["down"], width=1.8),
                   hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>paid</extra>"),
        go.Scatter(x=got.index, y=got + hdaily["book"], name="Received + open puts", line=dict(color=T["up"], width=1.8),
                   hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>received + book</extra>"),
        go.Scatter(x=got.index, y=got + hdaily["book"] - paid,
                   name="Net option P&L" + (" (SPY overlay not included)" if hs["overlay P&L"] else ""),
                   line=dict(color=T["core"], width=2.4),
                   hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>net</extra>")])
    fig.update_yaxes(tickprefix="$")
    show(fig, 380)
    by_layer = hlog.groupby("layer").agg(trades=("cash", "size"), paid=("cash", lambda c: -c[c < 0].sum()),
                                         received=("cash", lambda c: c[c > 0].sum()), costs=("cost", "sum"))
    st.html("<table class='tbl'><tr><th>Layer</th><th class='num'>Trades</th><th class='num'>Paid</th>"
            "<th class='num'>Received</th><th class='num'>Of which costs</th></tr>" + "".join(
                f"<tr><td>{k}</td><td class='num'>{int(r['trades'])}</td><td class='num'>${r['paid']:,.0f}</td>"
                f"<td class='num'>${r['received']:,.0f}</td><td class='num'>${r['costs']:,.0f}</td></tr>"
                for k, r in by_layer.iterrows()) + "</table>")

    LAYER_COLOR = {"base": T["core"], "top-up": T["down"], "stock": T["standby"], "sector": T["up"],
                   "collar": T["muted"], "overwrite": T["muted"], "SPY overlay": T["ink"]}
    LAYERS = ["base", "top-up", "stock", "sector", "collar", "overwrite"]
    in_sample = {k: v for k, v in stress.HISTORY.items() if pd.Timestamp(v[0]) >= navs.index[0]}

    # 2. hedge P&L by year or by market episode
    st.markdown("<h2>Where the hedge P&L comes from</h2><p class='lede'>Option cash flows plus the change in value of "
                "what is still open, per layer. Calm stretches bleed premium; crashes are where the puts pay.</p>",
                unsafe_allow_html=True)
    by = st.segmented_control("Group by", ["Year", "Market episode"], default="Year", key="hpnl_by") or "Year"
    dp = hv["pnl"]
    if by == "Year":
        label = dp.index.year.astype(str)
    else:
        label = pd.Series("Calm markets (every other day)", index=dp.index)
        for name, (a_, b_) in in_sample.items():
            label[(dp.index >= a_) & (dp.index <= b_)] = name
    grp = dp.groupby(np.asarray(label)).sum()
    if by == "Market episode":
        grp = grp.reindex([*[k for k in in_sample if k in grp.index], "Calm markets (every other day)"])
    fig = go.Figure([go.Bar(x=grp.index, y=grp[c], name=c, marker_color=LAYER_COLOR.get(c, T["standby"]),
                            hovertemplate="%{x}: $%{y:,.0f}<extra>" + c + "</extra>") for c in grp.columns])
    net_ = grp.sum(axis=1)
    fig.add_trace(go.Scatter(x=grp.index, y=net_, mode="markers+text", name="Net", text=[money_k(v) for v in net_],
                             textposition="top center", textfont=dict(color=T["ink"], size=11),
                             marker=dict(color=T["ink"], symbol="diamond", size=10),
                             hovertemplate="%{x}: net $%{y:,.0f}<extra></extra>"))
    fig.update_layout(barmode="relative")
    fig.update_yaxes(tickprefix="$")
    fig.update_xaxes(type="category")
    show(fig, 420)
    if by == "Market episode":
        st.html("<p class='note'>Episodes run from the first stress day to the trough (the Stress tab's in-sample "
                "dates). Everything else is calm markets.</p>")

    # strike ladder
    st.markdown("<h2>Every SPY put, against SPY</h2><p class='lede'>Each bar is one position at its strike, from the day "
                "it was bought to the day it was closed or expired; a dotted bar is the short leg of a spread. The marker "
                "says how it ended, green if it made money and red if it lost. Gaps between SPY and the bars are how far "
                "the market had to fall before a put paid.</p>", unsafe_allow_html=True)
    periods = {"Whole backtest": (navs.index[0], navs.index[-1])} | {
        k: (pd.Timestamp(a_) - pd.Timedelta(days=30), min(pd.Timestamp(b_) + pd.Timedelta(days=90), navs.index[-1]))
        for k, (a_, b_) in in_sample.items()}
    per = st.segmented_control("Period", list(periods), default="Whole backtest", key="hedge_period") or "Whole backtest"
    pa, pb = periods[per]
    pos = hv["positions"]
    spy_pos = pos[(pos["ticker"] == "SPY") & (pos["closed"] >= pa) & (pos["opened"] <= pb)]
    f_spy = data.load_prices("SPY")
    later = f_spy["splits"].where(f_spy["splits"] > 0, 1.0)[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    spy_px = (f_spy["close"] * later).loc[pa:pb]  # as traded: strikes are in traded units
    fig = go.Figure(go.Scatter(x=spy_px.index, y=spy_px, name="SPY", line=dict(color=T["muted"], width=1.4),
                               hovertemplate="%{x|%d %b %Y}  SPY $%{y:,.2f}<extra></extra>"))
    for lay in LAYERS:
        g = spy_pos[spy_pos["layer"] == lay]
        if g.empty:
            continue
        for col_, dash, w_ in [("strike", "solid", 3), ("short", "dot", 1.5)]:
            g_ = g.dropna(subset=[col_])
            if g_.empty:
                continue
            xs_ = [x for o, c in zip(g_["opened"], g_["closed"]) for x in (o, c, None)]
            ys_ = [y for k_ in g_[col_] for y in (k_, k_, None)]
            fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="lines", name=lay, legendgroup=lay, showlegend=col_ == "strike",
                                     line=dict(color=LAYER_COLOR[lay], width=w_, dash=dash), hoverinfo="skip"))
    SYM = {"rolled": "circle-open", "monetised": "star", "paid at expiry": "diamond", "expired worthless": "x",
           "open": "circle", "closed": "square-open", "cost at expiry": "diamond-open"}
    for outcome, g in spy_pos.groupby("outcome"):
        fig.add_trace(go.Scatter(
            x=g["closed"], y=g["strike"], mode="markers", name=outcome,
            marker=dict(symbol=SYM.get(outcome, "circle"), size=9, line=dict(width=1.5),
                        color=np.where(g["net"] > 0, T["up"], T["down"])),
            text=[f"{r.layer} put, strike {r.strike:,.0f}, {r.contracts:.0f} contracts<br>bought {r.opened:%d %b %Y}, "
                  f"ended {r.closed:%d %b %Y}<br>paid ${r.paid:,.0f}, got ${r.received + r.value:,.0f}, net ${r.net:+,.0f}"
                  for r in g.itertuples()],
            hovertemplate="%{text}<extra>" + outcome + "</extra>"))
    fig.update_yaxes(tickprefix="$")
    fig.update_xaxes(range=[pa, pb])
    show(fig, 520)
    won = spy_pos[spy_pos["net"] > 0]
    st.html(f"<p class='note'>{len(won)} of {len(spy_pos)} SPY positions in this period made money, for "
            f"${won['net'].sum() / 1e3:,.0f}k; the other {len(spy_pos) - len(won)} lost "
            f"${-spy_pos.loc[spy_pos['net'] <= 0, 'net'].sum() / 1e3:,.0f}k. Single-stock and sector puts are left out "
            "here (each is on its own underlying); the animation below shows them.</p>")

    # animation
    st.markdown("<h2>The hedge book, frame by frame</h2><p class='lede'>Every open option on each day: across, its "
                "strike as a share of its underlying's price (100% = at the money, right of it = in the money for a put); "
                "up, the days it has left. Bubble size is contracts, a line joins the two strikes of a spread. Press play "
                "to watch puts slide toward the money in a fall, get monetised or rolled, and run down to expiry. Right: "
                "the hedge P&L over the same period.</p>", unsafe_allow_html=True)
    if st.toggle(f"Play the hedge book ({per.lower()}, uses the period above)", key="hedge_anim"):
        rows, notes, fdays = book_frames(START, VERSION, HS, pa, pb)
        cum = hv["pnl"].sum(axis=1).loc[pa:pb].cumsum()
        bookv = hdaily["book"].loc[pa:pb]
        cmax = max(float(rows["contracts"].max()) if len(rows) else 1.0, 1.0)
        size = lambda c: 8 + 34 * np.sqrt(np.asarray(c, float) / cmax)
        y_top = max(float(rows["dte"].max()) if len(rows) else 60.0, 30.0) + 5
        lo_y, hi_y = float(min(cum.min(), bookv.min(), 0)), float(max(cum.max(), bookv.max(), 0))

        def frame_traces(d):
            r = rows[rows["date"] == d]
            out_ = []
            for lay in LAYERS:
                g = r[r["layer"] == lay]
                out_.append(go.Scatter(
                    x=g["m"], y=g["dte"], mode="markers", name=lay, legendgroup=lay,
                    marker=dict(size=size(g["contracts"]), color=LAYER_COLOR[lay], opacity=0.85,
                                line=dict(color=T["bg"], width=1)),
                    text=[f"{r.ticker} {lay}, strike {r.strike:,.2f} ({r.m:.0%})<br>{r.dte} days left, {r.contracts:.0f} "
                          f"contracts<br>value ${r.value:,.0f}, delta ${r.delta:,.0f}" for r in g.itertuples()],
                    hovertemplate="%{text}<extra></extra>"))
            sp_ = r.dropna(subset=["m_short"])
            out_.append(go.Scatter(x=[v for a1, b1 in zip(sp_["m"], sp_["m_short"]) for v in (a1, b1, None)],
                                   y=[v for y_ in sp_["dte"] for v in (y_, y_, None)], mode="lines", showlegend=False,
                                   line=dict(color=T["muted"], width=2), hoverinfo="skip"))
            out_.append(go.Scatter(x=[d, d], y=[lo_y, hi_y], mode="lines", showlegend=False,
                                   line=dict(color=T["muted"], width=1, dash="dot"), hoverinfo="skip"))
            c_ = cum.asof(d)
            out_.append(go.Scatter(x=[d], y=[c_], mode="markers", showlegend=False,
                                   marker=dict(color=T["core"], size=10), hoverinfo="skip"))
            return out_, r

        def title(d, r):
            note = notes.get(d) or "no trades"
            return (f"{d:%d %b %Y}: {len(r)} open, book ${r['value'].sum() / 1e3:,.0f}k, hedge P&L since "
                    f"{pa:%b %Y} {money_k(cum.asof(d))}<br><span style='font-size:12px'>{note}</span>")

        fig = make_subplots(rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.08)
        first, r0 = frame_traces(fdays[0])
        moving = [*range(len(LAYERS) + 1), len(LAYERS) + 3, len(LAYERS) + 4]  # bubbles, legs, cursor, dot
        for tr in first[:len(LAYERS) + 1]:
            fig.add_trace(tr, row=1, col=1)
        fig.add_trace(go.Scatter(x=cum.index, y=cum, name="Hedge P&L since start of period",
                                 line=dict(color=T["core"], width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=bookv.index, y=bookv, name="Open book value", line=dict(color=T["up"], width=1.4)),
                      row=1, col=2)
        for tr in first[len(LAYERS) + 1:]:
            fig.add_trace(tr, row=1, col=2)
        fig.frames = [go.Frame(name=f"{d:%Y-%m-%d}", data=frame_traces(d)[0], traces=moving,
                               layout=dict(title_text=title(d, rows[rows["date"] == d]))) for d in fdays]
        style(fig, 600)
        fig.add_vline(x=1.0, line=dict(color=T["muted"], width=1, dash="dash"), row=1, col=1)
        fig.update_xaxes(range=[0.7, 1.15], tickformat=".0%", title="Strike ÷ underlying", row=1, col=1)
        fig.update_yaxes(range=[0, y_top], title="Days to expiry", row=1, col=1)
        fig.update_yaxes(range=[lo_y * 1.1 - 1, hi_y * 1.1 + 1], tickprefix="$", row=1, col=2)
        play = dict(frame=dict(duration=140 if len(fdays) > 120 else 260, redraw=True), transition=dict(duration=0),
                    fromcurrent=True, mode="immediate")
        fig.update_layout(
            title=dict(text=title(fdays[0], r0), x=0, font=dict(size=14)), margin=dict(t=80, b=130),
            legend=dict(y=-0.36, x=0),
            updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.2, xanchor="left", showactive=False,
                              bgcolor=T["panel"], bordercolor=T["rule"], font=dict(color=T["ink"]),
                              buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                                       dict(label="❚❚ Pause", method="animate",
                                            args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
            sliders=[dict(x=0.16, len=0.84, y=-0.14, currentvalue=dict(visible=False), font=dict(color=T["muted"]),
                          bgcolor=T["panel"], bordercolor=T["rule"], tickcolor=T["rule"],
                          steps=[dict(method="animate", label=f"{d:%b %y}",  # plotly shows every nth label
                                      args=[[f"{d:%Y-%m-%d}"], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                   transition=dict(duration=0))])
                                 for i, d in enumerate(fdays)])])
        render(fig)
        st.html(f"<p class='note'>{len(fdays)} frames ({'one per day' if len(fdays) <= 260 and per != 'Whole backtest' else 'the last trading day of each week'}). "
                "Puts more than 10% in the money (110%) are sold and bought again lower, which is why bubbles vanish there. "
                "The text under the date lists what traded since the previous frame.</p>")

    # 3. does the hedge pay on down days
    st.markdown("<h2>Does the hedge pay on the days stocks fall?</h2><p class='lede'>Each dot is a day: the stock "
                "sleeve's gain or loss (across) and the hedge book's (up), both as a share of the previous day's value. A "
                "working hedge slopes down to the left, and steeper the bigger the fall. The gold line is the average "
                "hedge gain in each band of stock moves.</p>", unsafe_allow_html=True)
    prev_nav = navs[HS].shift()
    x_ = (hv["stock_pnl"] / prev_nav).iloc[1:]
    y_ = (hv["pnl"].sum(axis=1).reindex(x_.index, fill_value=0.0) / prev_nav.reindex(x_.index))
    edges = [-np.inf, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, np.inf]
    band = pd.cut(x_, edges)
    avg = pd.DataFrame({"x": x_, "y": y_}).groupby(band, observed=True).mean()
    fig = go.Figure([
        go.Scatter(x=x_, y=y_, mode="markers", name="Days", marker=dict(color=T["standby"], size=6, opacity=0.7),
                   hovertemplate="%{text}<br>stocks %{x:+.2%}, hedge %{y:+.2%}<extra></extra>",
                   text=[f"{d:%d %b %Y}" for d in x_.index]),
        go.Scatter(x=avg["x"], y=avg["y"], mode="lines+markers", name="Average per band",
                   line=dict(color=T["core"], width=2.4), marker=dict(size=8),
                   hovertemplate="stocks %{x:+.2%} on average: hedge %{y:+.2%}<extra></extra>")])
    fig.add_hline(y=0, line=dict(color=T["rule"], width=1))
    fig.add_vline(x=0, line=dict(color=T["rule"], width=1))
    fig.update_xaxes(tickformat="+.0%", title="Stock sleeve, day's gain or loss")
    fig.update_yaxes(tickformat="+.1%", title="Hedge book, day's gain or loss")
    show(fig, 460)
    bad_days = x_ < -0.02
    offset = -y_[bad_days].sum() / x_[bad_days].sum() if bad_days.any() else np.nan
    st.html(f"<p class='note'>On the {int(bad_days.sum())} days the stocks fell more than 2%, the hedges gave back "
            f"{pct(offset, False)} of the stock loss. On the other days they cost {pct(-y_[~bad_days].mean() * 252, False)} "
            "a year of value on average.</p>")

    # 4. net market exposure
    st.markdown("<h2>Market exposure, all in</h2><p class='lede'>How much the whole book moves with the market, as a "
                "share of total value: the stocks scaled by their betas to SPY, minus the options' delta, plus any SPY "
                "shares from the overlay. The gold line is the net. 100% would move one for one with SPY.</p>",
                unsafe_allow_html=True)
    ex_ = hv["exposure"]
    fig = go.Figure([
        go.Scatter(x=ex_.index, y=ex_["Stocks (beta-adjusted)"], name="Stocks (beta-adjusted)", fill="tozeroy",
                   line=dict(color=T["standby"], width=1), hovertemplate="%{x|%d %b %Y}  %{y:.0%}<extra>stocks</extra>"),
        go.Scatter(x=ex_.index, y=ex_["Options delta"], name="Options delta", fill="tozeroy",
                   line=dict(color=T["down"], width=1), hovertemplate="%{x|%d %b %Y}  %{y:.0%}<extra>options</extra>")]
        + ([go.Scatter(x=ex_.index, y=ex_["SPY overlay"], name="SPY overlay", line=dict(color=T["ink"], width=1.4, dash="dash"),
                       hovertemplate="%{x|%d %b %Y}  %{y:.0%}<extra>overlay</extra>")] if ex_["SPY overlay"].abs().sum() else [])
        + [go.Scatter(x=ex_.index, y=ex_["Net"], name="Net", line=dict(color=T["core"], width=2.2),
                      hovertemplate="%{x|%d %b %Y}  %{y:.0%}<extra>net</extra>")])
    fig.add_hline(y=0, line=dict(color=T["rule"], width=1))
    fig.update_yaxes(tickformat=".0%")
    show(fig, 420)
    st.html(f"<p class='note'>On average: stocks {pct(ex_['Stocks (beta-adjusted)'].mean(), False)}, options "
            f"{pct(ex_['Options delta'].mean())}, net {pct(ex_['Net'].mean(), False)}. Betas are 252-day betas known the "
            "day before; a stock put's delta counts at its stock's beta, SPY and sector ETF options at 1.</p>")

    st.markdown("<h2>Greeks of the hedge book</h2>", unsafe_allow_html=True)
    gk = hbook.groupby("date")[["delta", "vega", "theta"]].sum().reindex(hdaily.index, fill_value=0.0)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=["Delta, dollar exposure (negative: gains when markets fall)", "Vega, $ per vol point",
                                        "Theta, $ per day"])
    for i_, (c_, col) in enumerate([("delta", T["down"]), ("vega", T["core"]), ("theta", T["standby"])], 1):
        fig.add_trace(go.Scatter(x=gk.index, y=gk[c_], showlegend=False, line=dict(color=col, width=1.4),
                                 hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>" + c_ + "</extra>"), row=i_, col=1)
    style(fig, 620)
    fig.update_yaxes(tickprefix="$")
    fig.update_annotations(font=dict(family=FONT, color=T["muted"], size=13), x=0, xanchor="left")
    fig.update_layout(margin=dict(t=40))
    render(fig)
    st.html(f"<p class='note'>Delta of −$X means the puts gain about $X/100 for every 1% fall in their underlyings. "
            f"Stock exposure for comparison: about ${(navs[HS] * (1 - backtest.CAP['reserve'])).iloc[-1] / 1e6:,.1f}M "
            f"today.</p>")

    st.markdown("<h2>Open puts on one day</h2>", unsafe_allow_html=True)
    bdays = sorted(hbook["date"].unique())
    d = st.select_slider("Date", bdays, value=bdays[-1], format_func=lambda x: f"{pd.Timestamp(x):%d %b %Y}", key="book_d")
    ob = hbook[hbook["date"] == d]
    st.dataframe(ob[["layer", "ticker", "contracts", "strike", "short", "expiry", "spot", "vol", "value", "delta", "vega",
                     "theta"]].assign(expiry=ob["expiry"].dt.date), hide_index=True, width="stretch", column_config={
        "layer": "Layer", "ticker": "Ticker", "contracts": "Contracts",
        "strike": st.column_config.NumberColumn("Strike", format="%.2f"),
        "short": st.column_config.NumberColumn("Short strike", format="%.2f"), "expiry": "Expiry",
        "spot": st.column_config.NumberColumn("Spot", format="%.2f"),
        "vol": st.column_config.NumberColumn("Vol", format="percent"),
        "value": st.column_config.NumberColumn("Value", format="dollar"),
        "delta": st.column_config.NumberColumn("Delta $", format="dollar"),
        "vega": st.column_config.NumberColumn("Vega / pt", format="dollar"),
        "theta": st.column_config.NumberColumn("Theta / day", format="dollar")})

    # spot × vol grid: every open position repriced with its underlying moved by the same % and vol shifted
    moves, shifts = np.arange(-6, 3) * 0.05, np.arange(-2, 7) * 0.05
    dd_ = pd.Timestamp(d)
    grid = np.zeros((len(shifts), len(moves)))
    for _, r in ob.iterrows():
        T_ = max((r["expiry"] - dd_).days, 1) / 365
        rr, qq = options.rate(dd_), options.div_yield(r["ticker"], dd_)
        # second leg has the opposite sign: short put of a put spread, long call of the overwrite's call spread
        for k_, vol_, sg in [(r["strike"], r["vol"], r["sign"]), (r["short"], r["short_vol"], -r["sign"])]:
            if np.isnan(k_):
                continue
            S_ = r["spot"] * (1 + moves)
            grid += sg * r["shares"] * np.array([options.bs(S_, k_, T_, rr, qq, max(vol_ + dv, 0.01), r["kind"])
                                                 for dv in shifts])
    grid -= ob["value"].sum()
    fig = go.Figure(go.Heatmap(z=grid, x=[f"{m:+.0%}" for m in moves], y=[f"{v * 100:+.0f} pts" for v in shifts],
                               colorscale=[[0, T["down"]], [0.5, T["panel"]], [1, T["up"]]], zmid=0, showscale=False,
                               text=[[f"${v / 1e3:,.0f}k" for v in row] for row in grid], texttemplate="%{text}",
                               textfont=dict(family=FONT, size=11, color=T["ink"]), xgap=2, ygap=2,
                               hovertemplate="spot %{x}, vol %{y}: %{text}<extra></extra>"))
    fig.update_xaxes(title="Move in every underlying", showgrid=False, type="category")
    fig.update_yaxes(title="Vol shift", showgrid=False, type="category")
    show(fig, 380)
    st.html(f"<p class='note'>Change in the hedge book's value on {pd.Timestamp(d):%d %b %Y} if every underlying "
            f"moved at once, with the same days to expiry. Shocks are instant: no time decay.</p>")

    st.markdown("<h2>Payoff at expiry</h2>", unsafe_allow_html=True)
    xs = np.linspace(-0.30, 0.10, 81)
    pay = {}
    for _, r in ob.iterrows():
        S_ = r["spot"] * (1 + xs)
        legs = [(r["strike"], r["sign"], r["kind"]), (r["short"], -r["sign"], r["kind"])]
        v = sum(sg * np.maximum(k_ - S_ if kd == "put" else S_ - k_, 0.0) for k_, sg, kd in legs if not np.isnan(k_))
        pay[r["layer"]] = pay.get(r["layer"], 0.0) + r["shares"] * v - r["value"]
    fig = go.Figure([go.Scatter(x=xs, y=y, name=k, line=dict(width=1.4, dash="dot"),
                                hovertemplate="%{x:+.0%}  $%{y:,.0f}<extra>" + k + "</extra>") for k, y in pay.items()]
                    + [go.Scatter(x=xs, y=sum(pay.values()), name="All open positions", line=dict(color=T["core"], width=2.6),
                                  hovertemplate="%{x:+.0%}  $%{y:,.0f}<extra>all</extra>")])
    fig.add_hline(y=0, line=dict(color=T["muted"], dash="dot", width=1))
    fig.update_xaxes(tickformat="+.0%", title="Move in every underlying by expiry")
    fig.update_yaxes(tickprefix="$", title="Payoff − value today")
    show(fig, 360)
    st.html(f"<p class='note'>What the positions open on {pd.Timestamp(d):%d %b %Y} pay at their own expiry, minus "
            f"their model value that day. Spreads stop paying below their short strike.</p>")

    st.markdown("<h2>Other hedge designs</h2><p class='lede'>The same portfolio and triggers with the hedge book "
                "changed one way at a time. <b>Old design:</b> no always-on puts; 5% out-of-the-money SPY puts on "
                "100% of exposure only when a trigger fires, plus 5% puts on the top 20% of holdings by at-risk score. "
                "<b>Collar:</b> also sells 5% out-of-the-money SPY calls on the base puts' shares, so the calls pay for "
                "the puts. <b>Sector ETF puts:</b> adds 95/85 spreads on the sector ETF of any sector at 25% or more. "
                "<b>Delta / delta-gamma sizing:</b> base puts sized so their delta (or delta plus gamma on a 10% fall) "
                "matches the stocks' beta exposure, instead of their notional.</p>", unsafe_allow_html=True)
    if st.toggle("Run the comparison (about 3 minutes the first time, then cached)", key="hedge_cmp"):
        with st.spinner("Running five more backtests..."):
            comp, comp_navs = hedge_comparison(START, VERSION)
        rows_ = pd.concat([table.loc[[TRIG_V, FULL], cols], comp[cols]])
        st.html("<table class='tbl'><tr><th>Variant</th>" + "".join(f"<th class='num'>{c}</th>" for c in cols)
                + "<th class='num'>Max budget used</th></tr>" + "".join(
                    f"<tr><td>{k}</td>" + "".join(f"<td class='num'>{hfmt[c](rows_.at[k, c])}</td>" for c in cols)
                    + f"<td class='num'>{pct(comp.at[k, 'Budget used (max)'], False) if k in comp.index else pct(hedging.budget_check(extra['hedge_runs'][FULL][0]), False) if k == FULL else '–'}</td></tr>"
                    for k in rows_.index) + "</table>")
        fig = go.Figure([go.Scatter(x=navs.index, y=navs[k], name=k, line=dict(color=c, width=w),
                                    hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>" + k + "</extra>")
                         for k, c, w in [(TRIG_V, T["up"], 1.6), (FULL, T["core"], 2.4)]]
                        + [go.Scatter(x=comp_navs.index, y=comp_navs[k], name=k, line=dict(width=1.2, dash="dash"),
                                      visible="legendonly",
                                      hovertemplate="%{x|%d %b %Y}  $%{y:,.0f}<extra>" + k + "</extra>")
                           for k in comp_navs])
        fig.update_yaxes(tickprefix="$")
        show(fig, 420)
        st.html("<p class='note'>Hedge cost is every option payment (with costs) per year of average value; hedge P&L "
                "adds back everything received, including the collar's call premium (the budget counts that premium "
                "as funding for the puts).</p>")

    with st.expander(f"Hedge log ({len(hlog)} trades)"):
        num = st.column_config.NumberColumn
        st.dataframe(hlog.assign(date=hlog["date"].dt.date, expiry=hlog["expiry"].dt.date), hide_index=True,
                     width="stretch", column_config={
                         "date": "Date", "layer": "Layer", "ticker": "Ticker", "action": "Action", "contracts": "Contracts",
                         "strike": num("Strike", format="%.2f"), "short": num("Short strike", format="%.2f"),
                         "expiry": "Expiry", "price": num("Price / share", format="dollar"),
                         "cash": num("Cash", format="dollar"), "cost": num("Bid-ask + commission", format="dollar"),
                         "budget_used": num("12m budget used", format="percent")})

    n_chains =len(list(options.CHAINS.glob("*.parquet"))) if options.CHAINS.exists() else 0
    om = option_model(tuple((data.ROOT / f).stat().st_mtime for f in ["options.py", "config.toml"]) + (n_chains,))
    if om is None:
        st.info("No option chains cached yet. Run `uv run options.py`, then reload.")
    else:
        fit_, per, err = om
        st.markdown("<h2>Option pricer: model vs real put prices</h2><p class='lede'>Puts are priced with "
                    "Black-Scholes. Base vol = GARCH vol × clip(VIX ÷ SPY GARCH vol, 0.8, 2.0); at-the-money vol = premium × "
                    "base<sup>power</sup>; then a skew with curvature, flatter for longer expiries. All four are fitted "
                    "per bucket on real DoltHub puts from 2020 on.</p>",
                    unsafe_allow_html=True)
        o = options.OPT
        st.html("<table class='tbl'><tr><th>Bucket</th><th class='num'>Premium</th><th class='num'>Power</th><th class='num'>VIX power</th><th class='num'>Skew</th>"
                "<th class='num'>Curvature</th><th class='num'>Smiles</th><th class='num'>Median |vol error|</th><th class='num'>Median |price error|</th>"
                "<th class='num'>Inside bid-ask</th></tr>" + "".join(
                    f"<tr><td>{b}</td><td class='num'>{fit_[b]['premium']:.2f} <span class='muted'>({o['premium_' + b]})</span></td>"
                    f"<td class='num'>{fit_[b]['power']:.2f} <span class='muted'>({o['power_' + b]})</span></td>"
                    f"<td class='num'>{fit_[b].get('vix_power', 0):.2f} <span class='muted'>({o.get('vix_power_' + b, 0)})</span></td>"
                    f"<td class='num'>{fit_[b]['skew']:.2f} <span class='muted'>({o['skew_' + b]})</span></td>"
                    f"<td class='num'>{fit_[b]['curv']:.1f} <span class='muted'>({o['curv_' + b]})</span></td>"
                    f"<td class='num'>{fit_[b].get('smiles', 0)}</td>"
                    f"<td class='num'>{g['vol_err'].abs().median():.1%} pts</td>"
                    f"<td class='num'>{g['price_err'].abs().median():.0%}</td><td class='num'>{g['inside'].mean():.0%}</td></tr>"
                    for b, g in err.groupby("bucket")) + "</table>")
        st.html("<p class='note'>Config starting values in brackets. Errors compare each put on the expiry nearest "
                "35 days with its DoltHub mid price. Each date is priced with the fit the backtest had on that date (only earlier smiles), so this is an out-of-sample check.</p>")

        st.markdown("<h2>Volatility smile on one day</h2>", unsafe_allow_html=True)
        a, b = st.columns([1, 2])
        names = sorted(err["ticker"].unique(), key=lambda t: (t != "SPY", t))
        t = a.selectbox("Name", names, key="smile_t")
        days = sorted(err.loc[err["ticker"] == t, "date"].unique())
        d = b.select_slider("Date", days, value=days[-1], format_func=lambda x: f"{pd.Timestamp(x):%d %b %Y}", key="smile_d")
        g = err[(err["ticker"] == t) & (err["date"] == d)].sort_values("moneyness")
        grid = np.linspace(g["moneyness"].min(), g["moneyness"].max(), 60)
        bk = options.bucket(t)
        fd = options.month_fit(pd.Timestamp(d))[bk]  # the fit the backtest had on that date, as in the error table
        fig = go.Figure([
            go.Scatter(x=g["moneyness"], y=g["vol"], mode="markers", name="Real (DoltHub)",
                       marker=dict(color=T["ink"], size=7), hovertemplate="%{x:.0%}  %{y:.1%}<extra>real</extra>"),
            go.Scatter(x=grid, y=options.smile(options.model_atm(g["base"].iloc[0], fd, g["vix"].iloc[0], g["p"].iloc[0],
                                                                 g["jump"].iloc[0], g["dte"].iloc[0]), grid,
                                               fd["skew"], fd["curv"], g["dte"].iloc[0],
                                               *options.wing(fd, g["vix"].iloc[0])),
                       name="Model", line=dict(color=T["core"], width=2), hovertemplate="%{x:.0%}  %{y:.1%}<extra>model</extra>"),
        ])
        fig.update_xaxes(tickformat=".0%", title="Strike ÷ spot")
        fig.update_yaxes(tickformat=".0%", title="Implied vol")
        show(fig, 380)
        st.html(f"<p class='note'>Expiry {pd.Timestamp(g['expiration'].iloc[0]):%d %b %Y} ({g['dte'].iloc[0]} days), "
                f"spot {g['spot'].iloc[0]:,.2f}. Puts with a mid price under $0.05 are left out.</p>")

        st.markdown("<h2>Model error over time</h2>", unsafe_allow_html=True)
        by = err.groupby(["bucket", "date"]).agg(vol_err=("vol_err", "median"), price_err=("price_err", "median"))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=["Vol error, model − real (median per day)", "Price error, model ÷ mid − 1"])
        for bk, col in [("index", T["core"]), ("stock", T["standby"])]:
            if bk in by.index.get_level_values(0):
                s = by.loc[bk]
                fig.add_trace(go.Scatter(x=s.index, y=s["vol_err"], name=bk, line=dict(color=col, width=1.6),
                                         hovertemplate="%{x|%d %b %Y}  %{y:+.1%}<extra>" + bk + "</extra>"), row=1, col=1)
                fig.add_trace(go.Scatter(x=s.index, y=s["price_err"], showlegend=False, line=dict(color=col, width=1.6),
                                         hovertemplate="%{x|%d %b %Y}  %{y:+.0%}<extra>" + bk + "</extra>"), row=2, col=1)
        for r_ in (1, 2):
            fig.add_hline(y=0, line=dict(color=T["muted"], dash="dot", width=1), row=r_, col=1)
        style(fig, 560)
        fig.update_yaxes(tickformat=".0%")
        fig.update_annotations(font=dict(family=FONT, color=T["muted"], size=13), x=0, xanchor="left")
        fig.update_layout(margin=dict(t=60), legend=dict(y=1.13))
        render(fig)

        st.markdown("<h2>Does the VIX cap bind?</h2>", unsafe_allow_html=True)
        spy = err[err["ticker"] == "SPY"].groupby("date").agg(ratio=("vix_ratio", "first"), err=("vol_err", "median"))
        fig = go.Figure(go.Scatter(x=spy.index, y=spy["ratio"], name="VIX ÷ SPY GARCH vol",
                                   line=dict(color=T["core"], width=1.6), hovertemplate="%{x|%d %b %Y}  %{y:.2f}<extra></extra>"))
        for lv in o["vix_clip"]:
            fig.add_hline(y=lv, line=dict(color=T["down"], dash="dash", width=1))
        show(fig, 320)
        lo, hi = o["vix_clip"]
        out_ = [(n, s) for n, s in [("above the cap", spy[spy["ratio"] > hi]), ("below the floor", spy[spy["ratio"] < lo])] if len(s)]
        st.html(f"<p class='note'>Outside the {lo}–{hi} band the model ignores part of the VIX. Above the cap (panic) "
                "hedges come out too cheap; below the floor (VIX already calm, GARCH still remembering the crash) they "
                "come out too dear. " + " ".join(f"{n.capitalize()} on {len(s)} of {len(spy)} days, median SPY vol error "
                                                  f"{s['err'].median():+.1%} pts." for n, s in out_)
                + " Prices are European and model-based: real American puts cost a little more.</p>")

# ---------- Stress tab ----------
STRESS_LINES = {"Hedged: fixed puts": (T["core"], "solid", 2.4), "Hedged: fixed puts + delta hedge": (T["ink"], "solid", 1.8),
                "Hedged: fixed puts + gamma scalp": (T["ink"], "dash", 1.8), "Hedged: regime puts": (T["core"], "dash", 2.0),
                "Hedged: long-dated puts": (T["down"], "solid", 1.6), "Hedged: diagonal puts": (T["down"], "dash", 1.6),
                "Hedged: long-dated puts + call overwrite": (T["down"], "dot", 1.6), backtest.SANDBOX: (T["up"], "dot", 2.2),
                "SPY": (T["muted"], "dot", 1.2)}


def stress_chart(nv, n, fans=None):
    """Values from the injection day as multiples of it, for each strategy run and SPY; the Monte Carlo fan of the
    first strategy when given; a dashed line where the stress ends."""
    rel = nv / nv.iloc[0]
    fig = go.Figure()
    if fans:
        first = next(iter(fans))
        f = fans[first]
        for lo, hi, a in [(0.05, 0.95, 0.15), (0.25, 0.75, 0.3)]:
            fig.add_trace(go.Scatter(x=list(f.index) + list(f.index[::-1]), y=list(f[hi]) + list(f[lo][::-1]),
                                     fill="toself", fillcolor=T["core"], opacity=a, line=dict(width=0), hoverinfo="skip",
                                     name=f"{first} paths, {lo:.0%}–{hi:.0%}"))
    for c in [*[x for x in rel.columns if x != "SPY"], "SPY"]:
        col, dash, w = STRESS_LINES.get(c, (T["standby"], "solid", 1.8))
        fig.add_trace(go.Scatter(x=rel.index, y=rel[c], name=c, line=dict(color=col, width=w, dash=dash),
                                 hovertemplate="%{x|%d %b %Y}  %{y:.3f}<extra>" + c + "</extra>"))
    fig.add_vline(x=rel.index[min(n, len(rel) - 1)], line=dict(color=T["down"], dash="dash", width=1))
    fig.add_hline(y=1, line=dict(color=T["muted"], dash="dot", width=1))
    show(fig, 420)


def stress_table(rows):
    cols = ["Stress return", "Max drawdown", "Recovery (days)", "SPY", "Portfolio triggers", "Hedge P&L"]
    fmt = {"Recovery (days)": lambda x: "not yet" if pd.isna(x) else f"{x:.0f}",
           "Portfolio triggers": lambda x: f"{x:.0f}"}
    st.html("<table class='tbl'><tr><th>Variant</th>" + "".join(f"<th class='num'>{c}</th>" for c in cols) + "</tr>" +
            "".join(f"<tr><td>{k}</td>" + "".join(f"<td class='num'>{fmt.get(c, pct)(r.get(c, np.nan))}</td>"
                                                  for c in cols) + "</tr>" for k, r in rows.items()) + "</table>")


def scenario_note(sp, day):
    if sp["kind"] == "history":
        text = f"{sp['window'][0]} → {sp['window'][1]} replayed from {long_date(day)}"
    else:
        text = (", ".join(f"{stress.LABELS[k]} {stress.move_text(k, v)}" for k, v in sp["shocks"].items()) +
                f" over {sp['days']} trading days, {sp['shape']}, vol × {sp['vol']:g}, correlation boost {sp['corr']:g}, "
                f"VIX up to × {sp['iv']:g}")
    return f"<p class='note'>{text}. {sp['note'][:1].upper() + sp['note'][1:] + '.' if sp['note'] else ''}</p>"


def sector_area(h, n, colors, order):
    gw = group_weights(h, order)
    fig = go.Figure([go.Scatter(x=gw.index, y=gw[g], name=g, stackgroup="one", mode="lines",
                                line=dict(width=0.5, color=T["bg"]), fillcolor=colors[g],
                                hovertemplate="%{y:.1%}<extra>" + g + "</extra>") for g in order])
    fig.add_vline(x=gw.index[min(n, len(gw) - 1)], line=dict(color=T["down"], dash="dash", width=1))
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    style(fig, 460)
    fig.update_layout(hovermode="x unified", margin=dict(t=10, b=90), legend=dict(y=-0.12, yanchor="top"))
    render(fig)


def trade_bubbles(trades, n_end):
    t = trades
    fig = go.Figure()
    big = t["notional"].max() if len(t) else 1.0
    for side, col in [("Buy", T["up"]), ("Sell", T["down"])]:
        s = t[t["side"] == side]
        fig.add_trace(go.Scatter(
            x=s["date"], y=s["sector"], mode="markers", name=side,
            marker=dict(size=s["notional"], sizemode="area", sizeref=2 * big / 38 ** 2, sizemin=4, color=col,
                        opacity=0.75, line=dict(color=T["bg"], width=2)),
            customdata=s[["ticker", "shares", "price", "notional", "reason"]].to_numpy(),
            hovertemplate="%{x|%d %b %Y}  <b>" + side + " %{customdata[0]}</b><br>%{customdata[1]:,.0f} shares at "
                          "$%{customdata[2]:,.2f} = $%{customdata[3]:,.0f}<br>%{customdata[4]}<extra></extra>"))
    fig.add_vline(x=n_end, line=dict(color=T["down"], dash="dash", width=1))
    fig.update_yaxes(categoryorder="category descending")
    show(fig, 420)


def day_pies(h, d, colors, order):
    g = h[h["date"] == d]
    stocks = g[~g["ticker"].isin(OFF_BOOK)].sort_values(["group", "weight"], ascending=[True, False])
    stocks = stocks.assign(rank=stocks["group"].map({k: i for i, k in enumerate(order)})).sort_values(
        ["rank", "weight"], ascending=[True, False])
    rest = g[g["ticker"].isin(OFF_BOOK)]
    gw = g.groupby("group")["weight"].sum().reindex(order).fillna(0.0).clip(lower=0)
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "domain"}]],
                        subplot_titles=["Stocks (coloured by sector)", "Sectors"])
    fig.add_trace(go.Pie(labels=list(stocks["ticker"]) + list(rest["ticker"]),
                         values=list(stocks["weight"]) + list(rest["weight"].clip(lower=0)), sort=False,
                         direction="clockwise", hole=0.5, textposition="inside",
                         text=[t if w_ >= 0.015 else "" for t, w_ in zip(list(stocks["ticker"]) + list(rest["ticker"]),
                                                                       list(stocks["weight"]) + list(rest["weight"]))],
                         textinfo="text",
                         insidetextorientation="radial", textfont=dict(size=11), showlegend=False,
                         marker=dict(colors=[colors[x] for x in list(stocks["group"]) + list(rest["group"])],
                                     line=dict(color=T["bg"], width=1.5)),
                         customdata=list(stocks["sector"]) + ["", ""][:len(rest)],
                         hovertemplate="%{label} %{customdata}: %{percent}<extra></extra>"), 1, 1)
    fig.add_trace(go.Pie(labels=order, values=gw.to_numpy(), sort=False, direction="clockwise", hole=0.5,
                         text=slice_text(gw), textinfo="text", marker=dict(colors=[colors[x] for x in order],
                                                          line=dict(color=T["bg"], width=1.5)),
                         hovertemplate="%{label}: %{percent}<extra></extra>"), 1, 2)
    style(fig, 500)
    fig.update_layout(legend=dict(orientation="h", x=0, y=-0.12, yanchor="top"), margin=dict(t=40, b=90))
    fig.update_annotations(font=dict(family=FONT, color=T["muted"], size=13))
    render(fig)


def sector_flow(h, d0, d, colors, order):
    """Sankey from the sector mix on the injection day to the mix on day d. What a sector keeps flows to itself;
    what it loses is spread over the growing sectors in proportion to their gains (an approximation: trades don't
    pair a sale with a purchase)."""
    gw = group_weights(h, order).clip(lower=0)
    a, b = gw.loc[d0], gw.loc[d]
    keep = [g for g in order if a[g] > 5e-4 or b[g] > 5e-4]
    a, b = a[keep], b[keep]
    out, inn = (a - b).clip(lower=0), (b - a).clip(lower=0)
    src, dst, val, col = [], [], [], []
    for i, g in enumerate(keep):
        flows = [(i, min(a[g], b[g]), 0.35)] if min(a[g], b[g]) > 0 else []  # what the sector keeps
        flows += [(j, out[g] * inn[k] / inn.sum(), 0.6) for j, k in enumerate(keep) if out[g] > 0 and inn[k] > 0]
        for j, x, alpha in flows:
            src.append(i)
            dst.append(len(keep) + j)
            val.append(x)
            col.append(rgba(colors[g], alpha))
    labels = [f"{g} {a[g]:.0%}" for g in keep] + [f"{g} {b[g]:.0%}" for g in keep]
    fig = go.Figure(go.Sankey(
        arrangement="fixed", node=dict(label=labels, color=[colors[g] for g in keep] * 2, pad=10, thickness=14,
                                       line=dict(color=T["bg"], width=1)),
        link=dict(source=src, target=dst, value=val, color=col,
                  hovertemplate="%{source.label} → %{target.label}: %{value:.1%}<extra></extra>"),
        textfont=dict(family=FONT, color=T["ink"], size=12)))
    show(fig, 460)


def stress_detail(res, fans, key):
    """Chart, results and factor moves, then the portfolio: a replay, sector weights over time, every trade as a
    bubble, and one day in detail (pies, sector flow since day 0, holdings, trades)."""
    stress_chart(res["navs"], res["n"], fans)
    stress_table(res["rows"])
    mv = res["moves"]
    st.html("<p class='note'>Moves over the stress days: " + ", ".join(
        f"{'<b>' if g else ''}{f} {m}{'</b>' if g else ''}" for f, m, g in mv[["factor", "move", "given"]].values) +
        ". Bold: set by the scenario; the rest follow from them (or are history).</p>")

    st.markdown("<h3>The portfolio during the scenario</h3>", unsafe_allow_html=True)
    first = next(iter(res["holdings"]))
    v = st.segmented_control("Variant", list(res["holdings"]), default=first, key=f"{key}_v") or first
    h, colors, order = sector_groups(res["holdings"][v])
    tr = res["trades"][v]
    days = list(h["date"].drop_duplicates().sort_values())
    nav = h.groupby("date")["value"].sum()
    end = days[min(res["n"], len(days) - 1)]
    st.html("<p class='lede'>Press play to watch the stress day by day: the value, the sector mix and every "
            "holding. Bars outlined green are bought that day, red sold. The dashed line is the end of the stress; "
            "after it the market climbs back.</p>")
    replay(h, nav, tr, res["n"], colors, order)
    st.markdown("<h3>Sector weights over the scenario</h3>", unsafe_allow_html=True)
    sector_area(h, res["n"], colors, order)
    st.markdown("<h3>Every trade</h3>", unsafe_allow_html=True)
    st.html("<p class='note'>One bubble per trade, sized by the dollar amount: green buys, red sells. Hover for the "
            "stock, shares, price and why.</p>")
    trade_bubbles(tr, end)

    st.markdown("<h3>One day in detail</h3>", unsafe_allow_html=True)
    d = st.select_slider("Day", days, value=end, format_func=lambda x: f"{pd.Timestamp(x):%d %b %Y}", key=f"{key}_d")
    day_pies(h, d, colors, order)
    st.markdown(f"<h3>Sector mix: injection day → {pd.Timestamp(d):%d %b %Y}</h3>", unsafe_allow_html=True)
    if d == days[0]:
        st.html("<p class='note'>Move the day slider to see how the mix moved.</p>")
    else:
        sector_flow(h, days[0], d, colors, order)
        st.html("<p class='note'>What a sector keeps flows straight across; what it loses is shown spread over the "
                "sectors that grew, in proportion (trades don't pair a sale with a purchase, so the cross flows are "
                "indicative).</p>")
    now = h[h["date"] == d]
    first = h[h["date"] == days[0]].set_index("ticker")
    stocks = now[~now["ticker"].isin(OFF_BOOK)]
    stocks = stocks.assign(**{"shares vs day 0": stocks["shares"] - first["shares"].reindex(stocks["ticker"]).fillna(0).to_numpy()})
    gone = first.index.difference(stocks["ticker"]).difference(OFF_BOOK)
    side = now.set_index("ticker")["weight"]
    st.html(f"<p class='note'>{pd.Timestamp(d):%d %b %Y}: {len(stocks)} stocks, total value ${now['value'].sum():,.0f}; "
            f"cash {pct(side.get('Cash', 0.0), False)}" + (f", puts {pct(side.get('Puts', 0.0), False)}" if "Puts" in side else "")
            + (f". Sold since the injection day: {', '.join(gone)}" if len(gone) else "") + ".</p>")
    st.dataframe(stocks[["ticker", "sector", "shares", "price", "return", "value", "weight", "shares vs day 0"]],
                 hide_index=True, width="stretch", column_config={
                     "ticker": "Ticker", "sector": "Sector",
                     "shares": st.column_config.NumberColumn("Shares", format="%.1f"),
                     "price": st.column_config.NumberColumn("Price", format="dollar"),
                     "return": st.column_config.NumberColumn("Return vs day 0", format="percent",
                                                             help="Price move since the injection day"),
                     "value": st.column_config.NumberColumn("Value", format="dollar"),
                     "weight": st.column_config.NumberColumn("Weight", format="percent"),
                     "shares vs day 0": st.column_config.NumberColumn("Shares vs day 0", format="%+.1f")})
    cfg = {"date": st.column_config.DateColumn("Date"), "ticker": "Ticker", "sector": "Sector", "side": "Side",
           "shares": st.column_config.NumberColumn("Shares", format="%.1f"),
           "price": st.column_config.NumberColumn("Price", format="dollar"),
           "notional": st.column_config.NumberColumn("Amount", format="dollar"), "reason": "Why"}
    today = tr[tr["date"] == d]
    st.markdown(f"<h3>Trades on {pd.Timestamp(d):%d %b %Y}</h3>", unsafe_allow_html=True)
    if len(today):
        st.dataframe(today, hide_index=True, width="stretch", column_config=cfg)
    else:
        st.html("<p class='note'>No stock trades that day. The bubbles above show which days had trades.</p>")
    with st.expander(f"All {len(tr)} stock trades during the scenario ({v})"):
        st.dataframe(tr, hide_index=True, width="stretch", column_config=cfg)
    st.markdown(f"<h3>Triggers and hedge trades during the stress ({res.get('events_of') or stress.VARIANT[True]})</h3>",
                unsafe_allow_html=True)
    st.dataframe(res["events"].assign(date=res["events"]["date"].dt.date), hide_index=True, width="stretch")


with tab_stress:
    navs, table, trades, extra = backtest_runs(START, VERSION)
    st.markdown(
        "<h2>Stress tests</h2><p class='lede'>Each scenario starts on an injection day with the fixed-puts strategy's real "
        "holdings, triggers and puts, and runs through the same engine: monthly swaps and adds, risk parity, triggers "
        "and the hedge book all keep working on the shocked market. Scenarios move SPY, the 11 sector ETFs, "
        "semiconductors, the 10-year Treasury yield and the US dollar; every universe name follows its betas to them "
        "(504 days before the injection day) plus its own noise. Option prices see the shocked market, and the cash "
        f"and option rates move with the yield. After the stress the market climbs back over {stress.S['recovery']} "
        "trading days. Max drawdown is the worst fall from a previous high during the run; recovery is measured from "
        "the value on the injection day; hedge P&L is over "
        "the stress days, as a share of that value. Stock betas to rates and the dollar are rough (two years of daily "
        "data).</p>", unsafe_allow_html=True)
    saved_ = stress.OUT / "holdings.parquet"
    if not (saved_.exists() and saved_for_start(stress.OUT)):
        st.info("No saved preset results for this start date yet. Run `uv run stress.py` (a few minutes; prefix "
                "`START=<date>` for another start date), then reload.")
    else:
        load = lambda f: pd.read_parquet(f).rename(columns=stress.RENAMED).replace(stress.RENAMED)
        summ = load(stress.OUT / "summary.parquet")
        day = pd.Timestamp(summ["T"].iloc[0])
        files = {k: load(stress.OUT / f"{k}.parquet") for k in ["paths", "events", "trades", "holdings", "moves"]}
        fan_path = stress.OUT / "fan.parquet"
        fans_all = load(fan_path) if fan_path.exists() else None
        st.markdown(f"<h3>Presets, injected on {long_date(day)}</h3>", unsafe_allow_html=True)
        if any(SETTINGS):
            st.html("<p class='note'>These saved results use the config.toml settings, not your custom ones. To see a "
                    "preset with your settings, pick it in the scenario builder below.</p>")
        wide = summ.pivot_table(index=["scenario", "kind"], columns="variant", values="Max drawdown", sort=False)
        spy_ = summ.groupby(["scenario", "kind"], sort=False)["SPY"].first()
        st.html("<table class='tbl'><tr><th>Scenario</th><th>Run</th>" + "".join(
            f"<th class='num'>Max DD, {v}</th>" for v in wide.columns) + "<th class='num'>SPY</th></tr>" + "".join(
            f"<tr><td>{s_}</td><td>{k_}</td>" + "".join(f"<td class='num'>{pct(x)}</td>" for x in r) +
            f"<td class='num'>{pct(spy_[(s_, k_)])}</td></tr>" for (s_, k_), r in wide.iterrows()) + "</table>")
        pick = st.selectbox("Preset", stress.PRESETS, key="stress_pick")
        sp = stress.spec(pick)
        st.html(scenario_note(sp, day))
        mine = summ[summ["scenario"] == pick]
        label = mine["variant"] + np.where(mine["kind"] == "as it happened", " (as it happened)", "")
        of = {k: f[f["scenario"] == pick].drop(columns="scenario") for k, f in files.items()}
        res = {"navs": of["paths"].set_index("date").dropna(how="all"), "n": stress_days(sp),
               "rows": mine.set_index(label).to_dict("index"), "moves": of["moves"], "events": of["events"],
               "trades": {v: g.drop(columns="variant") for v, g in of["trades"].groupby("variant", sort=False)},
               "holdings": {v: g.drop(columns="variant") for v, g in of["holdings"].groupby("variant", sort=False)}}
        fans = None
        if fans_all is not None and pick in set(fans_all["scenario"]):
            g = fans_all[fans_all["scenario"] == pick]
            fans = {v: x.set_index("date").drop(columns=["scenario", "variant"]).rename(columns=float)
                    for v, x in g.groupby("variant")}
        stress_detail(res, fans, "preset")

    st.markdown("<h2>Scenario builder</h2>", unsafe_allow_html=True)
    days_ = extra["px"].index
    DEFAULT_MOVE = {"SPY": -20, "USD": 5}
    picked = st.pills("Factors to move (custom scenario)", stress.FACTORS, format_func=stress.LABELS.get,
                      selection_mode="multi", default=["SPY"], key="sb_pick") or []
    with st.form("stress_form"):
        choices = [*extra["full_strategies"], extra["trigger_variant"]]
        names = st.multiselect("Strategies to run", choices, default=[extra["full_variant"], extra["trigger_variant"]],
                               help="Each one adds about 2 s per path. The first one gets the Monte "
                                                    "Carlo fan and the trigger and hedge log.")
        a, b, c = st.columns(3)
        start_from = a.selectbox("Scenario", ["Custom (moves below)", *stress.PRESETS], key="sb_preset",
                                 help="A preset keeps its own settings; only the injection day, recovery and paths apply")
        when = b.date_input("Injection day", value=days_[-1], min_value=days_[300], max_value=days_[-1], key="sb_day")
        paths = c.slider("Monte Carlo paths", 0, 100, stress.S["preview"], key="sb_paths",
                         help="About 5 s each, both variants")
        a, b, c, d_ = st.columns(4)
        months = a.slider("Duration (months)", 1, 6, 3, key="sb_months")
        shape = b.selectbox("Path shape", stress.SHAPES, key="sb_shape")
        rec = c.slider("Recovery (months)", 0, 12, stress.S["recovery"] // 21, key="sb_rec")
        seed = int(d_.number_input("Seed", value=data.CFG["seed"], step=1, key="sb_seed"))
        a, b, c = st.columns(3)
        vol = a.slider("Vol multiplier", 1.0, 3.0, 1.5, 0.1, key="sb_vol")
        corr = b.slider("Correlation boost", 0.0, 0.9, 0.3, 0.1, key="sb_corr")
        iv = c.slider("VIX spike (× at the worst point)", 1.0, 4.0, 2.0, 0.1, key="sb_iv")
        st.html("<p class='note'>Pick the factors to move above the form; each gets a slider for its total move over "
                "the stress. The others follow from them through their correlations over the last 504 days.</p>")
        moves = {}
        cols = st.columns(3)
        for i, k in enumerate(picked):
            if k == "RATES":
                moves[k] = cols[i % 3].slider(stress.LABELS[k], -300, 300, 100, 25, format="%d bp", key=f"sb_m_{k}")
            else:
                moves[k] = cols[i % 3].slider(stress.LABELS[k], -50, 50, DEFAULT_MOVE.get(k, -10), 1, format="%d%%",
                                              key=f"sb_m_{k}")
        run_it = st.form_submit_button("Run scenario", icon=":material/play_arrow:")
    if run_it:
        if start_from in stress.PRESETS:
            sp = stress.spec(start_from) | {"recovery": rec * 21}
        else:
            given = {k: m / (1e4 if k == "RATES" else 100) for k, m in moves.items()}
            sp = stress.spec("Flash crash") | dict(name="Custom", shocks=given, days=months * 21, shape=shape, vol=vol,
                                                    corr=corr, iv=iv, recovery=rec * 21, note="")
        if sp["kind"] == "shock" and not sp["shocks"]:
            st.warning("Give at least one factor a total move.")
        elif not names:
            st.warning("Pick at least one strategy to run.")
        else:
            T_ = days_[days_ <= pd.Timestamp(when)][-1]
            st.session_state["sb_last"] = (T_, sp | {"seed": seed}, paths, tuple(names))
    if "sb_last" in st.session_state:  # keeps the result while the day slider and variant below are moved
        T_, sp, paths, names = st.session_state["sb_last"]
        res, fans, ps = stress_run(START, VERSION, T_, sp, paths, names)
        st.markdown(f"<h3>{sp['name']}, injected on {long_date(T_)}</h3>", unsafe_allow_html=True)
        st.html(scenario_note(sp, T_))
        if ps is not None:
            q = ps.groupby("variant")[["Max drawdown", "Stress return", "Hedge P&L"]].quantile([0.05, 0.5, 0.95])
            st.markdown(f"<h3>Across {paths} paths (5th / median / 95th percentile)</h3>", unsafe_allow_html=True)
            st.dataframe(q.unstack().map(pct).rename(columns={0.05: "5th pct", 0.5: "median", 0.95: "95th pct"},
                                                     level=1), width="stretch")
        stress_detail(res, fans, "builder")

# ---------- Settings tab: results (the form is drawn first, near the top) ----------
with tab_set:
    if any(SETTINGS):
        navs, table, trades, extra = backtest_runs(START, VERSION)
        base = backtest_runs(START, (VERSION[0], ((), (), ()), VERSION[2]))[1]
        st.markdown("<h3>Your settings vs Defaults</h3>", unsafe_allow_html=True)
        cols_ = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar", "Hedge cost / yr", "Hedge P&L / yr"]
        rows = []
        for k in extra["full_strategies"]:
            rows += [(k, "Defaults", base.loc[k]), (k, "Your settings", table.loc[k])]
        st.html("<table class='tbl'><tr><th>Strategy</th><th>Settings</th>" + "".join(
            f"<th class='num'>{c_}</th>" for c_ in cols_) + "</tr>" + "".join(
            f"<tr><td>{k if lab == 'Defaults' else ''}</td><td>{lab}</td>" + "".join(
                f"<td class='num'>{float(r[c_]):.2f}</td>" if c_ in ("Sharpe", "Calmar")
                else f"<td class='num'>{pct(float(r[c_]))}</td>" for c_ in cols_) + "</tr>"
            for k, lab, r in rows) + "</table>")

# ---------- Options Sandbox tab ----------
with tab_sand:
    st.markdown("<h2>Options Sandbox</h2><p class='lede'>Pick what you want to do, start from a ready-made strategy, "
                "then change any leg. Everything is priced with the same model the backtest uses. When you like it, "
                "run it as a strategy and compare it with the others on every tab.</p>", unsafe_allow_html=True)
    goal = st.pills("What do you want to do?", list(sandbox.GOALS), default=next(iter(sandbox.GOALS)),
                    key="sx_goal") or next(iter(sandbox.GOALS))
    tpl = st.pills("Start from", sandbox.GOALS[goal], default=sandbox.GOALS[goal][0],
                   key=f"sx_tpl_{goal}") or sandbox.GOALS[goal][0]
    st.html(f"<p class='note'><b>{tpl}:</b> {sandbox.TEMPLATES[tpl][2]}</p>")
    if st.session_state.get("sx_loaded") != tpl:  # a new template: fresh legs with new widget ids
        nxt_ = st.session_state.get("sx_next", 0)
        st.session_state["sx_legs"] = [dict(zip(sandbox.COLS, l), id=nxt_ + i)
                                       for i, l in enumerate(sandbox.TEMPLATES[tpl][0])]
        st.session_state["sx_next"] = nxt_ + len(sandbox.TEMPLATES[tpl][0])
        st.session_state["sx_loaded"] = tpl
    a, b, c = st.columns([1, 1, 1.4], vertical_alignment="bottom")
    und = a.selectbox("Underlying", ["SPY", *sorted(t for t in extra["px"].columns if t != "SPY")], key="sx_und",
                      help="What the options are on. The sandbox strategy always uses SPY.")
    last_ = navs.index[-1].date()
    day_ = b.date_input("Priced on", value=last_, key="sx_day", max_value=last_,
                        min_value=max(navs.index[0].date(), pd.Timestamp(options.OPT["chains_start"]).date()))
    with_port = c.toggle("Include the portfolio's stocks", value=sandbox.TEMPLATES[tpl][1], key=f"sx_port_{tpl}",
                         help="Adds the stock portfolio (moving one for one with the underlying) to the picture, so "
                              "you see the insurance and what it protects together")
    d_sb = options.frame(und).index.asof(pd.Timestamp(day_))  # last trading day on or before the date picked
    S0 = options.spot(und, d_sb)
    P_ = backtest.CAP["total"] * (1 - backtest.CAP["reserve"])  # the stock portfolio that size % refers to

    st.markdown("<h3>Legs</h3>", unsafe_allow_html=True)
    for leg in list(st.session_state["sx_legs"]):
        k = f"sx_{leg['id']}_"
        with st.container(border=True):
            c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1.1, 2.4, 1, 2, 0.5], vertical_alignment="bottom")
            side = c1.segmented_control("Side", ["Buy", "Sell"], default="Buy" if leg["side"] > 0 else "Sell",
                                        key=k + "side", help="Buy: you pay and are protected. Sell: you are paid "
                                                             "and take on the risk.")
            leg["side"] = (1 if side == "Buy" else -1) if side else leg["side"]
            kind = c2.segmented_control("Type", ["Put", "Call"], default=leg["kind"].title(), key=k + "kind",
                                        help="Put: pays when the price falls. Call: pays when it rises.")
            leg["kind"] = kind.lower() if kind else leg["kind"]
            leg["strike"] = c3.slider("Strike", 50, 150, int(leg["strike"]), 1, format="%d%%", key=k + "strike",
                                      help="Where the option starts to pay, as % of today's price")
            off = leg["strike"] - 100
            c3.caption(f"${S0 * leg['strike'] / 100:,.2f} · " + ("today's price" if off == 0 else
                       f"{abs(off)}% {'below' if off < 0 else 'above'} today"))
            leg["months"] = c4.selectbox("Expiry", [1, 2, 3, 6, 12], index=[1, 2, 3, 6, 12].index(int(leg["months"])),
                                         format_func=lambda m: f"{m} month{'s' if m > 1 else ''}", key=k + "months",
                                         help="Longer options cost more upfront but lose less value per day")
            leg["size"] = c5.slider("Size", 5, 200, int(leg["size"]), 5, format="%d%%", key=k + "size",
                                    help="Share of the stock portfolio's value this leg covers (100% = all of it)")
            c5.caption(f"${leg['size'] / 100 * P_:,.0f} of {und}")
            if c6.button("", icon=":material/delete:", key=k + "del", help="Remove this leg"):
                st.session_state["sx_legs"].remove(leg)
                st.rerun()
    if st.button("Add a leg", icon=":material/add:", key="sx_add"):
        st.session_state["sx_legs"].append(dict(side=1, kind="put", strike=90, months=1, size=100,
                                                id=st.session_state["sx_next"]))
        st.session_state["sx_next"] += 1
        st.rerun()

    legs = pd.DataFrame(st.session_state["sx_legs"], columns=sandbox.COLS)
    if legs.empty:
        st.info("Add at least one leg.")
    else:
        priced, S0 = sandbox.price_legs(und, d_sb, legs, P_)
        rr, qq = options.rate(d_sb), options.div_yield(und, d_sb)
        stocks = P_ if with_port else 0.0
        if (priced["contracts"] == 0).any():
            st.warning("A leg is too small for one contract (100 shares) and counts as nothing. Raise its size.")
        wide = np.linspace(0.001, 3.0, 3001) * S0  # summary: far enough to see what keeps growing
        summ_ = sandbox.summarise(priced, wide, sandbox.curves(priced, S0, rr, qq, wide, stocks)[0])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("You pay today" if summ_["cost"] > 0 else "You receive today", f"${abs(summ_['cost']):,.0f}",
                  help="Premium paid minus premium received, at model mid prices")
        m2.metric("Worst case", "No cap" if summ_["max loss"] is None else f"−${-summ_['max loss']:,.0f}",
                  help="The biggest loss by the first expiry, stocks included if shown")
        m3.metric("Best case", "No cap" if summ_["max gain"] is None else f"+${summ_['max gain']:,.0f}",
                  help="The biggest gain by the first expiry, stocks included if shown")
        yearly = (priced["cost"] * 12 / priced["months"]).sum()  # each leg bought again when it ends
        m4.metric("Yearly premium if repeated", f"{yearly / backtest.CAP['total']:+.1%}",
                  help=f"Each leg's premium × how often it would be bought in a year, as % of "
                       f"${backtest.CAP['total'] / 1e6:.0f}M (negative = income). The hedge budget is "
                       f"{hedging.H['budget']:.0%}. A rough guide: it ignores what the options pay back, and the "
                       f"strategy sells long legs early (with ~3 months left), which gets part of it back.")
        st.markdown(f"<p class='story'>{und} at <b>${S0:,.2f}</b> on {long_date(d_sb)}. "
                    f"{sandbox.describe(summ_, S0)}</p>", unsafe_allow_html=True)

        grid = np.linspace(0.6, 1.4, 321) * S0
        at_exp, now_ = sandbox.curves(priced, S0, rr, qq, grid, stocks)
        first_m = int(priced["months"].min())
        fig = go.Figure([
            go.Scatter(x=grid, y=np.where(at_exp > 0, at_exp, 0), fill="tozeroy", fillcolor=T["up"] + "33",
                       line=dict(width=0), hoverinfo="skip", showlegend=False),
            go.Scatter(x=grid, y=np.where(at_exp < 0, at_exp, 0), fill="tozeroy", fillcolor=T["down"] + "33",
                       line=dict(width=0), hoverinfo="skip", showlegend=False),
            go.Scatter(x=grid, y=now_, name="If the price moved today", line=dict(color=T["standby"], width=1.6, dash="dash"),
                       hovertemplate="$%{x:,.2f}  $%{y:,.0f}<extra>today</extra>"),
            go.Scatter(x=grid, y=at_exp, name=f"In {first_m} month{'s' if first_m > 1 else ''} (first expiry)",
                       line=dict(color=T["core"], width=2.6),
                       hovertemplate="$%{x:,.2f}  $%{y:,.0f}<extra>first expiry</extra>")])
        if with_port:  # the options alone, so the insurance shows next to what it protects
            fig.add_trace(go.Scatter(x=grid, y=sandbox.curves(priced, S0, rr, qq, grid, 0.0)[0],
                                     name="Options only (first expiry)", line=dict(color=T["muted"], width=1.4, dash="dot"),
                                     hovertemplate="$%{x:,.2f}  $%{y:,.0f}<extra>options only</extra>"))
        if len(priced) > 1:  # each leg on its own, so the combined line reads as their sum
            for i_ in priced.index:
                nm = f"{'Buy' if priced.at[i_, 'side'] > 0 else 'Sell'} {priced.at[i_, 'kind']} {priced.at[i_, 'strike']:.0f}%"
                fig.add_trace(go.Scatter(x=grid, y=sandbox.curves(priced.loc[[i_]], S0, rr, qq, grid, 0.0)[0], name=nm,
                                         line=dict(width=1, dash="dot"), opacity=0.6,
                                         hovertemplate="$%{x:,.2f}  $%{y:,.0f}<extra>" + nm + "</extra>"))
        fig.add_hline(y=0, line=dict(color=T["muted"], dash="dot", width=1))
        fig.add_vline(x=S0, line=dict(color=T["ink"], width=1), annotation_text="today",
                      annotation_position="bottom right", annotation_font_color=T["muted"])
        for n_, (_, l) in enumerate(priced.iterrows()):  # top of the chart, away from today, stepped down per leg
            fig.add_vline(x=l["strike $"], line=dict(color=T["muted"], dash="dot", width=1),
                          annotation_text=f"{'Buy' if l['side'] > 0 else 'Sell'} {l['kind']} {l['strike']:.0f}%",
                          annotation_font_color=T["muted"], annotation=dict(yshift=-18 * n_),
                          annotation_position="top left" if l["strike $"] < S0 else "top right")
        fig.update_xaxes(tickprefix="$", title=f"{und} price")
        fig.update_yaxes(tickprefix="$", title="Profit / loss" + (" (stocks + options)" if with_port else ""))
        show(fig, 400)

        left_, right_ = st.columns(2)
        left_.markdown("<h3>In plain words</h3>", unsafe_allow_html=True)
        left_.html("<table class='tbl'>" + "".join(
            f"<tr><td>{lab}</td><td class='num'><b class='{'up' if v >= 0 else 'down'}'>"
            f"{'+' if v >= 0 else '−'}${abs(v):,.0f}</b></td></tr>" for lab, v in sandbox.plain(priced, S0, stocks))
            + "</table><p class='note'>“Each day that passes” is the time decay: negative means the position "
              "loses value just by waiting, positive means it earns it.</p>")
        moves = [-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]
        wi = sandbox.what_if(priced, S0, rr, qq, moves, stocks)
        right_.markdown(f"<h3>What if, in {first_m} month{'s' if first_m > 1 else ''}</h3>", unsafe_allow_html=True)
        right_.html("<table class='tbl'><tr><th>" + und + " moves</th><th class='num'>You make</th></tr>" + "".join(
            f"<tr><td>{m:+.0%}</td><td class='num'><b class='{'up' if v >= 0 else 'down'}'>"
            f"{'+' if v >= 0 else '−'}${abs(v):,.0f}</b></td></tr>" for m, v in wi.items()) + "</table>")

        with st.expander("Details: each leg's price and risk numbers"):
            st.dataframe(priced[["side", "kind", "strike", "months", "contracts", "strike $", "vol", "price", "cost",
                                 "delta $", "vega", "theta"]], hide_index=True, width="stretch",
                         column_config={"side": st.column_config.NumberColumn("Side (+1 buy, −1 sell)", format="%d"),
                                        "strike": st.column_config.NumberColumn("Strike %", format="%.0f%%"),
                                        "strike $": st.column_config.NumberColumn("Strike $", format="dollar"),
                                        "vol": st.column_config.NumberColumn("Model vol", format="percent"),
                                        "price": st.column_config.NumberColumn("Price / share", format="dollar"),
                                        "cost": st.column_config.NumberColumn("Cost (− = received)", format="dollar"),
                                        "delta $": st.column_config.NumberColumn("Market exposure $", format="dollar"),
                                        "vega": st.column_config.NumberColumn("Fear sensitivity $", format="dollar"),
                                        "theta": st.column_config.NumberColumn("Time decay $ / day", format="dollar")})
            st.html("<p class='note'>Prices are model mids (Black-Scholes on the backtest's fitted smile), before the "
                    "bid-ask spread and commission." + (" <b>Calls are less checked:</b> the smile was fitted on put "
                    "prices only, so call prices may be off." if (priced["kind"] == "call").any() else "") + "</p>")
        with st.expander("What the words mean"):
            st.html("<table class='tbl'>" + "".join(f"<tr><td><b>{t}</b></td><td>{x}</td></tr>"
                                                    for t, x in sandbox.GLOSSARY) + "</table>")

        st.markdown("<h3>Run it as a strategy</h3><p class='lede'>“Hedged: sandbox” is the fixed-puts strategy with "
                    "these legs in place of its always-on SPY put. The same stocks, triggers, top-ups and budget. "
                    "Each month, legs with no open position are bought again at the same % strikes, sized on the "
                    "portfolio's market exposure. Longer legs are sold with about 3 months left (or at half their "
                    "life). It then shows on every tab next to the other strategies.</p>", unsafe_allow_html=True)
        if und != "SPY":
            st.html(f"<p class='note'>The strategy puts these legs on <b>SPY</b>, not {und}.</p>")
        saved_ = st.session_state.get("sandbox", ())
        b1, b2, _ = st.columns([1.6, 1.4, 2])
        if b1.button("Use these legs as “Hedged: sandbox”", icon=":material/play_arrow:", type="primary",
                     key="sx_use", disabled=sandbox.to_engine(legs) == saved_):
            st.session_state["sandbox"] = sandbox.to_engine(legs)
            st.rerun()
        if saved_ and b2.button("Remove the sandbox strategy", icon=":material/close:", key="sx_drop"):
            st.session_state["sandbox"] = ()
            st.rerun()
        if saved_:
            st.html("<p class='note'>Running now: " + ", ".join(
                f"{'buy' if s_ > 0 else 'sell'} {m_:.0%} {k_} {n_} mo on {r_:.0%}" for s_, k_, m_, n_, r_ in saved_)
                + ". Every tab reruns once with it (about a minute).</p>")

# ---------- Market data tab ----------
with tab_data:
    tickers = cached_tickers()
    if not tickers:
        st.info("No market data cached yet. Run `uv run data.py`, then reload.")
    else:
        a, b = st.columns([2, 1])
        t = a.selectbox("Ticker", tickers, index=tickers.index("SPY") if "SPY" in tickers else 0)
        col = b.radio("Series", ["adj_close", "close"], horizontal=True,
                      format_func={"adj_close": "Total return", "close": "Price"}.get,
                      help="Total return includes dividends; price is adjusted for splits only")
        df = data.load_prices(t)
        show(go.Figure(go.Scatter(x=df.index, y=df[col], line=dict(color=T["core"], width=1.6), name=t)), 380)
        a, b = st.columns(2)
        vix = data.load_prices("^VIX")
        with a:
            st.markdown("<h3>VIX</h3>", unsafe_allow_html=True)
            if vix is not None:
                show(go.Figure(go.Scatter(x=vix.index, y=vix["close"], line=dict(color=T["standby"], width=1.2))), 300)
        with b:
            st.markdown("<h3>3-month T-bill rate (%)</h3>", unsafe_allow_html=True)
            rf = data.risk_free()
            show(go.Figure(go.Scatter(x=rf.index, y=rf, line=dict(color=T["standby"], width=1.2))), 300)
        cov_path = data.DATA / "coverage.csv"
        if cov_path.exists():
            cov = pd.read_csv(cov_path)
            bad = cov[cov["status"] != "ok"]
            st.markdown(f"<h3>Price coverage</h3><p class='lede'>{(cov['status'] == 'ok').sum()} of {len(cov)} "
                        f"index members since the start date have full price history. Gaps:</p>",
                        unsafe_allow_html=True)
            st.html("<div class='scroll'><table class='tbl'><tr>" + "".join(f"<th>{c}</th>" for c in bad.columns) +
                    "</tr>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>"
                                      for r in bad.astype(str).values) + "</table></div>")
        with st.expander("Settings from config.toml"):
            st.code((data.ROOT / "config.toml").read_text(), language="toml")
