"""Streamlit dashboard. Run with: streamlit run app.py"""
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from volsurf import charts, data, engine

st.set_page_config(page_title="Volatility surface", layout="wide")


@st.cache_data(show_spinner="Computing implied vols and fitting the surface…", max_entries=12)
def fit_source(source, settings):
    chain = data.synthetic_chain() if source == "demo" else data.load_snapshot(source)
    return chain, engine.fit(chain, settings)


@st.cache_data(show_spinner=False, max_entries=24)
def run(source, settings):
    # Fees and flag thresholds do not change the fit, so drop them from its cache key.
    defaults = engine.Settings()
    chain, fitted = fit_source(source, replace(settings, min_vol_edge=defaults.min_vol_edge,
                                               fee_per_contract=defaults.fee_per_contract))
    return chain, engine.flag(chain, fitted, settings)


def choose_source():
    """Sidebar source picker. Returns 'demo' or a snapshot path."""
    sb = st.sidebar
    sb.header("Data")
    token = data.read_token()
    with sb.form("fetch"):
        symbol = st.text_input("Ticker", "SPY" if token else "AAPL",
                               help="AAPL works without an account. Other tickers need a free "
                                    "MarketData.app token in the .env file.")
        if st.form_submit_button("Fetch latest chain", type="primary", width="stretch"):
            try:
                with st.spinner("Downloading the chain…"):
                    path = data.save_snapshot(data.fetch_chain(symbol, token))
                fit_source.clear()
                run.clear()
                st.session_state.source = str(path)
            except data.DataError as e:
                st.error(str(e))
    options = [str(p) for p in data.list_snapshots()] + ["demo"]
    if st.session_state.get("source") not in options:
        st.session_state.source = options[0]
    return sb.selectbox("Showing", options, key="source", format_func=source_name)


def source_name(s):
    if s == "demo":
        return "Synthetic demo (planted errors)"
    symbol, date = data.Path(s).name.removesuffix(".json.gz").rsplit("_", 1)
    return f"{symbol}, {date}"


def choose_settings():
    sb = st.sidebar
    sb.header("Filters")
    lo, hi = sb.slider("Days to expiry", 1, 1100, (5, 800))
    spread = sb.slider("Widest spread used, % of mid", 5, 100, 50, 5)
    sb.header("Model")
    model = sb.segmented_control(
        "Surface", ["SVI", "SSVI"], default="SVI", required=True, key="model",
        help="SVI fits each expiry closely and is checked for arbitrage where options are quoted. "
             "SSVI fits less closely but is arbitrage-free at every strike.")
    free = sb.toggle("Penalise arbitrage", True, disabled=model == "SSVI",
                     help="SVI only. Pushes out negative probabilities and total variance that falls "
                          "with time. Turn off to see an unconstrained fit. SSVI always enforces both.")
    edge = sb.slider("Smallest rich/cheap gap, vol points", 0.1, 3.0, 0.5, 0.1)
    fee = sb.number_input("Fee per contract, $", 0.0, 5.0, 0.65, 0.05)
    return engine.Settings(min_dte=lo, max_dte=hi, max_rel_spread=spread / 100,
                           model=model, arbitrage_free=free,
                    min_vol_edge=edge / 100, fee_per_contract=fee)


def atm_vol(r, days=30):
    T = float(np.clip(days / 365, r.surface.Ts[0], r.surface.Ts[-1]))
    return float(r.surface.iv([0.0], T)[0]), T * 365


source = choose_source()
settings = choose_settings()
st.title("Volatility surface")
try:
    chain, r = run(source, settings)
except ValueError as e:
    st.warning(str(e))
    st.stop()

st.caption(f"**{chain.symbol}** at {chain.spot:,.2f}. Quotes from "
           f"{pd.Timestamp(chain.quote_time).tz_convert('America/New_York'):%d %b %Y, %H:%M} New York. "
           f"Source: {chain.source}. Rates: {chain.rates_note}.")

broken = int((~(r.slices.butterfly_ok & r.slices.calendar_ok)).sum())
vol, days = atm_vol(r)
rich, cheap = ((r.mispriced.flag == x).sum() for x in ("Rich", "Cheap"))
cols = st.columns(5)
cols[0].metric(f"At-the-money vol, {days:.0f} days", f"{vol:.1%}")
cols[1].metric("Arbitrage after costs", len(r.arbitrage),
               help="Trades that lock in a profit buying at the ask, selling at the bid and paying fees.")
cols[2].metric("Rich / cheap vs surface", f"{rich} / {cheap}",
               help="Quotes whose whole bid–ask range sits away from the fitted surface. A model "
                    "opinion, not a locked-in profit.")
cols[3].metric("No-arb, as quoted", f"{len(r.slices) - broken} of {len(r.slices)}",
               help="Expiries whose fitted curve has no negative implied probability, and no total "
                    "variance below a shorter expiry's, across the strikes that were quoted.")
cols[4].metric("No-arb, all strikes", f"{r.slices.everywhere_ok.sum()} of {len(r.slices)}",
               help="The same tests from 22% to 448% of the forward (log-moneyness −1.5 to 1.5), far "
                    "beyond any quote. SSVI passes by construction. SVI usually does not.")

NOTES = {
    "Implied vol": f"Market quotes and the fitted {r.model} surface.",
    "Local vol": "Dupire local volatility: the vol the surface implies at each future price and date. "
                 "Smoothed across neighbouring expiries.",
    "Gamma": "How fast delta changes per $1 move in the share price. It peaks at the money near expiry.",
    "Vega": "Dollar change per share for a one-point rise in implied vol.",
}
left, right = st.columns([3, 1], vertical_alignment="center")
view = left.segmented_control("Surface", list(charts.VIEWS), default="Implied vol", required=True,
                              label_visibility="collapsed")
show_quotes = right.toggle("Market quotes", True, disabled=view != "Implied vol")
st.plotly_chart(charts.surface_figure(chain, r, view, show_quotes), width="stretch", theme=None,
                key=f"surface-{view}")
st.caption(f"{NOTES[view]} Shows strikes from 60% to 150% of the forward, and is blank where there are too "
           "few quotes. Drag to rotate, scroll to zoom. Scroll the page from beside the chart.")

left, right = st.columns([3, 1], vertical_alignment="bottom")
left.subheader("One expiry")
expiries = list(r.slices.expiry)
label = dict(zip(expiries, r.slices.dte))
# Open on the most mispriced expiry if there is one, otherwise the one nearest 30 days.
nearest = (expiries.index(r.mispriced.expiry.iloc[0]) if len(r.mispriced)
           else int((r.slices.dte - 30).abs().idxmin()))
expiry = right.selectbox("Expiry", expiries, index=nearest, format_func=lambda e: f"{e} ({label[e]:.0f} days)")
i = expiries.index(expiry)
left, right = st.columns(2, gap="large")
left.markdown("**Volatility smile**")
left.plotly_chart(charts.smile_figure(r, i), width="stretch", theme=None, key="smile",
                   config=dict(displayModeBar=False))
right.markdown("**Price distribution implied by options**")
fig, K, cdf = charts.density_figure(r, i)
right.plotly_chart(fig, width="stretch", theme=None, key="density",
                   config=dict(displayModeBar=False))
band = ""
if cdf[0] < 0.16 and cdf[-1] > 0.84:
    lo, hi = np.interp([0.16, 0.84], cdf, K)
    band = f"Options price a 68% chance of ending between {lo:,.0f} and {hi:,.0f}. "
right.caption(band + "These are risk-neutral probabilities, which include the price of risk. They are not a forecast.")

st.subheader("Flags")
tab_arb, tab_rich, tab_fit, tab_all = st.tabs(["Arbitrage", "Rich and cheap", "Fit quality", "All vols"])
with tab_arb:
    if r.arbitrage.empty:
        st.success("No arbitrage survives the bid–ask spread and fees.", icon=":material/check_circle:")
    else:
        st.dataframe(r.arbitrage.assign(edge=r.arbitrage.edge * 100), hide_index=True, width="stretch",
                     column_config={
                         "type": "Type", "side": "Side", "expiry": "Expiry", "strikes": "Strikes", "trade": "Trade",
                         "edge": st.column_config.NumberColumn("Profit per contract", format="$%.2f"),
                         "size": st.column_config.NumberColumn("Contracts available")})
    st.caption(f"The same tests on mid prices give {r.mid_violations:,} apparent violations. "
               "Mid prices cannot be traded, so those are not opportunities. One bad quote can "
               "appear in several rows.")
with tab_rich:
    if r.mispriced.empty:
        st.info("Every quote is consistent with the surface at this threshold.", icon=":material/info:")
    else:
        m = r.mispriced
        view = pd.DataFrame({"Flag": m.flag, "Expiry": m.expiry, "Strike": m.strike, "Side": m.side,
                             "Bid": m.bid, "Ask": m.ask, "Surface price": m.fair,
                             "Gap, vol points": m.edge_vol * 100, "Gap, $ per contract": m.edge_usd * 100,
                             "Open interest": m.open_interest})
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.2f")
            for c in ("Bid", "Ask", "Surface price", "Gap, vol points", "Gap, $ per contract")})
    st.caption("Measured from the near side of the spread. The gap must also exceed three times the "
               "expiry's typical fitting error."
               + (" SSVI fits less closely than SVI, so expect more flags here that are model error. "
                  "Check them against SVI." if r.model == "SSVI" else ""))
with tab_fit:
    s = r.slices
    other = "SSVI" if r.model == "SVI" else "SVI"
    if st.toggle(f"Compare with {other}", key="compare"):
        _, o = run(source, replace(settings, model=other, arbitrage_free=True))
        st.dataframe(pd.DataFrame([{
            "Model": x.model, "Typical error, vol points": (x.points.mid_iv - x.points.svi_iv).pow(2).mean() ** .5 * 100,
            "Quotes matched inside bid–ask %": x.points.svi_iv.between(x.points.bid_iv, x.points.ask_iv).mean() * 100,
            "Arbitrage-free where quoted": f"{(x.slices.butterfly_ok & x.slices.calendar_ok).sum()} of {len(x.slices)}",
            "Arbitrage-free everywhere": f"{x.slices.everywhere_ok.sum()} of {len(x.slices)}"} for x in (r, o)]),
            hide_index=True, width="stretch", column_config={
                "Typical error, vol points": st.column_config.NumberColumn(format="%.2f"),
                "Quotes matched inside bid–ask %": st.column_config.NumberColumn(format="%.0f")})
    ok = {True: "OK", False: "Broken"}
    view = pd.DataFrame({"Expiry": s.expiry, "Days": s.dte, "Quotes": s.quotes, "Forward": s.forward,
                         "ATM vol %": s.atm_iv * 100, "RMSE, vol points": s.rmse * 100,
                         "Inside bid–ask %": s.inside_spread * 100,
                         "Butterfly": s.butterfly_ok.map(ok), "Calendar": s.calendar_ok.map(ok),
                         "Every strike": s.everywhere_ok.map(ok),
                         "a": s.a, "b": s.b, "ρ": s.rho, "m": s.m, "σ": s.sigma})
    fmt = {c: "%.0f" for c in ("Days", "Inside bid–ask %")} | {
        c: "%.2f" for c in ("Forward", "ATM vol %", "RMSE, vol points")} | {
        c: "%.4f" for c in ("a", "b", "ρ", "m", "σ")}
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format=f) for c, f in fmt.items()})
    if r.skipped:
        st.caption("Skipped: " + "; ".join(f"{e} ({why})" for e, why in r.skipped.items()))
with tab_all:
    keep = ["expiry", "dte", "strike", "side", "bid", "ask", "bid_iv", "mid_iv", "ask_iv", "svi_iv",
            "vendor_iv", "fair", "flag"]
    st.dataframe(r.points[keep], hide_index=True, width="stretch")
