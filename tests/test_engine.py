import numpy as np
import pandas as pd
import pytest

from volsurf import data, pricing
from volsurf.arbitrage import find_arbitrage
from volsurf.engine import Settings, analyse
from volsurf.svi import Slice, Surface, fit_slice


# ---- pricing ----

def test_black_matches_textbook_value():
    # Hull: S=42, K=40, r=10%, vol=20%, T=0.5 -> call 4.76, put 0.81
    D = np.exp(-0.05)
    assert pricing.black_price(42 / D, 40, .5, D, .2, 1) == pytest.approx(4.759, abs=1e-3)
    assert pricing.black_price(42 / D, 40, .5, D, .2, -1) == pytest.approx(0.808, abs=1e-3)


def test_american_put_matches_published_value():
    # Longstaff & Schwartz (2001), table 1: S=36, K=40, r=6%, vol=20%, T=1 -> 4.478
    assert pricing.american_price(36., 40., 1., .06, 0., .2, -1)[0] == pytest.approx(4.478, abs=0.01)


def test_american_call_without_dividends_has_no_premium():
    assert pricing.early_exercise_premium(100., 90., 1., .05, 0., .25, 1)[0] < 1e-9


def test_black_iv_round_trip_and_impossible_prices():
    K = np.linspace(70, 140, 30)
    cp = np.where(K > 100, 1, -1)
    p = pricing.black_price(100., K, .4, .98, .27, cp)
    assert np.allclose(pricing.black_iv(p, 100., K, .4, .98, cp), .27, atol=1e-6)
    assert np.isnan(pricing.black_iv([-1., 200.], 100., 100., .4, .98, 1)).all()


def test_american_iv_round_trip():
    K = np.linspace(75, 130, 23)
    cp = np.where(K >= 101, 1, -1)
    vol = .25 - .2 * np.log(K / 100)
    p = pricing.american_price(100., K, 1.5, .045, .01, vol, cp)
    assert np.allclose(pricing.american_iv(p, 100., K, 1.5, .045, .01, cp), vol, atol=2e-5)


def test_forward_recovered_from_american_prices():
    S, T, r, q = 100., 1., .05, .015
    K = np.arange(96., 109., 2)
    c, p = (pricing.american_price(S, K, T, r, q, .2, x) for x in (1, -1))
    ids = np.array(["x"] * len(K))
    F = pricing.implied_forward(S, K, np.full(len(K), T), np.full(len(K), r), c, p, ids)["x"]
    assert F == pytest.approx(S * np.exp(r - q), rel=2e-4)


# ---- SVI ----

def test_svi_parameters_recovered():
    true = Slice(.5, .01, .12, -.5, .02, .15, -.5, .4)
    k = np.linspace(-.5, .4, 40)
    fit = fit_slice(k, true.iv(k), np.full(40, .002), .5)
    assert np.allclose(fit.iv(k), true.iv(k), atol=1e-4)
    assert (fit.b, fit.rho, fit.s) == pytest.approx((.12, -.5, .15), rel=.03)


def test_known_butterfly_arbitrage_is_detected():
    # Axel Vogt's example (Gatheral & Jacquier 2014): positive variance, negative density
    vogt = Slice(1., -.0410, .1331, .3060, .3586, .4153, -1.5, 1.5)
    k = np.linspace(-1.5, 1.5, 301)
    assert vogt.w(k).min() > 0 and vogt.g(k).min() < 0
    assert not Surface([vogt]).diagnostics()[0]["butterfly_ok"]
    fixed = fit_slice(k[::10], vogt.iv(k[::10]), np.full(31, .005), 1.)
    assert Surface([fixed]).diagnostics()[0]["butterfly_ok"]


def test_g_is_the_implied_density():
    sl = Slice(.5, .01, .12, -.5, .02, .15, -.5, .4)
    K, h = np.linspace(.7, 1.3, 13), 1e-4
    price = lambda x: pricing.black_price(1., x, .5, 1., sl.iv(np.log(x)), 1)
    numeric = (price(K + h) - 2 * price(K) + price(K - h)) / h ** 2
    k = np.log(K)
    w = sl.w(k)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    assert np.allclose(sl.g(k) * np.exp(-d2 ** 2 / 2) / np.sqrt(2 * np.pi * w) / K, numeric, rtol=1e-4)


def test_calendar_crossing_detected_and_removed():
    k = np.linspace(-.3, .3, 25)
    short = Slice(.25, .01, .1, -.4, 0., .1, -.3, .3)
    target = np.sqrt(short.w(k) * .9 / .3)
    free = fit_slice(k, target, np.full(25, .002), .3, [short], arbitrage_free=False)
    safe = fit_slice(k, target, np.full(25, .002), .3, [short])
    assert not Surface([short, free]).diagnostics()[1]["calendar_ok"]
    assert Surface([short, safe]).diagnostics()[1]["calendar_ok"]


def test_narrow_slice_does_not_corrupt_longer_expiries():
    # Its wild wings lie outside its own quotes, so they must not constrain the next slice.
    k = np.linspace(-.3, .3, 30)
    narrow = Slice(.04, .0001, .04, .95, -.02, .02, -.03, .03)
    true = Slice(.06, .003, .03, -.4, 0., .1, -.3, .3)
    assert (narrow.w(k) > true.w(k)).any()
    fit = fit_slice(k, true.iv(k), np.full(30, .002), .06, [narrow])
    far = np.abs(k) > .06
    assert np.abs(fit.iv(k) - true.iv(k))[far].max() < .02


def test_surface_interpolates_only_where_quoted():
    a = Slice(.1, .004, .05, -.3, 0., .1, -.1, .1)
    b = Slice(.2, .008, .05, -.3, 0., .1, -.3, .3)
    s = Surface([a, b])
    assert s.iv([0.], .1)[0] == pytest.approx(a.iv(0.))
    assert s.iv([0.], .15)[0] ** 2 * .15 == pytest.approx((a.w(0.) + b.w(0.)) / 2)
    assert np.isnan(s.iv([.2], .15)[0]) and np.isnan(s.iv([0.], .3)[0])


# ---- arbitrage on quotes ----

def quotes(rows):
    d = pd.DataFrame(rows, columns=["expiry", "strike", "side", "bid", "ask"])
    return d.assign(bid_size=10, ask_size=10)


def kinds(rows, spot=100.):
    return set(find_arbitrage(quotes(rows), spot).type)


@pytest.mark.parametrize("rows, expected", [
    ([("a", 100, "call", 3, 3.1), ("a", 105, "call", 3.5, 3.6)], {"Vertical"}),
    ([("a", 95, "put", 3.5, 3.6), ("a", 100, "put", 3, 3.1)], {"Vertical"}),
    ([("a", 100, "call", 9, 9.1), ("a", 105, "call", 3, 3.1)], {"Vertical > width"}),
    ([("a", 100, "put", 3, 3.1), ("a", 105, "put", 9, 9.1)], {"Vertical > width"}),
    ([("a", 95, "call", 7, 7.1), ("a", 100, "call", 5.5, 5.6), ("a", 105, "call", 2, 2.1)], {"Butterfly"}),
    ([("a", 95, "put", 2, 2.1), ("a", 100, "put", 5.5, 5.6), ("a", 105, "put", 7, 7.1)], {"Butterfly"}),
    ([("a", 100, "call", 4, 4.1), ("b", 100, "call", 3, 3.1)], {"Calendar"}),
    ([("a", 90, "call", 8, 8.1)], {"Below intrinsic"}),
    ([("a", 110, "put", 8, 8.1)], {"Below intrinsic"}),
    ([("a", 100, "call", 3, 3.1), ("a", 105, "call", 3.05, 3.2)], set()),   # inside the spread
])
def test_each_quote_arbitrage(rows, expected):
    assert kinds(rows) == expected


def test_butterfly_uses_best_wings_and_reports_edge():
    arb = find_arbitrage(quotes([("a", 90, "call", 11, 11.2), ("a", 100, "call", 6.2, 6.3),
                                 ("a", 110, "call", .4, .5)]), 100., fee=0.)
    assert arb.edge.iloc[0] == pytest.approx(6.2 - .5 * 11.2 - .5 * .5)


# ---- whole pipeline on synthetic American quotes ----

@pytest.fixture(scope="module")
def clean():
    return analyse(data.synthetic_chain(planted=False))


@pytest.fixture(scope="module")
def planted():
    return analyse(data.synthetic_chain(planted=True))


def test_clean_chain_gives_true_surface_and_no_flags(clean):
    p = clean.points
    assert len(clean.arbitrage) == 0 and len(clean.mispriced) == 0
    assert np.abs(p.svi_iv - p.vendor_iv).max() < .004
    assert clean.slices.butterfly_ok.all() and clean.slices.calendar_ok.all()
    c = data.synthetic_chain(planted=False)
    expected = c.spot * np.exp(.028 * clean.slices.dte / 365)
    assert np.allclose(clean.slices.forward, expected, rtol=5e-4)


def test_planted_errors_are_found(planted):
    exp = sorted(data.synthetic_chain().quotes.expiry.unique())
    arb = planted.arbitrage
    assert ((arb.type == "Butterfly") & (arb.expiry == exp[2]) & arb.strikes.str.contains("600")).any()
    assert ((arb.side == "put") & (arb.expiry == exp[3]) & arb.strikes.str.contains("540")).any()
    assert (arb.type == "Calendar").any()
    flags = {(r.expiry, r.strike, r.side): r.flag for r in planted.mispriced.itertuples()}
    assert flags.get((exp[3], 540., "put")) == "Rich"
    assert flags.get((exp[5], 640., "call")) == "Cheap"


def test_planted_errors_do_not_bend_the_surface(planted):
    assert np.abs(planted.points.svi_iv - planted.points.vendor_iv).median() < .002


def test_snapshot_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "SNAPSHOTS", tmp_path)
    c = data.synthetic_chain()
    back = data.load_snapshot(data.save_snapshot(c))
    pd.testing.assert_frame_equal(back.quotes, c.quotes)
    assert (back.spot, back.quote_time, back.rates) == (c.spot, c.quote_time, c.rates)


def test_ticker_without_token_explains_itself():
    with pytest.raises(data.DataError, match="token"):
        data.fetch_chain("SPY", token=None)


def test_far_strikes_do_not_bend_the_fit_near_the_money():
    """Nearly worthless strikes many standard deviations out are left out of the fit."""
    r = analyse(data.synthetic_chain(planted=False), Settings(max_stdevs=2.0))
    reach = r.points.k.abs() / (r.points.mid_iv * np.sqrt(r.points["T"]))
    assert reach.max() < 2.5 and len(r.slices) == 9


REAL = data.ROOT / "tests" / "data" / "AAPL_2026-12-17.json.gz"


@pytest.mark.skipif(not REAL.exists(), reason="vendor quotes may not be redistributed")
def test_real_aapl_snapshot():
    """Regression on saved real quotes: the constrained fit must stay close to the market."""
    r = analyse(data.load_snapshot(REAL))
    assert len(r.slices) >= 18
    assert r.slices.butterfly_ok.all() and r.slices.calendar_ok.all()
    assert r.slices.rmse.median() < .005 and r.slices.inside_spread.median() > .85
    vendor = r.points[r.points.vendor_iv > 0]
    assert (vendor.mid_iv - vendor.vendor_iv).abs().median() < .003
