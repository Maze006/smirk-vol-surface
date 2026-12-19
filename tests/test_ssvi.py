import numpy as np
import pytest

from volsurf import data
from volsurf.engine import Settings, analyse
from volsurf.ssvi import SSVISurface, conditions, fit_ssvi, to_slice, total_variance

WIDE = np.linspace(-6, 6, 4001)


def random_surface(rng, n=6):
    """Random parameters, kept only when they satisfy the conditions."""
    while True:
        theta = np.cumsum(rng.uniform(1e-4, .03, n))
        u, d = np.cumsum(rng.uniform(0, .12, n)), np.cumsum(rng.uniform(0, .25, n))
        if u[0] > 0 and d[0] > 0 and min(conditions(theta, u, d).values()) >= 0:
            return theta, u, d


def test_ssvi_matches_textbook_formula_and_its_raw_svi_form():
    theta, rho, phi = .04, -.6, 3.
    u, d = theta * phi * (1 + rho), theta * phi * (1 - rho)
    k = np.linspace(-1, 1, 21)
    book = theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))
    assert np.allclose(total_variance(k, theta, u, d)[0], book)
    assert np.allclose(to_slice(1., theta, u, d, -1, 1).w(k), book)


def test_gradient():
    k, x, h = np.linspace(-1, 1, 9), np.array([.04, .05, .2]), 1e-6
    grad = total_variance(k, *x)[1]
    for i, e in enumerate(np.eye(3) * h):
        assert np.allclose(grad[i], (total_variance(k, *(x + e))[0] - total_variance(k, *(x - e))[0]) / (2 * h), atol=1e-7)


def test_conditions_rule_out_arbitrage_at_every_strike_and_maturity():
    """Checks the theory numerically: 300 random admissible surfaces, strikes from e^-6 to e^6,
    at the fitted expiries and at maturities interpolated between them."""
    rng = np.random.default_rng(1)
    Ts = np.arange(1., 7.)
    for _ in range(300):
        p = random_surface(rng)
        times = np.linspace(1, 6, 21)
        rows = [[np.interp(t, Ts, x) for x in p] for t in times]
        assert min(to_slice(t, *row, -1, 1).g(WIDE).min() for t, row in zip(times, rows)) > -1e-9
        w = np.array([total_variance(WIDE, *row)[0] for row in rows])
        assert np.diff(w, axis=0).min() > -1e-12


@pytest.mark.parametrize("theta, u, d, broken", [
    ([.02, .01], [.05, .06], [.1, .11], "variance rises"),
    ([.02, .04], [.05, .04], [.1, .11], "right wing rises"),
    ([.02, .04], [.05, .06], [.1, .05], "left wing rises"),
    ([.02, .021], [.05, .10], [.1, .20], "curvature falls"),
    ([.001, .002], [.1, .1], [.2, .2], "butterfly"),
    ([3., 4.], [4.5, 4.6], [.1, .2], "wing slope"),
])
def test_each_condition_is_detected(theta, u, d, broken):
    assert conditions(np.array(theta), np.array(u), np.array(d))[broken] < 0


def test_fit_recovers_an_ssvi_surface():
    Ts = np.array([.05, .15, .4, 1.])
    theta = .04 * Ts
    u, d = np.array([.006, .012, .02, .03]), np.array([.03, .06, .10, .14])
    assert min(conditions(theta, u, d).values()) > 0
    k = np.linspace(-.3, .2, 31)
    quotes = [(T, k * np.sqrt(T) * 2, np.sqrt(total_variance(k * np.sqrt(T) * 2, *x)[0] / T), np.full(31, .002))
              for T, *x in zip(Ts, theta, u, d)]
    s = fit_ssvi(quotes)
    for sl, (T, kk, iv, _) in zip(s.slices, quotes):
        assert np.abs(sl.iv(kk) - iv).max() < 5e-4


def test_pipeline_with_ssvi_is_clean_everywhere_even_with_bad_quotes():
    r = analyse(data.synthetic_chain(planted=True), Settings(model="SSVI"))
    assert isinstance(r.surface, SSVISurface) and r.model == "SSVI"
    assert min(conditions(r.surface.theta, r.surface.u, r.surface.d).values()) >= 0
    assert r.slices.everywhere_ok.all() and r.slices.butterfly_ok.all() and r.slices.calendar_ok.all()
    assert np.abs(r.points.svi_iv - r.points.vendor_iv).median() < .003
    flags = {(x.expiry, x.strike): x.flag for x in r.mispriced.itertuples()}
    exp = sorted(data.synthetic_chain().quotes.expiry.unique())
    assert flags.get((exp[3], 540.)) == "Rich" and flags.get((exp[5], 640.)) == "Cheap"


def test_single_expiry():
    c = data.synthetic_chain(planted=False)
    assert len(analyse(c, Settings(model="SSVI", min_dte=20, max_dte=30)).slices) == 1
