import numpy as np
import pandas as pd
import pytest

from volsurf import analytics, data, pricing
from volsurf.engine import Settings, fit
from volsurf.svi import Slice, Surface


@pytest.fixture(scope="module")
def demo():
    chain = data.synthetic_chain(planted=False)
    return chain, fit(chain, Settings())


def test_density_matches_option_prices_and_integrates_to_one():
    sl, F = Slice(.5, .01, .12, -.5, .02, .15, -3, 3), 100.
    K = np.geomspace(2, 2000, 40001)
    pdf, cdf = analytics.density(sl, F, K)
    step = np.diff(K)
    mid = lambda y: (y[1:] + y[:-1]) / 2
    assert np.sum(mid(pdf) * step) == pytest.approx(1, abs=2e-3)
    assert np.sum(mid(pdf * K) * step) == pytest.approx(F, rel=5e-3)         # mean = forward
    assert np.allclose(np.cumsum(mid(pdf) * step) + cdf[0], cdf[1:], atol=1e-4)
    put = np.sum(mid(np.maximum(95 - K, 0) * pdf) * step)
    assert put == pytest.approx(pricing.black_price(F, 95., .5, 1., sl.iv(np.log(.95)), -1), rel=1e-3)


def test_local_vol_of_flat_surface_is_the_flat_vol():
    slices = [Slice(T, .04 * T, 1e-9, 0., 0., .1, -.5, .5) for T in (.05, .1, .2, .35, .5, .8)]
    lv = analytics.local_vol(Surface(slices), np.linspace(-.3, .3, 9), [.1, .2, .4])
    assert np.allclose(lv, .2, atol=1e-6)


def true_local_vol(k, T, h=1e-4):
    w = lambda x, t: data.synthetic_vol(x, t) ** 2 * t
    from volsurf.svi import gatheral_g
    g = gatheral_g(k, w(k, T), (w(k + h, T) - w(k - h, T)) / (2 * h),
                   (w(k + h, T) - 2 * w(k, T) + w(k - h, T)) / h ** 2)
    return np.sqrt((w(k, T + h) - w(k, T - h)) / (2 * h) / g)


def test_local_vol_recovers_known_surface_from_noisy_quotes(demo):
    _, (_, surface, _, _) = demo
    k, T = np.linspace(-.12, .06, 10), np.array([.15, .25, .4, .7])
    lv = analytics.local_vol(surface, k, T)
    truth = np.array([true_local_vol(k, t) for t in T])
    assert np.isfinite(lv).all()
    print(np.round((lv - truth) * 100, 2))
    assert np.abs(lv - truth).max() < .02 and np.abs(lv - truth).mean() < .007


def test_local_vol_is_blank_outside_the_quotes(demo):
    _, (_, surface, _, _) = demo
    assert np.isnan(analytics.local_vol(surface, np.array([-3., 3.]), [.3])).all()
    assert np.isnan(analytics.local_vol(surface, np.array([0.]), [surface.Ts[0] / 2, 9.])).all()


def test_greeks_match_finite_differences(demo):
    chain, (_, surface, table, _) = demo
    k, T = np.array([-.05, 0., .04]), np.array([.2])
    gamma, vega = analytics.greeks(chain, surface, table, k, T)
    S, D = chain.spot, np.exp(-chain.rate(T) * T)
    carry = analytics.forward_curve(table, S, T) / S
    K, vol = S * carry * np.exp(k), surface.iv(k, T[0])
    price = lambda s, v: pricing.black_price(s * carry, K, T, D, v, 1)
    assert np.allclose(gamma[0], (price(S + .5, vol) - 2 * price(S, vol) + price(S - .5, vol)) / .25, rtol=1e-3)
    assert np.allclose(vega[0], (price(S, vol + .005) - price(S, vol - .005)), rtol=1e-3)
