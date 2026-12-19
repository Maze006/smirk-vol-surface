"""Raw SVI slices: w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + s^2)).

w is total implied variance (vol^2 * T) and k = ln(K/F). Internally the fit uses the
slice's minimum variance in place of `a`, which makes w >= 0 a simple bound.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

G_TOL = -1e-4        # density numerator below this counts as butterfly arbitrage
CAL_TOL = 1e-6       # total variance falling by more than this counts as calendar arbitrage
WIDE = np.linspace(-1.5, 1.5, 601)      # log-moneyness grid for the check beyond the quotes


@dataclass(frozen=True)
class Slice:
    T: float
    a: float
    b: float
    rho: float
    m: float
    s: float
    k_lo: float      # quoted range the slice was fitted on
    k_hi: float

    def w(self, k):
        x = np.asarray(k, float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.s ** 2))

    def iv(self, k):
        return np.sqrt(np.maximum(self.w(k), 0) / self.T)

    def derivs(self, k):
        """w and its first two derivatives in k."""
        x = np.asarray(k, float) - self.m
        root = np.sqrt(x * x + self.s ** 2)
        return (self.a + self.b * (self.rho * x + root), self.b * (self.rho + x / root),
                self.b * self.s ** 2 / root ** 3)

    def g(self, k):
        return gatheral_g(k, *self.derivs(k))


def gatheral_g(k, w, w1, w2):
    """Numerator of the implied probability density, which is negative where g < 0."""
    w = np.maximum(w, 1e-12)
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def check_grid(k_lo, k_hi, n=121):
    pad = 0.1 * (k_hi - k_lo)
    return np.linspace(k_lo - pad, k_hi + pad, n)


def variance_floor(shorter, k):
    """Highest total variance among shorter expiries at each k; -inf where none was quoted.

    A slice counts only inside its own quoted range. SVI wings beyond the quotes are
    guesses, and letting them constrain longer expiries corrupts the whole surface.
    """
    floor = np.full(len(k), -np.inf)
    for sl in shorter:
        floor = np.where((k >= sl.k_lo) & (k <= sl.k_hi), np.maximum(floor, sl.w(k)), floor)
    return floor


def fit_slice(k, iv, half_spread, T, shorter=(), arbitrage_free=True):
    """Fit one expiry, weighting each vol by how tightly it is quoted.

    With `arbitrage_free`, penalties push out negative density and any crossing
    below the already fitted `shorter` expiries.
    """
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    k_lo, k_hi = k.min(), k.max()
    span = k_hi - k_lo
    weight = 1 / np.maximum(half_spread, 0.001)
    grid = check_grid(k_lo, k_hi)
    floor = variance_floor(shorter, grid)
    w = iv ** 2 * T
    w_atm = np.interp(0, k, w)

    def make(x):
        wmin, b, rho, m, s = x
        return Slice(T, wmin - b * s * np.sqrt(1 - rho * rho), b, rho, m, s, k_lo, k_hi)

    def residuals(X, penalty):
        """One row of residuals per parameter row, so a whole Jacobian is one call."""
        sl = make(np.atleast_2d(X).T[:, :, None])
        # Robust loss on market errors only, so outliers cannot drag the curve and
        # the no-arbitrage penalties keep their full strength.
        res = [_robust((sl.iv(k) - iv) * weight) / np.sqrt(len(k))]
        if arbitrage_free:
            res.append(penalty * np.maximum(0.002 - sl.g(grid), 0))
            res.append(penalty * np.maximum(sl.b * (1 + np.abs(sl.rho)) - 2, 0))
            res.append(10 * penalty * np.maximum(floor + 2e-6 - sl.w(grid), 0) / w_atm)
        return np.concatenate(res, axis=1)

    def jacobian(x, penalty):
        h = 1e-7 * np.maximum(np.abs(x), 1e-2)
        R = residuals(np.vstack([x, x + np.diag(h)]), penalty)
        return ((R[1:] - R[0]) / h[:, None]).T

    def clean(sl):
        return sl.g(grid).min() >= G_TOL and (floor - sl.w(grid)).max() <= CAL_TOL

    lo = np.array([0, 1e-6, -0.999, k_lo - span, 1e-4])
    hi = np.array([2 * w.max(), 4, 0.999, k_hi + span, 2 * span + 0.1])
    slope = (w.max() - w.min()) / max(span / 2, 1e-6)

    def solve(x0, penalty, max_nfev):
        return least_squares(lambda x, p: residuals(x, p)[0], np.clip(x0, lo + 1e-7, hi - 1e-7),
                             jac=jacobian, bounds=(lo, hi), args=(penalty,), max_nfev=max_nfev,
                             x_scale=[w_atm, slope + 1e-3, 1, span, span])

    # Short runs from several starts, then a full run from the best one.
    starts = [solve([0.8 * w.min(), slope, rho0, k[np.argmin(w)], s0], 30, 25)
              for rho0 in (-0.7, -0.2, 0.3) for s0 in (0.1 * span, 0.35 * span)]
    penalty = 30
    best = solve(min(starts, key=lambda r: r.cost).x, penalty, 200)
    while arbitrage_free and not clean(make(best.x)) and penalty < 1e6:
        penalty *= 10
        best = solve(best.x, penalty, 200)
    return make(best.x)


def _robust(r, scale=3.0):
    """Quadratic for small residuals, linear beyond about `scale` half-spreads."""
    z = r / scale
    return scale * z * np.sqrt(2 / (1 + np.sqrt(1 + z * z)))


class Surface:
    """Slices joined by linear interpolation of total variance at fixed k."""

    def __init__(self, slices):
        self.slices = sorted(slices, key=lambda x: x.T)
        self.Ts = np.array([x.T for x in self.slices])

    def iv(self, k, T):
        """Vols at log-moneyness array k for one maturity.

        At each k only slices quoted there are used; NaN where T is not between two of them.
        """
        k = np.atleast_1d(np.asarray(k, float))
        t0, w0 = np.full(len(k), np.nan), np.full(len(k), np.nan)
        t1, w1 = t0.copy(), w0.copy()
        for sl in self.slices:
            cover = (k >= sl.k_lo) & (k <= sl.k_hi)
            if sl.T <= T:
                t0, w0 = np.where(cover, sl.T, t0), np.where(cover, sl.w(k), w0)
            if sl.T >= T:
                first = cover & np.isnan(t1)
                t1, w1 = np.where(first, sl.T, t1), np.where(first, sl.w(k), w1)
        gap = t1 - t0
        f = np.where(gap > 0, (T - t0) / np.where(gap > 0, gap, 1), 0.0)
        return np.sqrt(np.maximum((1 - f) * w0 + f * w1, 0) / T)

    def diagnostics(self):
        """Per slice: lowest g, and the worst drop in total variance from shorter expiries.

        These cover the quoted strikes. `everywhere_ok` repeats both tests on the WIDE grid and
        adds the wing condition b(1 + |rho|) <= 2.
        """
        rows = []
        highest = np.full(len(WIDE), -np.inf)
        for i, sl in enumerate(self.slices):
            grid = check_grid(sl.k_lo, sl.k_hi)
            gmin = float(sl.g(grid).min())
            drop = max(float(np.max(variance_floor(self.slices[:i], grid) - sl.w(grid))), 0.0)
            w = sl.w(WIDE)
            everywhere = (sl.g(WIDE).min() >= G_TOL and np.max(highest - w) <= CAL_TOL
                          and sl.b * (1 + abs(sl.rho)) <= 2)
            highest = np.maximum(highest, w)
            rows.append(dict(T=sl.T, min_g=gmin, butterfly_ok=gmin >= G_TOL,
                             worst_var_drop=drop, calendar_ok=drop <= CAL_TOL,
                             everywhere_ok=bool(everywhere)))
        return rows
