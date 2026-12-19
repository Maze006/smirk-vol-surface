"""Quantities derived from the fitted surface: implied density, local vol and Greeks."""
import numpy as np
from scipy.special import ndtr

from .svi import gatheral_g

BANDWIDTH = 0.35      # local-vol smoothing across expiries, in units of log(T)


def _pdf(x):
    return np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


def density(sl, F, K):
    """Risk-neutral density and cumulative probability of the price at expiry, at strikes K."""
    k = np.log(K / F)
    w, w1, _ = sl.derivs(k)
    root = np.sqrt(w)
    d2 = -k / root - root / 2
    return sl.g(k) * _pdf(d2) / (K * root), ndtr(-d2) + _pdf(d2) * w1 / (2 * root)


def local_vol(surface, k, T):
    """Dupire local vol on a grid, shape (len(T), len(k)); NaN where not supported by quotes.

    In total variance, Dupire's formula is  local variance = (dw/dT) / g(k).
    Raw differences between neighbouring expiries are far too noisy for dw/dT, so w and
    its k-derivatives are smoothed across expiries first, with a local linear regression
    in T at fixed k.
    """
    k, T = np.asarray(k, float), np.asarray(T, float)
    Ts = surface.Ts
    stack = np.array([sl.derivs(k) for sl in surface.slices])           # slice, derivative, k
    cover = np.array([(k >= sl.k_lo) & (k <= sl.k_hi) for sl in surface.slices])
    out = np.full((len(T), len(k)), np.nan)
    for i, t in enumerate(T):
        # The 1/T factor gives every expiry similar say: errors in w grow with T.
        weight = cover * (np.exp(-0.5 * (np.log(Ts / t) / BANDWIDTH) ** 2) / Ts ** 2)[:, None]
        dT = (Ts - t)[:, None]
        s0, s1, s2 = (np.sum(weight * dT ** n, axis=0) for n in (0, 1, 2))
        det = s0 * s2 - s1 ** 2
        near = np.abs(np.log(Ts / t)) < 2 * BANDWIDTH
        ok = ((cover & near[:, None]).sum(axis=0) >= 3) & (det > 1e-12 * s0 * s2)
        ok &= (cover & (Ts <= t * 1.0001)[:, None]).any(axis=0) & (cover & (Ts >= t * .9999)[:, None]).any(axis=0)
        with np.errstate(all="ignore"):
            level = [np.sum(weight * (s2 - s1 * dT) * stack[:, n], axis=0) / det for n in range(3)]
            slope = np.sum(weight * (s0 * dT - s1) * stack[:, 0], axis=0) / det
            g = gatheral_g(k, *level)
            ok &= (slope > 0) & (g > 0.02)
            out[i] = np.where(ok, np.sqrt(slope / g), np.nan)
    return out


def forward_curve(table, spot, T):
    """Forward at any maturity, interpolating log(F/S) between fitted expiries."""
    Ts = np.concatenate([[0], table.dte / 365])
    return spot * np.exp(np.interp(T, Ts, np.concatenate([[0], np.log(table.forward / spot)])))


def greeks(chain, surface, table, k, T):
    """Black gamma (per $1 move) and vega (per vol point) for one share, on a (T, k) grid.

    Uses the fitted vol at each point, held fixed as spot moves. Calls and puts share both
    values. Early exercise is ignored, which matters little out of the money.
    """
    T = np.asarray(T, float)
    vol = np.array([surface.iv(k, t) for t in T])
    F = forward_curve(table, chain.spot, T)[:, None]
    D = np.exp(-chain.rate(T) * T)[:, None]
    sd = vol * np.sqrt(T)[:, None]
    n = _pdf(-np.asarray(k) / sd + sd / 2)
    return D * n / (F * sd) * (F / chain.spot) ** 2, D * F * n * np.sqrt(T)[:, None] / 100
