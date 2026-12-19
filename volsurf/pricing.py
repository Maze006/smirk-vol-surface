"""Option pricing and implied volatility.

Listed US equity/ETF options are American, so each quote is converted to its
European equivalent by removing the early-exercise premium (EEP), measured on a
binomial tree. Everything after that uses Black's formula on the forward.

All functions are vectorised; `cp` is +1 for calls and -1 for puts.
"""
import numpy as np
from scipy.special import ndtr

TREE_STEPS = 100
VOL_LO, VOL_HI = 1e-3, 5.0


def black_price(F, K, T, D, vol, cp):
    """Discounted European option price on forward F."""
    sd = np.maximum(vol * np.sqrt(T), 1e-12)
    d1 = np.log(F / K) / sd + 0.5 * sd
    return D * cp * (F * ndtr(cp * d1) - K * ndtr(cp * (d1 - sd)))


def black_iv(price, F, K, T, D, cp, iters=60):
    """European implied vol by bisection. NaN where no vol can give the price."""
    price, F, K, T, D, cp = np.broadcast_arrays(
        *[np.asarray(x, float) for x in (price, F, K, T, D, cp)])
    lo, hi = np.full(price.shape, VOL_LO), np.full(price.shape, VOL_HI)
    ok = (price > black_price(F, K, T, D, lo, cp)) & (price < black_price(F, K, T, D, hi, cp))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = black_price(F, K, T, D, mid, cp) < price
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def early_exercise_premium(S, K, T, r, q, vol, cp, steps=TREE_STEPS, chunk=512):
    """American minus European price on one CRR tree, so tree error mostly cancels."""
    S, K, T, r, q, vol, cp = [np.atleast_1d(a).astype(float) for a in
                              np.broadcast_arrays(S, K, T, r, q, vol, cp)]
    out = np.full(K.shape, np.nan)
    good = np.flatnonzero(np.isfinite(vol) & (T > 0))
    for i in range(0, len(good), chunk):
        ix = good[i:i + chunk]
        out[ix] = _eep_chunk(S[ix], K[ix], T[ix], r[ix], q[ix], vol[ix], cp[ix], steps)
    return out


def _eep_chunk(S, K, T, r, q, vol, cp, n):
    dt = T / n
    dx = vol * np.sqrt(dt)
    u, d = np.exp(dx), np.exp(-dx)
    p = np.clip((np.exp((r - q) * dt) - d) / (u - d), 0.0, 1.0)
    disc = np.exp(-r * dt)
    pu, pd = (disc * p), (disc * (1 - p))
    # Row = tree node, column = option. Node j at step m sits at S*exp((2j-m)dx).
    grid = S * np.exp(np.arange(-n, n + 1)[:, None] * dx)
    payoff = np.maximum(cp * (grid - K), 0.0)
    am = payoff[::2].copy()
    eu = am.copy()
    for m in range(n - 1, -1, -1):
        eu = pu * eu[1:] + pd * eu[:-1]
        am = np.maximum(pu * am[1:] + pd * am[:-1], payoff[n - m:n + m + 1:2])
    return np.maximum(am[0] - eu[0], 0.0)


def american_price(S, K, T, r, q, vol, cp):
    F, D = S * np.exp((r - q) * T), np.exp(-r * T)
    return black_price(F, K, T, D, vol, cp) + early_exercise_premium(S, K, T, r, q, vol, cp)


def american_iv(price, S, K, T, r, q, cp, iters=5):
    """Vol whose American price matches `price`.

    Fixed point: strip the EEP at the current vol, re-invert, repeat. It converges
    quickly for at- and out-of-the-money options, the only ones used for fitting.
    """
    price = np.asarray(price, float)
    F, D = S * np.exp((r - q) * T), np.exp(-r * T)
    vol = black_iv(price, F, K, T, D, cp)
    for _ in range(iters):
        vol = black_iv(price - early_exercise_premium(S, K, T, r, q, vol, cp), F, K, T, D, cp)
    return vol


def implied_forward(S, K, T, r, call_mid, put_mid, expiry_id, iters=4):
    """Forward per expiry from put-call parity on near-the-money pairs.

    Parity holds only for European options, so each pass strips the EEP using the
    current dividend-yield estimate and re-solves. Returns {expiry_id: forward}.
    """
    ids, inv = np.unique(expiry_id, return_inverse=True)
    D = np.exp(-r * T)
    call, put = call_mid.copy(), put_mid.copy()
    for step in range(iters + 1):
        est = K + (call - put) / D
        fwd = np.array([np.nanmedian(est[inv == i]) for i in range(len(ids))])[inv]
        if step == iters:
            break
        q = r - np.log(fwd / S) / T
        vol = 0.5 * (black_iv(call, fwd, K, T, D, 1) + black_iv(put, fwd, K, T, D, -1))
        call = call_mid - np.nan_to_num(early_exercise_premium(S, K, T, r, q, vol, 1))
        put = put_mid - np.nan_to_num(early_exercise_premium(S, K, T, r, q, vol, -1))
    return {e: fwd[inv == i][0] for i, e in enumerate(ids)}
