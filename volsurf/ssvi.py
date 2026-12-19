"""Surface SVI (Gatheral & Jacquier 2014), with skew allowed to vary by expiry.

Each expiry has  w(k) = theta/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2)).

It is calibrated in the variables  theta,  u = theta*phi*(1 + rho),  d = theta*phi*(1 - rho):
at-the-money variance and the right and left wing slopes (times two). In these the sufficient
no-arbitrage conditions are short. With psi = theta*phi = (u + d)/2:

    butterfly:  max(u, d) < 4   and   psi * max(u, d) <= 4 * theta
    calendar:   theta, u and d never fall with maturity, and phi = psi/theta never rises

The calendar conditions are those of Hendriks & Martini (2019) for an expiry-dependent rho.
They hold at every strike, not only where options are quoted. They also survive linear
interpolation of (theta, u, d) between expiries, so the surface is clean at every maturity
between the first and the last.
"""
import numpy as np
from scipy.optimize import least_squares, minimize

from .svi import Slice, Surface, _robust

MARGIN = 1e-6       # relative safety margin kept on every constraint while fitting


def total_variance(k, theta, u, d):
    """w and its gradient with respect to (theta, u, d)."""
    psi, skew = (u + d) / 2, (u - d) / 2
    root = np.sqrt((psi * k) ** 2 + 2 * skew * theta * k + theta ** 2)
    w = (theta + skew * k + root) / 2
    by_skew = (k + theta * k / root) / 2
    by_psi = psi * k * k / root / 2
    return w, np.array([(1 + (skew * k + theta) / root) / 2, (by_psi + by_skew) / 2,
                        (by_psi - by_skew) / 2])


def to_slice(T, theta, u, d, k_lo, k_hi):
    """An SSVI slice is a raw SVI slice, so everything built for SVI works on it."""
    phi, rho = (u + d) / (2 * theta), (u - d) / (u + d)
    c = np.sqrt(1 - rho ** 2)
    return Slice(T, theta / 2 * c * c, theta * phi / 2, rho, -rho / phi, c / phi, k_lo, k_hi)


def conditions(theta, u, d):
    """Smallest slack in each no-arbitrage condition. All must be >= 0."""
    psi, top = (u + d) / 2, np.maximum(u, d)
    phi = psi / theta
    out = {"wing slope": np.min(4 - top), "butterfly": np.min(4 * theta - psi * top)}
    if len(theta) > 1:
        out |= {"variance rises": np.min(np.diff(theta)), "right wing rises": np.min(np.diff(u)),
                "left wing rises": np.min(np.diff(d)), "curvature falls": np.min(-np.diff(phi))}
    return {name: float(v) for name, v in out.items()}


class SSVISurface(Surface):
    def __init__(self, Ts, theta, u, d, ranges):
        self.theta, self.u, self.d = theta, u, d
        super().__init__([to_slice(*row, *r) for row, r in zip(zip(Ts, theta, u, d), ranges)])

    def iv(self, k, T):
        """Interpolates the parameters, which keeps every maturity arbitrage-free. Blank
        outside the quotes, like the SVI surface, so the two can be compared."""
        k = np.atleast_1d(np.asarray(k, float))
        quoted = np.isfinite(super().iv(k, T))
        w, _ = total_variance(k, *(np.interp(T, self.Ts, p) for p in (self.theta, self.u, self.d)))
        return np.where(quoted, np.sqrt(w / T), np.nan)


def fit_ssvi(quotes):
    """Fit all expiries together. `quotes` is a list of (T, k, iv, half_spread), sorted by T."""
    quotes = [(T, np.asarray(k, float), np.asarray(iv, float), 1 / np.maximum(h, 0.001))
              for T, k, iv, h in quotes]
    Ts = np.array([q[0] for q in quotes])
    start = _power_law(quotes, Ts)
    n, scale = len(Ts), np.concatenate(start)

    def loss(x):
        theta, u, d = (x * scale).reshape(3, n)
        total, grad = 0.0, np.zeros((3, n))
        for i, (T, k, iv, weight) in enumerate(quotes):
            w, dw = total_variance(k, theta[i], u[i], d[i])
            vol = np.sqrt(w / T)
            z = (vol - iv) * weight / 3                      # same robust loss as the SVI fit
            root = np.sqrt(1 + z * z)
            total += np.mean(18 * (root - 1))
            grad[:, i] = dw @ (6 * z / root * weight / (2 * vol * T)) / len(k)
        return total / n, grad.ravel() * scale / n

    def slack(x):
        theta, u, d = (x * scale).reshape(3, n)
        psi = (u + d) / 2
        rise = [(p[1:] - p[:-1]) / s[1:] for p, s in zip((theta, u, d), start)]
        fall = (psi[:-1] * theta[1:] - psi[1:] * theta[:-1]) / (start[0][1:] * (start[1] + start[2])[1:])
        fly = [4 - u, 4 - d, (4 * theta - psi * u) / start[0], (4 * theta - psi * d) / start[0]]
        return np.concatenate([*rise, fall, *fly]) - MARGIN

    def slack_jac(x):
        h = 1e-7
        base = slack(x)
        return np.array([(slack(x + h * e) - base) / h for e in np.eye(len(x))]).T

    sol = minimize(loss, np.ones(3 * n), jac=True, method="SLSQP", bounds=[(1e-4, None)] * (3 * n),
                   constraints=dict(type="ineq", fun=slack, jac=slack_jac),
                   options=dict(maxiter=300, ftol=1e-8))
    # The solver stops within rounding of a constraint; MARGIN keeps that on the safe side.
    safe = slack(sol.x).min() > -MARGIN / 2
    best = sol.x if safe and sol.fun < loss(np.ones(3 * n))[0] else np.ones(3 * n)
    theta, u, d = (best * scale).reshape(3, n)
    return SSVISurface(Ts, theta, u, d, [(q[1].min(), q[1].max()) for q in quotes])


def _power_law(quotes, Ts):
    """Starting point: one rho and phi = eta / (theta^gamma * (1+theta)^(1-gamma)).

    With eta*(1+|rho|) <= 2 and gamma <= 1/2 this already satisfies every condition.
    """
    atm = np.array([np.interp(0, k[np.argsort(k)], iv[np.argsort(k)]) ** 2 * T for T, k, iv, _ in quotes])
    theta = np.maximum.accumulate(atm) * (1 + 1e-4 * np.arange(1, len(Ts) + 1))

    def params(x):
        rho, share, gamma = x
        phi = share * 2 / (1 + abs(rho)) / (theta ** gamma * (1 + theta) ** (1 - gamma))
        return theta, theta * phi * (1 + rho), theta * phi * (1 - rho)

    def residual(x):
        _, u, d = params(x)
        return np.concatenate([
            _robust((np.sqrt(total_variance(k, theta[i], u[i], d[i])[0] / T) - iv) * weight) / np.sqrt(len(k))
            for i, (T, k, iv, weight) in enumerate(quotes)])

    fits = [least_squares(residual, (rho, 0.5, 0.4), bounds=([-.99, .01, .01], [.99, .999, .499]))
            for rho in (-0.6, 0.0)]
    return params(min(fits, key=lambda s: s.cost).x)
