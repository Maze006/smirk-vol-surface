"""Turns a Chain into implied vols, a fitted surface and two lists of flags."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import arbitrage, pricing
from .ssvi import fit_ssvi
from .svi import Surface, fit_slice

MIN_POINTS = 8      # an SVI slice has 5 parameters


@dataclass(frozen=True)
class Settings:
    min_dte: int = 5
    max_dte: int = 800
    min_bid: float = 0.05
    max_rel_spread: float = 0.5       # (ask - bid) / mid
    max_stdevs: float = 4.0           # fit strikes within this many at-the-money std devs
    model: str = "SVI"                # or "SSVI": looser fit, arbitrage-free at every strike
    arbitrage_free: bool = True       # SVI only: penalise arbitrage within the quoted strikes
    fee_per_contract: float = 0.65
    min_vol_edge: float = 0.005       # smallest rich/cheap gap flagged, in vol
    noise_multiple: float = 3.0       # and it must exceed this many times the fit's own noise


@dataclass
class Result:
    points: pd.DataFrame       # one row per fitted quote: k, bid_iv, mid_iv, ask_iv, svi_iv, flag...
    surface: Surface
    slices: pd.DataFrame       # per expiry: forward, SVI parameters, errors, diagnostics
    arbitrage: pd.DataFrame    # executable: buy at ask, sell at bid
    mid_violations: int        # the same tests run on mid prices
    mispriced: pd.DataFrame    # quotes away from the fitted surface
    skipped: dict              # expiry -> reason
    model: str


def analyse(chain, cfg=Settings()):
    return flag(chain, fit(chain, cfg), cfg)


def in_range(chain, cfg):
    q = chain.quotes.copy()
    q["dte"] = q["T"] * 365
    q = q[(q.dte >= cfg.min_dte) & (q.dte <= cfg.max_dte)]
    if q.empty:
        raise ValueError("No options in the chosen expiry range.")
    return q


def fit(chain, cfg):
    """The slow part: implied vols and the surface. Returns (points, surface, table, skipped)."""
    q = in_range(chain, cfg)
    points, forwards, skipped = implied_vols(chain, q, cfg)
    groups = []
    for expiry, g in points.groupby("expiry", sort=True):
        if len(g) < MIN_POINTS:
            skipped[expiry] = f"only {len(g)} usable quotes"
        else:
            groups.append((expiry, g))
    if not groups:
        raise ValueError("No expiry has enough usable quotes. Loosen the quote filters.")
    quotes = [(g["T"].iloc[0], g.k, g.mid_iv, (g.ask_iv - g.bid_iv).to_numpy() / 2) for _, g in groups]
    if cfg.model == "SSVI":
        surface = fit_ssvi(quotes)
    else:
        slices = []
        for T, k, iv, half in quotes:
            slices.append(fit_slice(k, iv, half, T, slices, cfg.arbitrage_free))
        surface = Surface(slices)

    info = []
    for (expiry, g), sl in zip(groups, surface.slices):
        err = g.mid_iv - sl.iv(g.k)
        info.append(dict(expiry=expiry, dte=g.dte.iloc[0], quotes=len(g), forward=forwards[expiry],
                         atm_iv=float(sl.iv(0.0)), rmse=float(np.sqrt(np.mean(err ** 2))),
                         inside_spread=float(np.mean((sl.iv(g.k) >= g.bid_iv) & (sl.iv(g.k) <= g.ask_iv))),
                         noise=float(1.4826 * np.median(np.abs(err - np.median(err)))),
                         a=sl.a, b=sl.b, rho=sl.rho, m=sl.m, sigma=sl.s))
    table = pd.DataFrame(info)
    table = pd.concat([table, pd.DataFrame(surface.diagnostics()).drop(columns="T")], axis=1)
    points = points[points.expiry.isin(table.expiry)].reset_index(drop=True)
    return points, surface, table, skipped


def flag(chain, fitted, cfg):
    """The quick part: everything that depends only on fees and flag thresholds."""
    points, surface, table, skipped = fitted
    q = in_range(chain, cfg)
    arb = arbitrage.find_arbitrage(q, chain.spot, cfg.fee_per_contract / 100)
    live = q[q.bid > 0]
    mid = (live.bid + live.ask) / 2
    mids = arbitrage.find_arbitrage(live.assign(bid=mid, ask=mid), chain.spot, 0.0)
    points = flag_mispriced(points.copy(), table, surface.slices, chain.spot, cfg)
    flagged = points[points.flag != ""].sort_values("edge_vol", ascending=False, ignore_index=True)
    return Result(points, surface, table, arb, len(mids), flagged, skipped, cfg.model)


def implied_vols(chain, q, cfg):
    """Forwards from parity, then bid/mid/ask vols for out-of-the-money quotes."""
    S, skipped = chain.spot, {}
    q = q.assign(mid=(q.bid + q.ask) / 2)
    two_sided = q[(q.bid > 0) & (q.ask > q.bid)]

    pairs = two_sided.pivot(index=["expiry", "T", "strike"], columns="side", values="mid")
    pairs = pairs.reindex(columns=["call", "put"]).dropna().reset_index()
    pairs["dist"] = (pairs.strike / S - 1).abs()
    pairs = pairs[pairs.dist < 0.1].sort_values("dist").groupby("expiry").head(8)
    counts = pairs.groupby("expiry").size()
    for e in q.expiry.unique():
        if counts.get(e, 0) < 3:
            skipped[e] = "too few near-the-money call/put pairs for a forward"
    pairs = pairs[~pairs.expiry.isin(skipped)]
    if pairs.empty:
        raise ValueError("No expiry has usable call/put pairs near the money.")
    T = pairs["T"].to_numpy()
    fwd = pricing.implied_forward(S, pairs.strike.to_numpy(), T, chain.rate(T), pairs.call.to_numpy(),
                                  pairs.put.to_numpy(), pairs.expiry.to_numpy())

    p = two_sided[two_sided.expiry.isin(fwd)].copy()
    p["F"] = p.expiry.map(fwd)
    p["cp"] = np.where(p.side == "call", 1, -1)
    p = p[np.where(p.cp == 1, p.strike >= p.F, p.strike < p.F)]
    p = p[(p.bid >= cfg.min_bid) & ((p.ask - p.bid) / p.mid <= cfg.max_rel_spread)]
    p["r"] = chain.rate(p["T"])
    p["q"] = p.r - np.log(p.F / S) / p["T"]
    p["k"] = np.log(p.strike / p.F)
    args = [p[c].to_numpy(float) for c in ("strike", "T", "r", "q", "cp")]
    n = len(p)
    if n:
        iv = pricing.american_iv(p[["bid", "mid", "ask"]].to_numpy().T.ravel(), S,
                                 *[np.tile(a, 3) for a in args]).reshape(3, n)
        p["bid_iv"], p["mid_iv"], p["ask_iv"] = iv
    else:
        p[["bid_iv", "mid_iv", "ask_iv"]] = np.nan
    p = p.dropna(subset=["bid_iv", "mid_iv", "ask_iv"])
    # Nearly worthless far strikes cannot be matched by SVI's five parameters together with
    # the rest of the smile, and would bend the curve where it matters.
    atm = {e: g.mid_iv[g.k.abs().nsmallest(4).index].mean() for e, g in p.groupby("expiry")}
    p = p[p.k.abs() <= cfg.max_stdevs * p.expiry.map(atm).astype(float) * np.sqrt(p["T"])]
    return p, fwd, skipped


def flag_mispriced(p, table, slices, spot, cfg):
    """Rich: even the bid is above the surface. Cheap: even the ask is below it.

    The gap must also clear the slice's typical fitting error, otherwise SVI's own
    misfit would be reported as mispricing.
    """
    by_expiry = dict(zip(table.expiry, slices))
    p["svi_iv"] = np.concatenate([by_expiry[e].iv(g.k) for e, g in p.groupby("expiry", sort=False)])
    need = np.maximum(cfg.min_vol_edge, cfg.noise_multiple * p.expiry.map(
        table.set_index("expiry").noise))
    rich, cheap = p.bid_iv - p.svi_iv, p.svi_iv - p.ask_iv
    p["flag"] = np.select([rich > need, cheap > need], ["Rich", "Cheap"], "")
    p["edge_vol"] = np.maximum(np.maximum(rich, cheap), 0)
    p["fair"] = pricing.american_price(spot, p.strike.to_numpy(), p["T"].to_numpy(), p.r.to_numpy(),
                                       p.q.to_numpy(), p.svi_iv.to_numpy(), p.cp.to_numpy())
    p["edge_usd"] = np.where(p.flag == "Rich", p.bid - p.fair, np.where(p.flag == "Cheap", p.fair - p.ask, 0))
    return p
