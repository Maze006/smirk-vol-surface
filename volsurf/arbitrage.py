"""Model-free static arbitrage on executable prices: buy at the ask, sell at the bid.

Every test here holds for American options: if the short leg is assigned early,
exercising the long legs covers it. No volatility model is involved.
Prices and edges are in dollars per share (one contract = 100 shares).
"""
import numpy as np
import pandas as pd

COLUMNS = ["type", "side", "expiry", "strikes", "trade", "edge", "size"]


def find_arbitrage(chain, spot, fee=0.0065, spot_slack=0.0005):
    """Return trades whose locked-in profit is positive after `fee` per share per leg.

    `chain` needs: expiry, strike, side ('call'/'put'), bid, ask, bid_size, ask_size.
    `spot_slack` is the stock-price mismatch tolerated by the intrinsic-value test.
    """
    rows = []
    for (expiry, side), g in chain.groupby(["expiry", "side"]):
        g = g[g.ask > 0].sort_values("strike")
        K, bid, ask = (g[c].to_numpy(float) for c in ("strike", "bid", "ask"))
        sizes = g.bid_size.to_numpy(float), g.ask_size.to_numpy(float)
        if side == "put":       # mirror, so one set of call-style rules covers both sides
            K, bid, ask = -K[::-1], bid[::-1], ask[::-1]
            sizes = sizes[0][::-1], sizes[1][::-1]
        rows += _verticals(expiry, side, K, bid, ask, *sizes, fee)
        rows += _butterflies(expiry, side, K, bid, ask, *sizes, fee)
        rows += _intrinsic(expiry, side, K, ask, sizes[1], spot, fee, spot_slack)
    rows += _calendars(chain, fee)
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.sort_values("edge", ascending=False, ignore_index=True)


def _verticals(expiry, side, K, bid, ask, bs, as_, fee):
    rows = []
    for j in range(len(K)):
        if bid[j] <= 0:
            continue
        # Selling j above the cost of a strike that always pays at least as much.
        if j > 0:
            i = int(np.argmin(ask[:j]))
            edge = bid[j] - ask[i] - 2 * fee
            if edge > 0:
                rows.append(_row("Vertical", side, expiry, (K[i], K[j]),
                                 f"buy {abs(K[i]):g}, sell {abs(K[j]):g}", edge, min(as_[i], bs[j])))
        # Collecting more than the strike width, which is the most the spread can lose.
        if j < len(K) - 1:
            i = j + 1 + int(np.argmin(ask[j + 1:] + K[j + 1:]))
            edge = (bid[j] + K[j]) - (ask[i] + K[i]) - 2 * fee
            if edge > 0:
                rows.append(_row("Vertical > width", side, expiry, (K[j], K[i]),
                                 f"sell {abs(K[j]):g}, buy {abs(K[i]):g}", edge, min(bs[j], as_[i])))
    return rows


def _butterflies(expiry, side, K, bid, ask, bs, as_, fee):
    """Prices must be convex in strike. The lower convex hull of the asks gives the
    cheapest pair of wings for every middle strike at once."""
    hull = []
    for i in range(len(K)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (ask[b] - ask[a]) * (K[i] - K[a]) >= (ask[i] - ask[a]) * (K[b] - K[a]):
                hull.pop()
            else:
                break
        hull.append(i)
    rows = []
    for a, c in zip(hull, hull[1:]):
        for j in range(a + 1, c):
            lam = (K[c] - K[j]) / (K[c] - K[a])
            edge = bid[j] - lam * ask[a] - (1 - lam) * ask[c] - 2 * fee
            if bid[j] > 0 and edge > 0:
                size = min(bs[j], as_[a] / lam, as_[c] / (1 - lam))
                rows.append(_row("Butterfly", side, expiry, (K[a], K[j], K[c]),
                                 f"buy {lam:.2f}×{abs(K[a]):g} + {1 - lam:.2f}×{abs(K[c]):g}, "
                                 f"sell {abs(K[j]):g}", edge, size))
    return rows


def _intrinsic(expiry, side, K, ask, as_, spot, fee, slack):
    value = spot - K if side == "call" else -K - spot
    edge = value - ask - fee - slack * spot
    return [_row("Below intrinsic", side, expiry, (K[i],), f"buy {abs(K[i]):g}, exercise, hedge stock",
                 edge[i], as_[i]) for i in np.flatnonzero(edge > 0)]


def _calendars(chain, fee):
    """A longer American option can never be worth less than a shorter one."""
    rows = []
    for (side, strike), g in chain[chain.ask > 0].groupby(["side", "strike"]):
        if len(g) < 2:
            continue
        g = g.sort_values("expiry")
        bid, ask, exp = g.bid.to_numpy(float), g.ask.to_numpy(float), list(g.expiry)
        bs, as_ = g.bid_size.to_numpy(float), g.ask_size.to_numpy(float)
        for i in range(len(g) - 1):
            j = i + 1 + int(np.argmin(ask[i + 1:]))
            edge = bid[i] - ask[j] - 2 * fee
            if bid[i] > 0 and edge > 0:
                rows.append(_row("Calendar", side, exp[i], (strike,),
                                 f"sell {exp[i]}, buy {exp[j]}", edge, min(bs[i], as_[j])))
    return rows


def _row(kind, side, expiry, strikes, trade, edge, size):
    label = " / ".join(f"{x:g}" for x in sorted(abs(s) for s in strikes))
    return dict(type=kind, side=side, expiry=expiry, strikes=label, trade=trade,
                edge=float(edge), size=int(size))
