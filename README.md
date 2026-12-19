# Smirk

An implied volatility surface engine for US options, with explicit no-arbitrage checks. It computes implied
volatility for a full option chain, fits an SVI or SSVI surface, and flags static arbitrage and mispriced
quotes in an interactive 3D dashboard. A volatility "smirk" is the lopsided smile that stocks and indices show.

![Rotating SPY implied volatility surface](docs/spy-surface.gif)

## Run

```powershell
git clone https://github.com/Maze006/smirk-vol-surface.git
cd smirk-vol-surface
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

It opens on a synthetic demo with planted errors. Click **Fetch latest chain** to load real AAPL quotes.
On macOS or Linux, use `.venv/bin/python` instead.

## Make a clip

```powershell
.venv\Scripts\python make_clip.py --view "Implied vol"
```

Writes a looping 1080×1080 MP4 of the rotating surface to `media/`. Views: Implied vol, Local vol, Gamma,
Vega. Needs Chrome and ffmpeg, and takes about 8 minutes for 10 seconds. `--still` writes one PNG instead.

## Data

Quotes come from [MarketData.app](https://www.marketdata.app). AAPL works without an account.
For SPY and everything else, create a free token, copy `.env.example` to `.env` and paste it in.
Never commit `.env`.

- The free plan is **24 hours delayed** and allows 100 credits a day. Requests always ask for a dated
  end-of-day chain, which costs 1 credit per 1,000 contracts.
- Each download is saved in `snapshots/`, so it can be reopened without using credits. Snapshots are not in
  this repository because the vendor does not allow redistribution.
- Interest rates come from the US Treasury's daily yield curve.

## Method

1. **Forward.** Put-call parity on the eight strikes nearest the money, per expiry.
2. **Implied vol.** US equity and ETF options are American, so the early-exercise premium is measured on a
   100-step binomial tree and removed. Bid, mid and ask vols come from Black's formula on what is left.
   Only out-of-the-money quotes within four standard deviations of the forward are used: five-cent options
   far beyond that bend the curve away from the strikes that matter.
3. **SVI.** Each expiry is fitted to total variance `w(k) = a + b(ρ(k−m) + √((k−m)² + σ²))`, weighted by
   how tight each quote is, with a robust loss. Penalties rule out negative probability density
   (butterfly) and total variance falling with time (calendar), checked across the quoted strikes.
   **SSVI** is the alternative: all expiries are fitted together under conditions that rule out both kinds of
   arbitrage at every strike. See below.
4. **Arbitrage list.** Verticals, butterflies, calendars and intrinsic value, tested on prices you could
   trade: buy at the ask, sell at the bid, pay fees. Uses no model.
5. **Rich/cheap list.** Quotes whose whole bid-ask range lies away from the surface by more than the chosen
   gap and three times the expiry's typical fitting error. This is a model opinion, not a locked-in profit.

## SVI or SSVI

| SPY, 17 Dec 2026 close | SVI | SSVI |
|---|---|---|
| Typical error, vol points | 0.24 | 0.48 |
| Expiries arbitrage-free where quoted | 29 of 29 | 29 of 29 |
| Expiries arbitrage-free for log-moneyness −1.5 to 1.5 | 0 of 29 | 29 of 29 |

SVI follows the market more closely, so it is the default and the better judge of rich and cheap quotes. Its
wings beyond the quotes are not arbitrage-free, so the dashboard does not draw them. Use SSVI when you need to
price outside the quoted strikes.

Each SSVI expiry is `w(k) = θ/2 · (1 + ρφk + √((φk + ρ)² + 1 − ρ²))`, with ρ allowed to differ by expiry.
Writing ψ = θφ, these conditions are sufficient:

- **Butterfly:** `ψ(1 + |ρ|) < 4` and `ψ²(1 + |ρ|) ≤ 4θ`.
- **Calendar:** θ, `ψ(1 + ρ)` and `ψ(1 − ρ)` never fall with maturity, and φ never rises.

The tests check them numerically on 300 random surfaces, including maturities between the fitted expiries.

References: Gatheral and Jacquier (2014), *Arbitrage-free SVI volatility surfaces*; Hendriks and Martini (2019),
*The extended SSVI volatility surface*.

## Derived views

- **Price distribution.** The risk-neutral density in closed form from the SVI slice. These are pricing
  probabilities, not a forecast.
- **Local vol.** Dupire's formula in total variance, `(∂w/∂T) / g(k)`. `w` is first smoothed across expiries,
  because raw differences between neighbouring expiries are mostly noise.
- **Gamma and vega.** Black's formula at the fitted vol, holding vol fixed as the price moves and ignoring
  early exercise.

## Limits

- Dividends are treated as a continuous yield, not as separate payments.
- End-of-day quotes cannot show whether an arbitrage was still there when you looked.
- The surface is blank where nothing was quoted. For SVI, butterfly checks cover each expiry's quoted strike
  range plus 10%, and calendar checks cover strikes that were quoted at both expiries.
- SSVI's looser fit produces more rich/cheap flags that are model error.

## Layout

| File | Contents |
|---|---|
| `volsurf/pricing.py` | Black, binomial tree, implied vol, forwards |
| `volsurf/svi.py` | SVI fit, surface interpolation, no-arbitrage checks |
| `volsurf/ssvi.py` | SSVI fit and its no-arbitrage conditions |
| `volsurf/arbitrage.py` | Tests on executable quotes |
| `volsurf/analytics.py` | Density, local vol, Greeks |
| `volsurf/charts.py` | Figures for the dashboard and clip |
| `volsurf/data.py` | Download, snapshots, synthetic demo |
| `volsurf/engine.py` | Joins the steps together |
| `app.py` | Dashboard |
| `make_clip.py` | Rotating video |

Tests: `.venv\Scripts\python -m pytest`
