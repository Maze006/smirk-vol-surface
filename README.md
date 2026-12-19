# Smirk

An arbitrage-free implied volatility surface engine for US options. It computes implied volatility for a
full option chain, fits an SVI surface, and flags static arbitrage and mispriced quotes in an interactive
3D dashboard. A volatility "smirk" is the lopsided smile that stocks and indices show.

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
   (butterfly) and total variance falling with time (calendar).
4. **Arbitrage list.** Verticals, butterflies, calendars and intrinsic value, tested on prices you could
   trade: buy at the ask, sell at the bid, pay fees. Uses no model.
5. **Rich/cheap list.** Quotes whose whole bid-ask range lies away from the surface by more than the chosen
   gap and three times the expiry's typical fitting error. This is a model opinion, not a locked-in profit.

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
- The surface is blank where nothing was quoted. Butterfly checks cover each expiry's quoted strike range
  plus 10%; calendar checks cover strikes that were quoted at both expiries.

## Layout

| File | Contents |
|---|---|
| `volsurf/pricing.py` | Black, binomial tree, implied vol, forwards |
| `volsurf/svi.py` | SVI fit, surface interpolation, no-arbitrage checks |
| `volsurf/arbitrage.py` | Tests on executable quotes |
| `volsurf/analytics.py` | Density, local vol, Greeks |
| `volsurf/charts.py` | Figures for the dashboard and clip |
| `volsurf/data.py` | Download, snapshots, synthetic demo |
| `volsurf/engine.py` | Joins the steps together |
| `app.py` | Dashboard |
| `make_clip.py` | Rotating video |

Tests: `.venv\Scripts\python -m pytest`
