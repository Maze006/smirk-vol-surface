"""Render a looping video of the rotating surface, sized for social feeds.

    python make_clip.py                                  # newest snapshot, implied vol
    python make_clip.py --view "Local vol" --seconds 8
Needs Google Chrome (to draw the frames) and ffmpeg on the PATH. Allow about 8 minutes for 10 seconds.
"""
import argparse
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import kaleido
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from volsurf import charts, data, engine

SUBTITLE = {"Implied vol": "Implied volatility surface", "Local vol": "Dupire local volatility surface",
            "Gamma": "Gamma surface", "Vega": "Vega surface"}


def frame(base, angle, size):
    fig = go.Figure(base)
    r = 2.8
    fig.update_layout(width=size, height=size, scene_camera=dict(
        eye=dict(x=r * np.cos(angle), y=r * np.sin(angle), z=1.15), center=dict(x=0, y=0, z=-0.1)))
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, help="file in snapshots/ (default: newest)")
    ap.add_argument("--view", choices=list(charts.VIEWS), default="Implied vol")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, default=1080)
    ap.add_argument("--still", action="store_true", help="write one PNG instead of a video")
    a = ap.parse_args()
    if not a.still and not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg was not found on the PATH.")
    snaps = data.list_snapshots()
    path = a.snapshot or (snaps[0] if snaps else None)
    if path is None:
        raise SystemExit("No snapshot found. Fetch a chain in the dashboard first.")

    chain = data.load_snapshot(path)
    r = engine.analyse(chain)
    base = charts.surface_figure(chain, r, a.view, show_flags=False)
    base.update_traces(showscale=False, selector=dict(type="surface"))
    base.update_traces(marker_size=2.6 if len(r.points) < 1500 else 1.5, selector=dict(name="Quotes"))
    note = f"{len(r.points):,} option quotes, {len(r.slices)} expiries, {chain.quote_time:%d %b %Y} close"
    base.update_layout(
        showlegend=False, font_size=15, margin=dict(l=0, r=0, t=110, b=0),
        annotations=[dict(text=f"<b>{chain.symbol}</b>  {SUBTITLE[a.view]}", x=0.05, y=1.07, xref="paper",
                          yref="paper", showarrow=False, xanchor="left", font=dict(size=34, color=charts.INK)),
                     dict(text=note, x=0.05, y=1.02, xref="paper", yref="paper", showarrow=False,
                          xanchor="left", font=dict(size=20, color=charts.MUTED))])

    out = data.ROOT / "media"
    out.mkdir(exist_ok=True)
    stem = out / f"{path.name.removesuffix('.json.gz')}_{a.view.lower().replace(' ', '-')}"
    start = np.arctan2(-1.75, 1.5)
    if a.still:
        pio.write_image(frame(base, start, a.size), f"{stem}.png")
        print(f"{stem}.png")
        return
    n = round(a.seconds * a.fps)
    warnings.filterwarnings("ignore", message="The kopts argument is ignored")
    kaleido.start_sync_server(n=4, silence_warnings=True)        # four browser tabs
    with tempfile.TemporaryDirectory() as tmp:
        files = [str(Path(tmp) / f"{i:04d}.png") for i in range(n)]
        for i in range(0, n, 30):        # batches keep memory flat and show progress
            idx = range(i, min(i + 30, n))
            pio.write_images([frame(base, start + 2 * np.pi * j / n, a.size) for j in idx],
                             [files[j] for j in idx])
            print(f"{idx[-1] + 1}/{n} frames", flush=True)
        kaleido.stop_sync_server(silence_warnings=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                        str(Path(tmp) / "%04d.png"), "-c:v", "libx264", "-crf", "16", "-preset", "slow",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{stem}.mp4"], check=True)
    print(f"{stem}.mp4")


if __name__ == "__main__":
    main()
