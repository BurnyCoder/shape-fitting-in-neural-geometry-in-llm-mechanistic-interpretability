"""Rotating 3D animations (GIF) of fitted clouds for the README: all preregistered real datasets, and one synthetic test
cloud per family with its ground truth, the method's fit and the classical fit.

Global context: phase `report` (report/numbers.py build_all) calls build_animations after the static figures. A GIF
shows the 3D structure that one static view hides (a helix seen end-on looks like a circle). Data come only from
results files: results/<run>/real/viz/*.json + real_results.json and results/<run>/gallery.json (written by phase
`gallery`). Frames are rendered by matplotlib and written with PillowWriter
(https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from neurogeom.logging_utils import get_logger  # noqa: E402
from neurogeom.realdata.common import is_prereg  # noqa: E402
from neurogeom.report.figures import INK, INK2, PALETTE, _scatter3d, fig_dir, is_cyclic  # noqa: E402

log = get_logger(__name__)


def rotating_grid_gif(panels: list, path: Path, cols: int, caption: str, frames: int = 30, fps: int = 8, dpi: int = 85,
                      size: float = 3.0) -> Path:
    """Draw each panel once with its `draw(ax)` callback, then rotate every axis by 360 degrees over `frames` frames."""
    rows = int(np.ceil(len(panels) / cols))
    fig = plt.figure(figsize=(size * cols, size * rows + 0.4))
    axes = []
    for k, draw in enumerate(panels):
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        draw(ax)
        ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
        axes.append(ax)
    fig.text(0.01, 0.005, caption, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    def frame(i):                                              # same elevation as matplotlib's default, azimuth sweeps 360
        for ax in axes:
            ax.view_init(elev=30, azim=-60 + 360 * i / frames)
        return axes
    FuncAnimation(fig, frame, frames=frames).save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    log.info("animation %s: %d panels, %d frames, %.1f MB", path.name, len(panels), frames, path.stat().st_size / 1e6)
    return path


def anim_real(results: list[dict], viz_dir: Path, name: str = "anim_real.gif") -> Path:
    """Every preregistered real dataset (the 12 of H3), so no example is picked by how well the fitter did."""
    rows = [r for r in results if r["id"].startswith("R") and is_prereg(r)]

    def panel(r):
        def draw(ax):
            v = json.load(open(viz_dir / f"{r['id']}.json"))
            lit = " / ".join(r["meta"].get("expected_fine") or ["-"])
            _scatter3d(ax, v["points"], v["labels"], v["shape"], f"{r['id']}\nliterature: {lit} | fit: {r['family']}", is_cyclic(r["id"]))
        return draw
    return rotating_grid_gif([panel(r) for r in rows], fig_dir() / name, cols=4,
                             caption="Preregistered real datasets. Points: top-3 PCA of activations, coloured by concept value. "
                                     "Red: fitted shape (crosses: point-set vertices).")


def anim_synth(gallery_path: Path, name: str = "anim_synth.gif") -> Path | None:
    """The gallery clouds (first test sample of each family in one fixed N/noise cell) with all four layers."""
    recs = json.load(open(gallery_path))
    if not all("gt_shape" in r for r in recs):               # gallery.json written before gt/B1 shapes were stored
        log.warning("gallery.json has no gt_shape/b1_shape; re-run phase `gallery` for %s", name)
        return None

    def panel(r):
        def draw(ax):
            true = r["expected_fine"][0]
            ok = lambda f: "ok" if f == true else "x"
            ax.scatter(*np.asarray(r["points"]).T, s=5, color=INK, alpha=0.6, depthshade=False)
            ax.scatter(*np.asarray(r["gt_shape"]).T, s=0.8, color=PALETTE[2], alpha=0.4, depthshade=False)
            ax.scatter(*np.asarray(r["shape"]).T, s=1.0, color=PALETTE[0], alpha=0.6, depthshade=False)
            ax.scatter(*np.asarray(r["b1_shape"]).T, s=1.0, color=PALETTE[1], alpha=0.45, depthshade=False)
            ax.set_title(f"true: {true}\nmethod: {r['family']} ({ok(r['family'])}) | B1: {r['b1_family']} ({ok(r['b1_family'])})",
                         fontsize=8)
        return draw
    return rotating_grid_gif([panel(r) for r in recs], fig_dir() / name, cols=5,
                             caption="Black: input points. Green: ground truth. Blue: method fit. Orange: classical B1 fit. "
                                     "First test sample of each family, N 65-256, relative noise 0.02-0.06.")


def build_animations(res_dir: Path) -> list[Path]:
    """All README animations whose inputs exist under results/<run>/."""
    out = []
    rr = res_dir / "real" / "real_results.json"
    if rr.exists():
        out.append(anim_real(json.load(open(rr)), res_dir / "real" / "viz"))
    g = res_dir / "gallery.json"
    if g.exists() and (p := anim_synth(g)) is not None:
        out.append(p)
    return out
