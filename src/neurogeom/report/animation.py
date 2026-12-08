"""Rotating 3D animations (GIF) of fitted clouds for the README: all preregistered real datasets, and one synthetic test
cloud per family with its ground truth, the method's fit and the classical fit. Also the static gallery of the method
against its no-refinement ablation A3, which shares the panel code.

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


def _grid(panels: list, cols: int, caption: str, size: float):
    """One 3D axis per `draw(ax)` callback, laid out in `cols` columns, with a caption at the bottom."""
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
    return fig, axes


def rotating_grid_gif(panels: list, path: Path, cols: int, caption: str, frames: int = 30, fps: int = 8, dpi: int = 85,
                      size: float = 3.0) -> Path:
    """Draw each panel once with its `draw(ax)` callback, then rotate every axis by 360 degrees over `frames` frames."""
    fig, axes = _grid(panels, cols, caption, size)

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


# (key in gallery.json, legend text, colour, marker size, alpha) of each layer drawn on a synthetic gallery cloud
POINTS = ("points", "Black: input points", INK, 5, 0.6)
GT = ("gt_shape", "Green: ground truth", PALETTE[2], 0.8, 0.4)
METHOD = ("shape", "Blue: method fit", PALETTE[0], 1.0, 0.6)
B1 = ("b1_shape", "Orange: classical B1 fit", PALETTE[1], 1.0, 0.45)
A3 = ("a3_shape", "Purple: ablation A3 fit (no refinement)", PALETTE[6], 1.0, 0.5)
GALLERY_CAPTION = "First test sample of each family, N 65-256, relative noise 0.02-0.06."


def _gallery_panels(recs: list[dict], layers: tuple, other: str, other_label: str) -> list:
    """One draw(ax) callback per gallery cloud: the given layers, titled with the method's and another system's family."""
    def panel(r):
        def draw(ax):
            true = r["expected_fine"][0]
            ok = lambda f: "ok" if f == true else "x"
            for key, _, color, s, alpha in layers:
                ax.scatter(*np.asarray(r[key]).T, s=s, color=color, alpha=alpha, depthshade=False)
            ax.set_title(f"true: {true}\nmethod: {r['family']} ({ok(r['family'])}) | {other_label}: {r[other]} ({ok(r[other])})", fontsize=8)
        return draw
    return [panel(r) for r in recs]


def _legend(layers: tuple) -> str:
    return ". ".join(lay[1] for lay in layers) + ". " + GALLERY_CAPTION


def anim_synth(gallery_path: Path, name: str = "anim_synth.gif") -> Path | None:
    """The gallery clouds (first test sample of each family in one fixed N/noise cell) with all four layers."""
    recs = json.load(open(gallery_path))
    if not all("gt_shape" in r for r in recs):               # gallery.json written before gt/B1 shapes were stored
        log.warning("gallery.json has no gt_shape/b1_shape; re-run phase `gallery` for %s", name)
        return None
    layers = (POINTS, GT, METHOD, B1)
    return rotating_grid_gif(_gallery_panels(recs, layers, "b1_family", "B1"), fig_dir() / name, cols=5, caption=_legend(layers))


def fig_gallery_ablation(gallery_path: Path, name: str = "fig_gallery_ablation.png") -> Path | None:
    """Static grid of the gallery clouds: the method against its no-refinement ablation A3 (H5b), with the ground truth."""
    recs = json.load(open(gallery_path))
    if not all("a3_shape" in r for r in recs):               # gallery.json written before A3 fits were stored
        log.warning("gallery.json has no a3_shape; re-run phase `gallery` for %s", name)
        return None
    layers = (POINTS, GT, METHOD, A3)
    fig, _ = _grid(_gallery_panels(recs, layers, "a3_family", "A3"), cols=5, caption=_legend(layers), size=3.0)
    p = fig_dir() / name
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def build_animations(res_dir: Path) -> list[Path]:
    """All README animations (and the A3 gallery figure) whose inputs exist under results/<run>/."""
    out = []
    rr = res_dir / "real" / "real_results.json"
    if rr.exists():
        out.append(anim_real(json.load(open(rr)), res_dir / "real" / "viz"))
    g = res_dir / "gallery.json"
    if g.exists():
        out += [p for p in (anim_synth(g), fig_gallery_ablation(g)) if p is not None]
    return out
