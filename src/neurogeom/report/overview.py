"""Overview images for the README: a paper-style architecture diagram, the whole paper in one image for an X/Twitter
post, and the whole paper as a NeurIPS poster.

Global context: called by report/numbers.py build_all (phase `report`) after the per-result figures of
report/figures.py, because the poster embeds those PNGs. Every number drawn here is read from analysis.json,
real_results.json or the merged config, never typed by hand. Colours follow report/figures.py (blue = method,
orange = B1, yellow = B1-fixed, aqua = B2, grey = trivial baselines; red = fitted shape on real clouds).
Poster size: NeurIPS asks for 24 in wide x 36 in high, portrait (https://neurips.cc/Conferences/2025/PosterInstructions).
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from neurogeom.logging_utils import get_logger  # noqa: E402
from neurogeom.report.figures import GRID, INK, INK2, PALETTE, _color, _scatter3d, _style, fig_dir, is_cyclic  # noqa: E402

log = get_logger(__name__)
REPO_URL = "https://github.com/BurnyCoder/shape-fitting-in-neural-geometry-in-llm-mechanistic-interpretability"
# The classic circle, helix and polytope examples of the README's motivation list (Engels et al. months, Yedidia's GPT-2
# W_pos helix, Elhage et al. toy-model polytopes). Chosen by their place in the literature, not by how the fitter did.
CLASSIC = ("R5b_llama_months", "R1_gpt2_wpos", "R3_tms_n6")
SHORT = {"method_subset": "Method (ours)", "B2_features": "Features + boosting (B2)", "B1_fixed": "Repaired classical (B1-fixed)",
         "B1_classical": "Classical fit + G-AIC (B1)", "B3c_random": "Random shape (B3c)"}
OK, NO = PALETTE[5], PALETTE[7]          # green check / red cross


def _box(ax, x, y, w, h, text, color, fs=10.0):
    """Rounded box centred at (x, y) in data units, tinted with the edge colour (hex + alpha 0x26 = 15%)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=color + "26", edgecolor=color, linewidth=1.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.35)


def _arrow(ax, frm, to, label=None, dashed=False, dx=0.0, dy=0.12):
    """Arrow from `frm` to `to`; the optional label sits at the midpoint, shifted by (dx, dy)."""
    ax.annotate("", xy=to, xytext=frm, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6, mutation_scale=14,
                                                       linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((frm[0] + to[0]) / 2 + dx, (frm[1] + to[1]) / 2 + dy, label, ha="center", va="bottom", fontsize=8.5, color=INK2)


def fig_architecture(cfg: dict, name: str = "fig_architecture.png") -> Path:
    """Paper-style block diagram of the fitter; hyperparameters come from the merged config."""
    m, inf, lo, sy = cfg["model"], cfg["infer"], cfg["loss"], cfg["synth"]
    fig, ax = plt.subplots(figsize=(16.4, 5.8))
    ax.set_xlim(0, 16.4), ax.set_ylim(0, 5.8), ax.axis("off")
    y, h = 3.8, 1.7                                            # main (inference) row
    _box(ax, 1.0, y, 1.75, h, "Activations\nN inputs x D dims\n(one row\nper input)", INK2)
    _box(ax, 3.25, y, 2.3, h, "PCA preprocessing\ncentre, top-3 PCs,\naxis signs by skewness,\nRMS radius 1", PALETTE[2])
    _box(ax, 6.0, y, 2.75, h, f"Set Transformer encoder\n{m['n_isab']} x ISAB ({m['n_inducing']} inducing pts)\n+ PMA pooling\n"
         f"d = {m['d_model']}, {m['n_heads']} heads", PALETTE[0])
    _box(ax, 8.75, y + 0.47, 2.1, 0.78, "Type head\n13-way softmax", PALETTE[6])
    _box(ax, 8.75, y - 0.47, 2.1, 0.78, "13 parameter heads\ncentre, 6D rotation,\nextents", PALETTE[6], fs=8.5)
    _box(ax, 11.15, y, 2.3, h, f"Test-time refinement\ntop-{inf['top_k']} families, each\n{inf['refine_steps']} Adam steps on\n"
         f"points->shape\n+ {inf['refine_back_weight']} x shape->points", PALETTE[1])
    _box(ax, 13.35, y, 1.7, h, "Family selection\ntemperature-\ncalibrated\nclassifier", PALETTE[3])
    _box(ax, 15.4, y, 1.75, h, "Output\nfamily +\ncanonical\nparameters", PALETTE[5])
    _arrow(ax, (1.875, y), (2.1, y))
    _arrow(ax, (4.4, y), (4.62, y))
    _arrow(ax, (7.375, y + 0.3), (7.7, y + 0.47))
    _arrow(ax, (7.375, y - 0.3), (7.7, y - 0.47))
    _arrow(ax, (9.8, y + 0.47), (10.0, y + 0.3))
    _arrow(ax, (9.8, y - 0.47), (10.0, y - 0.3))
    _arrow(ax, (12.3, y), (12.5, y))
    _arrow(ax, (14.2, y), (14.52, y))
    yb = 1.25                                                  # training-only row
    _box(ax, 3.25, yb, 3.4, 1.5, f"Synthetic generator (training)\n13 families, random parameters,\nnoise, outliers, density,\n"
         f"$R^D$ embedding + PCA ({100 * sy['embed_prob']:.0f}% of batches)", INK2, fs=9)
    _box(ax, 9.75, yb, 5.9, 1.3, f"Training loss\nCE(family) + Chamfer(predicted shape, ground-truth shape)\n+ {lo['w_residual']} x residual(points->shape)"
         f" + {lo['w_subtype']} x sub-type CE + annealed aux", INK2, fs=9)
    _arrow(ax, (3.25, yb + 0.75), (3.25, y - h / 2), "synthetic clouds", dx=0.75, dy=-0.05)
    _arrow(ax, (4.95, yb), (6.8, yb), "ground-truth\nfamily + shape", dashed=True)
    _arrow(ax, (8.75, y - 0.86), (8.75, yb + 0.65), "predictions", dashed=True, dx=0.55, dy=-0.05)
    _arrow(ax, (7.3, yb + 0.65), (6.4, y - h / 2), "gradients", dashed=True, dx=-0.5, dy=-0.05)
    ax.text(0.1, 5.5, "Shape fitter: amortised family classification and parameter regression, then test-time refinement",
            fontsize=13, weight="bold", color=INK)
    ax.text(0.1, 0.1, "Solid arrows: inference path (real activations and synthetic test clouds). Dashed: training only. "
            "Values read from configs/base.yaml.", fontsize=8.5, color=INK2)
    p = fig_dir() / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def _acc_dots(ax, s: dict, keys: list[str]):
    """Accuracy dots with 95% CI bars on a 0-100% axis (same encoding as fig_systems)."""
    keys = [k for k in keys if k in s]
    for i, k in enumerate(keys[::-1]):
        est, lo, hi = (100 * v for v in s[k]["fine_acc"])
        c = _color("method" if k == "method_subset" else k)
        ax.plot([lo, hi], [i, i], color=c, linewidth=3, solid_capstyle="round")
        ax.plot(est, i, "o", color=c, markersize=11, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(hi + 2, i, f"{est:.1f}%", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([SHORT.get(k, k) for k in keys[::-1]], fontsize=11, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("correct shape family (%)", color=INK2, fontsize=10)
    _style(ax)


def _h3_bars(ax, h3: dict):
    """Real-data coarse agreement counts out of n, starting at zero; the preregistered count gets its exact 95% CI."""
    n = h3["n"]
    rows = [("Ours, preregistered\n(subsample majority)", h3["agree"], PALETTE[0]),
            ("Ours, full cloud\n(post hoc)", h3.get("agree_full_cloud_posthoc"), PALETTE[0] + "99"),
            ("Always 'curve'\n(post hoc baseline)", h3.get("constant_majority_agree_posthoc"), INK2),
            ("Ours, exact family\n(post hoc)", h3.get("fine_agree_subsample_posthoc"), PALETTE[0] + "66")]
    rows = [r for r in rows if r[1] is not None]
    for i, (lab, v, c) in enumerate(rows[::-1]):
        ax.barh(i, v, color=c, height=0.6)
    lo, hi = (n * x for x in h3["ci"])
    top = len(rows) - 1                                        # the preregistered row is drawn last, at the top
    ax.errorbar(h3["agree"], top, xerr=[[h3["agree"] - lo], [hi - h3["agree"]]], fmt="none", ecolor=INK, elinewidth=1.5, capsize=5)
    for i, (lab, v, c) in enumerate(rows[::-1]):
        ax.text((hi if i == top else v) + 0.25, i, f"{v}/{n}", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=10, color=INK)
    ax.set_xlim(0, n)
    ax.set_xticks(range(0, n + 1, 2))
    ax.set_xlabel(f"datasets that match the literature (of {n})", color=INK2, fontsize=10)
    _style(ax)


def _real_panel(ax, did: str, res: dict, viz_dir: Path, fs: float = 9.0):
    """One real cloud: points coloured by concept value, fitted shape in red; title = literature vs fit."""
    r, v = res[did], json.load(open(viz_dir / f"{did}.json"))
    lit = " / ".join(r["meta"].get("expected_fine") or ["-"])
    _scatter3d(ax, v["points"], v["labels"], v["shape"], "", is_cyclic(did))
    ax.set_title(f"{did}\nliterature: {lit}  |  fit: {r['family']}", fontsize=fs, color=INK)


def _verdicts(analysis: dict) -> list[tuple[str, bool, str]]:
    """(label, supported, verdict text) for the preregistered hypotheses that were run."""
    h, out = analysis["hypotheses"], []
    for k, lab in (("H1", "H1: picks the family better\nthan the classical fit"), ("H2", "H2: fitted shape closer to\nground truth than classical"),
                   ("H5b_refinement", "H5b: refinement brings the\nshape closer to ground truth")):
        if k in h:
            out.append((lab, h[k]["supported"], "supported" if h[k]["supported"] else "not supported"))
    if "real" in analysis:
        h3, h4 = analysis["real"]["H3"], analysis["real"]["H4"]
        out.append(("H3: real clouds match\nthe literature", h3["supported"], "supported" if h3["supported"] else "not supported"))
        out.append(("H4: random controls are not\ncalled shapes", h4["supported"],
                    ("supported" if h4["supported"] else "not supported") + " (mean criterion)"))
    return out


def fig_summary_x(analysis: dict, results: list[dict], viz_dir: Path, name: str = "fig_summary_x.png") -> Path:
    """The whole paper in one 16:9 image (1600 x 900 px) for an X/Twitter post."""
    s, res = analysis["systems"], {r["id"]: r for r in results}
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.03, 0.935, "Can a network trained only on synthetic shapes name and fit the shapes found inside LLMs?",
             fontsize=21, weight="bold", color=INK)
    fig.text(0.03, 0.893, "Input: top-3 PCA of activations. Output: one of 13 shape families + its unique parameters.\n"
             "Set Transformer trained on synthetic clouds, then test-time refinement; preregistered evaluation.", fontsize=12.5,
             color=INK2, va="top")
    a = fig.add_axes((0.17, 0.33, 0.24, 0.46))
    _acc_dots(a, s, ["method_subset", "B2_features", "B1_fixed", "B1_classical", "B3c_random"])
    a.set_title(f"Synthetic test shapes: names the family\nfar more often than baselines  ✓", fontsize=13, loc="left",
                color=OK, weight="bold")
    a.text(0, -0.2, f"Same {s['B1_classical']['n']:,} clouds for every system; bars: 95% cluster-bootstrap CI.",
           transform=a.transAxes, fontsize=9, color=INK2, va="top")
    if "real" in analysis:
        h3 = analysis["real"]["H3"]
        b = fig.add_axes((0.585, 0.33, 0.14, 0.46))
        _h3_bars(b, h3)
        b.set_title("Real activations: not better than\nalways answering 'curve'  ✗", fontsize=13, loc="left", color=NO, weight="bold",
                    x=-0.95)
        b.text(-0.95, -0.2, f"Coarse class (point set / curve / surface / blob) on {h3['n']} preregistered datasets;\n"
               f"label-permutation p = {h3['p_permutation']:.3g}; black bar: exact 95% CI.", transform=b.transAxes, fontsize=9,
               color=INK2, va="top")
        for i, did in enumerate(d for d in CLASSIC if d in res):
            c = fig.add_axes((0.79, 0.63 - 0.205 * i, 0.19, 0.165), projection="3d")
            _real_panel(c, did, res, viz_dir, fs=9.5)
        fig.text(0.775, 0.875, "Classic literature examples\n(chosen by fame, not by result)", fontsize=11, color=INK,
                 weight="bold", va="top")
    for i, (lab, ok, txt) in enumerate(_verdicts(analysis)):
        x = 0.03 + 0.194 * i
        fig.text(x, 0.12, lab, fontsize=10.5, color=INK, va="center")
        fig.text(x, 0.055, ("✓ " if ok else "✗ ") + txt, fontsize=11, color=OK if ok else NO, weight="bold", va="center")
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.19, 0.19], color=GRID, linewidth=1.5, transform=fig.transFigure))
    fig.text(0.97, 0.012, REPO_URL.replace("https://", ""), fontsize=9, color=INK2, ha="right")
    p = fig_dir() / name
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


POSTER_W, POSTER_H = 24, 36                                    # inches, NeurIPS portrait format
BODY_PT, TITLE_PT, LINE = 21, 40, 1.3                          # body / heading font sizes (pt) and line spacing


def _poster_section(fig, x: float, top: float, w: float, title: str, body: list[str], image: Path | None = None,
                    wrap: int = 64, img_w: float = 1.0) -> float:
    """One poster block stacked from `top` down (figure fractions): heading, wrapped bullets, then an embedded PNG at
    its own aspect ratio and `img_w` of the column width. Returns the bottom edge, so a column is laid out by chaining."""
    fig.text(x, top, title, fontsize=TITLE_PT, weight="bold", color=PALETTE[0], va="top")
    y = top - 1.25 * TITLE_PT / 72 / POSTER_H                    # heading height in figure fraction
    text = "\n".join(textwrap.fill(b, wrap, initial_indent="• ", subsequent_indent="   ") for b in body)
    fig.text(x, y, text, fontsize=BODY_PT, color=INK, va="top", linespacing=LINE)
    y -= (text.count("\n") + 1) * LINE * BODY_PT / 72 / POSTER_H + 0.006
    if image is not None and Path(image).exists():
        img = mpimg.imread(image)
        iw = w * img_w
        ih = iw * POSTER_W / (img.shape[1] / img.shape[0]) / POSTER_H   # keep the PNG's aspect ratio
        ax = fig.add_axes((x + (w - iw) / 2, y - ih, iw, ih))
        ax.imshow(img)
        ax.axis("off")
        y -= ih
    return y


def fig_poster(analysis: dict, results: list[dict] | None, name: str = "fig_poster.png", dpi: int = 60) -> Path:
    """The whole paper as a 24 x 36 in portrait poster, built from analysis.json and the PNGs of docs/figures."""
    s, figs = analysis["systems"], fig_dir()
    acc = lambda k: f"{100 * s[k]['fine_acc'][0]:.1f}% [{100 * s[k]['fine_acc'][1]:.1f}, {100 * s[k]['fine_acc'][2]:.1f}]"
    fig = plt.figure(figsize=(POSTER_W, POSTER_H))
    fig.text(0.04, 0.982, "Fitting geometric shapes to neural geometry", fontsize=60, weight="bold", color=INK, va="top")
    fig.text(0.04, 0.957, "A learned shape-family classifier and parameter fitter for top-3 PCA activation clouds,\n"
             "trained only on synthetic shapes and evaluated on GPT-2, Llama-3.1-8B, grokking and toy models", fontsize=26,
             color=INK2, va="top", linespacing=1.25)
    fig.text(0.04, 0.926, "Libor \"Burny\" Burian, Hypercurious Lab", fontsize=26, color=INK, va="top", weight="bold")
    fig.text(0.96, 0.926, REPO_URL.replace("https://", ""), fontsize=20, color=INK2, va="top", ha="right")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.913, 0.913], color=PALETTE[0], linewidth=4, transform=fig.transFigure))
    xl, xr, w, gap, top = 0.04, 0.52, 0.44, 0.012, 0.9
    # left column: question, method, synthetic results (positive), synthetic examples
    y = _poster_section(fig, xl, top, w, "Motivation", [
        "Interpretability keeps finding low-dimensional shapes in activations: circles for weekdays and months, a helix in "
        "GPT-2's positional embeddings, polytopes in toy models of superposition, a paraboloid for colours.",
        "These shapes are spotted and fitted by hand. Can a network trained only on synthetic shapes do it, and does it "
        "agree with the literature on real activations?"])
    y = _poster_section(fig, xl, y - gap, w, "Method", [
        "13 shape families with canonical (unique) parameters, including a PCA 'ringing' artifact family.",
        "Set Transformer trained on on-the-fly synthetic clouds with a Chamfer loss to the ground-truth shape, then "
        "test-time refinement and calibrated family selection."], figs / "fig_architecture.png")
    if all(k in s for k in ("method", "method_subset", "B1_classical", "B2_features")):
        syn = [f"Full synthetic test set ({s['method']['n']:,} clouds): {acc('method')} correct family; median Chamfer to the "
               f"ground-truth shape {s['method']['median_chamfer'][0]:.3f}.",
               f"Same {s['B1_classical']['n']:,} clouds for every system: method {acc('method_subset')}, features + boosting "
               f"{acc('B2_features')}, classical fit + G-AIC {acc('B1_classical')}"
               + (f", repaired classical {acc('B1_fixed')}." if "B1_fixed" in s else ".")]
        y = _poster_section(fig, xl, y - gap, w, "Synthetic shapes (positive)", syn, figs / "fig_systems.png", img_w=0.95)
    y = _poster_section(fig, xl, y - gap, w, "Examples with known ground truth", [
        "Black: input points; green: ground truth; blue: method; orange: classical fit."], figs / "fig_gallery_synth.png")
    bottom = [y]
    # right column: real activations (negative), controls, limitations
    y = top
    if "real" in analysis:
        h3, h4 = analysis["real"]["H3"], analysis["real"]["H4"]
        bp = h4.get("C1_by_process_posthoc", {})
        y = _poster_section(fig, xr, y, w, "Real activations (negative)", [
            f"Coarse shape class matches the literature on {h3['agree']}/{h3['n']} preregistered datasets (permutation "
            f"p = {h3['p_permutation']:.3g}): H3 not supported. Always answering 'curve' gets "
            f"{h3.get('constant_majority_agree_posthoc', '-')}/{h3['n']}; the exact family matches on "
            f"{h3.get('fine_agree_subsample_posthoc', '-')}/{h3['n']}.",
            "Failure modes seen post hoc (not tested): shapes outside the 13 families, top-3 PCs holding little variance, "
            "clouds unlike any training shape."], figs / "fig_real.png", img_w=0.92)
        ctrl = [f"Matched-covariance Gaussians are called blob {100 * h4['C2_blob_rate_mean']:.0f}% of the time (mean)."]
        if "gp" in bp and "walk" in bp:
            ctrl.append(f"Smooth Gaussian processes are called helix {100 * bp['gp']['helix']:.0f}% of the time, random walks "
                        f"{100 * bp['walk']['helix']:.0f}%: a helix label needs a test against PCA ringing, circles and clusters.")
        y = _poster_section(fig, xr, y - gap, w, "Controls", ctrl, figs / "fig_controls.png", img_w=0.85)
    fl = analysis.get("posthoc", {}).get("design_checks", {}).get("chamfer_floor")
    lim = ["One seed; trained ablations and seed/hyperparameter sweeps are postponed.",
           "Only 13 families and only the top-3 PCs; no abstention outside the training distribution."]
    if fl:
        surf = [v["vs_fine"] for v in fl.values() if v["coarse"] == "2d"]
        lim.append(f"The Chamfer metric has a sampling-grid floor of {min(surf):.3f}-{max(surf):.3f} for surfaces.")
    bottom.append(_poster_section(fig, xr, y - gap, w, "Limitations and next steps", lim))
    # full-width strip: the verdict of every preregistered hypothesis that was run (same list as the X summary)
    y = min(bottom) - 2 * gap
    fig.text(xl, y, "Preregistered hypotheses", fontsize=TITLE_PT, weight="bold", color=PALETTE[0], va="top")
    verdicts = _verdicts(analysis)
    for i, (lab, ok, txt) in enumerate(verdicts):
        xi = xl + i * (0.92 / len(verdicts))
        fig.text(xi, y - 0.022, lab, fontsize=19, color=INK, va="top", linespacing=1.2)
        fig.text(xi, y - 0.047, ("✓ " if ok else "✗ ") + txt, fontsize=20, color=OK if ok else NO, weight="bold", va="top")
    if y - 0.06 < 0.02:
        log.warning("poster content overflows the page (lowest edge %.3f)", y - 0.06)
    fig.text(0.5, 0.008, "Every number on this poster is generated from results/ by `run.py report`.", fontsize=16, color=INK2,
             ha="center")
    p = fig_dir() / name
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


def build_overview(cfg: dict, analysis: dict, results: list[dict] | None, viz_dir: Path) -> list[Path]:
    """All overview images; the summary and the real panels of the poster need the real-activation results."""
    out = [fig_architecture(cfg)]
    if results:
        out.append(fig_summary_x(analysis, results, viz_dir))
    out.append(fig_poster(analysis, results))
    log.info("overview figures: %s", [p.name for p in out])
    return out
