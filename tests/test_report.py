"""Report helpers: compact paper tables, p-value display and LaTeX macro names (every paper number is a macro)."""

import re

import numpy as np

from neurogeom.eval.analysis import hypotheses_real
from neurogeom.realdata.common import is_prereg
from neurogeom.report.numbers import _tag, fmt_p, md_to_tex, select_cols

TABLE = "| A | B | C |\n|---|---|---|\n| 1 | 2 | 3 |\n| x | y | z |"


def test_select_cols_keeps_named_columns_in_order():
    out = select_cols(TABLE, ["C", "A"])
    assert out.splitlines()[0] == "| C | A |"
    assert out.splitlines()[-1] == "| z | x |"
    assert "\\begin{tabular}{ll}" in md_to_tex(out)   # separator row is dropped by md_to_tex


def test_fmt_p_floors_underflowed_values():
    assert fmt_p(0.0) == "< 1e-16"
    assert fmt_p(5.6e-124) == "< 1e-16"
    assert fmt_p(0.125) == "0.12"


def test_macro_tags_are_letters_only_and_distinct():
    ids = ["R1_gpt2_wpos", "R3_tms_n6", "R3_tms_n8", "R3_tms_n20", "R5a_llama_weekdays", "R5a_llama_weekdays_means", "C1_gp_0", "C1_gp_1"]
    tags = [_tag(i) for i in ids]
    assert all(re.fullmatch(r"[A-Za-z]+", t) for t in tags)
    assert len(set(tags)) == len(tags)


def _res(did, fit, coarse, majority, expected, prereg=True, helix_ok=None):
    """Minimal real_results.json entry for the H3/H4 bookkeeping."""
    return {"id": did, "family": fit, "coarse": coarse, "meta": {"prereg": prereg, "expected_coarse": expected, "expected_fine": ["x"]},
            "stability": {"coarse_majority": majority, "fine_majority": fit}, "helix_claim_supported": helix_ok}


def test_class_mean_views_are_not_preregistered_even_if_flagged():
    # deviations.md lists *_means as exploratory although their meta inherited prereg=True
    assert is_prereg(_res("R5a_llama_weekdays", "helix", "1d", "1d", "1d"))
    assert not is_prereg(_res("R5a_llama_weekdays_means", "helix", "1d", "1d", "1d"))
    assert not is_prereg(_res("R3_tms_n20", "sphere", "2d", "2d", "0d", prereg=False))


def test_h3_uses_subsample_majority_and_reports_full_cloud_agreement_post_hoc():
    res = [_res("R1_a", "helix", "1d", "1d", "1d"), _res("R3_b", "polytope", "0d", "2d", "0d"),
           _res("R5a_c_means", "arc", "1d", "1d", "1d"), _res("R9_d", "ringing", "1d", "1d", "0d", helix_ok=None),
           _res("R2_e", "helix", "1d", "1d", "1d", helix_ok=True), _res("C1_gp_0", "helix", "1d", "1d", "1d", helix_ok=False)]
    h3 = hypotheses_real(res)["H3"]
    assert (h3["agree"], h3["n"]) == (2, 4)                               # R1, R2 agree by subsample majority; _means excluded
    assert h3["agree_full_cloud_posthoc"] == 3                            # R3_b agrees only by its full-cloud label
    assert hypotheses_real(res)["helix_rule"] == {"R2_e": True, "C1_gp_0": False}


def test_calibration_reports_test_optimal_temperature(tmp_path):
    import json
    from neurogeom.eval.analysis import calibration
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, 5)) * 3
    y = np.array([rng.choice(5, p=np.exp(l) / np.exp(l).sum()) for l in logits])   # labels drawn from softmax(logits): T* = 1
    t = 0.5
    q = np.exp(logits / t)
    (tmp_path / "synth").mkdir()
    np.savez(tmp_path / "synth" / "probs.npz", probs=q / q.sum(1, keepdims=True), labels=y)
    json.dump({"temperature": t}, open(tmp_path / "synth" / "meta.json", "w"))
    assert abs(calibration(tmp_path)["t_test_optimal"] - 1.0) < 0.1


def test_h3_reports_constant_baseline_and_fine_agreement_post_hoc():
    # audit 2026-11-14: a constant predictor of the most frequent expected coarse label is the trivial H3 baseline,
    # and fine-family agreement is reported next to the preregistered coarse count
    res = [_res("R1_a", "helix", "1d", "1d", "1d"), _res("R2_b", "ringing", "1d", "1d", "1d"), _res("R3_c", "sphere", "2d", "2d", "0d")]
    res[0]["meta"]["expected_fine"] = ["helix"]                              # fine match by full cloud and subsample majority
    res[1]["meta"]["expected_fine"], res[1]["stability"]["fine_majority"] = ["helix"], "helix"   # fine match by majority only
    h3 = hypotheses_real(res)["H3"]
    assert h3["constant_majority_agree_posthoc"] == 2                       # always "1d"
    assert (h3["fine_agree_subsample_posthoc"], h3["fine_agree_full_cloud_posthoc"]) == (2, 1)


def test_h4_reports_preregistered_per_dataset_blob_rates_post_hoc():
    res = [dict(_res("R1_a", "helix", "1d", "1d", "1d"), C2_matched_gaussian={"blob": 1.0}),
           dict(_res("R3_b", "polytope", "0d", "0d", "0d"), C2_matched_gaussian={"blob": 0.5, "cone": 0.5}),
           dict(_res("R4b_c", "ringing", "1d", "1d", "1d", prereg=False), C2_matched_gaussian={"blob": 0.2}),
           _res("C1_gp_0", "helix", "1d", "1d", "1d"), _res("C1_walk_0", "ringing", "1d", "1d", "1d")]
    h4 = hypotheses_real(res)["H4"]
    assert abs(h4["C2_blob_rate_mean"] - 1.7 / 3) < 1e-12                  # implemented criterion: mean over all R datasets
    assert h4["C2_blob_rate_mean_prereg_posthoc"] == 0.75
    assert (h4["C2_prereg_at_least_80_posthoc"], h4["C2_prereg_n_posthoc"]) == (1, 2)


def test_set_overrides_read_scientific_notation_as_float():
    # PyYAML (YAML 1.1) reads "1e-4" as a string; scripts/sweep.sh passes train.lr=1e-4, which would crash AdamW
    from neurogeom.config import parse_overrides
    o = parse_overrides(["train.lr=1e-4", "infer.top_k=5", "eval.baselines=false", "eval.checkpoint=checkpoints/main_s0/final.pt"])
    assert o == {"train": {"lr": 1e-4}, "infer": {"top_k": 5}, "eval": {"baselines": False, "checkpoint": "checkpoints/main_s0/final.pt"}}


def test_planned_runs_match_sweep_script_and_config_run_names():
    from neurogeom.config import load_config
    from neurogeom.report.numbers import planned_runs
    runs = planned_runs()
    names = [r["run"] for r in runs]
    assert len(names) == len(set(names)) == 1 + 5 + 2 + 2 + 6          # main_s0, ablations, seeds, learning rates, inference settings
    for r in runs:
        if not r["sets"] and r["seed"] == 0:                            # runs named by their config's run_name
            assert load_config(r["config"])["run_name"] == r["run"]
    assert all(r["inference_only"] == r["run"].endswith("_main_s0") for r in runs)


def test_run_matrix_marks_only_runs_with_results_as_done(tmp_path):
    from neurogeom.report.numbers import run_matrix
    (tmp_path / "main_s0" / "train").mkdir(parents=True)
    (tmp_path / "main_s0" / "train" / "summary.json").write_text("{}")
    rows = run_matrix(tmp_path).splitlines()[2:]
    status = {r.split("|")[1].strip().strip("`"): r.rstrip(" |").rsplit("|", 1)[1].strip() for r in rows}
    assert status["main_s0"] == "done" and status["A1_paramloss_s0"] == "postponed"
    assert "`train.lr=1e-4`" in run_matrix(tmp_path)                     # overrides are shown as the script spells them


def test_example_io_reads_family_probability_and_parameters(tmp_path):
    import json
    from neurogeom.config import load_config
    from neurogeom.report.numbers import EXAMPLE_REAL, example_io
    params = {"family": "helix", "radius": 0.70001, "axes": [[1.0, 0, 0]], "axis": [1.0, 0.0, 0.0], "probability": 0.98765,
              "objective_normalised": 0.1}
    json.dump([{"expected_fine": ["helix"], "N": 99, "family": "helix", "params": params, "b1_family": "cone"}],
              open(tmp_path / "gallery.json", "w"))
    (tmp_path / "real").mkdir()
    json.dump([{"id": EXAMPLE_REAL, "N": 144, "D": 4096, "top3_explained": 0.55, "family": "helix", "probs": {"helix": 0.7},
                "params": params, "helix_claim_supported": True, "stability": {"fine_majority": "helix", "fine_freq": {"helix": 0.87}, "reps": 200},
                "meta": {"model": "m", "layer": 5, "template": "One month from January is", "expected_fine": ["arc"], "expected_coarse": "1d"}}],
              open(tmp_path / "real" / "real_results.json", "w"))
    out = example_io(tmp_path, load_config("main.yaml"))
    assert "99 points" in out and "B1 says cone" in out and "probability 0.99" in out
    assert '"radius": 0.7' in out and '"axes"' not in out and "objective" not in out   # rounded; redundant frame and internals dropped
    assert "One month from January is" in out and "Literature: **arc**" in out and "helix rule: accepted" in out


def test_helix_turns_are_measured_from_samples_alone():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from neurogeom.report.numbers import helix_turns
    s = np.linspace(0, 2 * np.pi * 2.9, 256)                                   # 2.9 turns, evenly sampled
    curve = np.stack([0.7 * np.cos(s), 0.7 * np.sin(s), 0.15 * s], 1) @ Rotation.from_euler("xyz", [0.4, -1.1, 0.7]).as_matrix().T
    assert abs(helix_turns(curve + [0.3, -0.2, 0.1]) - 2.9) < 0.05             # any axis direction and offset


def test_example_io_compares_the_synthetic_fit_with_the_ground_truth(tmp_path):
    import json
    import numpy as np
    from neurogeom.config import load_config
    from neurogeom.report.numbers import example_io
    s = np.linspace(0, 2 * np.pi * 3, 200)
    gt = np.stack([np.cos(s), np.sin(s), 0.1 * s], 1)
    params = {"family": "helix", "turns": 3.0, "probability": 0.9}
    json.dump([{"expected_fine": ["helix"], "N": 50, "family": "helix", "params": params, "b1_family": "cone",
                "gt_shape": gt.tolist(), "shape": gt.tolist(), "b1_shape": (gt + [0.5, 0, 0]).tolist(),
                "a3_family": "helix", "a3_params": {**params, "turns": 5.0}, "a3_shape": gt.tolist()}], open(tmp_path / "gallery.json", "w"))
    out = example_io(tmp_path, load_config("main.yaml"))
    assert "method 0.000" in out and "A3 (helix) 0.000" in out and "B1 (cone) 0." in out   # Chamfer to the ground truth
    assert "method 3.0, A3 5.0, true curve 3.0" in out                                     # helix turns
    from neurogeom.report.numbers import gallery_macros
    tex = gallery_macros(tmp_path / "gallery.json")                                         # the paper gets the same numbers
    assert r"\newcommand{\galHelixTurnsAthree}{5.0}" in tex and r"\newcommand{\galHelixCDMethod}{0.000}" in tex
    assert r"\newcommand{\galHelixFamBone}{cone}" in tex and r"\newcommand{\galHelixTurnsTrue}{3.0}" in tex


def test_ablation_gallery_is_skipped_without_a3_fits_and_drawn_with_them(tmp_path, monkeypatch):
    import json
    from neurogeom.report import animation
    monkeypatch.setattr(animation, "fig_dir", lambda: tmp_path)
    rec = {"expected_fine": ["line"], "family": "line", "points": [[0, 0, 0], [1, 1, 1]], "gt_shape": [[0, 0, 0], [1, 1, 1]],
           "shape": [[0, 0, 0], [1, 1, 1]]}
    json.dump([rec], open(tmp_path / "g.json", "w"))
    assert animation.fig_gallery_ablation(tmp_path / "g.json") is None            # old gallery.json: no A3 layer
    json.dump([{**rec, "a3_family": "arc", "a3_shape": [[0, 0, 0], [1, 0, 1]]}], open(tmp_path / "g.json", "w"))
    assert animation.fig_gallery_ablation(tmp_path / "g.json").exists()


def test_rotating_gif_has_one_frame_per_step(tmp_path):
    from PIL import Image
    from neurogeom.report.animation import rotating_grid_gif
    draw = lambda ax: ax.scatter([0, 1], [0, 1], [0, 1])
    p = rotating_grid_gif([draw, draw], tmp_path / "a.gif", cols=2, caption="test", frames=3, dpi=30, size=1.5)
    assert Image.open(p).n_frames == 3


def test_overview_figures_render_from_stored_results(tmp_path, monkeypatch):
    import json
    import pytest
    from neurogeom.config import REPO_ROOT, load_config
    from neurogeom.report import overview
    res = REPO_ROOT / "results" / "main_s0"
    if not (res / "analysis.json").exists():
        pytest.skip("needs results/main_s0")
    monkeypatch.setattr(overview, "fig_dir", lambda: tmp_path)              # do not overwrite docs/figures from a test
    out = overview.build_overview(load_config("main.yaml"), json.load(open(res / "analysis.json")),
                                  json.load(open(res / "real" / "real_results.json")), res / "real" / "viz")
    assert [p.name for p in out] == ["fig_architecture.png", "fig_summary_x.png", "fig_poster.png"] and all(p.exists() for p in out)
