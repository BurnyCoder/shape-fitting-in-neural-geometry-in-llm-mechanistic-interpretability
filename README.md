# Fitting geometric shapes to neural geometry

A neural network that looks at the activations of a language model, flattened to a 3D point cloud (the top-3 principal components), and says **which of 13 geometric shapes** it is (arc, helix, sphere, torus, clusters, polytope, PCA "ringing" artifact, ...) together with **the parameters that pin that shape down uniquely**. It is trained **only on computer-generated shapes**. It is tested on held-out synthetic shapes and on **real activations** from GPT-2, Llama-3.1-8B, a grokked modular-addition transformer and toy models of superposition, against classical baselines, random controls and ablations.

**Status:** first trained model (`main_s0`) evaluated with its controls and baselines. Postponed to later stages: trained ablations, more models, and seed and hyperparameter sweeps ([deviations](reports/deviations.md), [run matrix](#run-matrix)).
**Links:** [paper (PDF)](paper/main.pdf) · [interactive explorer](https://burnycoder.github.io/shape-fitting-in-neural-geometry-in-llm-mechanistic-interpretability/) · [model on Hugging Face](https://huggingface.co/BurnyCoder/neurogeom-shape-fitter-main-s0) · [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/fitting-geometric-shapes-to-neural-geometry-6ae635f979b04232274230ee) · [summary of all experiments](reports/summary.md) · [planned runs](reports/planned-runs.md)

**Contents:** [TL;DR](#tldr) · [Paper at a glance](#paper-at-a-glance) · [Motivation](#motivation) · [What this repository does](#what-this-repository-does) · [Novelty](#novelty) · [Highlights](#highlights-generated) · [Better or worse, in plain words](#where-the-method-is-better-or-worse-in-plain-words) · [Concrete examples](#concrete-examples-inputs-and-outputs) · [Results](#results) · [Method](#method) · [Run matrix](#run-matrix) · [What happens when you run it](#what-happens-when-you-run-it) · [Installation and usage](#installation-and-usage) · [Repository layout](#repository-layout) · [Glossary](#glossary) · [To do](#to-do) · [License](#license)

## TL;DR

**In plain words.** Researchers often find that a language model stores a concept as a shape: the twelve months, for example, sit on a circle. People normally decide what the shape is by eye. We trained a small network to make that call automatically, using only made-up shapes. On made-up test shapes it names the right shape far more often than a careful classical method or a classifier on hand-made features, and its fitted shapes are closer to the truth. On real model activations, its rough shape class agrees with the published shapes no more often than always answering "curve" would, and it tends to see spirals in smooth random curves. It works on clean shapes, but it cannot yet replace a careful check on real data.

**For experts.** The model is a Set Transformer (ISAB×2 + PMA) with a 13-way family head and one parameter head per family, using 6D rotations.
- **Training:** on-the-fly synthetic clouds with domain randomization (N, noise, outliers, sampling density, and an R^D embedding followed by PCA). The loss is cross-entropy plus the Chamfer distance to the noise-free ground-truth shape, with smaller residual and auxiliary terms.
- **Inference:** the top-3 families are refined by test-time optimization of a two-sided point–shape distance, and a temperature-calibrated classifier picks the family.
- **Verdicts:**
  - supported: preregistered H1 (macro-F1 against a classical fit + geometric AIC), H2 (Chamfer to ground truth against the same baseline) and H5b (refinement), with Holm-corrected tests and cluster-bootstrap CIs;
  - not supported: H3 (coarse-class agreement with the literature on 12 preregistered real datasets);
  - supported under the mean criterion only: H4 (random controls).

All numbers are in the [generated highlights](#highlights-generated).

## Paper at a glance

![The whole paper in one image: question, synthetic result, real-data result, three classic real clouds and the verdict of every preregistered hypothesis](docs/figures/fig_summary_x.png)

*The paper in one image, for an X/Twitter post. Left: on the synthetic clouds shared by every system, the method names the right family far more often than the baselines. Middle: on real activations, the coarse class agrees with the literature no more often than always answering "curve". Right: the classic circle (months), helix (GPT-2 positions) and polytope (toy model) examples, picked because they are famous, not because of how the fitter did. Every number in the image is read from `results/` by `run.py report`.*

**Every preregistered real dataset with its fitted shape, rotating** so that the 3D structure is visible. A helix seen end-on looks like a circle. To rotate and zoom any cloud yourself, synthetic or real, and to read its class probabilities and canonical parameters, open the [interactive explorer](https://burnycoder.github.io/shape-fitting-in-neural-geometry-in-llm-mechanistic-interpretability/).

![Rotating 3D views of the 12 preregistered real activation clouds with the fitted shapes in red](docs/figures/anim_real.gif)

**The paper as a NeurIPS poster** (24 x 36 in, portrait, as the [NeurIPS poster instructions](https://neurips.cc/Conferences/2025/PosterInstructions) ask; also generated by `run.py report`):

<img src="docs/figures/fig_poster.png" alt="NeurIPS-format poster of the whole paper" width="640">

## Motivation

Interpretability research keeps finding **low-dimensional shapes** in the activations of neural networks:
- circles for weekdays and months ([Engels et al. 2024](https://arxiv.org/abs/2405.14860));
- a helix in GPT-2's positional embeddings ([Yedidia 2023](https://www.lesswrong.com/posts/qvWP3aBDBaqXvPNhS/gpt-2-s-positional-embedding-matrix-is-a-helix));
- a helix-like manifold for character counts ([Gurnee et al. 2025](https://transformer-circuits.pub/2025/linebreaks/index.html));
- a paraboloid for colors, a helix for years, and lines for temperature and age, as labelled in the dataset table of [Bhalla et al. 2026](https://arxiv.org/abs/2604.28119). In their 3D PCA views, temperature and age are bent curves and years a broad cloud;
- circles of token embeddings in grokked modular addition ([Nanda et al. 2023](https://arxiv.org/abs/2301.05217); "clock" in [Zhong et al. 2023](https://arxiv.org/abs/2306.17844));
- uniform polytopes in toy models of superposition ([Elhage et al. 2022](https://transformer-circuits.pub/2022/toy_model/index.html)).

These shapes are usually spotted and fitted **by hand**. The judgement is subjective, and it is exposed to a known artifact. When the similarity between points decays smoothly along a sequence, PCA produces arches and wavy curves even when nothing curved is represented ([Novembre & Stephens 2008](https://doi.org/10.1038/ng.139); [Antognini & Sohl-Dickstein 2018](https://arxiv.org/abs/1806.08805); [Shinn 2023](https://doi.org/10.1073/pnas.2311420120)). In 3D such a curve can look like a helix.

## What this repository does

1. **Shape catalog.** [docs/shape_catalog.md](docs/shape_catalog.md) lists the shapes found empirically so far. Each entry gives the model, layer, method, whether the shape is visible in the top-3 PCs, and a source link.
2. **A learned shape fitter.** It is trained **only on synthetic shapes**. The input is a 3D point cloud: the **top-3 PCA coordinates of activations**. The output is:
   - a **shape family**, one of 13;
   - **parameters that specify the shape uniquely**, after canonicalizing the shape's symmetries;
   - a fit that **passes as close to the input points as possible**, because of a residual loss and test-time refinement.
3. **Evaluation.** The fitter is tested on held-out synthetic data and on **real activations** from GPT-2, Llama-3.1-8B, a grokked modular-addition transformer and toy models of superposition. It is compared with classical baselines, random controls and inference-time ablations (trained ablations are postponed).

The hypotheses, metrics and falsification criteria were preregistered before any training: [reports/preregistration.md](reports/preregistration.md).

### Features
- **One entry point, named phases.** `run.py <phase>` runs check-env, catalog, train, eval-synth, tune-b1-fixed, eval-b1-fixed, gallery, extract-real, eval-real, report, site and publish. Each phase writes a timestamped log to `logs/`.
- **Synthetic generator.**
  - 13 shape families with differentiable dense samplers;
  - label margins between nested families;
  - canonical forms that make the output parameters unique;
  - nuisances: noise, outliers, non-uniform density, and R^D embedding followed by PCA.
- **Fitter.** Set Transformer, followed by test-time refinement and calibrated family selection. `fit_cloud` fits any (N, D) activation matrix ([usage](#fit-your-own-activations)).
- **Baselines and ablations:**
  - B1, a classical fit with geometric AIC;
  - B1-fixed, a post-hoc repair of B1;
  - B2, gradient boosting on hand-made features;
  - B3a–c, trivial baselines;
  - A3 and A5, inference-time ablations;
  - configs for the trained ablations A0–A6.
- **Real activations and controls.**
  - Activations are extracted from GPT-2, Llama-3.1-8B, Pythia-410m, a grokked transformer and toy models of superposition. The prompts are logged, the counting corpus only in part ([data flow](#what-happens-when-you-run-it)).
  - Controls: Gaussian processes, random walks, matched-covariance Gaussians, randomly initialised networks, a memorised grokking checkpoint and a dense toy model.
- **Preregistered statistics.** Cluster-bootstrap CIs, Holm correction, Wilcoxon signed-rank tests, exact binomial CIs and label-permutation tests.
- **Generated reporting.** `run.py report` regenerates, from `results/`, every table, figure, number, LaTeX macro, overview image and animation in this README, `reports/` and the paper.
- **Interactive explorer** on GitHub Pages: rotate any cloud with its fit, and read its probabilities and parameters. Synthetic examples also show the ground truth and, on demand, the classical B1 fit and the no-refinement ablation A3; the header links the overview images and animations.
- **Resumable training.** The full training state is checkpointed every 2,000 steps; resume with `train.resume`.
- **Hugging Face publishing** of the checkpoint, model card, results and logs to one collection.

### Technologies
PyTorch 2.14.1 (pinned, CUDA 13.0 wheels), Hugging Face transformers, NumPy and SciPy, scikit-learn, ripser.py, matplotlib (with Pillow for the GIFs), plotly.js (explorer, loaded from a CDN), uv and pytest.

## Novelty

- **Task.** To our knowledge, no prior work learns shape-type classification plus parameter regression for activation point clouds (paper, Sec. 2). The closest are:
  - hypothesis-driven supervised MDS, which needs concept labels and has no free shape parameters ([Tiblias et al.](https://arxiv.org/abs/2510.01025));
  - manifold fitting with splines through concept centroids, where the shape (closed loop, open curve, sheet) is chosen by hand from the known task structure ([Wurgaft et al. 2026](https://arxiv.org/abs/2605.05115)).
- **Regime.** Deep primitive fitting on CAD point clouds ([SPFN](https://arxiv.org/abs/1811.08988), [ParSeNet](https://arxiv.org/abs/2003.12181), [HPNet](https://arxiv.org/abs/2105.10620)) targets large clouds made of several planes, cylinders and cones. Activation clouds differ in five ways:
  - they hold one shape;
  - they have few points (as few as 7: the weekday means);
  - they are noisy;
  - they include families absent from these methods' vocabularies (helix, torus, PCA ringing);
  - they come from a PCA projection of a much higher-dimensional space.
- **Vocabulary.** The PCA ringing (horseshoe) artifact is a family of its own, so a helix claim has to beat it.
- **Evaluation.** Preregistered, with baselines, random controls, inference ablations and two independent audits ([deviations](reports/deviations.md), [audit of 2026-11-22](reports/reviews/audit-2026-11-22.md)). Positive and negative results are both reported.
- **Not new, reused from the literature:**
  - the Set Transformer ([Lee et al. 2019](https://arxiv.org/abs/1810.00825));
  - 6D rotations ([Zhou et al. 2019](https://arxiv.org/abs/1812.07035));
  - the Chamfer distance ([Fan et al. 2017](https://arxiv.org/abs/1612.00603));
  - domain randomization ([Tobin et al. 2017](https://arxiv.org/abs/1703.06907));
  - temperature scaling ([Guo et al. 2017](https://arxiv.org/abs/1706.04599));
  - geometric AIC ([Kanatani 2004](https://iim.cs.tut.ac.jp/member/kanatani/papers/pamodel2.pdf)).

### Highlights (generated)

<!-- BEGIN:headline -->
- **Synthetic test set (39,000 clouds, 13 families):** the method picks the correct family in 87.9% [86.9, 88.9] of clouds; median Chamfer distance to the ground-truth shape 0.156 (RMS-radius units).
- **Same 3,120 clouds for every system:** method 87.4% [83.7, 90.9], B2 features + boosting 64.5% [59.0, 70.3], B1 classical fit + geometric AIC 52.2% [47.2, 57.5], B1-fixed (post hoc) 54.0% [49.0, 58.7], trivial baselines 7.7-7.9%.
- **H1** (macro-F1 method - B1): 0.3741 [0.3410, 0.4095], Holm p < 1e-16: supported.
- **H2** (median Chamfer method - B1): -0.0554 [-0.0766, -0.0412], Holm p < 1e-16: supported.
- **H5b_refinement** (median Chamfer method - no refinement): -0.0033 [-0.0055, -0.0011], Holm p < 1e-16: supported.
- **Selection rule:** choosing the family by geometric AIC instead of the classifier drops accuracy to 64.6% [63.0, 66.0]. On clouds whose true family is not blob, A5 reaches 70.0% vs the method's 88.1%.
- **Geometric AIC cannot select the blob (post hoc, audit 2026-11-14):** B1 and the A5 G-AIC rule output blob for 0% and 0% of blob clouds (the method: 86%), a structural property of the noise estimate (proof in reports/deviations.md). On the clouds whose true family is not blob, macro-F1 is 0.880 (method) vs 0.561 (B1), difference 0.319 [0.285, 0.356].
- **B1-fixed (post hoc; B1 with per-cloud cluster counts, exact residuals and a blob threshold tau = 0.213 fitted on 780 validation clouds):** accuracy 54.0% [49.0, 58.7]; method - B1-fixed macro-F1 0.338 [0.306, 0.375], median Chamfer -0.0608 [-0.0846, -0.0454]. Against B1, the repairs change macro-F1 by +0.036 [0.011, 0.055] and recover 55% of blob clouds.
- **Calibration:** temperature T = 0.772 (fitted on the validation stream) lowers ECE from 0.044 to 0.022 and NLL from 0.397 to 0.373; the NLL-optimal T on the test set itself is 0.784.
- **H3, real activations:** the coarse shape class (point set / curve / surface / blob; majority label over random 80% subsamples) agrees with the literature on 7/12 preregistered datasets (exact 95% CI 28-85%), label-permutation p = 0.125: not supported. Post hoc, with the full-cloud label instead of the subsample majority: 8/12. For reference (post hoc): always answering the most frequent expected class, curve, agrees on 8/12; the exact family agrees on 1/12 (full cloud: 2/12).
- **H4, controls:** matched-covariance Gaussians are labelled blob 86% of the time (mean over all 17 real datasets, exploratory ones included); ordinal-process controls ringing 60% vs helix 40%: supported (mean criterion); 10/12 preregistered datasets reach 80%. Post hoc: smooth Gaussian processes alone are labelled helix in 80%, random walks in 0%.
- **Helix rule (post hoc, every full-cloud helix fit with held-out folds):** the preregistered two-part rule rejects the helix claim for `C1_gp_0` and accepts it for `R2_grokking_WE`, `R5a_llama_weekdays`, `R5b_llama_months`, `R5b_llama_months_means`, all of which are expected to be non-helix shapes, so the rule is necessary, not sufficient.
- **Error bars:** 95% cluster bootstrap over generator chunks of 25 clouds (audit 2026-11-14), because clouds generated together share N and the R^D-embedding draw.
- **Audit 2026-11-22 (post hoc):** (i) resampling chunks within their family x N-bin x noise-bin stratum, as the test design fixes them, gives narrower full-test-set CIs (method accuracy [87.4, 88.3], median Chamfer [0.1540, 0.1580], H5b [-0.0048, -0.0020]), so the reported cluster-bootstrap CIs are conservative. (ii) By the true family's dimension, refinement changes the median Chamfer distance by -0.0088 [-0.0176, -0.0010] (point sets), -0.0112 [-0.0143, -0.0079] (curves), -0.0100 [-0.0117, -0.0081] (surfaces), +0.0331 [0.0252, 0.0434] (blobs). (iii) The Chamfer metric has a grid floor: an evaluation sampling against a 16x denser sampling of the same shape scores at most 0.010 for curves but 0.090-0.101 for surfaces, and two equivalent parameterisations of a cone, sphere or torus score up to 0.081.
<!-- END:headline -->

### Where the method is better or worse, in plain words
- **Where the method is better.** On computer-generated shapes it names the right shape far more often than the classical approach of fitting every shape and picking one by geometric AIC, or a classifier on hand-made features. Its fitted shapes are also closer to the true ones.
  - Against the classical approach, the gap grows with the number of points; against the feature classifier, it is largest for the smallest clouds ([accuracy by N](docs/figures/fig_by_n.png)).
  - The classical approach loses largely at *choosing* the family. Part of that is a defect found in an independent audit: its selection rule (geometric AIC with the noise estimated from the best surface) can never answer "blob". A repaired version (B1-fixed) does only slightly better than the original, so the method's advantage does not come from that defect.
  - Test-time refinement makes the shape hug the points more tightly, but never changes which family is chosen.
- **Where it is worse or fails.** On real activations its coarse shape class agrees with the literature on a little over half of the preregistered datasets. That is not more often than a label-permutation null, nor than always answering "curve". The exact shape family rarely matches (H3 line in the highlights). Inspecting the clouds afterwards suggests causes (not tested):
  - shapes outside its 13 families, such as GPT-2's spiral of positions, which it calls a sphere;
  - clouds whose top 3 principal components hold only a fraction of the variance (years);
  - clouds unlike any training shape (age, true/false statements);
  - an unstable label on a tiny cloud (the 8-feature toy model);
  - at the level of the exact family, more than 6 separate groups (weekdays, months), which it threads with a helix.
- **A correct family does not guarantee correct parameters.** In the synthetic helix example [below](#concrete-examples-inputs-and-outputs), the family is right but the fitted helix winds far more often than the true one, and its distance to the true shape is no better than B1's wrong family. On the test set, only the axis direction and the scale of correctly classified clouds are compared with the ground truth; other parameter errors, such as the number of turns, are not measured yet.
- **Controls.** Random Gaussian clouds are mostly called blobs, but much less often when the cloud is tiny (toy models, per-concept means; "Matched-Gaussian" column below). Random walks are correctly called PCA "ringing" artifacts. Smooth random processes, however, are often mistaken for helices (H4 in the highlights).
  - The preregistered held-out check rejects the helix fit on the one such draw it was run on (`C1_gp_0`; the other draws got only the full-cloud fit).
  - Yet the same check accepts helix fits on clouds the literature describes as circles: grokked embeddings, weekdays and months.
  - A helix label therefore needs that check and more: a test against circles and against clusters.

## Concrete examples: inputs and outputs

What the fitter receives and what it returns. The first example has a known ground truth, and its output is compared with it below the parameters. The second is the months cloud of [Engels et al. 2024](https://arxiv.org/abs/2405.14860), which the literature describes as a circle (an arc closed into a full circle). Both are generated from `results/`.

<!-- BEGIN:example_io -->
**Synthetic cloud (ground truth known).** Input: the first `helix` test cloud of the gallery cell (N in 65-256, relative noise 0.02-0.06): 229 points in 3D. Output: **helix** with probability 0.99 (true family: helix; the classical baseline B1 says cone). Canonical parameters in PCA coordinates (RMS radius 1):

```json
{
  "family": "helix",
  "center": [0.176, -0.005, 0.001],
  "radius": 0.7,
  "pitch": -0.192,
  "turns": 13.664,
  "axis": [0.945, -0.29, 0.152],
  "phase_axis": [-0.324, -0.895, 0.307],
  "handedness": "left",
  "height": 2.627,
  "probability": 0.987,
  "top_probs": {"helix": 0.987, "paraboloid": 0.002, "torus": 0.002}
}
```

Against the ground truth (Chamfer distance to the true shape, from the stored dense samples): method 0.345, no-refinement ablation A3 (helix) 0.353, B1 (cone) 0.315. Helix turns: method 13.7, A3 13.7, true curve 2.8 (counted from its stored samples by `helix_turns` in `report/numbers.py`).

**Real activations.** Input: `R5b_llama_months`, meta-llama/Llama-3.1-8B layer 5, Engels et al. template, hidden state at the month token; prompts like "Let's do some calendar math. One month from January is" (144 prompts x 4096 dims; the top-3 PCs hold 55% of the variance). Literature: **arc** (1d). Output: **helix** with probability 0.70; subsample majority helix (87% of 200 refits); preregistered helix rule: accepted. Canonical parameters:

```json
{
  "family": "helix",
  "center": [0.239, 0.192, -0.029],
  "radius": 1.257,
  "pitch": -0.248,
  "turns": 7.332,
  "axis": [0.117, -0.03, 0.993],
  "phase_axis": [0.245, -0.968, -0.059],
  "handedness": "left",
  "height": 1.815,
  "probability": 0.703,
  "top_probs": {"helix": 0.703, "polytope": 0.211, "clusters": 0.068}
}
```
<!-- END:example_io -->

**Synthetic examples with known ground truth**: one test cloud per family, the method against the classical baseline B1. These are the first test sample of each family in one fixed cell (N 65–256, relative noise 0.02–0.06), not picked by outcome.

![Synthetic test clouds with the fitted shapes of the method and of the classical baseline](docs/figures/fig_gallery_synth.png)

The same 13 clouds, rotating (black: input points; green: ground truth; blue: method; orange: B1):

![Rotating 3D views of the synthetic gallery: input points, ground truth, method fit and classical fit](docs/figures/anim_synth.gif)

**The same 13 clouds: the method against its ablation A3, the network's output without test-time refinement** (preregistered H5b: on average, refinement brings the fitted shape closer to the ground truth; for the helix, the Chamfer distances of both fits are in the example block above). Black: input points; green: ground truth; blue: method; purple: A3.

![Synthetic gallery clouds with the method's fit and the fit of the no-refinement ablation A3](docs/figures/fig_gallery_ablation.png)

**Real activations**: every real dataset except the per-concept means, with the full-cloud fit in red.

![Real activation clouds and the fitted shapes](docs/figures/fig_real.png)

## Results

Every number and figure in this section is generated by `uv run python run.py report --config main.yaml` from `results/`. Text between the `BEGIN`/`END` markers is overwritten by that command.

### Synthetic test set: method vs. baselines, controls and ablations

The method is compared with:
- baselines: B1, B1-fixed, B2, and the trivial B3a–c;
- inference ablations: A3 (no refinement) and A5 (a different selection rule).

All terms are defined in the [glossary](#glossary). Rows marked "baseline subset" use the same clouds as the baselines (column n).

<!-- BEGIN:results_table -->
| System | n | Fine accuracy [95% CI] | Macro-F1 [95% CI] | Coarse accuracy | Superset-OK accuracy | Median Chamfer to GT [95% CI] | Mean residual | Median axis error (deg) |
|---|---|---|---|---|---|---|---|---|
| Method (network + refinement) | 39000 | 87.9% [86.9, 88.9] | 0.879 [0.869, 0.889] | 92.7% | 88.4% | 0.156 [0.148, 0.164] | 0.105 | 1.1 |
| Method, baseline subset | 3120 | 87.4% [83.7, 90.9] | 0.873 [0.829, 0.904] | 92.3% | 87.9% | 0.154 [0.133, 0.180] | 0.106 | 1.0 |
| A3: no refinement | 39000 | 87.9% [86.9, 88.9] | 0.879 [0.869, 0.889] | 92.7% | 88.4% | 0.159 [0.152, 0.167] | 0.120 | 1.5 |
| A5: G-AIC selection | 39000 | 64.6% [63.0, 66.0] | 0.627 [0.616, 0.637] | 77.5% | 68.8% | 0.182 [0.173, 0.192] | 0.108 | 0.8 |
| A5: hybrid selection | 39000 | 85.6% [84.4, 86.8] | 0.858 [0.846, 0.869] | 91.1% | 86.6% | 0.157 [0.149, 0.165] | 0.103 | 1.1 |
| B1: classical fit + G-AIC | 3120 | 52.2% [47.2, 57.5] | 0.499 [0.453, 0.533] | 70.7% | 58.1% | 0.209 [0.183, 0.249] | 0.117 | 0.7 |
| B1-fixed: repaired classical fit (post hoc) | 3120 | 54.0% [49.0, 58.7] | 0.535 [0.486, 0.571] | 70.2% | 59.7% | 0.215 [0.190, 0.253] | 0.098 | 0.9 |
| B2: features + boosting | 3120 | 64.5% [59.0, 70.3] | 0.645 [0.582, 0.691] | 85.1% | 68.0% | 0.237 [0.194, 0.300] | 0.120 | 1.1 |
| B3a: always blob | 3120 | 7.7% [3.8, 12.2] | 0.011 [0.006, 0.017] | 7.7% | 7.7% | 0.543 [0.524, 0.573] | 0.120 | 11.7 |
| B3b: always arc (B1 arc fit) | 3120 | 7.7% [3.8, 12.2] | 0.011 [0.006, 0.017] | 38.5% | 7.7% | 0.545 [0.521, 0.570] | 0.276 | 0.5 |
| B3c: random shape | 3120 | 7.9% [7.0, 8.9] | 0.079 [0.068, 0.087] | 32.9% | 10.9% | 1.116 [1.074, 1.159] | 0.589 | 58.3 |
<!-- END:results_table -->

![systems](docs/figures/fig_systems.png)
![accuracy by N](docs/figures/fig_by_n.png)
![accuracy by noise](docs/figures/fig_by_noise.png)

**Which families get confused, and is the confidence honest?** Left: the method's row-normalised confusion matrix on the full synthetic test set. Right: the reliability diagram after temperature scaling; a perfectly calibrated model lies on the diagonal.

<img src="docs/figures/fig_confusion.png" alt="Confusion matrix of the method on the synthetic test set" width="49%"> <img src="docs/figures/fig_reliability.png" alt="Reliability diagram of the method after temperature scaling" width="45%">

**Training curves** of `main_s0`. Left: the training loss, total and geometric terms (thin: raw; thick: running mean). Right: validation family accuracy, and the validation Chamfer distance of the true family's parameter head, on the fixed `val` stream. Training stopped at the 110-minute wall-clock cap, before the end of the planned schedule ([models table](reports/summary.md#models-trained)).

![Training loss and validation curves of main_s0](docs/figures/fig_training.png)

### Real activations

<!-- BEGIN:real_table -->
| Dataset | Model / layer | N x D | Top-3 var. | Expected (coarse / fine) | Fit (full cloud) | p(fit) | Subsample majority (freq.) | Held-out resid. method / B1 / helix / ringing | Matched-Gaussian -> blob | Flags |
|---|---|---|---|---|---|---|---|---|---|---|
| `C1_gp_0` (prereg) | RBF Gaussian process over an ordinal index, length scale... / - | 200 x 768 | 99% | 1d / ringing | **helix** | 0.72 | ringing (58%) | 0.075 / 0.025 / 0.075 / 0.025 | 100% | - |
| `C1_walk_0` (prereg) | Gaussian random walk, 200 steps in R^768 / - | 200 x 768 | 83% | 1d / ringing | **ringing** | 0.99 | ringing (100%) | 0.030 / 0.030 / 0.082 / 0.030 | 100% | - |
| `C3_gpt2_wpos_init` (prereg) | GPT-2 initialisation N(0, 0.02^2) of W_pos / - | 1023 x 768 | 1% | 3d / blob | **blob** | 0.93 | blob (100%) | 0.235 / 0.553 / 0.326 / 0.504 | 100% | gap<1.5 |
| `C3_grokking_WE_init` (prereg) | 1-layer transformer trained on (a+b) mod 113 (Nanda et... / - | 113 x 128 | 9% | 3d / blob | **blob** | 0.95 | blob (100%) | 0.238 / 0.577 / 0.347 / 0.554 | 100% | gap<1.5 |
| `C3_grokking_WE_memorised` | 1-layer transformer trained on (a+b) mod 113 (Nanda et... / - | 113 x 128 | 15% | - / - | **blob** | 0.97 | blob (100%) | 0.236 / 0.501 / 0.326 / 0.542 | 100% | gap<1.5 |
| `C3_llama_counting_init` (prereg) | meta-llama/Llama-3.1-8B (random init) / 5 | 150 x 4096 | 14% | 3d / blob | **clusters** | 0.96 | clusters (98%) | 0.426 / 0.356 / 0.213 / 0.260 | 100% | gap<1.5, OOD |
| `C3_llama_months_init` (prereg) | meta-llama/Llama-3.1-8B (random init) / 5 | 144 x 4096 | 19% | 3d / blob | **clusters** | 0.93 | clusters (82%) | 0.395 / 0.224 / 0.228 / 0.393 | 100% | gap<1.5, OOD |
| `C3_llama_weekdays_init` (prereg) | meta-llama/Llama-3.1-8B (random init) / 5 | 49 x 4096 | 34% | 3d / blob | **polytope** | 0.72 | clusters (70%) | 0.389 / 0.123 / 0.125 / 0.175 | 100% | gap<1.5, OOD |
| `C3_tms_dense` | toy model, n=6, m=3, dense features (S=0) / - | 5 x 3 | 100% | - / - | **polytope** | 0.57 | polytope (100%) | 0.966 / 0.401 / 0.248 / 0.916 | 20% | - |
| `R1_gpt2_wpos` (prereg) | gpt2 / embedding | 1023 x 768 | 91% | 1d / helix | **sphere** | 0.65 | sphere (74%) | 0.069 / 0.068 / 0.130 / 0.383 | 100% | - |
| `R2_grokking_WE` (prereg) | 1-layer transformer trained on (a+b) mod 113 (Nanda et... / - | 113 x 128 | 32% | 1d / arc, ellipse | **helix** | 0.51 | helix (43%) | 0.185 / 0.299 / 0.191 / 0.494 | 100% | gap<1.5 |
| `R3_tms_n20` | toy model of superposition, n=20, m=3, sparsity=0.99 / - | 20 x 3 | 100% | 0d / polytope, clusters | **sphere** | 0.84 | sphere (78%) | 0.230 / 0.216 / 0.242 / 0.572 | 95% | - |
| `R3_tms_n6` (prereg) | toy model of superposition, n=6, m=3, sparsity=0.95 / - | 6 x 3 | 100% | 0d / polytope, clusters | **polytope** | 1.00 | polytope (100%) | 0.447 / 0.002 / 0.215 / 1.129 | 25% | - |
| `R3_tms_n8` (prereg) | toy model of superposition, n=8, m=3, sparsity=0.97 / - | 8 x 3 | 100% | 0d / polytope, clusters | **polytope** | 1.00 | sphere (56%) | 0.854 / 0.058 / 0.284 / 0.936 | 55% | - |
| `R4_llama_counting` (prereg) | meta-llama/Llama-3.1-8B / 5 | 150 x 4096 | 69% | 1d / helix | **ringing** | 0.74 | ringing (92%) | 0.094 / 0.257 / 0.133 / 0.094 | 100% | - |
| `R4b_pythia_counting` | EleutherAI/pythia-410m / 6 | 150 x 1024 | 75% | 1d / helix | **ringing** | 0.86 | ringing (100%) | 0.080 / 0.219 / 0.138 / 0.079 | 100% | - |
| `R5a_llama_weekdays` (prereg) | meta-llama/Llama-3.1-8B / 5 | 49 x 4096 | 66% | 1d / arc | **helix** | 0.83 | helix (58%) | 0.077 / 0.075 / 0.077 / 0.123 | 100% | gap<1.5 |
| `R5a_llama_weekdays_means` | meta-llama/Llama-3.1-8B / 5 | 7 x 4096 | 78% | 1d / arc | **sphere** | 0.40 | helix (74%) | 0.225 / 0.524 / 0.131 / 0.364 | 20% | gap<1.5 |
| `R5b_llama_months` (prereg) | meta-llama/Llama-3.1-8B / 5 | 144 x 4096 | 55% | 1d / arc | **helix** | 0.70 | helix (87%) | 0.078 / 0.086 / 0.078 / 0.312 | 100% | gap<1.5 |
| `R5b_llama_months_means` | meta-llama/Llama-3.1-8B / 5 | 12 x 4096 | 60% | 1d / arc | **helix** | 0.40 | helix (51%) | 0.230 / 0.215 / 0.136 / 0.492 | 60% | gap<1.5 |
| `R5c_llama_days_time` | meta-llama/Llama-3.1-8B / 19 | 336 x 4096 | 58% | 1d / arc | **ringing** | 0.83 | ringing (86%) | 0.163 / 0.106 / 0.109 / 0.163 | 100% | gap<1.5 |
| `R6_llama_years` (prereg) | meta-llama/Llama-3.1-8B / 19 | 199 x 4096 | 25% | 1d / helix | **cone** | 0.34 | paraboloid (62%) | 0.190 / 0.292 / 0.247 / 0.349 | 100% | gap<1.5 |
| `R7_llama_colors` (prereg) | meta-llama/Llama-3.1-8B / 19 | 900 x 4096 | 66% | 2d / paraboloid | **cone** | 0.79 | cone (83%) | 0.171 / 0.260 / 0.213 / 0.397 | 100% | gap<1.5 |
| `R8a_llama_temperature` (prereg) | meta-llama/Llama-3.1-8B / 19 | 150 x 4096 | 90% | 1d / line | **ringing** | 0.98 | ringing (100%) | 0.127 / 0.095 / 0.127 / 0.127 | 100% | - |
| `R8b_llama_age` (prereg) | meta-llama/Llama-3.1-8B / 19 | 99 x 4096 | 85% | 1d / line | **clusters** | 0.61 | clusters (96%) | 0.339 / 0.129 / 0.149 / 0.289 | 100% | OOD |
| `R9_llama_truth_cities` (prereg) | meta-llama/Llama-3.1-8B / 12 | 1496 x 4096 | 53% | 0d / clusters | **ringing** | 0.82 | ringing (100%) | 0.313 / 0.352 / 0.198 / 0.313 | 100% | OOD |
<!-- END:real_table -->

![controls: ordinal processes, randomly initialised networks and trained control checkpoints](docs/figures/fig_controls.png)

What the real-data results mean, and why each failure happens, is in [exp02's learnings](reports/exp02_real_activations.md#learnings).

### Preregistered hypotheses

<!-- BEGIN:hypotheses_table -->
| Hypothesis | Comparison | Estimate [95% CI] | p (Holm) | n | Verdict |
|---|---|---|---|---|---|
| H1 | macro-F1(method) - macro-F1(B1) | 0.3741 [0.3410, 0.4095] | < 1e-16 | 3120 | supported |
| H2 | median Chamfer(method) - median Chamfer(B1) | -0.0554 [-0.0766, -0.0412] | < 1e-16 | 3120 | supported |
| H5b_refinement | median Chamfer(method) - median Chamfer(no refinement) | -0.0033 [-0.0055, -0.0011] | < 1e-16 | 39000 | supported |
| H1, post hoc | macro-F1(method) - macro-F1(B1), clouds whose true family is not blob | 0.3191 [0.2848, 0.3560] | - | 2880 | method better |
| H1, post hoc | macro-F1(method) - macro-F1(B1-fixed) | 0.3381 [0.3062, 0.3746] | - | 3120 | method better |
| H2, post hoc | median Chamfer(method) - median Chamfer(B1-fixed) | -0.0608 [-0.0846, -0.0454] | < 1e-16 (unadjusted) | 3120 | method better |
| H3 | Coarse-label agreement (subsample majority) with literature on preregistered real datasets | 7/12 = 58% [28, 85] (exact binomial); post hoc: constant 'curve' 8/12, exact family 1/12 | perm. p = 0.125 | 12 | not supported |
| H4 | Controls: matched Gaussians -> blob (mean over 17 real datasets); ordinal processes -> ringing (not helix) | blob rate 86%; ringing 60% vs helix 40% | - | - | supported (mean criterion); 10/12 preregistered datasets reach 80% |
<!-- END:hypotheses_table -->

More detail: [reports/summary.md](reports/summary.md), [exp01 (synthetic)](reports/exp01_synthetic.md), [exp02 (real activations)](reports/exp02_real_activations.md), [deviations from the preregistration](reports/deviations.md).

## Method

### Architecture

![Architecture of the shape fitter: PCA preprocessing, Set Transformer encoder, type and parameter heads, test-time refinement, calibrated selection; training branch with the synthetic generator and the loss](docs/figures/fig_architecture.png)

The same pipeline as a graph:

```mermaid
flowchart LR
    A["activations<br/>(N x D)"] --> P["PCA to 3D<br/>centre, top-3 PCs,<br/>skewness signs, RMS = 1"]
    S["synthetic shape<br/>13 families + nuisances"] --> P
    P --> E["Set Transformer<br/>ISAB x2 + PMA"]
    E --> T["type head<br/>13-way softmax"]
    E --> H["13 parameter heads<br/>centre, 6D rotation, extents"]
    T --> K["top-3 families"]
    H --> K
    K --> R["refinement<br/>300 Adam steps on<br/>points->shape + 0.25 shape->points"]
    R --> C["selection<br/>calibrated classifier"]
    C --> O["family + canonical parameters<br/>in PCA coordinates"]
    S -. "training loss: CE + Chamfer to GT shape<br/>+ residual + aux" .-> E
```

### The 13 shape families

| Family | Unique parameters | Empirical anchor (see catalog) |
|---|---|---|
| `blob` | Gaussian: center, axes, σ1≥σ2≥σ3 | Null class for controls |
| `clusters` | k = 2..6 centroids sorted by PC1, spread | True vs. false statements separating in the top-2 PCs ([Marks & Tegmark](https://arxiv.org/abs/2310.06824)) |
| `polytope` | Template (regular triangle, square, pentagon, tetrahedron, octahedron, or the uniform square antiprism), center, circumradius, vertices sorted by PC1 | Uniform polytopes of features in superposition ([Elhage et al.](https://transformer-circuits.pub/2022/toy_model/index.html)) |
| `line` | Endpoints | Temperature, age: Table 1 labels of [Bhalla et al.](https://arxiv.org/abs/2604.28119), whose PCA views show bent curves |
| `arc` | Center, normal, radius, extent (closed circle when the extent is 2π) | Days, months ([Engels et al.](https://arxiv.org/abs/2405.14860)), grokked embeddings ([Nanda et al.](https://arxiv.org/abs/2301.05217)) |
| `ellipse` | Center, normal, major axis, a ≥ b | A linearly distorted circle; no separate empirical anchor |
| `helix` | Axis, radius, signed pitch, turns, phase | GPT-2 W_pos ([Yedidia](https://www.lesswrong.com/posts/qvWP3aBDBaqXvPNhS/gpt-2-s-positional-embedding-matrix-is-a-helix)), counting ([Gurnee et al.](https://transformer-circuits.pub/2025/linebreaks/index.html)), years ([Bhalla et al.](https://arxiv.org/abs/2604.28119)) |
| `ringing` | c + Σₖ aₖ cos(kπs) eₖ | The PCA horseshoe artifact, a confounder ([Novembre & Stephens 2008](https://doi.org/10.1038/ng.139)) |
| `disc` | Filled ellipse | "Pizza" algorithm in modular addition: averaged pair embeddings lie inside the embedding circle, on lines through its centre ([Zhong et al.](https://arxiv.org/abs/2306.17844)); that they fill a disc is our reading |
| `sphere` | Center, radius, pole, cap angle | Cities ([Tiblias et al.](https://arxiv.org/abs/2510.01025)); sky positions, mostly in PCs 2–4 rather than cleanly the top 3 ([Berdnikov & Liokumovich](https://arxiv.org/abs/2607.27092)) |
| `paraboloid` | Frame, κ1 ≥ \|κ2\|, patch radius (bowl, saddle or trough) | Colors ([Bhalla et al.](https://arxiv.org/abs/2604.28119)) |
| `cone` | Frustum: axis, bottom and top radius, height (covers cylinders) | The "narrow cone" of anisotropic embeddings, a high-dimensional statement rather than a fitted cone surface ([Ethayarajh 2019](https://arxiv.org/abs/1909.00512)) |
| `torus` | Center, axis, R, r | Grid cells ([Gardner et al. 2022](https://doi.org/10.1038/s41586-021-04268-7)), modular addition ([Moisescu-Pareja et al.](https://arxiv.org/abs/2512.25060)) |

### Method (short version)
1. **Preprocessing.** Synthetic and real clouds go through exactly the same steps:
   - center the points;
   - project onto the top-3 principal components;
   - set the sign of each axis by its skewness;
   - for 3D input, force a right-handed frame;
   - scale to RMS radius 1, **without whitening**.

   Code: [`geometry/preprocess.py`](src/neurogeom/geometry/preprocess.py).
2. **Synthetic data, generated on the fly.** For each shape family we sample ground-truth parameters, with label margins so that nested families are not ambiguous. Then we sample 5–1024 points with these perturbations:
   - noise, anisotropic in 30% of samples;
   - non-uniform density along curves and surfaces;
   - 0–10% outliers in 30% of samples;
   - with probability 0.25 per family batch, embedding into R^D (D ∈ {16, 64, 256}) with noise in every dimension, followed by PCA back to 3D, which mimics activations.

   Train, validation and test sets come from disjoint seed streams. Code: [`data/synth.py`](src/neurogeom/data/synth.py).
3. **Model.** A Set Transformer encoder (ISAB×2 + PMA; [Lee et al. 2019](https://arxiv.org/abs/1810.00825), adapted from the MIT-licensed [reference code](https://github.com/juho-lee/set_transformer)) feeds:
   - a 13-way type head;
   - one parameter head per family, using 6D rotations ([Zhou et al. 2019](https://arxiv.org/abs/1812.07035)).
4. **Loss.** Five terms:
   - cross-entropy on the family;
   - the **Chamfer distance between the predicted shape and the noise-free ground-truth shape**;
   - a residual from the input points to the predicted shape;
   - a small cross-entropy on the cluster count and polytope template;
   - annealed auxiliary axis and scale terms.

   Chamfer compares point sets, so it is invariant to every parameter symmetry.
5. **Inference.** Take the top-3 families. Refine each with test-time optimization of a two-sided point–shape distance. Pick the family with a calibrated classifier, or with geometric AIC ([Kanatani](https://iim.cs.tut.ac.jp/member/kanatani/papers/pamodel2.pdf)) as an ablation. Finally, map the result back to PCA coordinates and canonicalize.
6. **Training setup.**
   - AdamW with learning rate 3e-4 and weight decay 1e-4;
   - a 2k-step warmup, then a cosine schedule planned over 25k steps;
   - batches capped by a token budget (batch × N);
   - bf16 autocast in the encoder, geometry in fp32;
   - a 110-minute wall-clock cap on one 8 GB laptop GPU.

   Every value, with the reason it was chosen: [docs/methodology.md §6](docs/methodology.md#6-model-and-training-hyperparameters).
7. **Evaluation protocol.**
   - A fixed test set drawn from its own seed stream and stratified by family × N bin × noise bin; the baselines run on a fixed subset of it.
   - 95% cluster-bootstrap CIs over generator chunks.
   - Holm correction across the preregistered comparisons.
   - Real-data agreement with the literature uses the majority label over 200 random 80% subsamples, an exact binomial CI and a label-permutation null.

   Details: [docs/methodology.md §9](docs/methodology.md#9-statistics).

## Run matrix

Every completed and planned run, with its exact configuration. The table is generated by `run.py report` from `configs/*.yaml` and the loops of `scripts/sweep.sh`, and a run counts as done when its results exist. Runs differ only in the columns shown. Every run evaluates the method on the same fixed test clouds (the evaluation data seed is fixed), so all runs are paired with each other and with `main_s0`. The same table, with why each run exists, is in [reports/planned-runs.md](reports/planned-runs.md).

<!-- BEGIN:run_matrix -->
| Run | Stage | What it tests | Config + overrides | Encoder | Training objective | Data | Seed | Steps | Time cap (min) | Evaluation | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `main_s0` | 2: first model | the method as preregistered (H1-H4, H5b) | `main.yaml` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 0 | 25,000 | 110 | full synthetic test set, baselines B1-B3, A3/A5, real activations and controls | done |
| `A0_reference_s0` | 3: trained ablations | matched reference for A1/A2/A4/A6 (shorter budget) | `ablation_A0_reference.yaml` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix (short budget) | 0 | 12,000 | 60 | method only, 100 test clouds per family x N x noise cell | postponed |
| `A1_paramloss_s0` | 3: trained ablations | H5a: parameter-space loss instead of Chamfer | `ablation_A1_paramloss.yaml` | Set Transformer | CE + parameter-space loss | full synthetic mix (short budget) | 0 | 12,000 | 60 | method only, 100 test clouds per family x N x noise cell | postponed |
| `A2_noresidual_s0` | 3: trained ablations | the residual term of the training loss | `ablation_A2_noresidual.yaml` | Set Transformer | CE + Chamfer + aux (no residual) | full synthetic mix (short budget) | 0 | 12,000 | 60 | method only, 100 test clouds per family x N x noise cell | postponed |
| `A4_deepsets_s0` | 3: trained ablations | the encoder: DeepSets instead of Set Transformer | `ablation_A4_deepsets.yaml` | DeepSets | CE + Chamfer + residual + aux | full synthetic mix (short budget) | 0 | 12,000 | 60 | method only, 100 test clouds per family x N x noise cell | postponed |
| `A6_noembed_s0` | 3: trained ablations | the R^D-embedding augmentation | `ablation_A6_noembed.yaml` | Set Transformer | CE + Chamfer + residual + aux | no R^D embedding (short budget) | 0 | 12,000 | 60 | method only, 100 test clouds per family x N x noise cell | postponed |
| `main_s1` | 4: sensitivity | seed variance | `main.yaml` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 1 | 25,000 | 110 | method only, 100 test clouds per family x N x noise cell | postponed |
| `main_s2` | 4: sensitivity | seed variance | `main.yaml` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 2 | 25,000 | 110 | method only, 100 test clouds per family x N x noise cell | postponed |
| `H_lr1e-4_s0` | 4: sensitivity | learning rate 1e-4 (compared with A0) | `ablation_A0_reference.yaml` + `train.lr=1e-4` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix (short budget) | 0 | 12,000 | 60 | method only, 100 test clouds per family x N x noise cell | postponed |
| `H_lr1e-3_s0` | 4: sensitivity | learning rate 1e-3 (compared with A0) | `ablation_A0_reference.yaml` + `train.lr=1e-3` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix (short budget) | 0 | 12,000 | 60 | method only, 100 test clouds per family x N x noise cell | postponed |
| `H_refine_steps100_main_s0` | 4: sensitivity | inference setting refine_steps = 100 | `main.yaml` + `infer.refine_steps=100` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 0 | - | - | method only, 100 test clouds per family x N x noise cell, main_s0 weights | postponed |
| `H_refine_steps600_main_s0` | 4: sensitivity | inference setting refine_steps = 600 | `main.yaml` + `infer.refine_steps=600` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 0 | - | - | method only, 100 test clouds per family x N x noise cell, main_s0 weights | postponed |
| `H_refine_back_weight0.1_main_s0` | 4: sensitivity | inference setting refine_back_weight = 0.1 | `main.yaml` + `infer.refine_back_weight=0.1` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 0 | - | - | method only, 100 test clouds per family x N x noise cell, main_s0 weights | postponed |
| `H_refine_back_weight0.5_main_s0` | 4: sensitivity | inference setting refine_back_weight = 0.5 | `main.yaml` + `infer.refine_back_weight=0.5` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 0 | - | - | method only, 100 test clouds per family x N x noise cell, main_s0 weights | postponed |
| `H_top_k1_main_s0` | 4: sensitivity | inference setting top_k = 1 | `main.yaml` + `infer.top_k=1` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 0 | - | - | method only, 100 test clouds per family x N x noise cell, main_s0 weights | postponed |
| `H_top_k5_main_s0` | 4: sensitivity | inference setting top_k = 5 | `main.yaml` + `infer.top_k=5` | Set Transformer | CE + Chamfer + residual + aux | full synthetic mix | 0 | - | - | method only, 100 test clouds per family x N x noise cell, main_s0 weights | postponed |
<!-- END:run_matrix -->

## What happens when you run it

```text
run.py <phase>
  check-env     torch / CUDA / GPU sanity check
  catalog       catalog.yaml -> docs/shape_catalog.md, paper/generated/catalog_table.tex
  train         on-the-fly synthetic batches -> checkpoints/<run>/final.pt (+ last.pt), results/<run>/train/{curve,summary}.json
  eval-synth    fixed test set (seed stream "test") -> method vs. baselines vs. ablations -> results/<run>/synth/
  tune-b1-fixed post hoc: fits B1-fixed's blob threshold on 780 validation clouds -> results/<run>/synth/b1_fixed_tau.json
  eval-b1-fixed post hoc: B1-fixed on the 3,120-cloud baseline subset (resumable per cell) -> B1_fixed rows in per_sample.csv
  gallery       one synthetic example per family, method vs. classical fit vs. no-refinement ablation vs. ground truth -> docs/figures/fig_gallery_synth.png, results/<run>/gallery.json
  extract-real  real activations (GPT-2 W_pos, grokked model, toy models, Llama-3.1-8B prompts) -> data_cache/real/*.npz
  eval-real     top-3 PCA -> fitter (+ subsampling stability, held-out residual, controls) -> results/<run>/real/
  report        regenerates every table, figure, overview image, animation and number in README / reports / paper from results/
                (except the gallery figure and the catalog table)
  site          GitHub Pages explorer -> docs/index.html + docs/data/*.json
  publish       uploads checkpoint, model card, results, run logs and paper to Hugging Face and adds them to the collection
```

Each phase writes a timestamped log to `logs/`. `run.py all` runs every phase except `publish`, in the order above. `train` refuses to start unless `reports/preregistration.md` is committed.

Data flow for one run:
1. **Training.** `train` draws fresh synthetic clouds every step. All 13 families are generated, perturbed, sometimes embedded in R^D, then PCA-normalized. The Set Transformer learns to classify them and regress their parameters, and the result is saved to `checkpoints/<run>/final.pt`.
2. **Synthetic evaluation.**
   - `eval-synth` first fits a temperature on the validation stream.
   - It then fits every cloud of the fixed test set with the method and its inference ablations (A3, A5), and a fixed 3,120-cloud subset with the baselines (B1–B3).
   - It writes one row per cloud and system to `results/<run>/synth/per_sample.csv`.
   - The post-hoc `tune-b1-fixed` and `eval-b1-fixed` phases add the repaired classical baseline to the same file.
   - `gallery` fits one test cloud per family with the method, its no-refinement ablation A3 and B1, and stores the points, the ground truth and the three fits in `results/<run>/gallery.json`.
3. **Activation extraction.** `extract-real` runs the models on the prompts and logs them (in full, except the counting corpus: the first 200 characters per document for Llama, none for the exploratory Pythia run). It stores one activation matrix per dataset in `data_cache/real/` and also builds the control clouds.
4. **Real-data evaluation.** `eval-real` projects each matrix to its top-3 PCs and fits it.
   - For every dataset except 18 of the 20 ordinal-process controls (full-cloud fit only), it also runs 200 subsample refits, 5 held-out folds and 20 matched-Gaussian controls.
   - It writes `results/<run>/real/real_results.json`.
5. **Reporting.** `report` computes the preregistered statistics (cluster-bootstrap CIs over generator chunks) and the post-hoc audit checks in `analysis.json`. From those files it rewrites:
   - the tables and example blocks in this README and in `reports/`;
   - the LaTeX tables and macros in `paper/generated/`;
   - the figures, overview images (architecture, X summary, poster), rotating GIFs and the A3 gallery in `docs/figures/`. The method-vs-B1 gallery figure comes from `gallery`.

## Installation and usage

**Requirements:** Windows or Linux, an NVIDIA GPU (developed on an RTX 5070 Laptop with 8 GB), and [uv](https://docs.astral.sh/uv/). PyTorch comes from the CUDA 13.0 wheel index, as configured in `pyproject.toml`.

Set up the environment:

```bash
uv sync
```

```bash
cp .env.example .env
```

In `.env`, set `HF_HOME` to wherever you want to cache model weights.

Run the tests:

```bash
uv run pytest
```

Run a short smoke test (environment check and a few minutes of training):

```bash
uv run python run.py check-env train --config smoke.yaml
```

Train the full model (stopped by the 110-minute wall-clock cap in `configs/base.yaml` on an 8 GB laptop GPU):

```bash
uv run python run.py train --config main.yaml
```

Evaluate it on synthetic data and real activations, then rebuild every table, figure, the gallery, the overview images, the animations and the explorer. The synthetic evaluation with baselines takes several GPU hours on an 8 GB laptop GPU:

```bash
uv run python run.py eval-synth gallery extract-real eval-real report site --config main.yaml
```

Add the post-hoc repaired classical baseline B1-fixed: fit its blob threshold on validation clouds (about 40 min), then run it on the baseline subset (about 2 h, resumable per cell). Re-run `report site` afterwards:

```bash
uv run python run.py tune-b1-fixed eval-b1-fixed --config main.yaml
```

Rebuild the tables, figures, overview images, animations and paper macros from the stored `analysis.json` without re-running the bootstraps:

```bash
uv run python run.py report site --config main.yaml --set report.reuse_analysis=true
```

Compile the paper. MiKTeX or TeX Live is needed; the commands run in `paper/`:

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main && cp main.pdf ../reports/paper.pdf
```

Upload the checkpoint, model card, results, run logs and paper to Hugging Face (`NEUROGEOM_HF_REPO` in `.env` sets the repo prefix):

```bash
uv run python run.py publish --config main.yaml
```

Later stages, postponed for now, are run with `bash scripts/sweep.sh ablations` and `bash scripts/sweep.sh sensitivity` ([run matrix](#run-matrix)).

Llama-3.1-8B is gated. Accept its license on Hugging Face, or use the ungated mirror `unsloth/Meta-Llama-3.1-8B`. The mirror's safetensors shards are identical to the official ones (same LFS sha256 pointers; checked on 2026-10-31, 2026-11-01 and 2026-11-04), but its `config.json`, `generation_config.json` and tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`) differ. Our results use `meta-llama/Llama-3.1-8B`.

### Fit your own activations

The trained checkpoint and the calibration temperature are on Hugging Face. Pass any (N, D) array with one activation vector per input; the fitter takes its top-3 PCs itself.

```python
import json
import numpy as np
from huggingface_hub import hf_hub_download
from neurogeom.infer.predict import describe_fit, fit_cloud
from neurogeom.train.loop import load_model

repo = "BurnyCoder/neurogeom-shape-fitter-main-s0"
model, cfg = load_model(hf_hub_download(repo, "final.pt"))          # weights + the config they were trained with
temperature = json.load(open(hf_hub_download(repo, "results/meta.json")))["temperature"]
acts = np.load("my_activations.npy")                                  # (N, D), e.g. one row per weekday prompt
fit, frame, points3d = fit_cloud(model, acts, cfg["infer"], temperature)
print(describe_fit(fit, frame))                                       # family, probability, canonical parameters
```

Run it with `uv run python your_script.py` from the repository, so that the `neurogeom` package is importable. The output has the same format as the [concrete examples](#concrete-examples-inputs-and-outputs). It describes the shape of the top-3 PCA projection, not the intrinsic manifold; check the [helix caveat](#where-the-method-is-better-or-worse-in-plain-words) before trusting a helix.

## Repository layout
- `run.py`: the single entry point; it wires the phases together.
- `src/neurogeom/`: the package, with one subpackage per phase: `geometry`, `shapes`, `data`, `model`, `train`, `infer`, `baselines`, `realdata`, `eval` and `report`. `report/` covers the tables and figures, `overview.py` for the architecture, summary and poster images, and `animation.py` for the GIFs and the A3 gallery.
- `configs/`: YAML configs. `base.yaml` holds the defaults; `smoke.yaml`, `main.yaml` and the ablation configs override them.
- `scripts/`: `sweep.sh` for the postponed ablation and sensitivity runs, and `audit_checks.py` for the independent recomputation of the 2026-11-22 audit.
- `tests/`: pytest suite covering geometry, every shape family, the generator, the model, the loss, inference, evaluation and reporting.
- `results/`: raw results per run (`analysis.json`, per-cloud CSV, real-data JSON, gallery, training curve).
- `reports/`: the preregistration, deviations, plan, planned runs, per-experiment reports, the summary, reviews and a copy of the paper PDF (`paper.pdf`).
- `docs/`: the catalog, the methodology, the generated figures, images and animations (`docs/figures/`), and the GitHub Pages explorer (`index.html`, `data/`).
- `paper/`: the paper source and PDF.
- Not tracked: `checkpoints/` (on Hugging Face), `data_cache/` (re-extracted by `extract-real`), `logs/`, `.env`.

## Glossary

Each term in plain words, then precisely.

| Term | In plain words | Precisely |
|---|---|---|
| Activation, residual stream | The list of numbers a model computes for one token at one layer | Hugging Face `output_hidden_states[L]`: the residual stream after L blocks ([methodology §8](docs/methodology.md#8-real-activation-conventions)) |
| Point cloud | One dot per input (per weekday, per year, ...) | N activation vectors; here projected to 3D |
| PCA, top-3 PCs, "Top-3 var." | Rotating the data so the first three axes show the most spread | Principal component analysis: centre, then project onto the 3 covariance eigenvectors with the largest eigenvalues; "Top-3 var." is the share of variance they hold |
| Shape family, parameters, canonical parameters | The kind of shape; the numbers that pin one down; one agreed way to write those numbers | A family maps raw parameters θ to a shape S(θ) ⊂ R³; canonicalization picks one representative among parameterizations that give the same point set (paper Sec. 3) |
| Coarse class (0d / 1d / 2d / 3d) | Dots, a curve, a surface or a filled blob | The intrinsic dimension of the family: point set, curve, surface, volume |
| Fine / coarse accuracy | How often the exact shape / the rough kind is right | Fraction of clouds whose predicted family / coarse class equals the true one |
| Superset-OK accuracy | Also accepts a more general shape that contains the true one | Correct if the prediction is the true family or a listed superset (polytope → clusters, line → ringing, arc → ellipse or helix, disc → paraboloid; `shapes/registry.py`); an upper bound |
| Macro-F1 | Accuracy that weighs every shape family equally | Unweighted mean, over the families present in the test set, of the per-family F1 score; identical to scikit-learn's `f1_score(average="macro")` over those families |
| Chamfer distance | How far apart two shapes are; 0 means identical | Sum of the two mean nearest-neighbour distances between dense samples of the two shapes, each sample weighted by its length or area element, unsquared, in RMS-radius units ([Fan et al. 2017](https://arxiv.org/abs/1612.00603); [`geometry/chamfer.py`](src/neurogeom/geometry/chamfer.py)) |
| Residual, held-out residual | How far the points are from the fitted shape; the same on points the fit never saw | Mean distance from each input point to the fitted shape; held out: fit on 80% of the points, measure on the other 20% (5 folds) |
| Median axis error | How far off the shape's direction is | Median angle between predicted and true symmetry axis, on clouds whose family is predicted correctly |
| Refinement (test-time optimization) | After the network's guess, a few hundred small adjustments make the shape hug the points | 300 Adam steps on the points→shape distance + 0.25 × the shape→points distance, initialized by the network (cf. [SPIN](https://arxiv.org/abs/1909.12828)) |
| Set Transformer, ISAB, PMA | A network that reads an unordered set of points | Attention-based set encoder ([Lee et al. 2019](https://arxiv.org/abs/1810.00825)); ISAB: attention through m learned inducing points, cost O(N·m); PMA: pooling by multi-head attention |
| 6D rotation | A way for a network to output a 3D orientation smoothly | Two 3D vectors orthonormalized (Gram–Schmidt) into a rotation matrix; continuous, unlike Euler angles or quaternions ([Zhou et al. 2019](https://arxiv.org/abs/1812.07035)) |
| Cross-entropy (CE) | Penalty for giving the right family a low probability | −log p(true family); with label smoothing 0.05 in training |
| Domain randomization | Training on very varied fake data so that real data looks like one more variation | Randomizing the nuisance factors of synthetic data ([Tobin et al. 2017](https://arxiv.org/abs/1703.06907)) |
| R^D embedding | Hiding a 3D shape inside many dimensions with noise, then flattening it back | The shape is placed in R^D (D ∈ {16, 64, 256}) with noise in every dimension, then projected back with PCA, like real activations |
| Geometric AIC (G-AIC) | A classical rule for picking a shape: fit quality plus a complexity penalty | Kanatani's criterion J + 2(dN + p)ε², d = shape dimension, p = number of parameters, ε = noise level ([Kanatani 2004](https://iim.cs.tut.ac.jp/member/kanatani/papers/pamodel2.pdf)); with ε from the best surface fit the blob can never win ([proof](reports/deviations.md)) |
| B1, B1-fixed, B2, B3a–c | The comparison methods | B1: classical fit of every family + G-AIC. B1-fixed (post hoc): B1 plus a blob threshold τ fitted on validation clouds, per-cloud cluster counts and exact residuals. B2: gradient boosting on hand-made features. B3: always blob, always arc, random shape |
| A3, A5; A0–A6 | The method with one part removed or swapped | A3: no refinement. A5: family chosen by G-AIC or a hybrid rule instead of the classifier. A0–A6: trained ablations ([run matrix](#run-matrix)) |
| Temperature scaling, ECE, NLL, reliability diagram | Making the network's confidence honest, and measuring it | Logits divided by T fitted on validation clouds ([Guo et al. 2017](https://arxiv.org/abs/1706.04599)); ECE: gap between confidence and accuracy, averaged over confidence bins weighted by their size; NLL: mean −log p(true family); reliability diagram: accuracy against confidence |
| Bootstrap CI, cluster bootstrap, stratified bootstrap | Error bars from resampling the test set | 2,000 percentile-bootstrap resamples. Whole generator chunks of 25 clouds are resampled, because they share N and the embedding draw ([Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x)); the stratified version resamples within family × N × noise cells |
| Holm correction | Raising the bar when several hypotheses are tested at once | Holm's step-down adjustment of the p-values of H1, H2 and H5b ([Holm 1979](https://www.jstor.org/stable/4615733), *Scand. J. Statist.* 6:65–70) |
| Wilcoxon signed-rank test | Do paired differences centre on zero? | Applied to per-chunk mean Chamfer differences (H2, H5b) |
| Exact binomial CI, permutation test | Error bars, and a chance baseline, for "k of 12 datasets agree" | Clopper–Pearson interval; one-sided p from 10,000 random relabellings |
| Preregistration, post hoc | Writing the tests down before seeing results; analyses added afterwards | [reports/preregistration.md](reports/preregistration.md); post-hoc analyses are labelled and kept outside the Holm family |
| Subsample majority | The answer given most often when the fit is repeated on random parts of the cloud | 200 random 80% subsets without replacement; H3 uses the most frequent coarse label |
| Matched-Gaussian control | A random cloud with the same spread as the real one; it should be called blob | 20 Gaussian clouds with the real cloud's mean, covariance, N and D, passed through the same PCA |
| Ordinal-process controls (`C1_gp_*`, `C1_walk_*`) | Smooth random curves with no real shape in them | Gaussian processes with an RBF kernel over an ordinal index, and Gaussian random walks, in R^768 |
| Ringing / horseshoe artifact | PCA turns anything that changes smoothly into arches and wavy curves | With similarity decaying smoothly along a sequence, principal components are Fourier-like: horseshoes in 2D, Lissajous curves in 3D ([Novembre & Stephens 2008](https://doi.org/10.1038/ng.139); [Antognini & Sohl-Dickstein 2018](https://arxiv.org/abs/1806.08805); [Shinn 2023](https://doi.org/10.1073/pnas.2311420120)) |
| Helix rule | The extra check before believing a spiral | Preregistered: p(helix)/p(ringing) ≥ 3 and a lower held-out residual for helix than for ringing ([preregistration](reports/preregistration.md)) |
| `gap<1.5` flag | The 3D picture may be an arbitrary slice | The ratio of the 3rd to the 4th PCA eigenvalue is below 1.5, so the third axis is barely better defined than the fourth |
| `OOD` flag | The cloud looks unlike the training shapes | The fit's residual exceeds the 95th percentile of correctly classified synthetic test clouds in the same N bin |
| Grokking | A network that first memorises, then suddenly generalizes | The 1-layer transformer trained on (a + b) mod 113 of [Nanda et al. 2023](https://arxiv.org/abs/2301.05217); its token embeddings lie on circles |
| Toy model of superposition (TMS) | A tiny network forced to store more features than it has dimensions | n features in m = 3 dimensions; the feature directions form polytopes ([Elhage et al. 2022](https://transformer-circuits.pub/2022/toy_model/index.html)) |

## To do
The full plan and its status are in [reports/plan.md](reports/plan.md); every planned run is in the [run matrix](#run-matrix).
- Trained ablations A0, A1, A2, A4 and A6, including H5a (`bash scripts/sweep.sh ablations`).
- Seeds 1–2 and hyperparameter sensitivity (`bash scripts/sweep.sh sensitivity`), then the preregistered hierarchical bootstrap over seeds.
- The preregistered OOD synthetic set: 4D flat torus, two-frequency Fourier circles and the multi-period number helix.
- The real-data B1 column with B1-fixed, and an ambiguity tag that does not depend on B1's fits.
- A B1-fixed variant restricted to k < N clusters. With k ≤ N, geometric AIC picks degenerate one-point-per-cluster fits on the smallest clouds.
- Next models suggested by the failures:
  - a coverage check;
  - a Fourier-curve family;
  - more cluster centroids;
  - a helix test against circles and clusters;
  - abstention outside the training distribution.
- Measure per-family parameter errors on the test set (for example the number of helix turns), not only the axis and the scale; the synthetic helix example shows a correct family with a wrong number of turns.
- Store each system's predicted parameters per test cloud, and evaluate Chamfer on a finer grid or with the analytic distance (the 24 × 24 surface grid has a floor; [audit of 2026-11-22](reports/reviews/audit-2026-11-22.md)).

## License
MIT ([LICENSE](LICENSE)). `model/set_transformer.py` adapts MIT-licensed code by Juho Lee, whose notice is reproduced in LICENSE.
