# Review of the README restructuring, 2026-12-08 (reviewer report)

**Scope.** The README was rebuilt to follow the README format of the research spec, and new generated material was added:
- overview images (architecture, X/Twitter summary, NeurIPS poster);
- rotating GIFs;
- a gallery of the no-refinement ablation A3;
- input/output examples;
- a run matrix;
- a two-level glossary.

I checked four things:
1. No information or figure from the previous README was lost.
2. Every new number is generated from results files.
3. Every new definition matches the code.
4. Every new citation and link resolves to the source it claims.

No model was trained. The `gallery` phase was re-run twice, inference on 13 synthetic clouds; everything else reads stored results.

**How to reproduce.**

```
uv run python run.py gallery report site --config main.yaml --set report.reuse_analysis=true
```

```
uv run pytest
```

## 1. Nothing lost
- **Figures.** Every figure of the previous README is still shown: `fig_systems`, `fig_by_n`, `fig_by_noise`, `fig_gallery_synth`, `fig_real` and `fig_controls`.
- **Links and generated blocks.** Every link of the previous README is still present, checked by set difference of all `](...)` targets. So is every generated block (`headline`, `results_table`, `real_table`, `hypotheses_table`).
- **Generated blocks unchanged.** With `report.reuse_analysis=true`, the four blocks are byte-identical to the previous README.
- **Paper tables and macros.** `git diff` shows no change under `paper/generated/` except the new `run_matrix.tex`.
- **Lines that differ.** The only lines of the previous README missing from the new one are reworded prose; each statement is still present.
- **Summary glossary.** The glossary of `reports/summary.md` was replaced by a link to the README glossary. Each of its 14 terms is covered there.

## 2. Numbers come from results files
- **New blocks.** `example_io` and `run_matrix` are written by `run.py report` from `results/main_s0/gallery.json`, `results/main_s0/real/real_results.json`, `configs/*.yaml` and the loops of `scripts/sweep.sh`.
- **Run matrix status.** A run is "done" only when its results file exists; tested in `tests/test_report.py`.
- **Overview images.** The overview images read `analysis.json`, `real_results.json` and the config; no number is typed into the plotting code.
- **Hand-typed numbers removed.** Two hand-typed counts in new prose ("3,120 clouds") were removed during this review.
- **Remaining hand-typed constants.** These were already in the previous README:
  - design sizes in the phase list and the data flow (the 3,120-cloud baseline subset, 780 validation clouds);
  - config values (110-minute cap, learning rate, warmup).

  They describe the design, not results, and match `configs/base.yaml`.
- **Fit-your-own snippet.** The README snippet was run with the local copy of the published checkpoint and `results/main_s0/synth/meta.json` (T = 0.7721) on `data_cache/real/R5b_llama_months.npz`. It returns helix, p = 0.703, radius 1.257 and 7.33 turns, identical to `real_results.json` and the example block. The Hugging Face repo holds the two files the snippet downloads, `final.pt` and `results/meta.json`.

## 3. Definitions checked against the code
| Glossary term | Checked against | Result |
|---|---|---|
| Chamfer distance | `geometry/chamfer.py` | Symmetric, unsquared, length/area-weighted. The first draft omitted the weighting; fixed |
| Macro-F1 | `eval/stats.py` | Over the classes present in the true labels; the first draft omitted this; fixed |
| Superset-OK | `eval/metrics.py`, `shapes/registry.py` SUPERSETS | Matches |
| Median axis error | `eval/metrics.py` | Only for correctly classified clouds whose family has an axis; matches |
| Refinement | `configs/base.yaml` (`refine_steps` 300, `refine_back_weight` 0.25), `infer/predict.py` | Matches |
| Label smoothing | `train/losses.py`, `configs/base.yaml` (0.05) | Matches |
| Wilcoxon | `eval/stats.py` `wilcoxon_p` | Per-chunk mean differences; matches |
| Permutation null | preregistration §6, methodology §9 (10,000 permutations, one-sided) | Matches |
| Subsample majority | `eval/real_eval.py` (`replace=False`, 200 × 80%) | Matches |
| Matched Gaussian | `realdata/controls.py` | N draws from N(mean, cov) of the real cloud; matches |
| Ordinal controls | `realdata/controls.py` (RBF length scale 0.08–0.3, R^768) | Matches |
| Grokking, TMS | `realdata/weights_sets.py` ((a+b) mod 113; m = 3) | Matches |
| ECE | — | Reworded as the bin-size-weighted mean gap |
| Training curves caption | `report/figures.py` `fig_training` | Right panel is the validation Chamfer of the *true family's* head; caption fixed |

Other claims fixed during this review:
- **TL;DR loss.** It named only cross-entropy and Chamfer; the residual and auxiliary terms are now mentioned.
- **Prompt logging.** "Every prompt is logged" was false: the counting corpus is logged only in part, as the data-flow section says. Fixed.
- **Novelty, "few points (7 weekdays)".** The weekday cloud has 49 points; the 7-point cloud is the weekday means. Fixed.
- **Novelty, "families absent from CAD vocabularies (helix, torus, ...)".** The torus is absent from the vocabularies of SPFN, ParSeNet and HPNet, but not from every CAD vocabulary. Narrowed to "these methods' vocabularies". The paper (`paper/main.tex`, related work) has the same two phrasings; they should be fixed at the next paper rebuild.

## 4. Citations and links
- **arXiv IDs.** Every new arXiv ID resolves to the cited title (checked 2026-12-08):
  - 1612.00603 (Fan et al., point set generation, Chamfer);
  - 1703.06907 (domain randomization);
  - 1706.04599 (calibration);
  - 1812.07035 (6D rotations);
  - 1909.12828 (SPIN);
  - 1811.08988 (SPFN);
  - 2003.12181 (ParSeNet);
  - 2105.10620 (HPNet);
  - 1810.00825 (Set Transformer);
  - 2510.01025 (Tiblias et al.);
  - 2605.05115 (Wurgaft et al.).
- **NeurIPS poster instructions.** The NeurIPS 2025 poster page says "24W x 36H inches portrait layout", which is the poster's size.
- **Holm 1979.** JSTOR 4615733, confirmed through the Wikipedia reference list; JSTOR blocks scripted access.
- **Field & Welsh 2007.** The DOI redirects to the publisher; HTTP 403 for scripts.
- **Hugging Face collection.** Returns 200.
- **Relative links and anchors.** Every relative link and `#anchor` in README.md, reports/planned-runs.md, reports/summary.md and reports/plan.md resolves, checked by script against the heading slugs.

## 5. Findings from the new ground-truth comparison
- **The family is right, the parameters are not (existence proof, one cloud).** On the synthetic helix gallery cloud, the method predicts helix with p = 0.99, but the fitted helix has 13.7 turns where the true curve has 2.8.
  - Its Chamfer distance to the true shape (0.345) is larger than that of B1's wrong family, cone (0.315).
  - The A3 output (no refinement) already has 13.7 turns, so the extra turns come from the network, not from refinement.
  - The test set does not measure this kind of error: only axis direction and scale are compared with the ground truth.
  - Source: the generated `example_io` block, from `results/main_s0/gallery.json`.
- **The gallery's B1 was not reproducible.** `eval/gallery.py` called `fit_classical` without a generator, so B1's random restarts drew from the unseeded global RNG. Between two runs, B1's family changed on 2 of the 13 clouds (clusters: torus → clusters; ringing: torus → cone).
  - Fixed: the gallery now uses a seeded generator, as `synth_eval` does. Two seeded runs give identical families for all three systems.
  - Remaining differences are below 0.02 Chamfer, from GPU nondeterminism in the optimisation.
  - `eval/real_eval.py` made the same unseeded call for the held-out B1 residuals of the real datasets. The code is fixed in the follow-up below; the stored results predate the fix until the seeded eval-real re-run replaces them.
- **Synthetic evaluation unaffected.** The synthetic evaluation (`synth_eval`) seeds B1 everywhere, so the synthetic B1 results in the tables are unaffected.

## 6. Follow-up the same day (paper, explorer, real-data seeding)
- **Paper.** New: the architecture figure (Method), the method-vs-A3 gallery and a paragraph on the gallery helix (Results). Its numbers are macros (`\galHelix*`) generated by `gallery_macros` from the same comparison as the README block.
  - The limitations gain two items: unmeasured parameter errors, and the unseeded real-data B1 residuals.
  - The two related-work phrasings of §3 are corrected.
  - The PDF compiles to 22 pages without undefined references, citations or macros. The new pages were inspected.
  - The macro file was written from the stored results: `analysis.json`, the unchanged `real_results.json` and `gallery.json`. Every existing macro is unchanged; 8 were added.
- **Explorer.** Synthetic examples now draw the ground truth, and, as hidden legend entries, the B1 and A3 fits. The header links the overview images and animations. Checked in a local preview: five traces on `synth_helix`, no console errors.
- **Real-data seeding.** `eval/real_eval.py` now passes a seeded generator to `fit_classical`. A seeded re-run of `eval-real` was started.
  - It stopped after 27 of the 44 datasets (the 20 C1 curve controls and the 7 C3 controls) when the machine restarted. `real_results.json`, which holds the held-out residuals, is written only at the end, so no seeded B1 value was saved.
  - Compared with the stored results, from the run's log ([`logs/20261208_153950_main_s0_eval-real.log`](https://huggingface.co/BurnyCoder/neurogeom-shape-fitter-main-s0/blob/main/logs/20261208_153950_main_s0_eval-real.log), on Hugging Face): on all 27 datasets the family, p(fit) to two decimals and the subsample majority are the same.
  - The run rewrote 17 of the 27 visualisation files. The input points are identical. For the three largest differences (C1 GP clouds fitted as helices of radius about 19), the number of turns differs by at most 0.03 and the mean point-to-shape distance by at most 0.005. That is floating-point noise in GPU refinement, not a different fit. The partial files were discarded and the committed ones kept.

## 7. Remaining issues (not fixed here)
- Per-family parameter errors (beyond axis direction and scale) are not measured on the test set; see §5.
- The seeded `eval-real` re-run (GPU, about 2 h) is postponed. When it runs, the report, the paper and the site are regenerated from it, and the paper's limitation on unseeded real-data B1 residuals is updated.
