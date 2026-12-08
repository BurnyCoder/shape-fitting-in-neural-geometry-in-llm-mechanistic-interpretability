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
