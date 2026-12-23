# Calibrated Geometric Initialization ("Sketch-Tanh") for QAT MLPs

**Evaluation report (draft)** · October 7, 2026 · Framework: `AbstractIntegratedModule.py`

---

## 1. Summary

- **What it is.** A data-calibrated, signed weight initialization that keeps part of the original Abstract-Weight-Encoding signal (AME, anisotropy, covariance eigen-structure) in the final weights. The original init divided that signal away with `W /= max|W|`, which left plain U(0,1) weights for any data.
- **Versus the original init.** A large improvement. The original (U(0,1)) collapsed under plain SGD on higher-dimensional data. The sketch trains normally everywhere I tested.
- **Versus He and LSUV in QAT (3-8 bit).** Statistically indistinguishable. It ties He (ahead in 6 of 12 cells, +0.3 points, none significant) and is close to LSUV.
- **Where calibrated inits help.** Post-training quantization at 3 bits (scarce digits: sketch .877, LSUV .872, He .848) and, less consistently, 2-bit QAT stability. LSUV gets the same benefit.
- **Does the geometry contribute?** Not demonstrably. Ablations (PCA alignment off; constant gain instead of the AME gain) show no detectable difference in the plain MLP benchmark and at most a faint, non-significant edge (+0.4 points) in QAT. The variance calibration appears to do most of the work.
- **Recommendation.** Reasonable to use for classification QAT MLPs as a calibrated init. Describe it as "calibration plus a geometric component of unproven value" until it is validated on target data (TF-IDF windows).

---

## 2. Background: why a new version

Findings about the original init (`GeometricWeightShaping` + `/= max`):

| Finding | Evidence |
| --- | --- |
| Weights are strictly non-negative, U(0,1)-like (mean 0.5, std 0.29), about 3× the He scale, not the \[-1, 1\] stated in the code comment. | Weight statistics on digits and `make_classification` data |
| The data-dependent bound is cancelled by `/= max`. | Code reading; a plain U(0,1) control matched it in every setting tested |
| Its apparent consistency win in `MLP_AWE.py` came from the **ReLU on the output layer**. | 3-100-3 MLP, plain SGD: geometric .936 ± .001 vs Glorot .813 ± .169. With a linear output layer all inits tie at .935-.938 ± .001. |
| In QAT it lost to He on mean accuracy at 3-8 bit. | e.g. scarce digits w4: He .891 vs .829 |
| Ternary (2-bit) stability came from a dense start, not geometry. | Digits w2, 6 seeds: He .724 ± .227 (5-13% of weights nonzero at init), geometric .920 ± .023, U(0,1) .932 ± .014, signed U(-1,1) **.954 ± .010** |
| Under plain SGD with a linear output and 20-64 features it collapsed. | U(0,1): .405 on 3-class, .187 on scarce digits (calibrated inits: ≈.75 and ≈.87-.88) |

Other implementation notes: the `geometric` branch in `Dense._init_weights` of the uploaded framework is commented out (so `init='geometric'`/`'auto'` fall back to He); the init RNG is unseeded; AME and anisotropy depend on row order (about 1% change when shuffled).

---

## 3. Method (Sketch-Tanh)

Applied layer by layer to the float master weights before QAT, each layer receiving the ReLU activations of the previous one.

1. **Direction.** Random Gaussian vector mixed with a random combination of the layer input's top-k principal directions (k covers 90% of variance). Mix weight = √(anisotropy), clipped to 0.95.
2. **Gain.** `gain = 1 + 0.2·tanh(AME − AME_ref)`, where `AME_ref` is the AME of N(0,1) noise with the same shape as the layer input. (AME grows with feature count: noise AME is 0.88 / 1.74 / 2.48 / 4.18 / 7.13 for d = 3 / 10 / 20 / 64 / 256, so a fixed reference would not transfer.) In practice the gain is about 1.0 for the first layer and 0.87-0.92 for deeper ReLU layers.
3. **Calibration.** Scale W so mean pre-activation² = 2·gain² (hidden, ReLU) or 1.0·gain² (logits).

Design decisions supported by data: the earlier sigmoid mapping pinned the gain at ≈1.38, and a constant gain of 1.38 was worse than 1.0 in all 10 benchmark cells for calibrated random weights, so the gain is centred on 1 (and mostly below it).

Portable implementation: `geo_init_qat.py` (numpy only). It reproduces the tested sketch exactly (max weight difference 0 on all five benchmark datasets) and loads into the framework's Dense/QAT layers.

---

## 4. Experimental setup

| Test | Model / optimizer | Data | Trials |
| --- | --- | --- | --- |
| MLP benchmark | 64-64 ReLU, linear output, 300 epochs; plain SGD (lr 0.1) and Adam (lr 0.01) | 3 `make_classification` configs, scarce digits (150 train), wine | 40 paired |
| QAT check | Framework Dense layers, Adam lr 0.01, 300 epochs; per-tensor symmetric weight fake-quant w8/4/3/2, 8-bit activations, QAT from epoch 0 | wine, scarce digits, breast cancer | 16 paired |
| LSTM head | Framework `LSTMNetwork`, per-sample SGD lr 5e-3, MSE | Synthetic many-to-one task, 3 target offsets | 6 |

All comparisons are paired by trial (same split, same seed). p-values are Wilcoxon signed-rank. Initializations compared: He, Glorot, LSUV (orthogonal init plus unit-variance scaling), plain U(0,1), calibrated-random controls, and the sketch variants.

---

## 5. Results

### 5.1 Plain-numpy MLP benchmark (mean test accuracy)

| Cell | He | LSUV | Sketch (gain off) | **Sketch (tanh)** |
| --- | --- | --- | --- | --- |
| SGD, 3-class | .759 | **.776** | .759 | .760 |
| SGD, 5-class hard | .479 | **.496** | .479 | .484 |
| SGD, scarce 3-class | .660 | **.682** | .669 | .672 |
| SGD, digits scarce | .881 | **.894** | .880 | .884 |
| SGD, wine | .973 | .974 | .974 | .974 |
| Adam, 3-class | .780 | **.786** | .777 | .775 |
| Adam, 5-class hard | .510 | **.519** | .517 | .513 |
| Adam, scarce 3-class | .672 | .677 | **.690** | .685 |
| Adam, digits scarce | **.894** | **.894** | .893 | **.894** |
| Adam, wine | **.976** | **.976** | .973 | .974 |

- Sketch-tanh vs He: ahead in 8 of 10 cells, +0.3 points on average, none significant.
- Sketch-tanh vs LSUV: behind in 8 of 10 cells (-0.6 points), significantly in 3 (SGD 3-class -.016, SGD digits -.010, Adam 3-class -.010).
- Average rank among 7 contenders (1 = best): SGD, LSUV 1.2, sketch-tanh 2.8, He 5.2; Adam, LSUV 2.2, He 4.2, sketch-tanh 4.0.
- LSUV's advantage over He is mostly an SGD effect (significant in 3 SGD cells, none under Adam).

### 5.2 Ablations: is the geometry doing anything?

Mean accuracy difference, sketch-tanh minus control:

| Control | Plain MLP (10 cells) | QAT (12 cells) | PTQ (12 cells) |
| --- | --- | --- | --- |
| Alignment off (rest identical) | +0.04 pts, ahead in 6, none significant | +0.39 pts, ahead in 8, 1 significant (digits w8, +.005, p=.02) | -0.09 pts |
| Constant gain 0.9, no geometry | +0.03 pts, ahead in 4, none significant | +0.47 pts, ahead in 8, 1 significant (breast cancer w2, +.004, p=.03) | -0.52 pts |

2-bit QAT is inconsistent across datasets:

| Dataset | He | Sketch-tanh | Alignment off | Constant gain 0.9 |
| --- | --- | --- | --- | --- |
| wine | .968 | .965 ± .033 | .946 ± .054 | .927 ± .169 |
| scarce digits | .799 ± .145 | .828 ± .078 | .813 ± .090 | **.837 ± .043** |
| breast cancer | .965 | .964 ± .011 | .965 ± .009 | .959 ± .012 |

Mean across the 3 datasets is about 1 point in the sketch's favor, with standard deviations far larger than that.

### 5.3 QAT and PTQ (mean test accuracy; std where shown)

| Setting | He | LSUV | **Sketch (tanh)** |
| --- | --- | --- | --- |
| FP32: wine / scarce digits / breast cancer | .976 / .890 / .970 | .977 / .893 / .968 | .977 / .896 / .972 |
| QAT w4: wine / scarce digits / breast cancer | .978 / .889 / .970 | .978 / .892 / .968 | .979 / .895 / .973 |
| QAT w3: wine / scarce digits / breast cancer | .983 / .891 / .969 | .979 / .888 / .971 | .977 / .891 / .971 |
| QAT w2: wine / scarce digits / breast cancer | .968 / .799 / .965 | .959 / .836 / .963 | .965 / .828 / .964 |
| 2-bit QAT std, scarce digits | .145 | .043 | .078 |
| PTQ w3, scarce digits | .848 ± .031 | .872 ± .023 | **.877 ± .031** |

- QAT sketch-tanh vs He: ahead in 6 of 12 cells, +0.3 points, none significant. vs LSUV: ahead in 9 of 12, +0.1 point, 1 significant (breast cancer w4, +.005, p=.03). Highest mean per QAT cell: He 3, LSUV 3, sketch-tanh 3, other variants 3.
- PTQ sketch-tanh vs He: ahead in 10 of 12 cells, +1.1 points, significant on scarce digits at w3 (+.028, p=.01) and w2 (+.062, p=.03). 2-bit PTQ is unusable for every init.
- `describe()` shows only 6-19% of the sketch's weights survive ternary rounding (like He), so the 2-bit stability seen on scarce digits is not explained by a dense start and was not consistent across datasets.

### 5.4 LSTM regression head (tanh gain not run)

The LSTM tests used the earlier sketch variants (gain off), not the tanh gain. Validation MSE at epoch 20 (lower is better):

| Head init | Standardized | \[0,1\] target | Large offset |
| --- | --- | --- | --- |
| Glorot | **.272** | **.048** | **.431** |
| He | .321 | .049 | .434 |
| Sketch, rescaled to small output | .337 | .057 | .442 |
| Sketch (gain 1, as designed) | .732 | .301 | .698 |
| LSUV | .779 | .339 | .713 |

The calibration step sets the head's initial output std to about 1, against about 0.27 for Glorot and He, which is too large for regression. The fast early drop of the old geometric init was an effective-learning-rate effect: Glorot at 3× the learning rate beat it at every epoch.

---

## 6. Discussion

**Where the improvement comes from.** Replacing U(0,1) with a calibrated, signed init fixes the original's scale and sign problems. The same calibration is what LSUV does, which explains why LSUV and the sketch behave alike in QAT and PTQ.

**What "geometry" contributes.** The only genuinely geometric component is the PCA alignment, and it is weak: the original anisotropy statistic is small (0.03-0.23), so the mix weight is only about 0.17-0.45. Synthetic anisotropic data gives weights 1.9× more aligned than random, but no accuracy effect was detectable in the plain MLP, and only a non-significant trend appeared in QAT. The AME gain and the variance calibration are scalar rescalings, not shape information.

**Recurring lesson.** Each earlier "win" of the original init traced to its weight distribution interacting with the setup (output ReLU, ternary grid, small learning rate), not to data geometry.

---

## 7. Limitations

- Small datasets (sklearn and synthetic), 16-40 trials, one hidden width (64-64), per-tensor symmetric quantization.
- Roughly 100 statistical comparisons were run across the study; isolated p ≈ 0.03-0.05 cells are weak evidence.
- Classification MLPs only. Not tested: regression under QAT, deeper or wider networks, conv or LSTM layers, the tanh gain in the LSTM head, integer-only inference, or on-device init cost (covariance plus eigendecomposition per layer, not measured).
- The user's target data (TF-IDF window titles: high-dimensional, scarce, anisotropic) has not been tested. It is the most plausible setting for data-aware init to matter.

---

## 8. Recommendations and next steps

1. Use `geo_init_qat.py` for classification QAT MLPs if a calibrated init is wanted; He remains the zero-cost default and LSUV the strongest option in the plain-SGD benchmark.
2. Validate on target data with the same ablation: full sketch vs `align=False` vs constant gain 0.9 vs He vs LSUV, 40+ paired trials.
3. If testing the geometry further: strengthen or replace the anisotropy statistic (e.g. spectral effective rank), and try class-aware directions (LDA/Fisher) instead of unsupervised PCA.
4. For ternary targets, test a bounded flat signed init (signed uniform was the best in the one diagnostic) alongside the sketch.
5. Fix the code issues found: enable or remove the commented-out geometric branch, seed the RNG, and in the LSTM path make the train/validation loss factors consistent (`(1 − AMR)` vs `AMR`) and initialize the head from more than the first sample.

---

## Appendix: reproducibility

| Script | Purpose |
| --- | --- |
| `geo_init_qat.py` | Portable sketch-tanh init (numpy only) |
| `geometric_init_sketch.py` | Research version with sigmoid/tanh gain and alignment switch |
| `init_benchmark.py` | Plain-numpy MLP benchmark and ablations |
| `qat_init_comparison.py`, `qat_sketch_check.py` | QAT/PTQ harness and sketch comparison |
| `reproduce_awe.py`, `param_flex.py`, `signed_geo.py`, `weak.py`, `dead.py` | Original-init analyses (output-ReLU effect, parameter ratio sweep) |
| `lstm_head_test.py`, `lstm_lr_test.py`, `lstm_small.py`, `lstm_he_lsuv.py` | LSTM head experiments |
