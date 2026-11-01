# Results summary

Model `laion/larger_clap_general` (cached embeddings), tau = 0.5, 95% CIs from a cluster bootstrap over original_id (1000 resamples). Subset A = commented tracks (main result), A-reviewed = A without cells that still need review, B = all 256 tracks with no comment = OK. Categories with fewer than 5 expert positives are marked *not enough labels*.

Scores for ROC-AUC (`pred_score` = max over the requirements of a category): 1 - score percentile for CLAP checks, the CLAP probability of the wrong answer for vocal presence / gender / hallucination, 0/1 for the rule-based tempo check. Essentia is postponed, so `essentia_*` requirements use CLAP.

## Verdicts

2240 rows: satisfied 1493, ignored 578, changed 65, hallucinated 34, not_checked 36, none 34, unknown 0 (none = no hallucinated vocals).

## 1. Per category, subset A (main result)

| category | positives | cells | precision | recall | F1 | ROC-AUC | trivial F1 | note |
|---|---|---|---|---|---|---|---|---|
| genre | 14 | 183 | 0.21 [0.00, 0.48] | 0.36 [0.00, 0.83] | 0.26 [0.00, 0.52] | 0.76 [0.59, 0.93] | 0.22 [0.04, 0.38] |  |
| instruments | 36 | 183 | 0.26 [0.13, 0.41] | 0.61 [0.38, 0.83] | 0.37 [0.20, 0.52] | 0.59 [0.44, 0.73] | 0.35 [0.20, 0.49] |  |
| vocals | 70 | 183 | 0.64 [0.48, 0.80] | 0.90 [0.80, 0.98] | 0.75 [0.62, 0.85] | 0.84 [0.75, 0.91] | 0.55 [0.40, 0.68] |  |
| tempo | 0 | 183 | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | not enough labels |
| mood | 0 | 183 | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | not enough labels |
| other | 72 | 183 | 0.62 [0.45, 0.77] | 0.67 [0.53, 0.81] | 0.64 [0.50, 0.76] | 0.78 [0.68, 0.86] | 0.71 [0.57, 0.81] |  |
| micro | 192 | 732 | 0.49 [0.41, 0.57] | 0.72 [0.62, 0.81] | 0.58 [0.50, 0.65] | 0.78 [0.72, 0.83] | 0.48 [0.43, 0.53] |  |
| macro | 192 | 732 | 0.43 [0.35, 0.52] | 0.63 [0.50, 0.78] | 0.51 [0.41, 0.59] | 0.74 [0.67, 0.81] | 0.46 [0.40, 0.51] |  |

Experts never flagged tempo or mood, so every model flag there counts as a false positive; those rows are not an evaluation of the tempo / mood checks.

## 2. Micro / macro across GT subsets

| subset | system | average | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A_commented | modular | micro | 0.49 [0.41, 0.57] | 0.72 [0.62, 0.81] | 0.58 [0.50, 0.65] | 0.78 [0.72, 0.83] |
| A_commented | modular | macro | 0.43 [0.35, 0.52] | 0.63 [0.50, 0.78] | 0.51 [0.41, 0.59] | 0.74 [0.67, 0.81] |
| A_commented | trivial | micro | 0.32 [0.28, 0.37] | 0.92 [0.85, 0.98] | 0.48 [0.43, 0.53] | 0.65 [0.58, 0.72] |
| A_commented | trivial | macro | 0.33 [0.29, 0.37] | 0.95 [0.90, 0.99] | 0.46 [0.40, 0.51] | 0.66 [0.59, 0.73] |
| A_reviewed | modular | micro | 0.49 [0.41, 0.57] | 0.72 [0.62, 0.81] | 0.58 [0.50, 0.65] | 0.78 [0.72, 0.83] |
| A_reviewed | modular | macro | 0.43 [0.35, 0.52] | 0.63 [0.50, 0.78] | 0.51 [0.41, 0.59] | 0.74 [0.67, 0.81] |
| A_reviewed | trivial | micro | 0.32 [0.28, 0.37] | 0.92 [0.85, 0.98] | 0.48 [0.43, 0.53] | 0.65 [0.58, 0.72] |
| A_reviewed | trivial | macro | 0.33 [0.29, 0.37] | 0.95 [0.90, 0.99] | 0.46 [0.40, 0.51] | 0.66 [0.59, 0.73] |
| B_all | modular | micro | 0.38 [0.31, 0.45] | 0.72 [0.62, 0.81] | 0.50 [0.43, 0.57] | 0.78 [0.73, 0.83] |
| B_all | modular | macro | 0.36 [0.28, 0.43] | 0.63 [0.49, 0.79] | 0.45 [0.34, 0.52] | 0.74 [0.67, 0.81] |
| B_all | trivial | micro | 0.23 [0.19, 0.28] | 0.92 [0.85, 0.98] | 0.37 [0.31, 0.43] | 0.64 [0.57, 0.70] |
| B_all | trivial | macro | 0.24 [0.19, 0.29] | 0.95 [0.90, 0.99] | 0.36 [0.30, 0.42] | 0.64 [0.58, 0.71] |

Micro and macro use the categories with enough labels (genre, instruments, vocals, other).

## 3. Track level: any mismatch

| subset | system | positives | ROC-AUC | F1 | precision | recall |
|---|---|---|---|---|---|---|
| A_commented | modular system | 162/183 | 0.55 [0.40, 0.71] | 0.93 [0.88, 0.97] | 0.88 [0.81, 0.96] | 0.98 [0.95, 1.00] |
| A_commented | CLAP global similarity | 162/183 | 0.49 [0.25, 0.80] | 0.93 [0.88, 0.97] | 0.88 [0.80, 0.96] | 0.98 [0.95, 0.99] |
| A_commented | trivial (n categories with a requirement) | 162/183 | 0.58 [0.35, 0.79] | 0.94 [0.89, 0.98] | 0.89 [0.81, 0.96] | 1.00 [1.00, 1.00] |
| A_commented | modular (own rule: any category flagged) | 162/183 | 0.55 [0.40, 0.71] | 0.91 [0.85, 0.95] | 0.89 [0.81, 0.96] | 0.93 [0.87, 0.97] |
| B_all | modular system | 162/256 | 0.62 [0.52, 0.71] | 0.77 [0.69, 0.83] | 0.67 [0.56, 0.77] | 0.91 [0.84, 0.96] |
| B_all | CLAP global similarity | 162/256 | 0.56 [0.44, 0.68] | 0.78 [0.70, 0.85] | 0.65 [0.55, 0.75] | 0.98 [0.96, 1.00] |
| B_all | trivial (n categories with a requirement) | 162/256 | 0.51 [0.41, 0.62] | 0.77 [0.68, 0.84] | 0.63 [0.52, 0.73] | 0.99 [0.96, 1.00] |
| B_all | modular (own rule: any category flagged) | 162/256 | 0.62 [0.52, 0.71] | 0.78 [0.70, 0.84] | 0.67 [0.57, 0.77] | 0.93 [0.87, 0.97] |

F1 uses a threshold chosen on the other folds (5-fold GroupKFold over original_id). Subset A has very few negatives, so its ROC-AUC is noisy; B is the more informative track-level comparison.

## 4. tau for the CLAP checks

GroupKFold picks tau = 0.55, 0.55, 0.55, 0.55, 0.55 (one per fold). Out-of-fold F1 with the chosen tau vs the default:

| category | F1, tau = 0.5 | F1, tau by GroupKFold |
|---|---|---|
| genre | 0.26 [0.00, 0.52] | 0.28 [0.00, 0.55] |
| instruments | 0.37 [0.20, 0.52] | 0.37 [0.21, 0.52] |
| vocals | 0.75 [0.62, 0.85] | 0.75 [0.62, 0.85] |
| other | 0.64 [0.50, 0.76] | 0.68 [0.53, 0.78] |
| micro | 0.58 [0.50, 0.65] | 0.59 [0.51, 0.65] |
| macro | 0.51 [0.41, 0.59] | 0.52 [0.41, 0.61] |

![tau sweep](figures/tau_sweep.png)

## 5. Vocal presence (CLAP vs vocals_present_gt)

| label source | tracks | accuracy | macro-F1 |
|---|---|---|---|
| comment | 45 | 0.78 [0.64, 0.91] | 0.62 [0.42, 0.82] |
| instrumental_flag | 211 | 0.83 [0.75, 0.90] | 0.81 [0.72, 0.89] |
| all | 256 | 0.82 [0.75, 0.88] | 0.80 [0.70, 0.87] |

46 disagreements are in `results/vocals_listening.csv` for listening.

## 6. Tempo (listening check)

24 labelled tracks: verdict accuracy 0.71, tempo class accuracy 0.71.

## 7. Emotion (8 SunoCaps emotions, zero-shot)

| method | accuracy | macro-F1 |
|---|---|---|
| CLAP zero-shot | 0.32 [0.23, 0.40] | 0.23 [0.16, 0.28] |
| CLAP zero-shot + prior correction | 0.29 [0.22, 0.36] | 0.22 [0.17, 0.27] |
| majority class (happy) | 0.36 [0.26, 0.45] | 0.07 [0.05, 0.08] |

![emotion](figures/emotion_confusion.png)

## 8. Verdict shares per category (commented tracks)

| source | category | n | satisfied | ignored | changed | hallucinated |
|---|---|---|---|---|---|---|
| model | genre | 166 | 0.86 | 0.14 | 0.00 | 0.00 |
| model | instruments | 475 | 0.70 | 0.30 | 0.00 | 0.00 |
| model | vocals | 256 | 0.59 | 0.22 | 0.09 | 0.10 |
| model | tempo | 64 | 0.58 | 0.00 | 0.42 | 0.00 |
| model | mood | 286 | 0.73 | 0.27 | 0.00 | 0.00 |
| model | other | 294 | 0.57 | 0.43 | 0.00 | 0.00 |
| experts | genre | 166 | 0.92 | 0.00 | 0.08 | 0.00 |
| experts | instruments | 478 | 0.92 | 0.06 | 0.00 | 0.01 |
| experts | vocals | 240 | 0.70 | 0.15 | 0.10 | 0.04 |
| experts | tempo | 64 | 1.00 | 0.00 | 0.00 | 0.00 |
| experts | mood | 286 | 1.00 | 0.00 | 0.00 | 0.00 |
| experts | other | 294 | 0.72 | 0.09 | 0.18 | 0.00 |

Expert *satisfied* = parsed requirements minus expert ignored/changed records (approximation).

![verdict shares](figures/verdict_shares.png)

## 9. Aspect list vs caption (paired within original_id)

| measure | pairs | aspect list | caption | difference (aspect - caption) | Wilcoxon p |
|---|---|---|---|---|---|
| model: share of satisfied requirements (all categories) | 64 | 0.697 | 0.692 | 0.004 [-0.058, 0.067] | 0.803 |
| model: share of satisfied requirements (genre) | 33 | 0.871 | 0.879 | -0.008 [-0.152, 0.129] | 1.000 |
| model: share of satisfied requirements (instruments) | 59 | 0.712 | 0.698 | 0.014 [-0.091, 0.121] | 0.912 |
| model: share of satisfied requirements (vocals) | 44 | 0.690 | 0.656 | 0.034 [-0.064, 0.133] | 0.498 |
| model: share of satisfied requirements (tempo) | 13 | 0.654 | 0.577 | 0.077 [-0.192, 0.385] | 0.766 |
| model: share of satisfied requirements (mood) | 30 | 0.753 | 0.695 | 0.058 [-0.047, 0.168] | 0.365 |
| model: share of satisfied requirements (other) | 28 | 0.610 | 0.675 | -0.065 [-0.193, 0.071] | 0.351 |
| experts: share of tracks with a mismatch (no comment = OK) | 64 | 0.648 | 0.617 | 0.031 [-0.070, 0.125] | 0.598 |

Rates, not counts: aspect prompts have ~10.5 requirements, captions ~6.5.

## 10. CLAP vs Essentia vs their average

`data/processed/essentia_scores.csv` not found, so this comparison is skipped. Run `notebooks/04_essentia.ipynb` in Colab and copy the file to `data/processed/`.
