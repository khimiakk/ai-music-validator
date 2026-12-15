# Results summary

Model `laion/larger_clap_general` (cached embeddings), tau = 0.5, 95% CIs from a cluster bootstrap over original_id (1000 resamples). Subset A = commented tracks (main result), A-reviewed = A without cells that still need review, B = all 256 tracks with no comment = OK. Categories with fewer than 5 expert positives are marked *not enough labels*.

Scores for ROC-AUC (`pred_score` = max over the requirements of a category): 1 - score percentile for CLAP checks, the probability of the wrong answer for vocal presence / hallucination (Essentia) and gender (CLAP), 0/1 for the rule-based tempo check. `essentia_*` requirements use CLAP here; section 10 compares the two models.

## Verdicts

2238 rows: satisfied 1520, ignored 565, changed 77, hallucinated 51, not_checked 8, none 17, unknown 0 (none = no hallucinated vocals).

## 1. Per category, subset A (main result)

| category | positives | cells | precision | recall | F1 | ROC-AUC | trivial F1 | note |
|---|---|---|---|---|---|---|---|---|
| genre | 14 | 183 | 0.21 [0.00, 0.48] | 0.36 [0.00, 0.83] | 0.26 [0.00, 0.52] | 0.76 [0.59, 0.93] | 0.22 [0.04, 0.38] |  |
| instruments | 36 | 183 | 0.26 [0.13, 0.41] | 0.61 [0.38, 0.83] | 0.37 [0.20, 0.52] | 0.58 [0.44, 0.73] | 0.35 [0.20, 0.49] |  |
| vocals | 70 | 183 | 0.64 [0.49, 0.78] | 0.97 [0.93, 1.00] | 0.77 [0.65, 0.87] | 0.88 [0.80, 0.95] | 0.55 [0.40, 0.68] |  |
| tempo | 0 | 183 | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | not enough labels |
| mood | 0 | 183 | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | not enough labels |
| other | 72 | 183 | 0.62 [0.45, 0.77] | 0.67 [0.53, 0.81] | 0.64 [0.50, 0.76] | 0.78 [0.68, 0.86] | 0.71 [0.57, 0.81] |  |
| micro | 192 | 732 | 0.49 [0.42, 0.57] | 0.74 [0.65, 0.83] | 0.59 [0.52, 0.66] | 0.79 [0.73, 0.83] | 0.48 [0.43, 0.53] |  |
| macro | 192 | 732 | 0.43 [0.35, 0.52] | 0.65 [0.52, 0.79] | 0.51 [0.42, 0.59] | 0.75 [0.69, 0.81] | 0.46 [0.40, 0.51] |  |

Experts never flagged tempo or mood, so every model flag there counts as a false positive; those rows are not an evaluation of the tempo / mood checks.

## 2. Micro / macro across GT subsets

| subset | system | average | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A_commented | modular | micro | 0.49 [0.42, 0.57] | 0.74 [0.65, 0.83] | 0.59 [0.52, 0.66] | 0.79 [0.73, 0.83] |
| A_commented | modular | macro | 0.43 [0.35, 0.52] | 0.65 [0.52, 0.79] | 0.51 [0.42, 0.59] | 0.75 [0.69, 0.81] |
| A_commented | trivial | micro | 0.32 [0.28, 0.37] | 0.92 [0.85, 0.98] | 0.48 [0.43, 0.53] | 0.65 [0.58, 0.72] |
| A_commented | trivial | macro | 0.33 [0.29, 0.37] | 0.95 [0.90, 0.99] | 0.46 [0.40, 0.51] | 0.66 [0.59, 0.73] |
| A_reviewed | modular | micro | 0.49 [0.42, 0.57] | 0.74 [0.65, 0.83] | 0.59 [0.52, 0.66] | 0.79 [0.73, 0.83] |
| A_reviewed | modular | macro | 0.43 [0.35, 0.52] | 0.65 [0.52, 0.79] | 0.51 [0.42, 0.59] | 0.75 [0.69, 0.81] |
| A_reviewed | trivial | micro | 0.32 [0.28, 0.37] | 0.92 [0.85, 0.98] | 0.48 [0.43, 0.53] | 0.65 [0.58, 0.72] |
| A_reviewed | trivial | macro | 0.33 [0.29, 0.37] | 0.95 [0.90, 0.99] | 0.46 [0.40, 0.51] | 0.66 [0.59, 0.73] |
| B_all | modular | micro | 0.38 [0.31, 0.46] | 0.74 [0.66, 0.83] | 0.50 [0.43, 0.57] | 0.78 [0.73, 0.82] |
| B_all | modular | macro | 0.35 [0.27, 0.43] | 0.65 [0.52, 0.79] | 0.44 [0.35, 0.52] | 0.75 [0.68, 0.81] |
| B_all | trivial | micro | 0.23 [0.19, 0.28] | 0.92 [0.85, 0.98] | 0.37 [0.31, 0.43] | 0.64 [0.57, 0.70] |
| B_all | trivial | macro | 0.24 [0.19, 0.29] | 0.95 [0.90, 0.99] | 0.36 [0.30, 0.42] | 0.64 [0.58, 0.71] |

Micro and macro use the categories with enough labels (genre, instruments, vocals, other).

## 3. Track level: any mismatch

| subset | system | positives | ROC-AUC | F1 | precision | recall |
|---|---|---|---|---|---|---|
| A_commented | modular system | 162/183 | 0.57 [0.39, 0.76] | 0.93 [0.88, 0.97] | 0.88 [0.80, 0.96] | 0.98 [0.94, 1.00] |
| A_commented | CLAP global similarity | 162/183 | 0.49 [0.25, 0.80] | 0.93 [0.88, 0.97] | 0.88 [0.80, 0.96] | 0.98 [0.95, 0.99] |
| A_commented | trivial (n categories with a requirement) | 162/183 | 0.58 [0.35, 0.79] | 0.94 [0.89, 0.98] | 0.89 [0.81, 0.96] | 1.00 [1.00, 1.00] |
| A_commented | modular (own rule: any category flagged) | 162/183 | 0.57 [0.39, 0.76] | 0.91 [0.86, 0.95] | 0.89 [0.81, 0.96] | 0.94 [0.89, 0.98] |
| B_all | modular system | 162/256 | 0.60 [0.49, 0.69] | 0.76 [0.68, 0.83] | 0.64 [0.53, 0.73] | 0.94 [0.89, 0.98] |
| B_all | CLAP global similarity | 162/256 | 0.56 [0.44, 0.68] | 0.78 [0.70, 0.85] | 0.65 [0.55, 0.75] | 0.98 [0.96, 1.00] |
| B_all | trivial (n categories with a requirement) | 162/256 | 0.51 [0.41, 0.62] | 0.77 [0.68, 0.84] | 0.63 [0.52, 0.73] | 0.99 [0.96, 1.00] |
| B_all | modular (own rule: any category flagged) | 162/256 | 0.60 [0.49, 0.69] | 0.78 [0.70, 0.84] | 0.66 [0.56, 0.76] | 0.94 [0.89, 0.98] |

F1 uses a threshold chosen on the other folds (5-fold GroupKFold over original_id). Subset A has very few negatives, so its ROC-AUC is noisy; B is the more informative track-level comparison.

## 4. tau for the CLAP checks

GroupKFold picks tau = 0.55, 0.55, 0.50, 0.55, 0.55 (one per fold). Out-of-fold F1 with the chosen tau vs the default:

| category | F1, tau = 0.5 | F1, tau by GroupKFold |
|---|---|---|
| genre | 0.26 [0.00, 0.52] | 0.28 [0.00, 0.55] |
| instruments | 0.37 [0.20, 0.52] | 0.36 [0.20, 0.51] |
| vocals | 0.77 [0.65, 0.87] | 0.77 [0.64, 0.86] |
| other | 0.64 [0.50, 0.76] | 0.67 [0.53, 0.78] |
| micro | 0.59 [0.52, 0.66] | 0.59 [0.52, 0.65] |
| macro | 0.51 [0.42, 0.59] | 0.52 [0.42, 0.61] |

![tau sweep](figures/tau_sweep.png)

## 5. Vocal presence (Essentia vs vocals_present_gt)

The main system uses the Essentia voice model for vocal presence and hallucinated vocals (CLAP where the Essentia score is missing). Vocal gender and all other checks use CLAP.

| label source | tracks | accuracy | macro-F1 |
|---|---|---|---|
| comment | 45 | 0.96 [0.89, 1.00] | 0.86 [0.49, 1.00] |
| instrumental_flag | 211 | 0.91 [0.86, 0.96] | 0.87 [0.81, 0.93] |
| all | 256 | 0.92 [0.87, 0.96] | 0.88 [0.81, 0.93] |

21 disagreements: 1 are in `results/vocals_listening.csv`, 20 in `results/vocals_listening_extra.csv`.

Listening check (labels from `results/vocals_listening*.csv`):

| sheet | system | vocals heard | reference confirmed | system correct |
|---|---|---|---|---|
| vocals_listening.csv | CLAP | 46/46 | 46/46 | 0/46 (0.00) |
| vocals_listening.csv | Essentia | 46/46 | 46/46 | 45/46 (0.98) |

These are not random samples: `vocals_listening.csv` has the tracks where CLAP disagreed with the reference, `vocals_listening_extra.csv` the other tracks where Essentia did. So the first sheet is biased against CLAP and the second against Essentia; the accuracy on all 256 tracks is the fair comparison.

Not labelled yet: `vocals_listening_extra.csv`.

## 6. Tempo (listening check)

24 labelled tracks: verdict accuracy 0.79, tempo class accuracy 0.79.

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
| model | instruments | 473 | 0.70 | 0.30 | 0.00 | 0.00 |
| model | vocals | 287 | 0.61 | 0.16 | 0.11 | 0.11 |
| model | tempo | 64 | 0.58 | 0.00 | 0.42 | 0.00 |
| model | mood | 286 | 0.73 | 0.27 | 0.00 | 0.00 |
| model | other | 294 | 0.57 | 0.43 | 0.00 | 0.00 |
| experts | genre | 166 | 0.92 | 0.00 | 0.08 | 0.00 |
| experts | instruments | 476 | 0.92 | 0.07 | 0.00 | 0.01 |
| experts | vocals | 264 | 0.73 | 0.14 | 0.09 | 0.04 |
| experts | tempo | 64 | 1.00 | 0.00 | 0.00 | 0.00 |
| experts | mood | 286 | 1.00 | 0.00 | 0.00 | 0.00 |
| experts | other | 294 | 0.72 | 0.09 | 0.18 | 0.00 |

Expert *satisfied* = parsed requirements minus expert ignored/changed records (approximation).

![verdict shares](figures/verdict_shares.png)

## 9. Aspect list vs caption (paired within original_id)

| measure | pairs | aspect list | caption | difference (aspect - caption) | Wilcoxon p |
|---|---|---|---|---|---|
| model: share of satisfied requirements (all categories) | 64 | 0.701 | 0.697 | 0.004 [-0.051, 0.065] | 0.734 |
| model: share of satisfied requirements (genre) | 33 | 0.871 | 0.879 | -0.008 [-0.152, 0.129] | 1.000 |
| model: share of satisfied requirements (instruments) | 59 | 0.712 | 0.698 | 0.014 [-0.091, 0.121] | 0.912 |
| model: share of satisfied requirements (vocals) | 44 | 0.699 | 0.677 | 0.022 [-0.052, 0.102] | 0.757 |
| model: share of satisfied requirements (tempo) | 13 | 0.654 | 0.577 | 0.077 [-0.192, 0.385] | 0.766 |
| model: share of satisfied requirements (mood) | 30 | 0.753 | 0.695 | 0.058 [-0.047, 0.168] | 0.365 |
| model: share of satisfied requirements (other) | 28 | 0.610 | 0.675 | -0.065 [-0.193, 0.071] | 0.351 |
| experts: share of tracks with a mismatch (no comment = OK) | 64 | 0.648 | 0.617 | 0.031 [-0.070, 0.125] | 0.598 |

Rates, not counts: aspect prompts have ~10.5 requirements, captions ~6.5.

## 10. CLAP vs Essentia vs their average

Essentia scores for 256 tracks (0 missing). 960 of 968 `essentia_*` requirements got an Essentia score (the rest keep CLAP: label not in the Essentia models or track missing); 256 tracks have an Essentia voice score. Same verdict rules, tau and calibration for every system; subset A (commented tracks).

| category | positives | F1 CLAP | F1 Essentia | F1 average | F1 trivial | AUC CLAP | AUC Essentia | AUC average |
|---|---|---|---|---|---|---|---|---|
| genre | 14 | 0.26 [0.00, 0.52] | 0.29 [0.00, 0.55] | 0.29 [0.00, 0.55] | 0.22 [0.04, 0.38] | 0.76 [0.59, 0.93] | 0.83 [0.67, 0.96] | 0.81 [0.62, 0.95] |
| instruments | 36 | 0.37 [0.20, 0.52] | 0.35 [0.19, 0.50] | 0.35 [0.18, 0.52] | 0.35 [0.20, 0.49] | 0.58 [0.44, 0.73] | 0.61 [0.47, 0.75] | 0.61 [0.46, 0.76] |
| vocals | 70 | 0.75 [0.62, 0.85] | 0.77 [0.65, 0.87] | 0.77 [0.65, 0.87] | 0.55 [0.40, 0.68] | 0.84 [0.75, 0.91] | 0.88 [0.80, 0.95] | 0.89 [0.82, 0.96] |
| other | 72 | 0.64 [0.50, 0.76] | 0.64 [0.50, 0.76] | 0.64 [0.50, 0.76] | 0.71 [0.57, 0.81] | 0.78 [0.68, 0.86] | 0.78 [0.68, 0.86] | 0.78 [0.68, 0.86] |
| micro | 192 | 0.58 [0.50, 0.65] | 0.59 [0.52, 0.67] | 0.60 [0.52, 0.67] | 0.48 [0.43, 0.53] | 0.78 [0.72, 0.83] | 0.80 [0.75, 0.85] | 0.80 [0.75, 0.86] |
| macro | 192 | 0.51 [0.41, 0.59] | 0.51 [0.41, 0.60] | 0.51 [0.41, 0.61] | 0.46 [0.40, 0.51] | 0.74 [0.67, 0.81] | 0.77 [0.71, 0.83] | 0.77 [0.70, 0.84] |

Track level (any mismatch):

| subset | system | ROC-AUC | F1 |
|---|---|---|---|
| A_commented | clap | 0.55 [0.40, 0.71] | 0.93 [0.88, 0.97] |
| B_all | clap | 0.62 [0.52, 0.71] | 0.77 [0.69, 0.84] |
| A_commented | essentia | 0.66 [0.45, 0.85] | 0.92 [0.87, 0.97] |
| B_all | essentia | 0.62 [0.51, 0.71] | 0.74 [0.66, 0.81] |
| A_commented | average | 0.62 [0.42, 0.82] | 0.92 [0.87, 0.96] |
| B_all | average | 0.63 [0.53, 0.72] | 0.79 [0.71, 0.85] |

Vocal presence vs `vocals_present_gt` (all 256 tracks):

| system | accuracy | macro-F1 |
|---|---|---|
| clap | 0.82 [0.75, 0.88] | 0.80 [0.70, 0.87] |
| essentia | 0.92 [0.87, 0.96] | 0.88 [0.81, 0.93] |
| average | 0.90 [0.85, 0.95] | 0.88 [0.80, 0.93] |

Paired difference **Essentia − CLAP** (same bootstrap resamples for both; a CI that excludes 0 means a real difference):

| level | subset | category | Δ F1 (or Δ accuracy) | Δ ROC-AUC |
|---|---|---|---|---|
| category | A_commented | genre | 0.02 [0.00, 0.06] | 0.07 [-0.00, 0.16] |
| category | A_commented | instruments | -0.02 [-0.09, 0.06] | 0.02 [-0.11, 0.12] |
| category | A_commented | vocals | 0.02 [-0.06, 0.10] | 0.04 [-0.04, 0.13] |
| category | A_commented | other | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| category | A_commented | micro | 0.01 [-0.02, 0.05] | 0.02 [-0.01, 0.05] |
| track | A_commented | any mismatch | -0.01 [-0.03, 0.01] | 0.10 [-0.02, 0.22] |
| track | B_all | any mismatch | -0.03 [-0.07, 0.00] | -0.00 [-0.07, 0.07] |
| vocal presence | all | accuracy | 0.10 [0.01, 0.18] |  |

## 11. Text prompts: single phrase vs ensemble

Ensemble = normalised mean of "music with {x}", "a song featuring {x}", "the sound of {x}", "{x} playing"; prohibitions keep the single phrase. Same cells, paired difference ensemble − phrase. The main system uses: **phrase**.

| ensemble for | subset | category | F1 phrase | F1 ensemble | Δ F1 | AUC phrase | AUC ensemble | Δ ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| instruments | A_commented | instruments | 0.367 | 0.331 | -0.036 [-0.130, 0.065] | 0.585 | 0.569 | -0.016 [-0.119, 0.085] |
| instruments | A_commented | micro | 0.592 | 0.580 | -0.013 [-0.038, 0.014] | 0.786 | 0.785 | -0.001 [-0.015, 0.013] |
| instruments | A_commented | any mismatch | 0.927 | 0.927 | 0.000 [0.000, 0.000] | 0.568 | 0.559 | -0.009 [-0.044, 0.014] |
| instruments | B_all | any mismatch | 0.760 | 0.762 | 0.002 [-0.007, 0.014] | 0.596 | 0.579 | -0.017 [-0.040, 0.005] |
| genre | A_commented | genre | 0.263 | 0.300 | 0.037 [-0.053, 0.157] | 0.761 | 0.774 | 0.012 [-0.134, 0.123] |
| genre | A_commented | micro | 0.592 | 0.594 | 0.002 [-0.013, 0.015] | 0.786 | 0.789 | 0.002 [-0.007, 0.012] |
| genre | A_commented | any mismatch | 0.927 | 0.927 | 0.000 [0.000, 0.000] | 0.568 | 0.577 | 0.008 [-0.002, 0.032] |
| genre | B_all | any mismatch | 0.760 | 0.760 | 0.000 [0.000, 0.000] | 0.596 | 0.597 | 0.002 [-0.001, 0.006] |
| instruments + genre | A_commented | instruments | 0.367 | 0.331 | -0.036 [-0.130, 0.065] | 0.585 | 0.569 | -0.016 [-0.119, 0.085] |
| instruments + genre | A_commented | genre | 0.263 | 0.300 | 0.037 [-0.053, 0.157] | 0.761 | 0.774 | 0.012 [-0.134, 0.123] |
| instruments + genre | A_commented | micro | 0.592 | 0.581 | -0.011 [-0.039, 0.018] | 0.786 | 0.788 | 0.001 [-0.017, 0.019] |
| instruments + genre | A_commented | any mismatch | 0.927 | 0.927 | 0.000 [0.000, 0.000] | 0.568 | 0.567 | -0.002 [-0.041, 0.028] |
| instruments + genre | B_all | any mismatch | 0.760 | 0.762 | 0.002 [-0.007, 0.014] | 0.596 | 0.581 | -0.015 [-0.039, 0.008] |

## 12. CLAP vs MuQ-MuLan

Model `OpenMuQ/MuQ-MuLan-large` (24 kHz audio) with the same 3 x 10 s windows, requirements, texts, percentile calibration and tau. Both systems are zero-shot for everything, also for vocals and tempo, so CLAP here is the `clap` system of section 10. The main system stays CLAP.

Sanity check, rank of each track's own prompt among the 64 prompts of its type (random = 32.5):

| model | prompt type | tracks | median rank | top-1 | top-5 |
|---|---|---|---|---|---|
| clap | aspect_list | 128 | 9.0 | 11.7% | 37.5% |
| clap | caption | 128 | 8.0 | 11.7% | 38.3% |
| muq | aspect_list | 128 | 5.0 | 17.2% | 53.1% |
| muq | caption | 128 | 9.0 | 14.8% | 43.8% |

Paired difference **MuQ − CLAP** (same cells and bootstrap resamples):

| level | subset | category | F1 CLAP | F1 MuQ | Δ F1 | AUC CLAP | AUC MuQ | Δ ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| category | A_commented | genre | 0.263 | 0.353 | 0.090 [-0.121, 0.254] | 0.761 | 0.780 | 0.018 [-0.082, 0.092] |
| category | A_commented | instruments | 0.367 | 0.288 | -0.079 [-0.175, 0.020] | 0.585 | 0.515 | -0.069 [-0.215, 0.052] |
| category | A_commented | vocals | 0.750 | 0.523 | -0.227 [-0.360, -0.114] | 0.841 | 0.627 | -0.214 [-0.328, -0.102] |
| category | A_commented | other | 0.644 | 0.649 | 0.005 [-0.134, 0.130] | 0.776 | 0.786 | 0.009 [-0.085, 0.100] |
| category | A_commented | micro | 0.581 | 0.493 | -0.088 [-0.161, -0.016] | 0.780 | 0.715 | -0.065 [-0.127, -0.008] |
| track | A_commented | any mismatch | 0.930 | 0.938 | 0.009 [-0.007, 0.027] | 0.553 | 0.538 | -0.016 [-0.266, 0.227] |
| track | B_all | any mismatch | 0.774 | 0.776 | 0.002 [-0.037, 0.046] | 0.619 | 0.494 | -0.125 [-0.224, -0.008] |
| track (global similarity) | A_commented | any mismatch | 0.927 | 0.930 | 0.003 [-0.016, 0.021] | 0.487 | 0.528 | 0.041 [-0.164, 0.238] |
| track (global similarity) | B_all | any mismatch | 0.783 | 0.748 | -0.035 [-0.064, -0.007] | 0.560 | 0.582 | 0.022 [-0.065, 0.110] |

Global similarity = the whole prompt vs the track, without requirements.

Vocal presence accuracy (256 tracks): CLAP 0.820, MuQ 0.613, difference -0.207 [-0.301, -0.117].

Tempo verdict accuracy (24 listened tracks): CLAP 0.79, MuQ 0.75.

## 13. Audio LLM judge (40 tracks)

`Qwen2-Audio-7B-Instruct` answers one yes/no question per requirement about 30 s from the middle of the track (notebook 06, `scripts/analyze_judge.py`). 40 tracks of 10 prompts, all commented by the experts (subset A). *System* = our main system on the same tracks.

430 questions: 0 without an answer, 0 answered with neither yes nor no; 1.2 s per question, 12.6 s per track.

**The judge tends to say "yes" to everything it is asked about instruments.**

Controls ask about an instrument or genre that is not in the prompt, so the expected answer is "no" (nobody checked by listening that the element is really absent). Share of "yes": all 55%, genre 25%, instruments 85%. For elements the prompt asks for: all 93%, genre 89%, instruments 96%, mood 100%, other 94%, tempo 100%, vocals 76%.

Against the expert labels, same cells:

| category | positives | system | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| genre | 8 (2 prompts) | judge | 1.00 [1.00, 1.00] | 0.50 [0.00, 1.00] | 0.67 [0.00, 1.00] | 0.84 [0.56, 1.00] |
| genre | 8 (2 prompts) | system | 0.43 [0.00, 1.00] | 0.38 [0.00, 0.75] | 0.40 [0.00, 0.80] | 0.81 [0.58, 1.00] |
| genre | 8 (2 prompts) | trivial | 0.29 [0.00, 0.62] | 1.00 [1.00, 1.00] | 0.44 [0.00, 0.76] | 0.72 [0.44, 0.89] |
| instruments | 8 (2 prompts) | judge | 0.67 [0.00, 1.00] | 0.25 [0.00, 0.50] | 0.36 [0.00, 0.67] | 0.73 [0.41, 0.99] |
| instruments | 8 (2 prompts) | system | 0.33 [0.00, 0.80] | 0.50 [0.00, 1.00] | 0.40 [0.00, 0.80] | 0.68 [0.29, 0.99] |
| instruments | 8 (2 prompts) | trivial | 0.21 [0.00, 0.50] | 1.00 [1.00, 1.00] | 0.35 [0.00, 0.67] | 0.67 [0.28, 1.00] |
| vocals | 14 (5 prompts) | judge | 0.80 [0.50, 0.96] | 0.86 [0.67, 1.00] | 0.83 [0.57, 0.95] | 0.97 [0.89, 1.00] |
| vocals | 14 (5 prompts) | system | 0.56 [0.21, 0.90] | 1.00 [1.00, 1.00] | 0.72 [0.34, 0.95] | 0.91 [0.73, 1.00] |
| vocals | 14 (5 prompts) | trivial | 0.54 [0.23, 0.81] | 1.00 [1.00, 1.00] | 0.70 [0.37, 0.90] | 0.75 [0.47, 0.96] |
| other | 20 (6 prompts) | judge | 0.75 [0.00, 1.00] | 0.15 [0.00, 0.33] | 0.25 [0.00, 0.47] | 0.75 [0.40, 1.00] |
| other | 20 (6 prompts) | system | 0.92 [0.67, 1.00] | 0.55 [0.22, 0.91] | 0.69 [0.33, 0.93] | 0.90 [0.73, 1.00] |
| other | 20 (6 prompts) | trivial | 0.62 [0.31, 0.92] | 1.00 [1.00, 1.00] | 0.77 [0.48, 0.96] | 0.82 [0.66, 0.98] |
| micro | 50 | judge | 0.81 [0.59, 0.93] | 0.42 [0.22, 0.60] | 0.55 [0.32, 0.71] | 0.87 [0.79, 0.93] |
| micro | 50 | system | 0.57 [0.39, 0.72] | 0.64 [0.42, 0.85] | 0.60 [0.41, 0.74] | 0.80 [0.66, 0.90] |
| micro | 50 | trivial | 0.40 [0.29, 0.51] | 1.00 [1.00, 1.00] | 0.57 [0.45, 0.67] | 0.73 [0.62, 0.85] |
| micro, only cells with a question | 50 | judge | 0.81 [0.59, 0.93] | 0.42 [0.22, 0.60] | 0.55 [0.32, 0.71] | 0.80 [0.71, 0.88] |
| micro, only cells with a question | 50 | system | 0.67 [0.48, 0.84] | 0.64 [0.42, 0.85] | 0.65 [0.46, 0.80] | 0.78 [0.64, 0.91] |
| micro, only cells with a question | 50 | trivial | 0.40 [0.29, 0.51] | 1.00 [1.00, 1.00] | 0.57 [0.45, 0.67] | 0.60 [0.46, 0.76] |

The CIs are wide because there are only 10 prompts to resample, and they are still only approximate. Cells without a question are always right for the judge (no question, no mismatch in this sample), so the row with only the asked cells is the fairer ROC-AUC.

Paired difference **judge − system**:

| category | Δ F1 | Δ ROC-AUC |
|---|---|---|
| genre | 0.27 [0.00, 0.60] | 0.03 [-0.05, 0.11] |
| instruments | -0.04 [-0.26, 0.21] | 0.05 [-0.17, 0.33] |
| vocals | 0.11 [-0.10, 0.36] | 0.06 [-0.10, 0.24] |
| other | -0.44 [-0.69, -0.22] | -0.15 [-0.45, 0.06] |
| micro | -0.05 [-0.18, 0.04] | 0.07 [-0.02, 0.17] |

Concept Coverage Score (CCS) = mean probability that a requirement of the track is satisfied: judge 0.87, system 0.70 on average (per track: `results/judge_track_scores.csv`). Track level, any mismatch:

| score | ROC-AUC |
|---|---|
| judge CCS | 0.90 |
| system CCS | 0.88 |
| system, highest mismatch score (main results) | 0.88 |

Only 4 tracks have no mismatch and they come from 1 prompt(s), so these ROC-AUC values cannot show which score is better (no CI for the same reason).

Agreement per requirement (satisfied or not). The judge marks 91% as satisfied, the system 82%, so a high % agreement is expected by chance; kappa corrects for that:

| category | requirements | agreement | Cohen's kappa |
|---|---|---|---|
| all | 349 | 84% | 0.32 |
| genre | 36 | 86% | 0.47 |
| instruments | 96 | 82% | 0.04 |
| mood | 80 | 89% | 0.00 |
| other | 70 | 79% | 0.03 |
| tempo | 10 | 90% | 0.00 |
| vocals | 57 | 82% | 0.61 |

Examples of disagreements: `results/judge_examples.csv`.
