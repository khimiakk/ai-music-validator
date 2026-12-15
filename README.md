# AI Music Generation Validator

UCU AI course project. Checks whether AI-generated music follows its text prompt and compares
the result with expert judgements.

Data: [SunoCaps](https://www.kaggle.com/datasets/miguelcivit/sunocaps), 256 Suno tracks =
64 MusicCaps source examples × 4 versions (`_1`/`_2` generated from the aspect list, `_3`/`_4` from the
caption), with expert comments about where a track does not match its prompt. See the [data documentation](data/README.md).

**Final results:** all metric tables [`results/summary.md`](results/summary.md) · final analysis
[`notebooks/05_final_analysis.ipynb`](notebooks/05_final_analysis.ipynb) · audio LLM judge
[`notebooks/06_audio_llm_judge.ipynb`](notebooks/06_audio_llm_judge.ipynb)

**Midterm:** [`notebooks/03_first_results.ipynb`](notebooks/03_first_results.ipynb) ·
[`docs/midterm_status.md`](docs/midterm_status.md) (older numbers)

## What it does

1. Parse each prompt into checkable requirements in 6 categories:
   **genre, instruments, vocals, tempo, mood, other** (e.g. "fast tempo", "female vocals", "no strings").
2. Check every requirement against the audio and give a verdict:

   | verdict | meaning |
   |---|---|
   | `satisfied` | the requirement is met |
   | `ignored` | a requested element is missing (or a prohibited one is present) |
   | `changed` | the element is there but different (e.g. slow instead of fast) |
   | `hallucinated` | something not in the prompt was added |

3. Compare the verdicts with the expert comments (turned into per-category ground truth).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
kaggle datasets download -d miguelcivit/sunocaps -p data/raw --unzip
```

Local dataset layout:

```
data/raw/SunoCaps_dataset.csv
data/raw/audio/<track_id>.mp3     # 256 files; subfolders are fine, aimv.data.audio_path searches them
```

## How to run (in order)

| step | command | status |
|---|---|---|
| 1. audio features (tempo + CLAP embeddings, ~70 s on Apple-silicon MPS) | `python scripts/extract_audio_features.py` | done |
| 2. Essentia scores (Google Colab, ~6.5 s per track) | `notebooks/04_essentia.ipynb` → copy `essentia_scores.csv` to `data/processed/` | done, 256 tracks |
| 3. MuQ-MuLan embeddings (optional) | `python scripts/extract_audio_features.py --muq` | done, 256 tracks |
| 4. expert ground truth | `python scripts/build_ground_truth.py` (`--review` lists drafts) | done; 203 records, none marked for review |
| 5. prompt requirements | `python scripts/parse_prompts.py` (`--examples` prints 8 prompts side by side) | done; 2,170 requirements, covers 98.9% of expert records by category, 96.8% by element |
| 6. verdicts + evaluation | `python scripts/run_validation.py` (~2 min, cached embeddings only) | done; see `results/summary.md` |
| 7. audio LLM judge (optional, Google Colab with a T4 GPU) | `python scripts/make_judge_questions.py` → `notebooks/06_audio_llm_judge.ipynb` → copy `judge_answers.csv` to `data/processed/` | done; 430 questions about 40 tracks |
| 8. judge vs system vs experts | `python scripts/analyze_judge.py`, then step 6 again to put the results into the summary | done |
| 9. final analysis | `notebooks/05_final_analysis.ipynb` | done; category and track-level tables are from the run with CLAP vocals |

- Without `essentia_scores.csv`, step 6 uses CLAP for vocal presence and skips the CLAP vs Essentia and
  CLAP vs MuQ comparisons. Without the MuQ or judge files it skips only those sections.
- Do not repeat `make_judge_questions.py` after the judge has answered: the answers belong to that question file.
- Options of step 6: `--vocals {essentia,clap}`, `--text-mode {phrase,ensemble}`, `--tau`.
- Listening labels are in `results/*_listening.csv` (filled by hand, never overwritten by the scripts).
- Extra checks: `python scripts/check_audio_features.py`, `python scripts/compare_tempo.py`
  (`--score-listening` scores the tempo labels), `python scripts/compare_llm_parser.py`. Tests: `pytest`.

## Reproduce the main result

Install the dependencies and prepare the local inputs as described in [Setup](#setup) and
[How to run](#how-to-run-in-order). Steps 1, 2, 4 and 5 prepare the CLAP audio features,
Essentia scores, expert labels and parsed requirements. Use the complete Essentia score
file for all 256 tracks.

From the repository root, run this command with the prepared inputs:

```sh
test -s data/processed/essentia_scores.csv && python scripts/run_validation.py --vocals essentia --text-mode phrase --tau 0.5 --n-boot 1000
```

Check for `vocal presence model: essentia` in the log. In
[`results/metrics_per_category.csv`](results/metrics_per_category.csv), the
`A_commented` / `modular` / `micro` row reports category-level **micro-F1 0.59**
(95% CI 0.52–0.66). The `trivial` row for the same subset and average reports
**0.48** (95% CI 0.43–0.53). The `micro` average pools genre, instruments, vocals and
other on 183 tracks. The cluster bootstrap uses 1,000 resamples grouped by
`original_id` and seed 0. This run writes local files to `results/` and
`data/processed/`.

## Dashboard

```bash
streamlit run app/dashboard.py
```

Opens at http://localhost:8501. *Overview*: dataset statistics, metric tables and figures. *Track*: filters, audio
player, prompt, expert comment, requirement verdicts and system vs expert per category. It only reads cached files
(`data/raw/`, `data/processed/`, `results/`), so run the steps above first; missing files are skipped with a note.

## Ground truth (expert comments)

The 183 expert comments become 203 mismatch records (`src/aimv/annotations.py`): 99 from the notebook-02
rules and 104 from the manual review batches (01, 02, 04 and 05). No record is marked for review any more:
91 are direct output of the rules, 104 were checked by text and 8 by listening.

Change vs notebook 02: the rule_v2 records "not instrumental" / "does not follow instrumental" mean
the prompt asked for no vocals and the track has vocals, the same as "added voice", so their
error_type is `added` (verdict `ignored`) instead of `incorrect` (`changed`). The notebook-02 rules
alone still give 117 records on 104 tracks; 18 of them now carry source `manual_review_04`.

## Model choices

- **CLAP: `laion/larger_clap_general`** (3 × 10 s windows per track, averaged), for zero-shot checks.
  The HF checkpoint `laion/larger_clap_music` produced near-identical embeddings in our setup
  (tested with two transformers versions), so we use the general LAION CLAP; the original music
  checkpoint via the `laion_clap` package is a later check.
- **Explicit BPM** ("120 bpm"): librosa beat tracker, ±8%, half/double tempo accepted.
- **Tempo words** ("slow", "fast", ...): CLAP zero-shot over *slow / medium / fast tempo music*.
  On the 88 tracks with a tempo word, ROC-AUC for fast vs slow prompts was
  **0.47** (librosa beat tracker), **0.69** (librosa with a flat prior), **0.90** (CLAP).
  CLAP leans towards "slow", so each class probability is divided by its mean over all 256 tracks
  before the argmax (prior correction): satisfied tempo words 42 → 50 of 88.
  On the 24 tracks labelled by listening, the tempo class is right for 33% (librosa), 71% (CLAP) and
  **79%** (CLAP with the prior correction). See `scripts/compare_tempo.py`.
- **Vocal presence: Essentia voice model** (p ≥ 0.5), because it is clearly better than CLAP there
  (accuracy 0.92 vs 0.82). Vocal gender stays with CLAP zero-shot.
- **Verdicts** (`src/aimv/verdicts.py`): every other requirement by CLAP similarity, calibrated as the
  percentile of the track's score among tracks whose prompt does not mention that element
  (satisfied if ≥ tau = 0.5; prohibitions reversed); vocals heard in a track whose prompt says nothing about vocals → `hallucinated`.
- **Text for CLAP:** one phrase per requirement. An ensemble of four phrases was not better (instruments
  ROC-AUC 0.57 vs 0.58), so it is only an option.
- **MuQ-MuLan** (`OpenMuQ/MuQ-MuLan-large`, weights under CC BY-NC 4.0) was tested instead of CLAP with the same
  rules. It is not better overall, so the main system stays CLAP + Essentia voice.
- **Evaluation** (`src/aimv/evaluation.py`): 95% CIs from a cluster bootstrap over `original_id`
  (1000 resamples, seed 0). The main CLAP threshold is fixed at 0.5. A separate threshold-sensitivity
  check and track-level threshold selection use 5-fold GroupKFold over `original_id`.

## Final results (details in `results/summary.md`)

Main system = CLAP + Essentia voice model, tau = 0.5. Main result = the 183 commented tracks, one cell per
track and category, 95% CIs in brackets:

| category | expert positives | F1 | ROC-AUC | trivial baseline F1 |
|---|---|---|---|---|
| vocals | 70 | 0.77 [0.65, 0.87] | 0.88 [0.80, 0.95] | 0.55 |
| other | 72 | 0.64 [0.50, 0.76] | 0.78 [0.68, 0.86] | 0.71 |
| instruments | 36 | 0.37 [0.20, 0.52] | 0.58 [0.44, 0.73] | 0.35 |
| genre | 14 | 0.26 [0.00, 0.52] | 0.76 [0.59, 0.93] | 0.22 |
| **micro (these 4)** | 192 | **0.59 [0.52, 0.66]** | **0.79 [0.73, 0.83]** | 0.48 |

The trivial baseline flags every category that the prompt mentions.

| other checks | data | result |
|---|---|---|
| any mismatch in the track, ROC-AUC | all 256 tracks | 0.60 [0.49, 0.69]; global CLAP similarity 0.56, trivial 0.51 |
| vocal presence, accuracy | all 256 tracks | 0.92 [0.87, 0.96]; CLAP 0.82 [0.75, 0.88], always "vocals" 0.76 |
| vocal presence, listening | 46 tracks where CLAP disagreed with the reference | vocals heard in all 46; Essentia right on 45, CLAP on 0 (by selection) |
| tempo, listening | 24 tracks | accuracy 0.79 |
| instruments, listening (notebook 05) | 30 requirements | accuracy 0.63 |
| emotion, 8 classes, vs the dataset labels | all 256 tracks | accuracy 0.32, macro-F1 0.23 (majority class 0.36 / 0.07) |
| emotion, listening (notebook 05) | 40 tracks | accuracy 0.28, macro-F1 0.19 |
| aspect list vs caption, satisfied share | 64 prompt pairs | 0.70 vs 0.70, no clear difference |
| prompt parser vs Qwen2.5-3B (element coverage) | 187 expert records | rules 96.8%, LLM 48.1% |

**Other audio models** (same rules and calibration; difference to CLAP with 95% CIs, **bold** = CI excludes 0):

| ROC-AUC | CLAP | Essentia − CLAP | MuQ − CLAP |
|---|---|---|---|
| genre | 0.76 | +0.07 [−0.00, 0.16] | +0.02 [−0.08, 0.09] |
| instruments | 0.58 | +0.02 [−0.11, 0.12] | −0.07 [−0.21, 0.05] |
| vocals | 0.84 | +0.04 [−0.04, 0.13] | **−0.21 [−0.33, −0.10]** |
| other | 0.78 | 0 (same CLAP checks) | +0.01 [−0.09, 0.10] |
| micro | 0.78 | +0.02 [−0.01, 0.05] | **−0.06 [−0.13, −0.01]** |
| any mismatch (256 tracks) | 0.62 | −0.00 [−0.07, 0.07] | **−0.12 [−0.22, −0.01]** |
| vocal presence accuracy | 0.82 | **+0.10 [0.01, 0.18]** | **−0.21 [−0.30, −0.12]** |

**Audio LLM judge** (Qwen2-Audio-7B-Instruct, one yes/no question per requirement, 40 tracks of 10 prompts):

| F1 vs experts | judge | main system | judge − system |
|---|---|---|---|
| genre | 0.67 | 0.40 | +0.27 [0.00, 0.60] |
| instruments | 0.36 | 0.40 | −0.04 [−0.26, 0.21] |
| vocals | 0.83 | 0.72 | +0.11 [−0.10, 0.36] |
| other | 0.25 | 0.69 | **−0.44 [−0.69, −0.22]** |
| micro | 0.55 | 0.60 | −0.05 [−0.18, 0.04] |

The judge says "yes" too easily: for 85% of the instruments and 25% of the genres that are not in the prompt.
It agrees with the main system on 84% of the requirements (Cohen's kappa 0.32).

## Limitations

- **Ground truth from comments.** A category without a comment counts as correct, and on all 256 tracks a track
  without a comment counts as OK, so mismatches that the experts did not mention look like our false positives.
- **Few labels.** Genre has only 14 positives, and only 21 of the 183 commented tracks have no mismatch, so these
  CIs are wide. Tempo and mood have no expert mismatches, we can check them only by listening.
- **Instruments** are the weakest check with every model (ROC-AUC 0.52-0.61, all CIs include 0.5): many songs contain
  bass, drums or keyboards that the prompt does not mention, and a missing instrument is hard to confirm.
- **Other:** the trivial baseline has a higher F1 (0.71) than our system (0.64).
- **Track level** is weak: 0.60 [0.49, 0.69], not clearly better than chance or than global CLAP similarity.
- **Vocals reference.** For 211 tracks it is the generator's `Instrumental` setting, not a listening label. The 46
  listened tracks confirm it, but they are not a random sample. The 20 other tracks where Essentia disagrees
  (`results/vocals_listening_extra.csv`) are not labelled yet.
- **Tempo:** "medium" is often heard as slow (17 of 30 medium prompts).
- **Small listening sheets** (24 to 46 rows), and no agreement between two listeners yet.
- **Judge:** only 10 prompts, so its CIs are approximate.
- **One dataset:** the parser word lists were checked on the same 128 prompts and all tracks come from one
  generator, so results on other prompts or generators can be different.

## AI usage

| Tool | Use | Verification |
|---|---|---|
| ChatGPT | Drafting and revising analysis code and notebook explanations, presentation preparation, and help with Git and local run commands | We ran the scripts locally, compared the reported counts and metrics with saved CSVs and notebook outputs, and checked the audio predictions against manual listening labels. |
| Qwen2.5-3B-Instruct | Experimental extraction of requirements from text prompts | We checked extracted fields and source phrases, then measured element-level coverage against eligible expert records. The main pipeline uses the rule-based parser. |
| Qwen2-Audio-7B-Instruct | Experimental yes/no audio judge | We evaluated answers against expert labels and compared the judge with the modular validator on the same evaluated categories. |

## Contribution statement

- **Victoria Khimiak** led data preparation, expert-comment review, manual listening annotations, prompt-parser evaluation, metrics analysis and the final analysis notebook.
- **Sofia Sychak** led audio analysis, model integration and comparison experiments, the audio-judge study and the Streamlit dashboard.
<!-- After both contributors confirm, add: Both team members reviewed and agreed to this contribution statement. -->
