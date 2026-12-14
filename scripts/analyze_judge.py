"""audio LLM judge vs the main system vs experts, 40 tracks.

Needs judge_answers.csv (notebook 06) and requirement_verdicts.csv (run_validation.py).
Rerun run_validation.py afterwards to put the results into summary.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aimv import CATEGORIES  # noqa: E402
from aimv.data import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from aimv.evaluation import (METRICS, MIN_POSITIVES, category_metrics, metrics_with_ci,  # noqa: E402
                             paired_difference)
from aimv.verdicts import clap_verdict, predictions_per_category  # noqa: E402
from parse_prompts import element_hit  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
ASKED = "micro, only cells with a question"
N_EXAMPLES = 5


def judge_verdicts(answers: pd.DataFrame) -> pd.DataFrame:
    """verdict and mismatch score per requirement; "yes" breaks a prohibition."""
    v = answers[answers["is_control"] == 0].copy()
    v["mismatch_score"] = np.where(v["polarity"] > 0, 1 - v["p_yes"], v["p_yes"])
    v["verdict"] = [clap_verdict(p, polarity, tau=0.5) for p, polarity in zip(v["p_yes"], v["polarity"])]
    return v


def coverage_score(verdicts: pd.DataFrame) -> pd.Series:
    """Concept Coverage Score: mean probability that a requirement is satisfied."""
    v = verdicts[(verdicts["check"] != "vocal_hallucination") & (verdicts["verdict"] != "not_checked")]
    return (1 - v["mismatch_score"]).groupby(v["track_id"]).mean()


class Table:
    """long table, one number per row."""

    def __init__(self):
        self.rows = []

    def add(self, part, system, category, metric, value, lo=np.nan, hi=np.nan, n=np.nan, positives=np.nan):
        self.rows.append(dict(part=part, system=system, category=category, metric=metric, value=value, value_lo=lo,
                              value_hi=hi, n=n, positives=positives))

    def add_metrics(self, part, system, category, r, metrics):
        for k in metrics:
            self.add(part, system, category, k, r[k], r[f"{k}_lo"], r[f"{k}_hi"], r.get("n"), r.get("support"))


def check_answers(table, questions, answers):
    """answered questions, failures, time and share of yes."""
    answered = questions["question_id"].isin(answers["question_id"])
    unclear = answers["yes_no_mass"] < 0.5  # neither yes nor no
    table.add("answers", "judge", "all", "questions", len(questions))
    table.add("answers", "judge", "all", "without_answer", int((~answered).sum()))
    table.add("answers", "judge", "all", "unclear_answer", int(unclear.sum()))
    table.add("answers", "judge", "all", "seconds_per_question", answers["seconds"].mean())
    table.add("answers", "judge", "all", "seconds_per_track", answers.groupby("track_id")["seconds"].sum().mean())
    yes = answers.assign(yes=answers["p_yes"] >= 0.5)
    for part, rows in (("controls", yes[yes["is_control"] == 1]), ("requirements", yes[yes["polarity"] > 0])):
        table.add(part, "judge", "all", "share_yes", rows["yes"].mean(), n=len(rows))
        for category, g in rows.groupby("category"):
            table.add(part, "judge", category, "share_yes", g["yes"].mean(), n=len(g))


def compare_cells(table, judge, system, track_ids, gt_cat):
    """judge, system and trivial baseline on the same cells."""
    cells = {name: predictions_per_category(v, track_ids).merge(gt_cat, on=["track_id", "category"])
             for name, v in (("judge", judge), ("system", system))}
    c = cells["judge"]
    cells["trivial"] = c.assign(pred_mismatch=c["n_requirements"] > 0, pred_score=c["n_requirements"])
    positives = c.groupby("category")["gt_mismatch"].sum()
    enough = [k for k in CATEGORIES if positives[k] >= MIN_POSITIVES]
    asked = c["category"].isin(enough) & (c["n_requirements"] > 0)
    for name, part in cells.items():
        rows = category_metrics(part, CATEGORIES).set_index("category")
        for k in enough + ["micro"]:
            table.add_metrics("cells", name, k, rows.loc[k], METRICS)
        p = part[asked]
        table.add_metrics("cells", name, ASKED, metrics_with_ci(p["gt_mismatch"], p["pred_mismatch"], p["pred_score"],
                                                                p["original_id"]), METRICS)
    prompts = c[c["gt_mismatch"] == 1].groupby("category")["original_id"].nunique()
    for k in enough:
        table.add("cells", "experts", k, "prompts_with_mismatch", prompts[k])
    a, b = cells["system"], cells["judge"]
    for k in enough + ["micro"]:
        m = a["category"].isin(enough) if k == "micro" else a["category"] == k
        table.add_metrics("judge - system", "judge - system", k, paired_difference(
            a["gt_mismatch"][m], a["pred_mismatch"][m], a["pred_score"][m], b["pred_mismatch"][m], b["pred_score"][m],
            a["original_id"][m]), ["f1_diff", "roc_auc_diff"])


def compare_tracks(table, judge, system, tracks) -> pd.DataFrame:
    """coverage score per track and its ROC-AUC against any_mismatch."""
    t = tracks[["track_id", "original_id", "any_mismatch"]].set_index("track_id")
    t["judge_ccs"], t["system_ccs"] = coverage_score(judge), coverage_score(system)
    t["system_max_mismatch"] = system.groupby("track_id")["mismatch_score"].max()
    for name, score in (("judge CCS", -t["judge_ccs"]), ("system CCS", -t["system_ccs"]),
                        ("system, highest mismatch score (main results)", t["system_max_mismatch"])):
        table.add("track", name, "any mismatch", "roc_auc", roc_auc_score(t["any_mismatch"], score), n=len(t),
                  positives=t["any_mismatch"].sum())
    table.add("track", "judge CCS", "all", "mean", t["judge_ccs"].mean(), n=len(t))
    table.add("track", "system CCS", "all", "mean", t["system_ccs"].mean(), n=len(t))
    clean = t[t["any_mismatch"] == 0]
    table.add("track", "experts", "no mismatch", "tracks", len(clean))
    table.add("track", "experts", "no mismatch", "prompts", clean["original_id"].nunique())
    return t.reset_index()


def compare_requirements(table, judge, system) -> pd.DataFrame:
    """agreement of judge and system, satisfied or not."""
    both = judge.merge(system[["req_id", "verdict", "mismatch_score"]], on="req_id", suffixes=("_judge", "_system"))
    both = both[both["verdict_system"] != "not_checked"]
    both["judge_ok"], both["system_ok"] = both["verdict_judge"] == "satisfied", both["verdict_system"] == "satisfied"
    for category, g in [("all", both), *both.groupby("category")]:
        table.add("agreement", "judge vs system", category, "share", (g["judge_ok"] == g["system_ok"]).mean(), n=len(g))
        table.add("agreement", "judge vs system", category, "kappa", cohen_kappa_score(g["judge_ok"], g["system_ok"]),
                  n=len(g))
    for name in ("judge", "system"):
        table.add("agreement", name, "all", "share_satisfied", both[f"{name}_ok"].mean(), n=len(both))
    return both[both["judge_ok"] != both["system_ok"]]


def disagreements_with_comment(disagree, tracks, records) -> pd.DataFrame:
    """disagreements where the expert says this element is wrong."""
    expected = records.groupby(["track_id", "category"])["expected"].agg(list)
    hit = [any(element_hit(e, pd.DataFrame([dict(value=r.value, phrase=r.value, polarity=r.polarity)]))
               for e in expected.get((r.track_id, r.category), [])) for r in disagree.itertuples()]
    d = disagree[hit].merge(tracks[["track_id", "original_id", "actual_prompt", "expert_comment"]], on="track_id")
    d["gap"] = (d["mismatch_score_judge"] - d["mismatch_score_system"]).abs()
    d["requirement"] = np.where(d["polarity"] > 0, d["value"], "no " + d["value"])
    # the expert found a mismatch, so "satisfied" is wrong
    d["expert_agrees_with"] = np.where(d["judge_ok"], "system", "judge")
    return d.sort_values("gap", ascending=False)


def main():
    questions = pd.read_csv(PROCESSED_DIR / "judge_questions.csv")
    answers = pd.read_csv(PROCESSED_DIR / "judge_answers.csv")
    tracks = pd.read_csv(PROCESSED_DIR / "judge_tracks.csv")
    verdicts = pd.read_csv(PROCESSED_DIR / "requirement_verdicts.csv")
    gt_cat = pd.read_csv(PROCESSED_DIR / "ground_truth_per_category.csv")
    records = pd.read_csv(PROCESSED_DIR / "mismatch_records.csv")
    track_ids = tracks["track_id"].tolist()
    judge, system = judge_verdicts(answers), verdicts[verdicts["track_id"].isin(track_ids)]

    table = Table()
    check_answers(table, questions, answers)
    compare_cells(table, judge, system, track_ids, gt_cat)
    scores = compare_tracks(table, judge, system, tracks)
    disagree = compare_requirements(table, judge, system)
    commented = disagreements_with_comment(disagree, tracks, records)
    # biggest disagreements, one per prompt
    examples = commented.drop_duplicates("original_id").head(N_EXAMPLES).rename(columns={
        "actual_prompt": "prompt", "answer": "judge_answer", "verdict_judge": "judge_verdict",
        "verdict_system": "system_verdict"})

    metrics = pd.DataFrame(table.rows)
    metrics.to_csv(RESULTS / "metrics_judge.csv", index=False)
    scores.to_csv(RESULTS / "judge_track_scores.csv", index=False)
    examples[["track_id", "prompt", "category", "requirement", "question", "judge_answer", "p_yes", "judge_verdict",
              "system_verdict", "expert_comment", "expert_agrees_with"]].to_csv(RESULTS / "judge_examples.csv", index=False)

    print(metrics.round(3).drop(columns="positives").to_string(index=False, na_rep=""))
    print(f"\n{len(disagree)} disagreements, {len(commented)} about an element the expert marked as wrong; "
          f"the expert agrees with: {commented['expert_agrees_with'].value_counts().to_dict()}")
    print(examples[["track_id", "requirement", "judge_answer", "p_yes", "system_verdict", "expert_comment",
                    "expert_agrees_with"]].to_string(index=False))


if __name__ == "__main__":
    main()
