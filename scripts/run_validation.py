"""stage 4: verdicts, CLAP baseline and evaluation against expert labels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aimv import CATEGORIES  # noqa: E402
from aimv.audio.clap import ClapScorer  # noqa: E402
from aimv.audio.tempo import TEMPO_CLASSES, TEMPO_WORD_CLASSES, prior_correct  # noqa: E402
from aimv.data import PROCESSED_DIR, PROJECT_ROOT, load_sunocaps  # noqa: E402
from aimv.evaluation import (MIN_POSITIVES, binary_metrics, category_metrics, cluster_bootstrap,  # noqa: E402
                             fmt_ci, metrics_with_ci, multiclass_metrics_with_ci, oof_threshold_predictions,
                             own_prompt_ranks, paired_difference, with_ci)
from aimv.verdicts import (DEFAULT_TAU, ENSEMBLE_CATEGORIES, ENSEMBLE_TEXTS, ESSENTIA_CSV,  # noqa: E402
                           ESSENTIA_PREFIX, SYSTEMS, TEMPO_COLS, add_essentia_voice, all_verdicts, apply_tau,
                           audio_evidence, clap_percentiles, essentia_percentiles, load_essentia_scores,
                           predictions_per_category, softmax_probs, stack_track_embeddings, system_inputs,
                           use_essentia_voice)
from aimv.vocab import SUNOCAPS_EMOTIONS  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
TAUS = np.round(np.arange(0.30, 0.801, 0.05), 2)
SHOWN_VERDICTS = ["satisfied", "ignored", "changed", "hallucinated"]
MUQ_NPZ, MUQ_META = PROCESSED_DIR / "muq_audio_windows.npz", PROCESSED_DIR / "muq_meta.json"
JUDGE_CSV = RESULTS / "metrics_judge.csv"  # written by analyze_judge.py
VOCAL_SHEETS = ["vocals_listening.csv", "vocals_listening_extra.csv"]  # clap errors, other essentia errors
GT_COLS = ["track_id", "category", "original_id", "prompt_type", "gt_mismatch", "gt_source", "gt_needs_review"]
# chart colours: surface, text, muted text, grid, categorical slots
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def load_inputs():
    reqs = pd.read_csv(PROCESSED_DIR / "requirements.csv")
    reqs["params"] = reqs["params"].map(json.loads)
    df = load_sunocaps().set_index("track_id")
    return dict(
        meta=json.load(open(PROCESSED_DIR / "clap_meta.json")),
        window_embs=dict(np.load(PROCESSED_DIR / "clap_audio_windows.npz")),
        bpm=pd.read_csv(PROCESSED_DIR / "audio_features.csv").set_index("track_id")["bpm"].to_dict(),
        reqs=reqs,
        gt_cat=pd.read_csv(PROCESSED_DIR / "ground_truth_per_category.csv"),
        gt_track=pd.read_csv(PROCESSED_DIR / "ground_truth_per_track.csv"),
        records=pd.read_csv(PROCESSED_DIR / "mismatch_records.csv"),
        prompts=df["actual_prompt"],
        comments=df["Comments"],
    )


def load_muq(reqs, track_ids, ensemble=()):
    """MuQ-MuLan evidence and scores, same texts and calibration as CLAP."""
    if not MUQ_NPZ.exists():
        return None
    from aimv.audio.muq import MuQScorer

    meta = json.load(open(MUQ_META))
    scorer = MuQScorer(meta["model"])  # text embeddings only
    window_embs = dict(np.load(MUQ_NPZ))
    _, E = stack_track_embeddings({t: window_embs[t] for t in track_ids})
    evidence = audio_evidence(track_ids, E, scorer.embed_text, meta["logit_scale"])
    return dict(E=E, embed_text=scorer.embed_text, evidence=evidence,
                scores=clap_percentiles(reqs, track_ids, E, scorer.embed_text, ensemble),
                class_means=evidence[TEMPO_COLS].mean().to_numpy())


def subsets(cells: pd.DataFrame) -> dict:
    """ground-truth subsets: commented, commented and reviewed, all tracks."""
    a = cells[cells["gt_source"] != "no_comment_assumed_ok"]
    return {"A_commented": a, "A_reviewed": a[~a["gt_needs_review"]], "B_all": cells}


def evaluate_categories(preds, n_boot):
    """per-category metrics, modular system vs trivial baseline, every subset."""
    frames = []
    for name, cells in subsets(preds).items():
        trivial = cells.assign(pred_mismatch=cells["n_requirements"] > 0, pred_score=cells["n_requirements"])
        for system, c in (("modular", cells), ("trivial", trivial)):
            frames.append(category_metrics(c, CATEGORIES, n_boot).assign(system=system, subset=name))
    return pd.concat(frames, ignore_index=True)


def prompt_similarity(track_ids, E, prompts, embed_text) -> pd.Series:
    """similarity of every track to its whole prompt."""
    texts = sorted(set(prompts[track_ids]))
    text_emb = dict(zip(texts, embed_text(texts)))
    return pd.Series([float(e @ text_emb[prompts[t]]) for t, e in zip(track_ids, E)], index=track_ids)


def evaluate_track_level(preds, gt_track, track_ids, E, prompts, embed_text, n_boot):
    """track-level any_mismatch: modular vs CLAP similarity vs trivial."""
    per_track = preds.groupby("track_id").agg(modular=("pred_score", "max"), modular_any=("pred_mismatch", "any"),
                                              trivial=("n_requirements", lambda n: (n > 0).sum()))
    per_track["prompt_similarity"] = prompt_similarity(track_ids, E, prompts, embed_text)
    t = gt_track.set_index("track_id").join(per_track)

    rows, roc = [], {}
    for name, part in (("A_commented", t[t["has_comment"]]), ("B_all", t)):
        y, groups = part["any_mismatch"].to_numpy(bool), part["original_id"].to_numpy()
        systems = {"modular system": part["modular"], "CLAP global similarity": -part["prompt_similarity"],
                   "trivial (n categories with a requirement)": part["trivial"]}
        for system, score in systems.items():
            pred, thresholds = oof_threshold_predictions(y, score.to_numpy(float), groups)
            rows.append(dict(subset=name, system=system, thresholds=", ".join(f"{x:.3g}" for x in thresholds),
                             **metrics_with_ci(y, pred, score, groups, n_boot)))
            if name == "B_all":
                roc[system] = roc_curve(y, score)
        rows.append(dict(subset=name, system="modular (own rule: any category flagged)", thresholds="",
                         **metrics_with_ci(y, part["modular_any"].to_numpy(bool), part["modular"], groups, n_boot)))
    return pd.DataFrame(rows), roc


def tau_sweep(verdicts, gt_cat, track_ids, n_boot):
    """tau sweep of per-category F1, plus tau chosen by GroupKFold."""
    a_keys = gt_cat[gt_cat["gt_source"] != "no_comment_assumed_ok"]
    enough = [c for c in CATEGORIES if a_keys.loc[a_keys["category"] == c, "gt_mismatch"].sum() >= MIN_POSITIVES]
    cells, by_tau, rows = None, {}, []
    for tau in TAUS:
        p = predictions_per_category(apply_tau(verdicts, tau), track_ids).merge(a_keys, on=["track_id", "category"])
        cells = p if cells is None else cells
        by_tau[tau] = p["pred_mismatch"].to_numpy(bool)
        y, cat = p["gt_mismatch"].to_numpy(bool), p["category"].to_numpy()
        row = {c: binary_metrics(y[cat == c], by_tau[tau][cat == c])["f1"] for c in enough}
        m = np.isin(cat, enough)
        rows.append(dict(tau=tau, **row, micro=binary_metrics(y[m], by_tau[tau][m])["f1"]))
    sweep = pd.DataFrame(rows)

    y, cat, groups = cells["gt_mismatch"].to_numpy(bool), cells["category"].to_numpy(), cells["original_id"]
    m = np.isin(cat, enough)
    oof, chosen = np.zeros(len(y), bool), []
    for train, test in GroupKFold(n_splits=5).split(np.zeros((len(y), 1)), y, groups):
        tr = train[m[train]]
        best = max(TAUS, key=lambda t: binary_metrics(y[tr], by_tau[t][tr])["f1"])
        chosen.append(float(best))
        oof[test] = by_tau[best][test]
    cv = category_metrics(cells.assign(pred_mismatch=oof), CATEGORIES, n_boot)
    cv["chosen_taus"] = ", ".join(f"{t:.2f}" for t in chosen)
    return sweep, cv, enough


def evaluate_vocals(evidence, gt_track, reqs, comments, n_boot):
    """vocal presence vs vocals_present_gt; disagreements go to listening sheet."""
    v = gt_track.set_index("track_id")[["original_id", "vocals_present_gt", "vocals_gt_source"]].join(evidence["p_vocals"])
    v["y"] = v["vocals_present_gt"].astype(int)
    v["pred"] = (v["p_vocals"] >= 0.5).astype(int)
    rows = []
    for source, part in (("comment", v[v["vocals_gt_source"] == "comment"]),
                         ("instrumental_flag", v[v["vocals_gt_source"] == "instrumental_flag"]), ("all", v)):
        rows.append(dict(label_source=source, **multiclass_metrics_with_ci(part["y"], part["pred"], [0, 1],
                                                                          part["original_id"], n_boot)))
    vocal_reqs = reqs[(reqs["category"] == "vocals") & (reqs["value"] == "vocals")]
    says = vocal_reqs.groupby("track_id")["polarity"].min().map({1: "asks for vocals", -1: "no vocals"})
    disagree = v[v["y"] != v["pred"]].assign(prompt_says=lambda d: d.index.map(says).fillna("not mentioned"),
                                             expert_comment=lambda d: d.index.map(comments))
    sheet = disagree.reset_index()[["track_id", "vocals_gt_source", "vocals_present_gt", "p_vocals",
                                    "prompt_says", "expert_comment"]].round({"p_vocals": 3})
    sheet["my_label"] = ""  # vocals / no vocals, by listening
    path = RESULTS / "vocals_listening.csv"
    if path.exists():
        print(f"  {path.name} already exists, not overwriting it")
    else:
        sheet.to_csv(path, index=False)
    # new disagreements that are not in the first sheet
    extra = sheet[~sheet["track_id"].isin(pd.read_csv(path)["track_id"])]
    extra_path = RESULTS / "vocals_listening_extra.csv"
    if extra_path.exists():
        print(f"  {extra_path.name} already exists, not overwriting it")
    elif len(extra):
        extra.to_csv(extra_path, index=False)
    return pd.DataFrame(rows), len(sheet), len(extra)


def evaluate_vocals_listening(p_vocals):
    """accuracy of each vocals model on the labelled listening sheets."""
    rows = []
    for name in VOCAL_SHEETS:
        if not (RESULTS / name).exists():
            continue
        sheet = pd.read_csv(RESULTS / name, dtype={"my_label": str}).set_index("track_id")
        label = sheet["my_label"].fillna("").str.strip().str.lower()
        sheet, label = sheet[label.isin(["vocals", "no vocals"])], label[label.isin(["vocals", "no vocals"])]
        if sheet.empty:
            continue
        heard = label == "vocals"
        for system, p in p_vocals.items():
            rows.append(dict(sheet=name, system=system, n=len(sheet), heard_vocals=int(heard.sum()),
                             gt_confirmed=int((heard == (sheet["vocals_present_gt"] == 1)).sum()),
                             correct=int((heard == (p.loc[sheet.index] >= 0.5)).sum())))
    out = pd.DataFrame(rows, columns=["sheet", "system", "n", "heard_vocals", "gt_confirmed", "correct"])
    return out.assign(accuracy=out["correct"] / out["n"])


def evaluate_tempo_listening(verdicts, evidence, class_means):
    """accuracy of tempo verdicts against the filled tempo listening sheet."""
    sheet = pd.read_csv(RESULTS / "tempo_listening.csv", dtype=str).fillna("")
    sheet["my_label"] = sheet["my_label"].str.strip().str.lower()
    sheet = sheet[sheet["my_label"].isin(TEMPO_CLASSES)]
    if sheet.empty:
        return None
    tempo = verdicts[verdicts["check"] == "tempo"].set_index("track_id")
    rows = []
    for _, r in sheet.iterrows():
        word = tempo.loc[r["track_id"], "value"]
        top = TEMPO_CLASSES[int(np.argmax(prior_correct(evidence.loc[r["track_id"], TEMPO_COLS].to_numpy(float),
                                                        class_means)))]
        truth = "satisfied" if r["my_label"] in TEMPO_WORD_CLASSES[word] else "changed"
        rows.append(dict(verdict_ok=tempo.loc[r["track_id"], "verdict"] == truth, class_ok=top == r["my_label"]))
    rows = pd.DataFrame(rows)
    return dict(n=len(rows), verdict_accuracy=rows["verdict_ok"].mean(), class_accuracy=rows["class_ok"].mean())


def evaluate_emotion(E, track_ids, gt_track, embed_text, logit_scale, n_boot):
    """zero-shot CLAP emotion vs emotion_gt, plus majority-class baseline."""
    gt = gt_track.set_index("track_id").loc[track_ids]
    P = softmax_probs(E, embed_text([f"{e} music" for e in SUNOCAPS_EMOTIONS]), logit_scale)
    labels = np.array(SUNOCAPS_EMOTIONS)
    majority = gt["emotion_gt"].value_counts().idxmax()
    preds = {"CLAP zero-shot": labels[P.argmax(1)],
             "CLAP zero-shot + prior correction": labels[(P / P.mean(0)).argmax(1)],
             f"majority class ({majority})": np.full(len(gt), majority)}
    rows = [dict(method=m, **multiclass_metrics_with_ci(gt["emotion_gt"], p, SUNOCAPS_EMOTIONS, gt["original_id"],
                                                        n_boot)) for m, p in preds.items()]
    confusion = pd.crosstab(pd.Categorical(gt["emotion_gt"], SUNOCAPS_EMOTIONS),
                            pd.Categorical(preds["CLAP zero-shot"], SUNOCAPS_EMOTIONS),
                            rownames=["expert emotion"], colnames=["CLAP zero-shot"], dropna=False)
    return pd.DataFrame(rows), confusion


def verdict_shares(verdicts, records, gt_track):
    """verdict shares per category, model vs experts, commented tracks."""
    commented = set(gt_track.loc[gt_track["has_comment"], "track_id"])
    v = verdicts[verdicts["track_id"].isin(commented)]
    model = pd.crosstab(v["category"], v["verdict"]).reindex(index=CATEGORIES, columns=SHOWN_VERDICTS, fill_value=0)
    checked = v["verdict"].isin(["satisfied", "ignored", "changed"])  # requirement rows with a real verdict
    n_req = v[checked].groupby("category").size().reindex(CATEGORIES, fill_value=0)
    rec = records[records["track_id"].isin(commented)]
    experts = pd.crosstab(rec["category"], rec["verdict"]).reindex(index=CATEGORIES, columns=SHOWN_VERDICTS,
                                                                   fill_value=0)
    experts["satisfied"] = (n_req - experts["ignored"] - experts["changed"]).clip(lower=0)
    rows = []
    for source, counts in (("model", model), ("experts", experts)):
        shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
        for cat in CATEGORIES:
            rows.append(dict(source=source, category=cat, n=int(counts.loc[cat].sum()),
                             **{f"n_{k}": int(counts.loc[cat, k]) for k in SHOWN_VERDICTS},
                             **{f"share_{k}": shares.loc[cat, k] for k in SHOWN_VERDICTS}))
    return pd.DataFrame(rows)


def prompt_type_comparison(verdicts, gt_track, n_boot):
    """aspect_list vs caption, paired within original_id."""
    v = verdicts[(verdicts["check"] != "vocal_hallucination") & verdicts["verdict"].isin(["satisfied", "ignored",
                                                                                           "changed"])]
    measures = {"model: share of satisfied requirements (all categories)": v}
    for cat in CATEGORIES:
        measures[f"model: share of satisfied requirements ({cat})"] = v[v["category"] == cat]
    rows = []
    for name, part in measures.items():
        per_track = part.assign(ok=part["verdict"] == "satisfied").groupby(
            ["original_id", "prompt_type", "track_id"])["ok"].mean()
        rows.append(paired_row(name, per_track.groupby(["original_id", "prompt_type"]).mean().unstack(), n_boot))
    expert = gt_track.groupby(["original_id", "prompt_type"])["any_mismatch"].mean().unstack()
    rows.append(paired_row("experts: share of tracks with a mismatch (no comment = OK)", expert, n_boot))
    return pd.DataFrame(rows)


def track_level_parts(gt, score):
    """subset -> (y, out-of-fold prediction, score, groups) for any mismatch."""
    t = gt.join(score.rename("score"))
    parts = {}
    for name, part in (("A_commented", t[t["has_comment"]]), ("B_all", t)):
        y, groups, score = part["any_mismatch"].to_numpy(bool), part["original_id"].to_numpy(), part["score"]
        pred, _ = oof_threshold_predictions(y, score.to_numpy(float), groups)
        parts[name] = (y, pred, score.to_numpy(float), groups)
    return parts


def paired_systems(a, b, gt, n_boot):
    """paired differences system b - system a, all levels."""
    paired = []
    cells_a, cells_b = a["cells"], b["cells"]
    cat = cells_a["category"].to_numpy()
    y = cells_a["gt_mismatch"].to_numpy(bool)
    enough = [c for c in CATEGORIES if y[cat == c].sum() >= MIN_POSITIVES]
    for c in enough + ["micro"]:
        m = np.isin(cat, enough) if c == "micro" else cat == c
        diff = paired_difference(y[m], cells_a["pred_mismatch"].to_numpy()[m], cells_a["pred_score"].to_numpy()[m],
                                 cells_b["pred_mismatch"].to_numpy()[m], cells_b["pred_score"].to_numpy()[m],
                                 cells_a["original_id"].to_numpy()[m], n_boot)
        paired.append(dict(level="category", subset="A_commented", category=c, **diff))
    paired += paired_track_level(a["track"], b["track"], "track", n_boot)
    y_v = gt["vocals_present_gt"].astype(int).to_numpy()
    acc = lambda i: {"accuracy_diff": float(np.mean(b["vocals"][i] == y_v[i]) - np.mean(a["vocals"][i] == y_v[i]))}  # noqa: E731
    boot = cluster_bootstrap(acc, gt["original_id"].to_numpy(), n_boot)
    paired.append(dict(level="vocal presence", subset="all", category="accuracy",
                       **with_ci(acc(np.arange(len(y_v))), boot, ["accuracy_diff"])))
    return paired


def paired_track_level(a, b, level, n_boot):
    """paired track-level differences b - a for both subsets."""
    return [dict(level=level, subset=name, category="any mismatch",
                 **paired_difference(y, pred_a, score_a, *b[name][1:3], groups, n_boot))
            for name, (y, pred_a, score_a, groups) in a.items()]


def compare_systems(inp, track_ids, evidence, clap_scores, class_means, tau, essentia, n_boot, muq=None):
    """compare CLAP, Essentia, their average and MuQ, with paired differences."""
    ess_scores = essentia_percentiles(inp["reqs"], essentia, track_ids)
    ev_all = add_essentia_voice(evidence, essentia)
    gt = inp["gt_track"].set_index("track_id")
    per_cat, track, vocals, all_v = [], [], [], []
    kept = {}  # system -> subset-A cells, track-level parts, vocal predictions
    for system in SYSTEMS + (["muq"] if muq else []):
        if system == "muq":
            ev, scores, means = muq["evidence"], muq["scores"], muq["class_means"]
        else:
            ev, scores = system_inputs(system, ev_all, clap_scores, ess_scores)
            means = class_means
        v = all_verdicts(inp["reqs"], ev, scores, means, tau, inp["bpm"])
        all_v.append(v.assign(system=system))
        preds = predictions_per_category(v, track_ids).merge(inp["gt_cat"][GT_COLS], on=["track_id", "category"])
        parts = subsets(preds)
        for name in ("A_commented", "B_all"):
            per_cat.append(category_metrics(parts[name], CATEGORIES, n_boot).assign(system=system, subset=name))
            if system == "clap":  # the trivial baseline does not depend on the audio model
                cells = parts[name]
                trivial = cells.assign(pred_mismatch=cells["n_requirements"] > 0, pred_score=cells["n_requirements"])
                per_cat.append(category_metrics(trivial, CATEGORIES, n_boot).assign(system="trivial", subset=name))
        track_parts = track_level_parts(gt, preds.groupby("track_id")["pred_score"].max())
        for name, (y, pred, score, groups) in track_parts.items():
            track.append(dict(system=system, subset=name, **metrics_with_ci(y, pred, score, groups, n_boot)))
        vv = gt.join(ev["p_vocals"])
        vocal_pred = (vv["p_vocals"] >= 0.5).astype(int)
        vocals.append(dict(system=system, **multiclass_metrics_with_ci(
            vv["vocals_present_gt"].astype(int), vocal_pred, [0, 1], vv["original_id"], n_boot)))
        kept[system] = dict(cells=parts["A_commented"], track=track_parts, vocals=vocal_pred.to_numpy())

    paired = pd.DataFrame(paired_systems(kept["clap"], kept["essentia"], gt, n_boot))
    muq_paired = None
    if muq:
        muq_paired = pd.DataFrame(paired_systems(kept["clap"], kept["muq"], gt, n_boot))

    n_ess = int(inp["reqs"]["check"].isin(ESSENTIA_PREFIX).sum())
    info = dict(tracks=len(essentia), missing_tracks=len(set(track_ids) - set(essentia.index)),
                essentia_requirements=n_ess, with_essentia_score=int(ess_scores["score_pct"].notna().sum()),
                with_voice_score=int(ev_all["p_voice"].notna().sum()))
    return (pd.concat(per_cat, ignore_index=True), pd.DataFrame(track), pd.DataFrame(vocals), paired,
            info, pd.concat(all_v), muq_paired)


def compare_global_similarity(inp, track_ids, models, n_boot):
    """whole prompt vs track as mismatch score, CLAP vs MuQ."""
    gt = inp["gt_track"].set_index("track_id")
    rows, parts = [], {}
    for name, (E, embed_text) in models.items():
        parts[name] = track_level_parts(gt, -prompt_similarity(track_ids, E, inp["prompts"], embed_text))
        for subset, (y, pred, score, groups) in parts[name].items():
            rows.append(dict(system=name, subset=subset, **metrics_with_ci(y, pred, score, groups, n_boot)))
    paired = paired_track_level(parts["clap"], parts["muq"], "track (global similarity)", n_boot)
    return pd.DataFrame(rows), pd.DataFrame(paired)


def muq_comparison(sys_cat, sys_track, sys_vocals, sim_track, paired):
    """CLAP and MuQ values next to their paired difference."""
    keys, cols = ["level", "subset", "category"], ["f1", "roc_auc", "accuracy"]
    values = pd.concat([sys_cat.assign(level="category"), sys_track.assign(level="track", category="any mismatch"),
                        sim_track.assign(level="track (global similarity)", category="any mismatch"),
                        sys_vocals.assign(level="vocal presence", subset="all", category="accuracy")])
    for system in ("clap", "muq"):
        part = values.loc[values["system"] == system, keys + cols]
        paired = paired.merge(part.rename(columns={c: f"{c}_{system}" for c in cols}), on=keys)
    return paired


def compare_retrieval(inp, track_ids, models):
    """rank of each track's own prompt among 64 prompts."""
    info = inp["gt_track"].set_index("track_id").loc[track_ids]
    rows = []
    for name, (E, embed_text) in models.items():
        for prompt_type in sorted(info["prompt_type"].unique()):
            m = (info["prompt_type"] == prompt_type).to_numpy()
            part = info[m]
            first = part.drop_duplicates("original_id")
            own = part["original_id"].map({o: i for i, o in enumerate(first["original_id"])}).to_numpy()
            ranks = own_prompt_ranks(E[m], embed_text(inp["prompts"][first.index].tolist()), own)
            rows.append(dict(system=name, prompt_type=prompt_type, tracks=len(ranks), prompts=len(first),
                             median_rank=np.median(ranks), top1=np.mean(ranks == 1), top5=np.mean(ranks <= 5)))
    return pd.DataFrame(rows)


def compare_text_modes(inp, track_ids, E, evidence, embed_text, class_means, tau, n_boot):
    """text ensemble vs single phrase on the same cells."""
    gt = inp["gt_track"].set_index("track_id")
    modes = {"phrase": [], "instruments": ["instruments"], "genre": ["genre"],
             "instruments + genre": ["instruments", "genre"]}
    parts = {}  # mode -> {(level, subset, category): (y, pred, score, groups)}
    for mode, categories in modes.items():
        scores = clap_percentiles(inp["reqs"], track_ids, E, embed_text, categories)
        v = all_verdicts(inp["reqs"], evidence, scores, class_means, tau, inp["bpm"])
        preds = predictions_per_category(v, track_ids).merge(inp["gt_cat"][GT_COLS], on=["track_id", "category"])
        cells = subsets(preds)["A_commented"]
        positives = cells.groupby("category")["gt_mismatch"].sum()
        enough = [c for c in CATEGORIES if positives[c] >= MIN_POSITIVES]
        parts[mode] = {}
        for c, names in (("instruments", ["instruments"]), ("genre", ["genre"]), ("micro", enough)):
            m = cells[cells["category"].isin(names)]
            parts[mode]["category", "A_commented", c] = (m["gt_mismatch"].to_numpy(bool), m["pred_mismatch"],
                                                         m["pred_score"], m["original_id"].to_numpy())
        for name, part in track_level_parts(gt, preds.groupby("track_id")["pred_score"].max()).items():
            parts[mode]["track", name, "any mismatch"] = part

    rows = []
    for mode in list(modes)[1:]:
        for key, (y, pred_a, score_a, groups) in parts["phrase"].items():
            if key[2] in ("instruments", "genre") and key[2] not in modes[mode]:
                continue  # this category is the same in both modes
            _, pred_b, score_b, _ = parts[mode][key]
            a, b = binary_metrics(y, pred_a, score_a), binary_metrics(y, pred_b, score_b)
            rows.append(dict(ensemble_for=mode, level=key[0], subset=key[1], category=key[2],
                             f1_phrase=a["f1"], f1_ensemble=b["f1"], roc_auc_phrase=a["roc_auc"],
                             roc_auc_ensemble=b["roc_auc"],
                             **paired_difference(y, pred_a, score_a, pred_b, score_b, groups, n_boot)))
    return pd.DataFrame(rows)


def paired_row(name, wide, n_boot):
    wide = wide.dropna()
    diff = (wide["aspect_list"] - wide["caption"]).to_numpy()
    boot = cluster_bootstrap(lambda i: {"diff": diff[i].mean()}, wide.index.to_numpy(), n_boot)
    p = wilcoxon(diff).pvalue if np.any(diff != 0) else np.nan
    return dict(measure=name, n_pairs=len(diff), aspect_list=wide["aspect_list"].mean(), caption=wide["caption"].mean(),
                **with_ci({"diff": diff.mean()}, boot, ["diff"]), wilcoxon_p=p)


def _axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)


def plot_tau_sweep(sweep, cv, enough, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURFACE)
    _axes(ax)
    for color, c in zip(SLOTS, enough):
        ax.plot(sweep["tau"], sweep[c], color=color, linewidth=2, marker="o", markersize=4, label=c)
    ax.plot(sweep["tau"], sweep["micro"], color=INK, linewidth=2, linestyle="--", label="micro (these 4)")
    ax.axvline(DEFAULT_TAU, color=MUTED, linewidth=1, linestyle=":")
    ax.text(DEFAULT_TAU + 0.005, ax.get_ylim()[1], " default tau", color=MUTED, va="top", fontsize=8)
    ax.set_xlabel("tau (CLAP checks: satisfied if score percentile >= tau)", color=MUTED)
    ax.set_ylabel("F1 (subset A, commented tracks)", color=MUTED)
    ax.set_title(f"F1 per category vs tau  (GroupKFold picks: {cv['chosen_taus'].iloc[0]})", loc="left",
                 color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_verdict_shares(shares, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=SURFACE, sharey=True)
    for ax, source in zip(axes, ("model", "experts")):
        _axes(ax)
        ax.grid(False)
        part = shares[shares["source"] == source].set_index("category").loc[CATEGORIES[::-1]]
        left = np.zeros(len(part))
        for color, k in zip(SLOTS, SHOWN_VERDICTS):
            vals = part[f"share_{k}"].fillna(0).to_numpy()
            ax.barh(part.index, vals, left=left, color=color, edgecolor=SURFACE, linewidth=2, label=k, height=0.6)
            left += vals
        ax.set_xlim(0, 1)
        ax.set_title(f"{source} (commented tracks)", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("share of verdicts", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.18))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_emotion_confusion(confusion, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5), facecolor=SURFACE)
    m = confusion.to_numpy()
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(confusion.columns)), confusion.columns, rotation=45, ha="right", color=MUTED)
    ax.set_yticks(range(len(confusion.index)), confusion.index, color=MUTED)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > m.max() / 2 else INK)
    ax.set_xlabel("CLAP zero-shot", color=MUTED)
    ax.set_ylabel("expert emotion", color=MUTED)
    ax.set_title("Emotion: expert label vs CLAP zero-shot (256 tracks)", loc="left", color=INK, fontsize=10)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_track_roc(roc, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5), facecolor=SURFACE)
    _axes(ax)
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    for color, (system, (fpr, tpr, _)) in zip(SLOTS, roc.items()):
        ax.plot(fpr, tpr, color=color, linewidth=2, label=system)
    ax.set_xlabel("false positive rate", color=MUTED)
    ax.set_ylabel("true positive rate", color=MUTED)
    ax.set_title("Track-level any mismatch (subset B, 256 tracks)", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def md_table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def judge_section(path) -> list[str]:
    """summary section about the audio LLM judge, from its metrics file."""
    m = pd.read_csv(path).set_index(["part", "system", "category", "metric"])

    def val(*key):
        return m.loc[key, "value"]

    def ci(*key):
        return fmt_ci(m.loc[key], "value")

    def categories(part, system, metric):
        keys = [k for k in m.index if k[0] == part and k[1] == system and k[3] == metric]
        return list(dict.fromkeys(k[2] for k in keys))

    out = ["## 13. Audio LLM judge (40 tracks)", "",
           "`Qwen2-Audio-7B-Instruct` answers one yes/no question per requirement about 30 s from the middle of the "
           "track (notebook 06, `scripts/analyze_judge.py`). 40 tracks of 10 prompts, all commented by the experts "
           "(subset A). *System* = our main system on the same tracks.", "",
           f"{val('answers', 'judge', 'all', 'questions'):.0f} questions: "
           f"{val('answers', 'judge', 'all', 'without_answer'):.0f} without an answer, "
           f"{val('answers', 'judge', 'all', 'unclear_answer'):.0f} answered with neither yes nor no; "
           f"{val('answers', 'judge', 'all', 'seconds_per_question'):.1f} s per question, "
           f"{val('answers', 'judge', 'all', 'seconds_per_track'):.1f} s per track.", ""]

    controls = {c: val("controls", "judge", c, "share_yes") for c in categories("controls", "judge", "share_yes")}
    high = [c for c, share in controls.items() if c != "all" and share >= 0.5]
    if high:
        out += [f"**The judge tends to say \"yes\" to everything it is asked about {' and '.join(high)}.**", ""]
    out += ["Controls ask about an instrument or genre that is not in the prompt, so the expected answer is \"no\" "
            "(nobody checked by listening that the element is really absent). Share of \"yes\": "
            + ", ".join(f"{c} {share:.0%}" for c, share in controls.items()) + ". For elements the prompt asks for: "
            + ", ".join(f"{c} {val('requirements', 'judge', c, 'share_yes'):.0%}"
                        for c in categories("requirements", "judge", "share_yes")) + ".", ""]

    rows = []
    for c in categories("cells", "judge", "f1"):
        positives = f"{m.loc[('cells', 'judge', c, 'f1'), 'positives']:.0f}"
        if ("cells", "experts", c, "prompts_with_mismatch") in m.index:
            positives += f" ({val('cells', 'experts', c, 'prompts_with_mismatch'):.0f} prompts)"
        for system in ("judge", "system", "trivial"):
            rows.append([c, positives, system] + [ci("cells", system, c, k)
                                                  for k in ("precision", "recall", "f1", "roc_auc")])
    out += ["Against the expert labels, same cells:", "",
            md_table(["category", "positives", "system", "precision", "recall", "F1", "ROC-AUC"], rows), "",
            "The CIs are wide because there are only 10 prompts to resample, and they are still only approximate. "
            "Cells without a question are always right for the judge (no question, no mismatch in this sample), so the "
            "row with only the asked cells is the fairer ROC-AUC.", ""]
    diff = "judge - system"
    rows = [[c, ci(diff, diff, c, "f1_diff"), ci(diff, diff, c, "roc_auc_diff")]
            for c in categories(diff, diff, "f1_diff")]
    out += ["Paired difference **judge − system**:", "", md_table(["category", "Δ F1", "Δ ROC-AUC"], rows), ""]

    rows = [[k[1], f"{val(*k):.2f}"] for k in m.index if k[0] == "track" and k[3] == "roc_auc"]
    out += ["Concept Coverage Score (CCS) = mean probability that a requirement of the track is satisfied: judge "
            f"{val('track', 'judge CCS', 'all', 'mean'):.2f}, system {val('track', 'system CCS', 'all', 'mean'):.2f} "
            "on average (per track: `results/judge_track_scores.csv`). Track level, any mismatch:", "",
            md_table(["score", "ROC-AUC"], rows), "",
            f"Only {val('track', 'experts', 'no mismatch', 'tracks'):.0f} tracks have no mismatch and they come from "
            f"{val('track', 'experts', 'no mismatch', 'prompts'):.0f} prompt(s), so these ROC-AUC values cannot show "
            "which score is better (no CI for the same reason).", ""]

    pair = "judge vs system"
    rows = [[c, f"{m.loc[('agreement', pair, c, 'share'), 'n']:.0f}", f"{val('agreement', pair, c, 'share'):.0%}",
             f"{val('agreement', pair, c, 'kappa'):.2f}"] for c in categories("agreement", pair, "share")]
    out += [f"Agreement per requirement (satisfied or not). The judge marks "
            f"{val('agreement', 'judge', 'all', 'share_satisfied'):.0%} as satisfied, the system "
            f"{val('agreement', 'system', 'all', 'share_satisfied'):.0%}, so a high % agreement is expected by chance; "
            "kappa corrects for that:", "", md_table(["category", "requirements", "agreement", "Cohen's kappa"], rows),
            "", "Examples of disagreements: `results/judge_examples.csv`.", ""]
    return out


def vocals_listening_section(listening):
    """summary lines for the vocal listening check."""
    out = ["Listening check (labels from `results/vocals_listening*.csv`):", ""]
    if listening.empty:
        return out + ["No vocal labels yet.", ""]
    rows = [[r["sheet"], r["system"], f"{r['heard_vocals']}/{r['n']}", f"{r['gt_confirmed']}/{r['n']}",
             f"{r['correct']}/{r['n']} ({r['accuracy']:.2f})"] for _, r in listening.iterrows()]
    out += [md_table(["sheet", "system", "vocals heard", "reference confirmed", "system correct"], rows), "",
            "These are not random samples: `vocals_listening.csv` has the tracks where CLAP disagreed with the "
            "reference, `vocals_listening_extra.csv` the other tracks where Essentia did. So the first sheet is "
            "biased against CLAP and the second against Essentia; the accuracy on all 256 tracks is the fair "
            "comparison.", ""]
    missing = [name for name in VOCAL_SHEETS if name not in set(listening["sheet"])]
    if missing:
        out += [f"Not labelled yet: {', '.join(f'`{name}`' for name in missing)}.", ""]
    return out


def write_summary(path, n_boot, tau, per_cat, track, sweep_cv, enough, vocals, n_vocal_sheet, n_vocal_extra,
                  vocals_listen, tempo_listen, emotion, shares, ptype, verdicts, vocals_model, text_mode, text_modes,
                  systems=None, muq_tables=None):
    voice = {"clap": "CLAP", "essentia": "Essentia"}[vocals_model]
    out = ["# Results summary", "",
           f"Model `laion/larger_clap_general` (cached embeddings), tau = {tau}, 95% CIs from a cluster bootstrap "
           f"over original_id ({n_boot} resamples). Subset A = commented tracks (main result), "
           "A-reviewed = A without cells that still need review, B = all 256 tracks with no comment = OK. "
           f"Categories with fewer than {MIN_POSITIVES} expert positives are marked *not enough labels*.", "",
           "Scores for ROC-AUC (`pred_score` = max over the requirements of a category): 1 - score percentile for "
           f"CLAP checks, the probability of the wrong answer for vocal presence / hallucination ({voice}) and "
           "gender (CLAP), 0/1 for the rule-based tempo check. `essentia_*` requirements use CLAP here; "
           "section 10 compares the two models.", ""]

    counts = verdicts["verdict"].value_counts()
    out += ["## Verdicts", "", f"{len(verdicts)} rows: " + ", ".join(f"{k} {counts.get(k, 0)}" for k in
            SHOWN_VERDICTS + ["not_checked", "none", "unknown"]) + " (none = no hallucinated vocals).", ""]

    out += ["## 1. Per category, subset A (main result)", ""]
    a = per_cat[(per_cat["subset"] == "A_commented")]
    rows = []
    for _, r in a[a["system"] == "modular"].iterrows():
        triv = a[(a["system"] == "trivial") & (a["category"] == r["category"])].iloc[0]
        rows.append([r["category"], r["support"], r["n"], fmt_ci(r, "precision"), fmt_ci(r, "recall"),
                     fmt_ci(r, "f1"), fmt_ci(r, "roc_auc"), fmt_ci(triv, "f1"), r["note"]])
    out += [md_table(["category", "positives", "cells", "precision", "recall", "F1", "ROC-AUC", "trivial F1", "note"],
                     rows), "",
            "Experts never flagged tempo or mood, so every model flag there counts as a false positive; those rows "
            "are not an evaluation of the tempo / mood checks.", ""]

    out += ["## 2. Micro / macro across GT subsets", ""]
    rows = []
    for _, r in per_cat[per_cat["category"].isin(["micro", "macro"])].iterrows():
        rows.append([r["subset"], r["system"], r["category"], fmt_ci(r, "precision"), fmt_ci(r, "recall"),
                     fmt_ci(r, "f1"), fmt_ci(r, "roc_auc")])
    out += [md_table(["subset", "system", "average", "precision", "recall", "F1", "ROC-AUC"], rows),
            "", f"Micro and macro use the categories with enough labels ({', '.join(enough)}).", ""]

    out += ["## 3. Track level: any mismatch", ""]
    rows = [[r["subset"], r["system"], f"{r['support']}/{r['n']}", fmt_ci(r, "roc_auc"), fmt_ci(r, "f1"),
             fmt_ci(r, "precision"), fmt_ci(r, "recall")] for _, r in track.iterrows()]
    out += [md_table(["subset", "system", "positives", "ROC-AUC", "F1", "precision", "recall"], rows), "",
            "F1 uses a threshold chosen on the other folds (5-fold GroupKFold over original_id). Subset A has very "
            "few negatives, so its ROC-AUC is noisy; B is the more informative track-level comparison.", ""]

    out += ["## 4. tau for the CLAP checks", "", f"GroupKFold picks tau = {sweep_cv['chosen_taus'].iloc[0]} "
            "(one per fold). Out-of-fold F1 with the chosen tau vs the default:", ""]
    a_mod = a[a["system"] == "modular"].set_index("category")
    rows = [[c, fmt_ci(a_mod.loc[c], "f1"), fmt_ci(sweep_cv.set_index("category").loc[c], "f1")]
            for c in enough + ["micro", "macro"]]
    out += [md_table(["category", f"F1, tau = {tau}", "F1, tau by GroupKFold"], rows), "",
            "![tau sweep](figures/tau_sweep.png)", ""]

    out += [f"## 5. Vocal presence ({voice} vs vocals_present_gt)", ""]
    if vocals_model == "essentia":
        out += ["The main system uses the Essentia voice model for vocal presence and hallucinated vocals "
                "(CLAP where the Essentia score is missing). Vocal gender and all other checks use CLAP.", ""]
    rows = [[r["label_source"], r["n"], fmt_ci(r, "accuracy"), fmt_ci(r, "macro_f1")] for _, r in vocals.iterrows()]
    out += [md_table(["label source", "tracks", "accuracy", "macro-F1"], rows), "",
            f"{n_vocal_sheet} disagreements: {n_vocal_sheet - n_vocal_extra} are in `results/vocals_listening.csv`, "
            f"{n_vocal_extra} in `results/vocals_listening_extra.csv`.", ""]
    out += vocals_listening_section(vocals_listen)

    out += ["## 6. Tempo (listening check)", ""]
    if tempo_listen is None:
        out += ["`results/tempo_listening.csv` is not labelled yet, so there is no tempo accuracy.", ""]
    else:
        out += [f"{tempo_listen['n']} labelled tracks: verdict accuracy {tempo_listen['verdict_accuracy']:.2f}, "
                f"tempo class accuracy {tempo_listen['class_accuracy']:.2f}.", ""]

    out += ["## 7. Emotion (8 SunoCaps emotions, zero-shot)", ""]
    rows = [[r["method"], fmt_ci(r, "accuracy"), fmt_ci(r, "macro_f1")] for _, r in emotion.iterrows()]
    out += [md_table(["method", "accuracy", "macro-F1"], rows), "", "![emotion](figures/emotion_confusion.png)", ""]

    out += ["## 8. Verdict shares per category (commented tracks)", ""]
    rows = [[r["source"], r["category"], r["n"]] + [f"{r[f'share_{k}']:.2f}" if pd.notna(r[f'share_{k}']) else "–"
                                                   for k in SHOWN_VERDICTS] for _, r in shares.iterrows()]
    out += [md_table(["source", "category", "n"] + SHOWN_VERDICTS, rows), "",
            "Expert *satisfied* = parsed requirements minus expert ignored/changed records (approximation).", "",
            "![verdict shares](figures/verdict_shares.png)", ""]

    out += ["## 9. Aspect list vs caption (paired within original_id)", ""]
    rows = [[r["measure"], r["n_pairs"], f"{r['aspect_list']:.3f}", f"{r['caption']:.3f}",
             fmt_ci(r, "diff", 3), f"{r['wilcoxon_p']:.3f}" if pd.notna(r["wilcoxon_p"]) else "–"]
            for _, r in ptype.iterrows()]
    out += [md_table(["measure", "pairs", "aspect list", "caption", "difference (aspect - caption)", "Wilcoxon p"],
                     rows), "", "Rates, not counts: aspect prompts have ~10.5 requirements, captions ~6.5.", ""]

    out += ["## 10. CLAP vs Essentia vs their average", ""]
    if systems is None:
        out += [f"`data/processed/{ESSENTIA_CSV.name}` not found, so this comparison is skipped. Run "
                "`notebooks/04_essentia.ipynb` in Colab and copy the file to `data/processed/`.", ""]
    else:
        sys_cat, sys_track, sys_vocals, sys_paired, info = systems
        out += [f"Essentia scores for {info['tracks']} tracks ({info['missing_tracks']} missing). "
                f"{info['with_essentia_score']} of {info['essentia_requirements']} `essentia_*` requirements got an "
                "Essentia score (the rest keep CLAP: label not in the Essentia models or track missing); "
                f"{info['with_voice_score']} tracks have an Essentia voice score. Same verdict rules, tau and "
                "calibration for every system; subset A (commented tracks).", ""]
        a = sys_cat[sys_cat["subset"] == "A_commented"]
        rows = []
        for c in enough + ["micro", "macro"]:
            r = {s: a[(a["system"] == s) & (a["category"] == c)].iloc[0] for s in SYSTEMS + ["trivial"]}
            rows.append([c, r["clap"]["support"]] + [fmt_ci(r[s], "f1") for s in SYSTEMS + ["trivial"]]
                        + [fmt_ci(r[s], "roc_auc") for s in SYSTEMS])
        out += [md_table(["category", "positives", "F1 CLAP", "F1 Essentia", "F1 average", "F1 trivial",
                          "AUC CLAP", "AUC Essentia", "AUC average"], rows), ""]
        rows = [[r["subset"], r["system"], fmt_ci(r, "roc_auc"), fmt_ci(r, "f1")] for _, r in sys_track.iterrows()
                if r["system"] in SYSTEMS]
        out += ["Track level (any mismatch):", "", md_table(["subset", "system", "ROC-AUC", "F1"], rows), ""]
        rows = [[r["system"], fmt_ci(r, "accuracy"), fmt_ci(r, "macro_f1")] for _, r in sys_vocals.iterrows()
                if r["system"] in SYSTEMS]
        out += ["Vocal presence vs `vocals_present_gt` (all 256 tracks):", "",
                md_table(["system", "accuracy", "macro-F1"], rows), ""]
        rows = []
        for _, r in sys_paired.iterrows():
            if r["level"] == "vocal presence":
                rows.append([r["level"], r["subset"], "accuracy", fmt_ci(r, "accuracy_diff"), ""])
            else:
                rows.append([r["level"], r["subset"], r["category"], fmt_ci(r, "f1_diff"), fmt_ci(r, "roc_auc_diff")])
        out += ["Paired difference **Essentia − CLAP** (same bootstrap resamples for both; a CI that excludes 0 "
                "means a real difference):", "",
                md_table(["level", "subset", "category", "Δ F1 (or Δ accuracy)", "Δ ROC-AUC"], rows), ""]

    out += ["## 11. Text prompts: single phrase vs ensemble", "",
            "Ensemble = normalised mean of " + ", ".join(f'"{t.format(x="{x}")}"' for t in ENSEMBLE_TEXTS)
            + "; prohibitions keep the single phrase. Same cells, paired difference ensemble − phrase. "
            f"The main system uses: **{text_mode}**.", ""]
    rows = [[r["ensemble_for"], r["subset"], r["category"], f"{r['f1_phrase']:.3f}", f"{r['f1_ensemble']:.3f}",
             fmt_ci(r, "f1_diff", 3), f"{r['roc_auc_phrase']:.3f}", f"{r['roc_auc_ensemble']:.3f}",
             fmt_ci(r, "roc_auc_diff", 3)] for _, r in text_modes.iterrows()]
    out += [md_table(["ensemble for", "subset", "category", "F1 phrase", "F1 ensemble", "Δ F1", "AUC phrase",
                      "AUC ensemble", "Δ ROC-AUC"], rows), ""]

    out += ["## 12. CLAP vs MuQ-MuLan", ""]
    if muq_tables is None:
        out += [f"`data/processed/{MUQ_NPZ.name}` not found, so this comparison is skipped. Run "
                "`scripts/extract_audio_features.py --muq`.", ""]
    else:
        retrieval, comparison, muq_tempo = muq_tables
        out += ["Model `OpenMuQ/MuQ-MuLan-large` (24 kHz audio) with the same 3 x 10 s windows, requirements, texts, "
                "percentile calibration and tau. Both systems are zero-shot for everything, also for vocals and tempo, "
                "so CLAP here is the `clap` system of section 10. The main system stays CLAP.", "",
                "Sanity check, rank of each track's own prompt among the 64 prompts of its type (random = 32.5):", ""]
        rows = [[r["system"], r["prompt_type"], r["tracks"], f"{r['median_rank']:.1f}", f"{r['top1']:.1%}",
                 f"{r['top5']:.1%}"] for _, r in retrieval.iterrows()]
        out += [md_table(["model", "prompt type", "tracks", "median rank", "top-1", "top-5"], rows), "",
                "Paired difference **MuQ − CLAP** (same cells and bootstrap resamples):", ""]
        rows = [[r["level"], r["subset"], r["category"], f"{r['f1_clap']:.3f}", f"{r['f1_muq']:.3f}",
                 fmt_ci(r, "f1_diff", 3), f"{r['roc_auc_clap']:.3f}", f"{r['roc_auc_muq']:.3f}",
                 fmt_ci(r, "roc_auc_diff", 3)] for _, r in comparison[comparison["level"] != "vocal presence"].iterrows()]
        out += [md_table(["level", "subset", "category", "F1 CLAP", "F1 MuQ", "Δ F1", "AUC CLAP", "AUC MuQ",
                          "Δ ROC-AUC"], rows), "",
                "Global similarity = the whole prompt vs the track, without requirements.", ""]
        v = comparison[comparison["level"] == "vocal presence"].iloc[0]
        out += [f"Vocal presence accuracy (256 tracks): CLAP {v['accuracy_clap']:.3f}, MuQ {v['accuracy_muq']:.3f}, "
                f"difference {fmt_ci(v, 'accuracy_diff', 3)}.", ""]
        if tempo_listen and muq_tempo:
            out += [f"Tempo verdict accuracy ({muq_tempo['n']} listened tracks): CLAP "
                    f"{tempo_listen['verdict_accuracy']:.2f}, MuQ {muq_tempo['verdict_accuracy']:.2f}.", ""]
    if JUDGE_CSV.exists():
        out += judge_section(JUDGE_CSV)
    path.write_text("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--vocals", choices=["essentia", "clap"], default="essentia")
    ap.add_argument("--text-mode", choices=["phrase", "ensemble"], default="phrase")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    inp = load_inputs()
    scorer = ClapScorer(inp["meta"]["model"])  # text embeddings only
    logit_scale = inp["meta"]["logit_scale"]
    track_ids, E = stack_track_embeddings(inp["window_embs"])

    print("verdicts ...", flush=True)
    clap_evidence = audio_evidence(track_ids, E, scorer.embed_text, logit_scale)
    essentia = load_essentia_scores()
    vocals_model = args.vocals if essentia is not None else "clap"
    evidence = use_essentia_voice(clap_evidence, essentia) if vocals_model == "essentia" else clap_evidence
    print(f"vocal presence model: {vocals_model}")
    class_means = evidence[TEMPO_COLS].mean().to_numpy()
    ensemble = ENSEMBLE_CATEGORIES if args.text_mode == "ensemble" else []
    clap_scores = clap_percentiles(inp["reqs"], track_ids, E, scorer.embed_text, ensemble)
    verdicts = all_verdicts(inp["reqs"], evidence, clap_scores, class_means, args.tau, inp["bpm"])
    verdicts.assign(params=verdicts["params"].map(lambda p: json.dumps(p) if isinstance(p, dict) else "")).to_csv(
        PROCESSED_DIR / "requirement_verdicts.csv", index=False)
    preds = predictions_per_category(verdicts, track_ids).merge(inp["gt_cat"][GT_COLS], on=["track_id", "category"])
    preds.to_csv(PROCESSED_DIR / "predictions_per_category.csv", index=False)
    print(verdicts["verdict"].value_counts().to_string())

    print("per-category metrics ...", flush=True)
    per_cat = evaluate_categories(preds, args.n_boot)
    per_cat.to_csv(RESULTS / "metrics_per_category.csv", index=False)

    print("track level ...", flush=True)
    track, roc = evaluate_track_level(preds, inp["gt_track"], track_ids, E, inp["prompts"], scorer.embed_text,
                                      args.n_boot)
    track.to_csv(RESULTS / "metrics_track_level.csv", index=False)
    plot_track_roc(roc, FIGURES / "track_level_roc.png")

    print("tau sweep ...", flush=True)
    sweep, sweep_cv, enough = tau_sweep(verdicts, inp["gt_cat"], track_ids, args.n_boot)
    sweep.to_csv(RESULTS / "metrics_tau_sweep.csv", index=False)
    sweep_cv.to_csv(RESULTS / "metrics_tau_cv.csv", index=False)
    plot_tau_sweep(sweep, sweep_cv, enough, FIGURES / "tau_sweep.png")

    print("vocals, tempo, emotion ...", flush=True)
    vocals, n_vocal_sheet, n_vocal_extra = evaluate_vocals(evidence, inp["gt_track"], inp["reqs"], inp["comments"],
                                                           args.n_boot)
    vocals.to_csv(RESULTS / "metrics_vocals.csv", index=False)
    p_vocals = {"CLAP": clap_evidence["p_vocals"]}
    if essentia is not None:
        p_vocals["Essentia"] = use_essentia_voice(clap_evidence, essentia)["p_vocals"]
    vocals_listen = evaluate_vocals_listening(p_vocals)
    vocals_listen.to_csv(RESULTS / "metrics_vocals_listening.csv", index=False)
    tempo_listen = evaluate_tempo_listening(verdicts, evidence, class_means)
    emotion, confusion = evaluate_emotion(E, track_ids, inp["gt_track"], scorer.embed_text, logit_scale, args.n_boot)
    emotion.to_csv(RESULTS / "metrics_emotion.csv", index=False)
    confusion.to_csv(RESULTS / "metrics_emotion_confusion.csv")
    plot_emotion_confusion(confusion, FIGURES / "emotion_confusion.png")

    print("analysis ...", flush=True)
    shares = verdict_shares(verdicts, inp["records"], inp["gt_track"])
    shares.to_csv(RESULTS / "metrics_verdict_shares.csv", index=False)
    plot_verdict_shares(shares, FIGURES / "verdict_shares.png")
    ptype = prompt_type_comparison(verdicts, inp["gt_track"], args.n_boot)
    ptype.to_csv(RESULTS / "metrics_prompt_type.csv", index=False)

    print("text modes ...", flush=True)
    text_modes = compare_text_modes(inp, track_ids, E, evidence, scorer.embed_text, class_means, args.tau, args.n_boot)
    text_modes.to_csv(RESULTS / "metrics_text_modes.csv", index=False)

    systems, muq_tables = None, None
    if essentia is None:
        print(f"no {ESSENTIA_CSV.name} in data/processed/ - skipping the Essentia comparison "
              "(run notebooks/04_essentia.ipynb in Colab first)")
    else:
        muq = load_muq(inp["reqs"], track_ids, ensemble)
        if muq is None:
            print(f"no {MUQ_NPZ.name} - skipping MuQ (run scripts/extract_audio_features.py --muq first)")
        print(f"CLAP vs Essentia vs average{' vs MuQ' if muq else ''} ({len(essentia)} tracks with Essentia scores) ...",
              flush=True)
        sys_cat, sys_track, sys_vocals, sys_paired, info, sys_verdicts, muq_paired = compare_systems(
            inp, track_ids, clap_evidence, clap_scores, class_means, args.tau, essentia, args.n_boot, muq)
        if muq:
            models = {"clap": (E, scorer.embed_text), "muq": (muq["E"], muq["embed_text"])}
            retrieval = compare_retrieval(inp, track_ids, models)
            retrieval.to_csv(RESULTS / "metrics_muq_retrieval.csv", index=False)
            sim_track, sim_paired = compare_global_similarity(inp, track_ids, models, args.n_boot)
            comparison = muq_comparison(sys_cat, sys_track, sys_vocals, sim_track, pd.concat([muq_paired, sim_paired]))
            comparison.to_csv(RESULTS / "metrics_muq_vs_clap.csv", index=False)
            sim_track["system"] += " global similarity"
            sys_track = pd.concat([sys_track, sim_track], ignore_index=True)
            muq_tempo = evaluate_tempo_listening(sys_verdicts[sys_verdicts["system"] == "muq"], muq["evidence"],
                                                 muq["class_means"])
            muq_tables = (retrieval, comparison, muq_tempo)
        sys_cat.to_csv(RESULTS / "metrics_systems_per_category.csv", index=False)
        sys_track.to_csv(RESULTS / "metrics_systems_track_level.csv", index=False)
        sys_vocals.to_csv(RESULTS / "metrics_systems_vocals.csv", index=False)
        sys_paired.to_csv(RESULTS / "metrics_systems_paired.csv", index=False)
        sys_verdicts.drop(columns=["params"]).to_csv(PROCESSED_DIR / "requirement_verdicts_systems.csv", index=False)
        systems = (sys_cat, sys_track, sys_vocals, sys_paired, info)

    write_summary(RESULTS / "summary.md", args.n_boot, args.tau, per_cat, track, sweep_cv, enough, vocals,
                  n_vocal_sheet, n_vocal_extra, vocals_listen, tempo_listen, emotion, shares, ptype, verdicts, vocals_model,
                  args.text_mode, text_modes, systems, muq_tables)
    print(f"done -> {RESULTS / 'summary.md'}")


if __name__ == "__main__":
    main()
