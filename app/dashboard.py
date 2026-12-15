"""dashboard: dataset statistics and per-track view, cached files only."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from aimv import CATEGORIES  # noqa: E402
from aimv.data import PROCESSED_DIR, PROJECT_ROOT, RAW_CSV, audio_path, load_sunocaps  # noqa: E402
from aimv.evaluation import fmt_ci  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
BLUE = "#2a78d6"
VERDICT_COLORS = {"satisfied": "#0aac23", "changed": "#fbb315", "ignored": "#dc3c3d", "hallucinated": "#7a5cd6"}
POLARITY = {1: "wanted", -1: "not wanted", 0: "not in prompt"}
METRICS = ["precision", "recall", "f1", "roc_auc"]


@st.cache_data
def read_file(path, mtime):
    """mtime is here to reload files after a rerun."""
    return load_sunocaps(path) if path == RAW_CSV else pd.read_csv(path)


def load(path):
    """cached table, or None with a note if missing."""
    if not path.exists():
        st.info(f"{path.name} not found, this part is skipped.")
        return None
    return read_file(path, path.stat().st_mtime)


def count_by_category(df):
    return df["category"].value_counts().reindex(CATEGORIES, fill_value=0)


def mark(mismatch):
    return "✗" if mismatch else "✓"


def color_verdict(verdict):
    return f"background-color: {VERDICT_COLORS[verdict]}55" if verdict in VERDICT_COLORS else ""


def key_numbers(df, reqs, records):
    numbers = {"tracks": len(df), "original prompts": df["original_id"].nunique(),
               "commented tracks": df["Comments"].notna().sum(),
               "requirements": "–" if reqs is None else len(reqs),
               "expert mismatch records": "–" if records is None else len(records)}
    for col, (label, value) in zip(st.columns(len(numbers)), numbers.items()):
        col.metric(label, value)


def category_charts(reqs, records):
    # horizontal charts swap x_label and y_label
    left, right = st.columns(2)
    if reqs is not None:
        left.subheader("Requirements per category")
        left.bar_chart(count_by_category(reqs), horizontal=True, sort=False, color=BLUE, x_label="",
                       y_label="requirements", height=280)
    if records is not None:
        right.subheader("Expert mismatches per category")
        right.bar_chart(count_by_category(records), horizontal=True, sort=False, color=BLUE, x_label="",
                        y_label="records", height=280)


def verdict_charts():
    st.subheader("Verdict shares per category (commented tracks)")
    shares = load(RESULTS / "metrics_verdict_shares.csv")
    if shares is None:
        return
    for col, source in zip(st.columns(2), ["model", "experts"]):
        part = shares[shares["source"] == source].set_index("category")
        part = part[[f"share_{v}" for v in VERDICT_COLORS]].set_axis(list(VERDICT_COLORS), axis=1)
        col.markdown(f"**{source}**")
        col.bar_chart(part, horizontal=True, sort=False, color=list(VERDICT_COLORS.values()),
                      x_label="", y_label="share of verdicts", height=320)


def metric_tables():
    st.subheader("Per-category metrics (subset A, commented tracks)")
    per_cat = load(RESULTS / "metrics_per_category.csv")
    if per_cat is not None:
        a = per_cat[per_cat["subset"] == "A_commented"]
        trivial = a[a["system"] == "trivial"].set_index("category")
        rows = [{"category": r["category"], "positives": r["support"], **{m: fmt_ci(r, m) for m in METRICS},
                 "trivial f1": fmt_ci(trivial.loc[r["category"]], "f1")}
                for _, r in a[a["system"] == "modular"].iterrows()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("95% CIs in brackets. Experts never flagged tempo or mood, so those rows are not an evaluation.")

    st.subheader("Track level: any mismatch")
    track = load(RESULTS / "metrics_track_level.csv")
    if track is not None:
        track = track[~track["system"].str.contains("own rule")]
        rows = [{"subset": r["subset"], "system": r["system"], "positives": f"{r['support']}/{r['n']}",
                 **{m: fmt_ci(r, m) for m in METRICS}} for _, r in track.iterrows()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("A = commented tracks, B = all 256 tracks (no comment = OK).")

    st.subheader("Aspect list vs caption")
    ptype = load(RESULTS / "metrics_prompt_type.csv")
    if ptype is not None:
        rows = [{"measure": r["measure"], "pairs": r["n_pairs"], "aspect list": round(r["aspect_list"], 3),
                 "caption": round(r["caption"], 3), "difference": fmt_ci(r, "diff", 3),
                 "Wilcoxon p": round(r["wilcoxon_p"], 3)} for _, r in ptype.iterrows()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def all_results():
    st.subheader("All metric tables")
    files = {p.name: p for p in sorted(RESULTS.glob("metrics_*.csv"))}
    if files:
        st.dataframe(load(files[st.selectbox("file", list(files))]), hide_index=True)
    else:
        st.info("no metrics files in results/ yet.")

    st.subheader("Figures")
    st.caption("Saved figures for the report; they use their own colours.")
    columns = st.columns(2)
    for i, path in enumerate(sorted((RESULTS / "figures").glob("*.png"))):
        columns[i % 2].image(str(path), caption=path.stem.replace("_", " "), width="stretch")


def overview(df):
    st.title("AI Music Generation Validator")
    reqs = load(PROCESSED_DIR / "requirements.csv")
    records = load(PROCESSED_DIR / "mismatch_records.csv")
    key_numbers(df, reqs, records)
    category_charts(reqs, records)
    verdict_charts()
    metric_tables()
    all_results()


def filter_tracks(df, verdicts, preds):
    """track ids that pass all filters."""
    cols = st.columns(5)
    prompt_type = cols[0].selectbox("prompt type", ["all", "aspect_list", "caption"])
    comment = cols[1].selectbox("has expert comment", ["all", "yes", "no"])
    category = cols[2].selectbox("category", ["all"] + CATEGORIES)
    verdict = cols[3].selectbox("verdict", ["all"] + list(VERDICT_COLORS))
    mismatch = cols[4].selectbox("expert says mismatch", ["all", "yes", "no"])

    keep = pd.Series(True, index=df["track_id"])
    if prompt_type != "all":
        keep &= (df["prompt_type"] == prompt_type).to_numpy()
    if comment != "all":
        keep &= (df["Comments"].notna() == (comment == "yes")).to_numpy()
    if verdicts is not None and (category != "all" or verdict != "all"):
        v = verdicts
        if category != "all":
            v = v[v["category"] == category]
        if verdict != "all":
            v = v[v["verdict"] == verdict]
        keep &= keep.index.isin(v["track_id"])
    if preds is not None and mismatch != "all":
        p = preds if category == "all" else preds[preds["category"] == category]
        flagged = keep.index.isin(p.loc[p["gt_mismatch"] == 1, "track_id"])
        keep &= flagged if mismatch == "yes" else ~flagged
    return list(keep.index[keep])


def track_info(row):
    try:
        st.audio(str(audio_path(row["track_id"])))
    except FileNotFoundError:
        st.info("audio file not found in data/raw/audio.")
    has_comment = pd.notna(row["Comments"])
    st.markdown(f"**Prompt** ({row['prompt_type']})")
    st.text(row["actual_prompt"])
    st.markdown("**Expert comment**")
    st.text(row["Comments"] if has_comment else "no comment")
    st.markdown("**Emotion label**")
    st.text(row["emotion_clean"])
    return has_comment


def requirements_table(verdicts):
    st.subheader("Requirements")
    table = verdicts[["category", "value", "polarity", "check", "verdict", "mismatch_score"]].copy()
    table["polarity"] = table["polarity"].map(POLARITY)
    table = table.rename(columns={"mismatch_score": "score"})
    st.dataframe(table.style.map(color_verdict, subset=["verdict"]).format({"score": "{:.2f}"}), hide_index=True)
    st.caption("score: 0 = follows the prompt, 1 = mismatch. Checks named essentia_* are scored by CLAP here.")


def system_vs_expert(preds, has_comment):
    st.subheader("System vs expert")
    rows = []
    for _, r in preds.iterrows():
        # vocals are checked even if the prompt skips them
        checked = r["n_requirements"] > 0 or r["category"] == "vocals"
        rows.append({"category": r["category"], "requirements": r["n_requirements"],
                     "system": mark(r["pred_mismatch"]) if checked else "–",
                     "expert": mark(r["gt_mismatch"]) if checked or r["gt_mismatch"] else "–",
                     "agree": "yes" if r["pred_mismatch"] == r["gt_mismatch"] else "no"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("✓ follows the prompt, ✗ mismatch, – not in the prompt.")

    st.subheader("Track level")
    left, right = st.columns(2)
    left.metric("system mismatch score (highest category)", f"{preds['pred_score'].max():.2f}")
    right.metric("expert label", "✗ mismatch" if preds["gt_mismatch"].any() else "✓ no mismatch")
    if not has_comment:
        st.caption("No expert comment, so the track is counted as OK.")


def track_page(df):
    st.title("Track")
    verdicts = load(PROCESSED_DIR / "requirement_verdicts.csv")
    preds = load(PROCESSED_DIR / "predictions_per_category.csv")
    tracks = filter_tracks(df, verdicts, preds)
    if not tracks:
        st.warning("No tracks match these filters.")
        return
    track_id = st.selectbox(f"track ({len(tracks)} match)", tracks)
    has_comment = track_info(df.set_index("track_id", drop=False).loc[track_id])
    if verdicts is not None:
        requirements_table(verdicts[verdicts["track_id"] == track_id])
    if preds is not None:
        system_vs_expert(preds[preds["track_id"] == track_id], has_comment)


st.set_page_config(page_title="AI Music Validator", layout="wide")
page = st.sidebar.radio("page", ["Overview", "Track"])
sunocaps = load(RAW_CSV)
if sunocaps is not None:
    if page == "Overview":
        overview(sunocaps)
    else:
        track_page(sunocaps)
