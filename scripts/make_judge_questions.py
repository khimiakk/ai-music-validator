"""yes/no questions about 40 tracks for the audio LLM judge."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aimv.audio.tempo import TEMPO_WORD_CLASSES  # noqa: E402
from aimv.data import PROCESSED_DIR  # noqa: E402
from aimv.evaluation import MIN_POSITIVES  # noqa: E402

SEED = 0
N_PROMPTS = 10
MIN_CLEAN_TRACKS = 4  # positive or neutral comment, no expert mismatch
MISMATCH_CATEGORIES = ["vocals", "instruments", "genre", "other"]
QUESTION_COLS = ["question_id", "track_id", "req_id", "category", "value", "polarity", "check", "question", "is_control"]

# clearer names for some parsed values
NAMES = {
    "kick": "kick drum", "snare": "snare drum", "drum": "drums", "string": "string instruments",
    "strings": "string instruments", "brass": "brass instruments", "keys": "keyboard", "pads": "synth pads",
    "synth pad": "synth pads", "808": "808 bass", "beats": "a beat", "rimshot": "rimshots",
    "instruments": "any musical instruments", "orchestra": "an orchestra", "hi-hat": "hi-hats", "crowd": "a crowd",
    "choir": "a choir", "choral": "a choir", "rap": "rapping", "beatbox": "beatboxing", "yodel": "yodeling",
    "vocables": "singing without words", "lyrics": "sung words",
    "love": "like a love song", "loneliness": "lonely", "bored": "boring",
}
GENRE_NOUNS = {"ballad", "jingle", "lullaby", "fanfare"}
LOW_QUALITY = {"low quality", "poor quality", "poor audio quality", "low quality audio"}
OTHER_QUESTIONS = {
    "live performance": "Is this a live performance?", "amateur recording": "Is this an amateur recording?",
    "noisy": "Is this recording noisy?", "noise": "Is this recording noisy?", "mono": "Is this a mono recording?",
    "distorted": "Does this music sound distorted?", "muffled": "Does this music sound muffled?",
    "foreign language": "Is the singing in a language other than English?",
}
SOUNDS = {"sound effects", "sound effect", "water", "water flowing", "clapping", "nature", "whirring", "rustling",
          "people talking", "chatter", "echo", "reverb", "ducks", "birds", "birds chirping", "ambient noise", "crowd",
          "cheering", "glass shattering", "distortion"}
SOUND_ENDINGS = ("sound", "sounds", "tones", "sweeps")

# controls never come from a family in the prompt
CONTROL_FAMILIES = {
    "plucked": ["guitar", "banjo", "mandolin", "bouzouki", "string"],
    "bowed": ["violin", "fiddle", "string", "orchestra"],
    "wind": ["flute", "saxophone", "harmonica", "trumpet", "horn", "brass", "woodwind", "windpipe", "didgeridoo",
             "orchestra"],
    "keys": ["accordion", "organ", "piano", "key", "synth"],
    "bells": ["xylophone", "bell", "triangle"],
    "indian": ["sitar", "tabla", "shrutibox", "bansuri", "indian", "hind", "raga"],
    "rock": ["rock", "punk", "metal", "electric guitar", "e-guitar", "distort"],
    "electronic": ["electronic", "techno", "dubstep", "dance", "dj", "synth", "digital"],
    "reggae": ["reggae", "ska", "dub", "caribbean"],
    "african": ["african", "afro"],
    "latin": ["samba", "latin"],
    "classical": ["classical", "opera", "symphon", "orchestra", "violin"],
    "folk": ["folk", "country", "irish", "fiddle", "banjo", "flute", "yodel"],
    "urban": ["hip hop", "rap", "r&b", "soul", "funk", "beatbox"],
    "blues": ["blues", "jazz"],
}
CONTROL_VALUES = {
    "instruments": ["banjo", "mandolin", "violins", "flute", "saxophone", "harmonica", "trumpet", "didgeridoo",
                    "accordion", "organ", "xylophone", "sitar", "tabla"],
    "genre": ["punk", "metal", "techno", "dubstep", "reggae", "ska", "afrobeat", "samba", "classical", "opera",
              "irish folk", "country", "hip hop", "blues"],
}


def make_question(category, value, check, named_instruments=()) -> str:
    """one yes/no question about the element itself."""
    name = NAMES.get(value, value)
    if check == "vocal_presence":
        q = "Does this music have singing vocals?"
    elif check == "vocal_gender":
        q = f"Is the singer {value.split()[0]}?"
    elif check == "tempo":
        q = f"Is the tempo of this music {' or '.join(TEMPO_WORD_CLASSES[value])}?"
    elif category == "genre":
        q = f"Is this music a {value}?" if value in GENRE_NOUNS else f"Is this {value.removesuffix(' music')} music?"
    elif category == "mood":
        q = f"Does this music sound {name}?"
    elif value == "other instruments" and len(named_instruments):
        names = dict.fromkeys(NAMES.get(v, v) for v in named_instruments)
        q = f"Can you hear any instruments other than {' and '.join(names)} in this music?"
    elif value in LOW_QUALITY:
        q = "Is the recording quality of this music low?"
    elif value in OTHER_QUESTIONS:
        q = OTHER_QUESTIONS[value]
    elif category in ("instruments", "vocals") or value in SOUNDS or value.endswith(SOUND_ENDINGS):
        q = f"Can you hear {name} in this music?"
    else:
        q = f'Does the description "{value}" fit this music?'
    return q + " Answer yes or no."


def pick_prompts(gt_cat, gt_track, reqs, rng) -> list[str]:
    """random prompts until every category has enough expert mismatches."""
    asked = set(zip(reqs["track_id"], reqs["category"]))
    mismatch = gt_cat[gt_cat["gt_mismatch"] == 1]
    covered = np.array([key in asked for key in zip(mismatch["track_id"], mismatch["category"])])
    commented = gt_track.groupby("original_id")["has_comment"].all()
    # all 4 versions commented, every mismatch has a question
    candidates = sorted(set(commented[commented].index) - set(mismatch.loc[~covered, "original_id"]))
    clean = gt_track[(gt_track["any_mismatch"] == 0) & gt_track["comment_type"].isin(["positive", "descriptive"])]
    while True:
        picked = sorted(rng.choice(candidates, N_PROMPTS, replace=False))
        counts = mismatch[mismatch["original_id"].isin(picked)]["category"].value_counts()
        n_clean = clean["original_id"].isin(picked).sum()
        if n_clean >= MIN_CLEAN_TRACKS and all(counts.get(c, 0) >= MIN_POSITIVES for c in MISMATCH_CATEGORIES):
            return picked


def control_values(text: str, category: str, available) -> list[str]:
    """controls from other prompts, no related word in the text."""
    related = {w for words in CONTROL_FAMILIES.values() if any(x in text for x in words) for w in words}
    return [v for v in CONTROL_VALUES[category] if v in available and not any(w in v for w in related)]


def make_questions(tracks, reqs, rng) -> pd.DataFrame:
    """requirement questions plus two controls for every track."""
    rows = []
    # prompts and expert comments of all versions of one prompt
    texts = (tracks["actual_prompt"] + " " + tracks["expert_comment"].fillna("")).str.lower()
    texts = texts.groupby(tracks["original_id"]).agg(" ".join)
    for _, t in tracks.iterrows():
        own = reqs[reqs["track_id"] == t["track_id"]]
        named = own.loc[(own["category"] == "instruments") & (own["polarity"] > 0), "value"]
        for _, r in own.iterrows():
            rows.append(dict(track_id=t["track_id"], req_id=r["req_id"], category=r["category"], value=r["value"],
                             polarity=r["polarity"], check=r["check"], is_control=0,
                             question=make_question(r["category"], r["value"], r["check"], named)))
        for category in CONTROL_VALUES:
            others = set(reqs.loc[(reqs["original_id"] != t["original_id"]) & (reqs["category"] == category), "value"])
            value = str(rng.choice(control_values(texts[t["original_id"]], category, others)))
            # polarity 0 = not in the prompt, expected answer "no"
            rows.append(dict(track_id=t["track_id"], req_id=f"{t['track_id']}#control_{category}", category=category,
                             value=value, polarity=0, check="control", is_control=1,
                             question=make_question(category, value, "control")))
    out = pd.DataFrame(rows)
    out["question_id"] = [f"q{i:03d}" for i in range(1, len(out) + 1)]
    return out[QUESTION_COLS]


def main():
    reqs = pd.read_csv(PROCESSED_DIR / "requirements.csv")
    gt_cat = pd.read_csv(PROCESSED_DIR / "ground_truth_per_category.csv")
    gt_track = pd.read_csv(PROCESSED_DIR / "ground_truth_per_track.csv")
    rng = np.random.default_rng(SEED)

    picked = pick_prompts(gt_cat, gt_track, reqs, rng)
    tracks = gt_track.loc[gt_track["original_id"].isin(picked), ["track_id", "original_id", "generation_version",
                          "prompt_type", "comment_type", "any_mismatch", "actual_prompt",
                          "expert_comment"]].copy()
    mismatch = gt_cat[gt_cat["gt_mismatch"] == 1].groupby("track_id")["category"].agg(", ".join)
    tracks.insert(6, "mismatch_categories", tracks["track_id"].map(mismatch).fillna(""))
    questions = make_questions(tracks, reqs, rng)
    tracks.to_csv(PROCESSED_DIR / "judge_tracks.csv", index=False)
    questions.to_csv(PROCESSED_DIR / "judge_questions.csv", index=False)

    print(f"{len(tracks)} tracks from {len(picked)} prompts, {(tracks['any_mismatch'] == 0).sum()} without a mismatch")
    print("tracks with an expert mismatch:", tracks["mismatch_categories"].str.split(", ").explode()
          .loc[lambda s: s != ""].value_counts().to_dict())
    print(f"{len(questions)} questions, {questions['is_control'].sum()} of them controls")
    print(questions.groupby(["category", "is_control"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
