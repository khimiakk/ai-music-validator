"""make_judge_questions.py: question texts and controls."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_judge_questions import control_values, make_question, make_questions  # noqa: E402


@pytest.mark.parametrize("category, value, check, expected", [
    ("vocals", "vocals", "vocal_presence", "Does this music have singing vocals?"),
    ("vocals", "female vocals", "vocal_gender", "Is the singer female?"),
    ("tempo", "uptempo", "tempo", "Is the tempo of this music fast?"),
    ("tempo", "medium fast", "tempo", "Is the tempo of this music medium or fast?"),
    ("genre", "techno", "essentia_genre", "Is this techno music?"),
    ("genre", "wedding music", "clap", "Is this wedding music?"),
    ("mood", "sad", "essentia_mood", "Does this music sound sad?"),
    ("instruments", "piano", "essentia_instrument", "Can you hear piano in this music?"),
    ("other", "poor audio quality", "clap", "Is the recording quality of this music low?"),
    ("other", "skilled", "clap", 'Does the description "skilled" fit this music?'),
])
def test_make_question(category, value, check, expected):
    assert make_question(category, value, check) == expected + " Answer yes or no."


def test_other_instruments_names_the_allowed_ones():
    q = make_question("instruments", "other instruments", "clap", ["piano", "kick"])
    assert q.startswith("Can you hear any instruments other than piano and kick drum")


def test_controls_are_not_related_to_the_prompt():
    available = {"banjo", "trumpet", "violins", "sitar"}
    assert control_values("acoustic guitar and a fiddle", "instruments", available) == ["trumpet", "sitar"]


def test_make_questions_adds_two_controls_per_track():
    tracks = pd.DataFrame([dict(track_id="a_1", original_id="a", actual_prompt="no piano, rock", expert_comment=None)])
    cols = ["req_id", "track_id", "original_id", "category", "value", "polarity", "check"]
    reqs = pd.DataFrame([("a_1#00", "a_1", "a", "instruments", "piano", -1, "essentia_instrument"),
                         ("b_1#00", "b_1", "b", "instruments", "trumpet", 1, "essentia_instrument"),
                         ("b_1#01", "b_1", "b", "genre", "samba", 1, "clap")], columns=cols)
    q = make_questions(tracks, reqs, np.random.default_rng(0))
    assert list(q["question_id"]) == ["q001", "q002", "q003"]
    assert q.loc[0, "question"].startswith("Can you hear piano") and q.loc[0, "polarity"] == -1  # yes = violation
    controls = q[q["is_control"] == 1]
    assert list(controls["value"]) == ["trumpet", "samba"] and (controls["polarity"] == 0).all()
