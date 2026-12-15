"""analyze_judge.py: scores, coverage and the summary section."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_judge import coverage_score, disagreements_with_comment, judge_verdicts  # noqa: E402
from run_validation import JUDGE_CSV, judge_section  # noqa: E402


def test_yes_breaks_a_prohibition():
    answers = pd.DataFrame(dict(p_yes=[0.9, 0.9, 0.2, 0.9], polarity=[1, -1, -1, 0], is_control=[0, 0, 0, 1]))
    v = judge_verdicts(answers)
    assert list(v["verdict"]) == ["satisfied", "ignored", "satisfied"]  # the control is left out
    assert list(v["mismatch_score"]) == pytest.approx([0.1, 0.9, 0.2])


def test_coverage_score_uses_only_checked_requirements():
    v = pd.DataFrame([("a", "clap", "satisfied", 0.2), ("a", "clap", "ignored", 0.6),
                      ("a", "vocal_gender", "not_checked", 0.0), ("a", "vocal_hallucination", "hallucinated", 1.0)],
                     columns=["track_id", "check", "verdict", "mismatch_score"])
    assert coverage_score(v)["a"] == pytest.approx(0.6)


def test_examples_are_about_the_element_from_the_comment():
    d = pd.DataFrame([dict(track_id="a_1", category="other", value=v, polarity=1, judge_ok=True,
                           mismatch_score_judge=0.1, mismatch_score_system=0.9) for v in ("low quality", "mono")])
    tracks = pd.DataFrame([dict(track_id="a_1", original_id="a", actual_prompt="low quality, mono",
                                expert_comment="Not low quality")])
    records = pd.DataFrame([dict(track_id="a_1", category="other", expected="low recording quality")])
    out = disagreements_with_comment(d, tracks, records)
    assert list(out["value"]) == ["low quality"] and list(out["expert_agrees_with"]) == ["system"]


@pytest.mark.skipif(not JUDGE_CSV.exists(), reason="no judge results")
def test_judge_section():
    text = "\n".join(judge_section(JUDGE_CSV))
    assert text.startswith("## 13. Audio LLM judge") and "Cohen's kappa" in text and "nan" not in text
