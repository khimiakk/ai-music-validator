"""vocal listening check: only labelled rows count."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_validation as rv  # noqa: E402


def write_sheets(folder, labels, extra_labels):
    for name, values in zip(rv.VOCAL_SHEETS, (labels, extra_labels)):
        pd.DataFrame(dict(track_id=["a", "b", "c"], vocals_present_gt=[1.0, 1.0, 0.0], my_label=values)).to_csv(
            folder / name, index=False)


P_VOCALS = {"CLAP": pd.Series(dict(a=0.1, b=0.2, c=0.9)), "Essentia": pd.Series(dict(a=0.9, b=0.2, c=0.1))}


def test_only_labelled_rows_are_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(rv, "RESULTS", tmp_path)
    write_sheets(tmp_path, ["vocals", " No vocals ", ""], ["", "", ""])
    out = rv.evaluate_vocals_listening(P_VOCALS).set_index("system")
    assert list(out["sheet"].unique()) == ["vocals_listening.csv"]  # the empty sheet is skipped
    assert list(out["n"]) == [2, 2] and list(out["gt_confirmed"]) == [1, 1]
    assert out.loc["CLAP", "correct"] == 1 and out.loc["Essentia", "correct"] == 2
    assert "Not labelled yet: `vocals_listening_extra.csv`" in "\n".join(rv.vocals_listening_section(out.reset_index()))


def test_no_labels_at_all(tmp_path, monkeypatch):
    monkeypatch.setattr(rv, "RESULTS", tmp_path)
    write_sheets(tmp_path, ["", "", ""], ["", "", ""])
    out = rv.evaluate_vocals_listening(P_VOCALS)
    assert out.empty and "No vocal labels yet." in rv.vocals_listening_section(out)
