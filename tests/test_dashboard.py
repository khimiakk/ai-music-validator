"""dashboard pages run without exceptions."""
import pytest

from aimv.data import PROCESSED_DIR, PROJECT_ROOT, RAW_CSV

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(PROJECT_ROOT / "app" / "dashboard.py")
pytestmark = pytest.mark.skipif(not PROCESSED_DIR.exists() or not RAW_CSV.exists(), reason="no local data")


def open_page(page):
    app = AppTest.from_file(APP, default_timeout=60).run()
    return app.sidebar.radio[0].set_value(page).run()


@pytest.mark.parametrize("page", ["Overview", "Track"])
def test_page_runs(page):
    app = open_page(page)
    assert not app.exception
    assert len(app.dataframe) > 0


def test_track_filters():
    app = open_page("Track")
    app.selectbox[2].set_value("vocals")
    app.selectbox[3].set_value("hallucinated").run()
    assert not app.exception
    assert "hallucinated" in app.dataframe[0].value["verdict"].tolist()


@pytest.mark.parametrize("page", ["Overview", "Track"])
def test_missing_files_do_not_crash(page, tmp_path, monkeypatch):
    monkeypatch.setattr("aimv.data.PROCESSED_DIR", tmp_path)
    monkeypatch.setattr("aimv.data.PROJECT_ROOT", tmp_path)
    app = open_page(page)
    assert not app.exception
    assert len(app.info) > 0
