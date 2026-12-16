"""Headless tests: the matching logic and the Streamlit app itself.

Run:  python tests/test_app.py
"""

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)

from matcher import analyse, extract_skills  # noqa: E402

RESUME = open("samples/resume_sample.txt", encoding="utf-8").read()
JD_FRESHER = open("samples/jd_sample_fresher.txt", encoding="utf-8").read()
JD_REAL = open("samples/jd_sample.txt", encoding="utf-8").read()


def test_skill_extraction_handles_aliases():
    found = extract_skills("Experienced in ML, sklearn and Postgres.")
    assert "machine learning" in found, found
    assert "scikit-learn" in found, found
    assert "postgresql" in found, found
    # "java" must not be picked up inside "javascript"
    assert "java" not in extract_skills("I write JavaScript daily.")


def test_scores_are_ordered():
    fresher = analyse(RESUME, JD_FRESHER)
    senior = analyse(RESUME, JD_REAL)
    assert 0 <= senior["score"] < fresher["score"] <= 100, (senior["score"], fresher["score"])
    assert fresher["coverage"] > senior["coverage"]


def test_gaps_and_suggestions():
    result = analyse(RESUME, JD_FRESHER)
    assert [item["label"] for item in result["missing"]], "expected some gaps"
    assert result["suggestions"], "expected suggestions"
    assert result["matched"], "expected matched skills"


def test_short_input_is_rejected():
    try:
        analyse("too short", JD_FRESHER)
    except ValueError:
        pass
    else:
        raise AssertionError("short resume should raise ValueError")


def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=90).run()
    assert not app.exception, app.exception

    app.text_area(key="resume_box").input(RESUME)
    app.text_area(key="jd_box").input(JD_FRESHER)
    app.button[0].click().run()
    assert not app.exception, app.exception
    assert app.session_state["result"]["score"] > 0
    assert any("Match score" in str(block.value) for block in app.markdown), "score not rendered"


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("ok -", name)
    print("all tests passed")
