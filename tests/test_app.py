"""Streamlit AppTest checks for the Patient Input and Explain pages.

AppTest runs the app headlessly inside Python. It is NOT a real browser test: it does not
check rendering, CSS, or what a user sees on screen. Skipped automatically if Streamlit
is not installed.
"""

import pytest

from src.data import FEATURES, GENDER_OPTIONS, PROJECT_ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(PROJECT_ROOT / "app.py")
PAGES = ["Home", "Patient Input", "Explain This Prediction", "Model Performance", "About the Project"]


def new_app() -> AppTest:
    """Start the app and run it once. AppTest's element tree (including ``at.sidebar``) is empty
    until the first run, so the sidebar must not be touched before this returns."""
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def open_page(name: str, at: AppTest = None) -> AppTest:
    """Select a page with the app's real sidebar radio ("Navigate") and run the app."""
    at = at if at is not None else new_app()
    at.sidebar.radio[0].set_value(name).run()
    return at


def submit(at: AppTest, gender: str) -> AppTest:
    at.selectbox(key="gender").set_value(gender)
    at.button[0].click().run()
    assert not at.exception
    return at


def test_every_page_runs_without_exceptions():
    at = new_app()
    for page in PAGES:
        open_page(page, at)
        assert not at.exception, f"{page}: {at.exception}"


def test_patient_input_keeps_gender_dropdown_with_male_and_female():
    at = open_page("Patient Input")
    gender = at.selectbox(key="gender")
    assert gender.label == "Gender"
    assert list(gender.options) == list(GENDER_OPTIONS)
    assert not any(s.label.lower() in ("sex",) for s in at.selectbox)


def test_gender_is_stored_as_metadata_and_not_in_the_prediction_result():
    at = open_page("Patient Input")
    submit(at, "Female")
    assert at.session_state["patient_metadata"] == {"gender": "Female"}
    assert list(at.session_state["patient_df"].columns) == list(FEATURES)
    assert not any(k in ("sex", "gender") for k in at.session_state["result"]["contributions"])


def test_male_and_female_give_identical_prediction_in_the_app():
    results = {}
    for gender in GENDER_OPTIONS:
        at = open_page("Patient Input")
        submit(at, gender)
        results[gender] = (at.session_state["result"], [m.value for m in at.metric])
    male, female = results["Male"], results["Female"]
    assert male[0]["probability_class1"] == female[0]["probability_class1"]
    assert male[0]["predicted_class"] == female[0]["predicted_class"]
    assert male[0]["contributions"] == female[0]["contributions"]
    assert male[1] == female[1]            # displayed metrics identical


def test_explain_page_has_no_gender_row():
    at = open_page("Patient Input")
    submit(at, "Male")
    open_page("Explain This Prediction", at)
    assert not at.exception
    table = at.dataframe[0].value
    assert set(table["Feature"]) == set(FEATURES)
    assert not any("sex" in f.lower() or "gender" in f.lower() for f in table["Feature"])
