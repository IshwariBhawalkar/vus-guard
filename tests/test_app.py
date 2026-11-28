"""Streamlit app smoke tests (headless, via streamlit.testing). Phase 2: three sections."""
import os

import pytest

from vusguard.paths import ROOT

APP = os.path.join(ROOT, "app", "app.py")


def _app(section=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    if section:
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, at.exception
    return at


def test_app_loads_without_error():
    at = _app()
    assert at.sidebar.radio[0].value == "Dashboard"


def test_dashboard_shows_real_metrics():
    """The dashboard must render; metric values come from the report files, not hard-coded strings."""
    at = _app("Dashboard")
    html = " ".join(m.value for m in at.markdown)
    assert "VUS-Guard" in html and "Missense ROC-AUC" in html
    assert "0.962" in html                                   # real missense AUC from metrics.json
    sidebar_text = " ".join([c.value for c in at.sidebar.caption] + [m.value for m in at.sidebar.markdown])
    assert "Ishwari Bhawalkar" in sidebar_text


@pytest.mark.parametrize("section", ["Dashboard", "Mutation Analysis", "Research Information"])
def test_all_sections_render(section):
    at = _app(section)
    assert not at.exception


def test_analysis_classifies_and_offers_report():
    at = _app("Mutation Analysis")
    # default is Rifampicin / rpoB / p.Leu430Val -> WHO RRDR rule -> RESISTANT
    [b for b in at.button if b.label == "Classify mutation"][0].click().run()
    assert not at.exception
    shown = " ".join(x.value for x in list(at.error) + list(at.warning) + list(at.success) + list(at.markdown))
    assert "RESISTANT" in shown
    assert any("Download research report" in b.label for b in at.download_button)


@pytest.mark.parametrize("mut, expect", [
    ("p.Ser450Leu", "RESISTANT"),       # WHO catalogue grade
    ("p.Ala450Leu", "INPUT REJECTED"),  # reference residue mismatch
    ("p.Ser450Ter", "ABSTAIN"),         # truncation, no WHO LoF
])
def test_outcomes_display(mut, expect):
    at = _app("Mutation Analysis")
    at.text_input(key="mutation").set_value(mut).run()
    [b for b in at.button if b.label == "Classify mutation"][0].click().run()
    assert not at.exception
    shown = " ".join(x.value for x in list(at.error) + list(at.warning) + list(at.success) + list(at.markdown)
                     + list(at.info))
    assert expect in shown


def test_susceptible_outcome_displays():
    at = _app("Mutation Analysis")
    at.selectbox(key="drug").set_value("Streptomycin").run()
    at.selectbox(key="gene").set_value("rrs").run()
    at.text_input(key="mutation").set_value("n.1401A>G").run()
    [b for b in at.button if b.label == "Classify mutation"][0].click().run()
    assert not at.exception
    shown = " ".join(x.value for x in list(at.success) + list(at.markdown))
    assert "SUSCEPTIBLE" in shown


def test_download_report_content_matches_prediction():
    at = _app("Mutation Analysis")
    at.text_input(key="mutation").set_value("p.Trp191fs").run()
    at.selectbox(key="drug").set_value("Isoniazid").run()
    at.selectbox(key="gene").set_value("katG").run()
    [b for b in at.button if b.label == "Classify mutation"][0].click().run()
    assert not at.exception
    assert any("Download research report" in b.label for b in at.download_button)
    report = at.session_state["last_report"]                 # the exact report the app built for this prediction
    assert "VUS-Guard" in report and "katG" in report and "p.Trp191fs" in report and "RESISTANT" in report
