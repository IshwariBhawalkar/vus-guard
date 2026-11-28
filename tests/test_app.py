"""Streamlit app smoke tests (headless, via streamlit.testing)."""
import os

import pytest

from vusguard.paths import ROOT

APP = os.path.join(ROOT, "app", "app.py")
SECTIONS = ["1 · Decision", "2 · WHO evidence", "3 · Model prediction (VUS-Guard V1, unchanged)"]


def _run(mutation=None, drug=None, gene=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    if drug:
        at.selectbox[0].set_value(drug).run()
    if gene:
        at.selectbox[1].set_value(gene).run()
    if mutation is not None:
        at.text_input[0].set_value(mutation).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def test_app_loads_with_sensible_defaults():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.selectbox[0].value == "Rifampicin" and at.selectbox[1].value == "rpoB"
    assert any("Not clinically validated" in w.value for w in at.warning)
    assert [m.value for m in at.metric][0] == "0.962"


def test_app_shows_all_decision_sections():
    at = _run()
    heads = [h.value for h in at.subheader]
    for s in SECTIONS:
        assert s in heads
    md = " ".join(m.value for m in at.markdown)
    assert "WHO_RULE_RRDR" in md and "`WHO_RULE`" in md
    assert any(e.label == "Input and H37Rv reference checks" for e in at.expander)


@pytest.mark.parametrize("mutation, text", [("p.Ala450Leu", "INPUT REJECTED"), ("p.Ser450Ter", "ABSTAIN")])
def test_app_corrected_outputs(mutation, text):
    at = _run(mutation)
    shown = " ".join(x.value for x in list(at.info) + list(at.warning) + list(at.error) + list(at.success))
    assert text in shown


def test_app_has_no_clinical_directive():
    src = open(APP).read()
    assert "Send the isolate" not in src
