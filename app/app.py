"""VUS-Guard research app.  Run:  streamlit run app/app.py

Shows the resolved decision (WHO evidence first, then safety checks, then the frozen V1 model),
with the unchanged V1 model prediction alongside.
"""
import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from predict import DISCLAIMER  # noqa: E402  (original V1 module, unchanged)
from vusguard import DECISION_LAYER_VERSION  # noqa: E402
from vusguard.resolve import Resolver  # noqa: E402

st.set_page_config(page_title="VUS-Guard", page_icon="🧬", layout="centered")

st.markdown("""
<style>
.stApp {
    background-image:
        radial-gradient(circle at 85% 20%, rgba(35, 150, 220, 0.18), transparent 25%),
        radial-gradient(circle at 90% 65%, rgba(40, 110, 210, 0.15), transparent 28%),
        linear-gradient(135deg, #071522, #102B3A);
    background-attachment: fixed;
    color: #EAF4F4;
}
.block-container { max-width: 1050px; padding-top: 2rem; padding-bottom: 3rem; }
h1 { color: #55D6C2 !important; font-size: 2.8rem !important; font-weight: 800 !important; }
h2, h3 { color: #8BE3D5 !important; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background-color: #193747; border: 1px solid #397080; border-radius: 10px;
}
.stButton > button {
    background: linear-gradient(90deg, #087F8C, #19B5A5); color: white; border: none;
    border-radius: 10px; padding: 0.6rem 1.5rem; font-weight: 700; transition: 0.2s;
}
.stButton > button:hover { background: #20C5B2; color: #071522; border: none; }
.streamlit-expanderHeader { background-color: #193747; border-radius: 10px; }
hr { border-color: #285466; }
.stApp::before {
    content: ""; position: fixed; top: 10%; right: 3%; width: 280px; height: 480px;
    pointer-events: none; z-index: 0; opacity: 0.25;
    background:
        radial-gradient(circle, #39BDEB 3px, transparent 5px) 20px 20px / 55px 65px,
        radial-gradient(circle, #248ED0 2px, transparent 5px) 45px 45px / 65px 75px;
}
</style>
""", unsafe_allow_html=True)

DECISION_TEXT = {
    "R": "Associated with RESISTANCE",
    "S": "NOT associated with resistance",
    "abstain": "ABSTAIN: no call is reported for this variant",
    "invalid": "INPUT REJECTED: no prediction made",
}
BASIS_TEXT = {
    "WHO_CATALOGUE": "WHO catalogue 2023 grade",
    "WHO_RULE": "WHO-documented expert rule",
    "ML_MODEL": "VUS-Guard V1 ML model (research hypothesis)",
    "ABSTAIN": "Decision layer abstained",
    "INVALID_INPUT": "Input or reference-sequence check failed",
}


@st.cache_resource
def get_resolver():
    return Resolver()


@st.cache_data
def load_reports():
    def j(*p):
        path = os.path.join(ROOT, *p)
        return json.load(open(path)) if os.path.exists(path) else None
    return (j("reports", "metrics.json"), j("reports", "sanity_checks.json"),
            j("reports", "v1.1_resolved", f"resolution_summary_v{DECISION_LAYER_VERSION}.json"))


res = get_resolver()
metrics, sanity, summary = load_reports()
cat = res.catalogue.df

st.title("🧬 VUS-GUARD")
st.caption("Ishwari Bhawalkar | Computational Genomics & Bioinformatics")
st.markdown("---")

c1, c2, c3 = st.columns(3)
mis_auc = metrics["summary"]["missense_only"]["models"][metrics["selected_model"]]["roc_auc"]["mean"]
lgo = sum(sanity["leave_gene_out_missense_auc"]) / len(sanity["leave_gene_out_missense_auc"])
c1.metric("Missense ROC-AUC (unseen positions)", f"{mis_auc:.3f}")
c2.metric("ROC-AUC on unseen genes", f"{lgo:.2f}")
c3.metric("Reference dataset", "WHO 2023")
st.caption("Both AUCs come from internal cross-validation on WHO-labelled variants. "
           "No independent external validation has been performed yet.")
st.markdown("---")
st.warning(DISCLAIMER)

drugs = sorted(cat.drug.unique())
drug = st.selectbox("Drug", drugs, index=drugs.index("Rifampicin") if "Rifampicin" in drugs else 0)
genes = sorted(cat[cat.drug == drug].gene.unique())
gene = st.selectbox("Gene", genes, index=genes.index("rpoB") if "rpoB" in genes else 0)
mutation = st.text_input("Mutation (HGVS-style)", value="p.Leu430Val",
                         help="Examples: p.Ser450Leu or p.S450L (rpoB), p.Trp191fs or p.Trp191* (katG), "
                              "c.-15C>T (upstream), n.1401A>G (rrs), p.Ala285dup, p.Leu95del, LoF. "
                              "Positions are checked against H37Rv (NC_000962.3).")


def show_resolution(r):
    st.subheader("1 · Decision")
    text = f"**{DECISION_TEXT[r.final_decision]}**  \nBasis: {BASIS_TEXT[r.decision_basis]}"
    {"R": st.error, "S": st.success, "abstain": st.warning, "invalid": st.info}[r.final_decision](text)
    if r.canonical_mutation and r.canonical_mutation != r.input_mutation.strip():
        st.caption(f"Interpreted as **{gene} {r.canonical_mutation}** ({r.effect}).")
    elif r.effect:
        st.caption(f"Variant class: {r.effect}.")
    for code, why in zip(r.reason_codes, r.reasons):
        st.markdown(f"- `{code}`: {why}")
    for n in r.notes:
        st.caption(f"Note: {n}")

    st.subheader("2 · WHO evidence")
    w = r.who_evidence
    if w is None:
        st.markdown("Not in the WHO catalogue 2023, and no WHO expert rule applies.")
    elif w["type"] == "catalogue_grade":
        st.markdown(f"WHO catalogue 2023 grade for **{drug}**: **{w['grade']}** (variant `{w['variant']}`).")
        st.caption(w["source"])
    else:
        st.markdown(f"WHO expert rule **{w['rule']}** would assign **{w['grade']}**: {w['detail']}")
        st.caption(f"Source: {w['citation']}")

    st.subheader("3 · Model prediction (VUS-Guard V1, unchanged)")
    m = r.model
    if m.computed:
        st.progress(min(max(m.p_resistant, 0.0), 1.0),
                    text=f"V1 model score for resistance: {m.p_resistant:.3f} (a score, not a calibrated probability)")
        st.markdown(f"Conformal prediction set (alpha = 0.10): **{m.prediction_set}**; "
                    f"V1 decision: **{m.conformal_decision}**")
    else:
        st.markdown("Not computed: the input was rejected, WHO has already graded this variant, or it is out of scope.")
    st.caption("Safety checks decide whether the model output may be reported. They do not change the model "
               "and are not an improvement in model performance.")

    with st.expander("Input and H37Rv reference checks"):
        if r.checks:
            st.dataframe(pd.DataFrame([{"check": c["check"], "result": "pass" if c["passed"] else "FAIL",
                                        "detail": c["detail"]} for c in r.checks]), hide_index=True)
        else:
            st.markdown("No checks were run (the mutation could not be read).")


if st.button("Classify", type="primary"):
    show_resolution(res.resolve(drug, gene, mutation))

with st.expander("Model calls vs final decisions on all WHO grade-3 variants"):
    if summary:
        t = pd.DataFrame(summary["transitions_v1_to_resolved"]).T.fillna(0).astype(int)
        t.index.name, t.columns.name = "V1 model decision", "final decision"
        st.dataframe(t)
        st.markdown(f"{summary['decisions_changed']:,} of {summary['frozen_v1_reproduction']['rows']:,} decisions "
                    f"changed; R↔S flips: {summary['r_s_flips']}. Changes by reason:")
        st.dataframe(pd.Series(summary["changed_by_reason"], name="variants").to_frame())
        st.caption(summary["interpretation"])
    else:
        st.caption("Run src/vusguard/batch_resolve.py to generate the comparison.")

with st.expander("How reliable is this?"):
    st.markdown(
        "- The V1 model was validated **only internally**: grouped cross-validation on WHO-labelled variants, "
        "testing **new positions in genes with labelled mutations** (missense ROC-AUC about 0.96).\n"
        "- It **does not transfer to unseen genes** (leave-gene-out AUC about 0.54), so the app abstains there.\n"
        "- 920 of the 1,383 'resistant' training labels were initially 'uncertain' in WHO's statistics and were "
        "assigned by WHO expert rules or other evidence (mostly loss of function and RRDR), which the model can "
        "partly re-learn from gene, effect and position.\n"
        "- Predictions on WHO 'uncertain significance' variants are hypotheses: none has been checked against "
        "laboratory phenotypes, and the conformal coverage guarantee need not hold for them.\n"
        "- No independent external validation (e.g. CRyPTIC) has been run yet. CRyPTIC data contributed to the "
        "WHO catalogue, so it would not be independent without removing the overlap.\n"
        "- See docs/METHODS_AND_LIMITATIONS.md for the full list.")

st.caption("Data: WHO catalogue of mutations in M. tuberculosis complex, 2nd ed. 2023 (WHO/UCN/TB/2023.7; "
           "ODC-By 1.0). Reference genome: H37Rv NC_000962.3. No patient data is used or stored.")
