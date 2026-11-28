"""VUS-Guard research application.

Run:  streamlit run app/app.py

Three sections (sidebar): Dashboard, Mutation Analysis, Research Information.
The underlying V1 model, the decision layer and all safety checks are unchanged; this file is
presentation only. All performance numbers are read from the committed report files, never hard-coded.
"""
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from vusguard import DECISION_LAYER_VERSION  # noqa: E402
from vusguard.report import DISCLAIMER, build_report, report_filename  # noqa: E402
from vusguard.resolve import Resolver  # noqa: E402

st.set_page_config(page_title="VUS-Guard", page_icon="🧬", layout="wide",
                   initial_sidebar_state="auto")   # auto-collapses on phones, expanded on desktop

# ----------------------------------------------------------------------------- theme
TEAL, CYAN, INK = "#2DD4BF", "#38BDF8", "#E6F0F2"
CSS = f"""
<style>
:root {{ --teal:{TEAL}; --cyan:{CYAN}; --ink:{INK}; }}
.stApp {{ background: #0A1420; color: var(--ink); }}
section[data-testid="stSidebar"] {{ background: #0C1826; border-right: 1px solid #1E2E40; }}
.block-container {{ padding-top: 3rem; padding-bottom: 3rem; max-width: 1200px; }}
h1, h2, h3, h4 {{ color: var(--ink); font-weight: 700; letter-spacing: -0.01em; }}
h1 {{ font-size: 2.2rem; }}
a {{ color: var(--cyan); }}
hr {{ border-color: #1E2E40; }}
/* eyebrow / small caps label */
.vg-eyebrow {{ color: var(--teal); font-size: .78rem; font-weight: 700; letter-spacing: .14em;
               text-transform: uppercase; }}
.vg-sub {{ color: #8FA7B8; font-size: .95rem; line-height: 1.55; }}
/* metric cards */
.vg-cards {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 6px 0 4px; }}
.vg-card {{ flex: 1 1 180px; background: linear-gradient(180deg,#10202F,#0D1A27);
           border: 1px solid #1E2E40; border-radius: 14px; padding: 16px 18px; }}
.vg-card .lab {{ color:#8FA7B8; font-size:.72rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }}
.vg-card .val {{ color: var(--ink); font-size: 1.7rem; font-weight: 750; margin-top: 4px; }}
.vg-card .val span {{ font-size: .9rem; color:#8FA7B8; font-weight:600; }}
.vg-card .foot {{ color:#6E8599; font-size:.74rem; margin-top:6px; }}
.vg-card.accent {{ border-color: #1F6F68; }}
.vg-card.accent .val {{ color: var(--teal); }}
/* workflow chips */
.vg-flow {{ display:flex; flex-wrap:wrap; align-items:stretch; gap:10px; margin-top:8px; }}
.vg-step {{ flex:1 1 150px; background:#10202F; border:1px solid #1E2E40; border-left:3px solid var(--cyan);
           border-radius:10px; padding:12px 14px; }}
.vg-step .n {{ color:var(--cyan); font-size:.72rem; font-weight:700; letter-spacing:.05em; }}
.vg-step .t {{ color:var(--ink); font-weight:700; margin-top:3px; }}
.vg-step .d {{ color:#8FA7B8; font-size:.8rem; margin-top:4px; line-height:1.4; }}
/* result banner */
.vg-result {{ border-radius:16px; padding:22px 24px; border:1px solid; margin-top:4px; }}
.vg-result .tag {{ font-size:.75rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }}
.vg-result .big {{ font-size:1.9rem; font-weight:800; margin:6px 0 2px; }}
.vg-result .basis {{ font-size:.9rem; }}
.vg-R {{ background:linear-gradient(180deg,#2A1216,#1A0E12); border-color:#7F2A33; }}
.vg-R .big, .vg-R .tag {{ color:#FF7A85; }}
.vg-S {{ background:linear-gradient(180deg,#0E2420,#0B1A18); border-color:#1F6F62; }}
.vg-S .big, .vg-S .tag {{ color:#3BDCB8; }}
.vg-A {{ background:linear-gradient(180deg,#241C0C,#19140A); border-color:#8A6A24; }}
.vg-A .big, .vg-A .tag {{ color:#F5C451; }}
.vg-I {{ background:linear-gradient(180deg,#141E2A,#0D1620); border-color:#33506B; }}
.vg-I .big, .vg-I .tag {{ color:#8FB4D6; }}
/* pills and panels */
.vg-panel {{ background:#0E1C29; border:1px solid #1E2E40; border-radius:12px; padding:14px 16px; margin-top:10px; }}
.vg-pill {{ display:inline-block; background:#10202F; border:1px solid #244056; color:#9FD6E8;
           border-radius:999px; padding:3px 11px; font-size:.78rem; margin:3px 4px 0 0; }}
.stButton>button {{ background:linear-gradient(90deg,#0E9488,#1FB6A6); color:#04161A; border:none;
                    border-radius:10px; padding:.55rem 1.4rem; font-weight:800; }}
.stButton>button:hover {{ filter:brightness(1.08); }}
.stDownloadButton>button {{ background:#10202F; color:var(--ink); border:1px solid #2A4A5E; border-radius:10px;
                            font-weight:700; }}
.vg-foot {{ color:#5F7488; font-size:.76rem; margin-top:26px; }}
@media (max-width: 640px) {{ h1 {{ font-size:1.7rem; }} .block-container {{ padding-top:1.2rem; }} }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- loaders
@st.cache_resource
def get_resolver():
    return Resolver()


@st.cache_data
def load_metrics():
    """Genuine validation metrics, read from the committed report files (never hard-coded)."""
    def j(*p):
        path = os.path.join(ROOT, *p)
        return json.load(open(path)) if os.path.exists(path) else None
    m, s, c = j("reports", "metrics.json"), j("reports", "sanity_checks.json"), \
        j("reports", "v2_experiment", "comparison_results.json")
    out = {}
    if m:
        lg = m["summary"]["missense_only"]["models"]["logreg"]["roc_auc"]
        conf = m["conformal"]["logreg"]["missense_only"]["0.1"]
        out.update(missense_auc=lg["mean"], missense_auc_sd=lg["std"], alpha=m["alpha"],
                   coverage=conf["coverage"], abstain_rate=conf["abstain_rate"], acc_decided=conf["acc_decided"])
    if s:
        out["unseen_gene_auc"] = sum(s["leave_gene_out_missense_auc"]) / len(s["leave_gene_out_missense_auc"])
        out["perm_auc"] = sum(s["label_permutation_missense_auc"]) / len(s["label_permutation_missense_auc"])
    if c:
        v = c["arms"]["v1_logreg"]["missense"]
        out["brier_raw"] = v["brier_raw"]["mean"]
        out["brier_cal"] = v["brier_calibrated"]["mean"]
    return out


res = get_resolver()
M = load_metrics()
art = res.art
MODEL_INFO = {"model_name": art["model_name"], "alpha": art["alpha"],
              "n_train": art["n_train"], "n_cal": art["n_cal"]}
cat = res.catalogue.df
DRUGS = sorted(cat.drug.unique())


def fmt(key, pct=False, dash="—"):
    v = M.get(key)
    if v is None:
        return dash
    return f"{v * 100:.1f}%" if pct else f"{v:.3f}"


def cards_html(items):
    body = "".join(
        f'<div class="vg-card {c}"><div class="lab">{l}</div><div class="val">{v}</div>'
        f'<div class="foot">{f}</div></div>' for l, v, f, c in items)
    return f'<div class="vg-cards">{body}</div>'


# -------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="vg-eyebrow">🧬 VUS-Guard</div>', unsafe_allow_html=True)
    st.markdown("#### Computational genomics platform")
    st.caption("Uncertainty-aware prediction of drug resistance in *Mycobacterium tuberculosis*.")
    section = st.radio("Navigate", ["Dashboard", "Mutation Analysis", "Research Information"],
                       label_visibility="collapsed")
    st.markdown("---")
    st.caption(f"Model: VUS-Guard v1 · {MODEL_INFO['model_name']} · conformal α = {MODEL_INFO['alpha']}")
    st.caption(f"Decision layer v{DECISION_LAYER_VERSION}")
    st.markdown('<div class="vg-sub" style="margin-top:8px">Developed by<br><b>Ishwari Bhawalkar</b></div>',
                unsafe_allow_html=True)
    st.markdown("---")
    st.caption("⚠️ Research prototype. Not clinically validated. Not medical advice.")


# ======================================================================== DASHBOARD
def render_dashboard():
    st.markdown('<div class="vg-eyebrow">Research platform</div>', unsafe_allow_html=True)
    st.markdown("# VUS-Guard")
    st.markdown(
        '<div class="vg-sub">An <b>uncertainty-aware machine-learning system</b> for predicting drug '
        "resistance-associated mutations in <i>Mycobacterium tuberculosis</i>. VUS-Guard classifies a mutation as "
        "<b>resistant</b>, <b>susceptible</b>, or <b>abstains</b> when the evidence is insufficient — reporting the "
        "WHO catalogue evidence first and the model only when it is in a validated regime.</div>",
        unsafe_allow_html=True)

    st.markdown("### Model performance")
    st.caption("Internal cross-validation on WHO-labelled variants (missense subset, mean over 3 seeds). "
               "These are not external-validation results.")
    st.markdown(cards_html([
        ("Missense ROC-AUC", fmt("missense_auc"),
         f"±{M.get('missense_auc_sd', 0):.3f} · unseen positions", "accent"),
        ("Brier score", fmt("brier_cal"), "calibrated · lower is better", ""),
        ("Unseen-gene ROC-AUC", fmt("unseen_gene_auc"), "does not transfer to new genes", ""),
        ("Label-shuffle ROC-AUC", fmt("perm_auc"), "≈0.5 expected · no leakage", ""),
    ]), unsafe_allow_html=True)
    st.markdown(cards_html([
        ("Abstention rate", fmt("abstain_rate", pct=True), f"conformal α = {M.get('alpha', 0.1)}", ""),
        ("Accuracy when answered", fmt("acc_decided", pct=True), "on non-abstained missense", "accent"),
        ("Conformal coverage", fmt("coverage", pct=True), "target 90%", ""),
        ("Training variants", f"{MODEL_INFO['n_train'] + MODEL_INFO['n_cal']:,}",
         f"{MODEL_INFO['n_train']:,} fit · {MODEL_INFO['n_cal']:,} calibration", ""),
    ]), unsafe_allow_html=True)

    st.markdown("### How VUS-Guard works")
    steps = [
        ("01", "Input", "A bacterial mutation (HGVS-style) and a drug."),
        ("02", "Validate", "Checked against the H37Rv (NC_000962.3) reference: position, residue, notation."),
        ("03", "Features", "Sequence-derived features; no lab-phenotype leakage."),
        ("04", "Model — Logistic Regression V1", "Conformal prediction set at α = 0.10."),
        ("05", "WHO evidence", "WHO 2023 catalogue grade and documented expert rules take precedence."),
        ("06", "Decision", "RESISTANT · SUSCEPTIBLE · ABSTAIN, with the reason."),
    ]
    st.markdown('<div class="vg-flow">' + "".join(
        f'<div class="vg-step"><div class="n">{n}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for n, t, d in steps) + "</div>", unsafe_allow_html=True)

    st.markdown("")
    st.info("Open **Mutation Analysis** in the sidebar to classify a variant, or **Research Information** for the "
            "evidence model, limitations and data sources.")


# =================================================================== MUTATION ANALYSIS
EXAMPLES = [("Rifampicin", "rpoB", "p.Ser450Leu"), ("Rifampicin", "rpoB", "p.Leu430Val"),
            ("Isoniazid", "katG", "p.Trp191fs"), ("Rifampicin", "rpoB", "p.Ala450Leu"),
            ("Streptomycin", "rrs", "n.1401A>G")]
RESULT_META = {
    "R": ("vg-R", "Predicted outcome", "RESISTANT", "Associated with resistance"),
    "S": ("vg-S", "Predicted outcome", "SUSCEPTIBLE", "Not associated with resistance"),
    "abstain": ("vg-A", "Predicted outcome", "ABSTAIN", "No confident call is reported"),
    "invalid": ("vg-I", "Input status", "INPUT REJECTED", "No prediction was made"),
}
BASIS_LABEL = {"WHO_CATALOGUE": "WHO catalogue 2023 grade", "WHO_RULE": "WHO-documented expert rule",
               "ML_MODEL": "VUS-Guard V1 model (research hypothesis)", "ABSTAIN": "Safety check — abstained",
               "INVALID_INPUT": "Input / reference-sequence check failed"}


def render_result(r):
    cls, tag, big, sub = RESULT_META[r.final_decision]
    interp = ""
    if r.canonical_mutation and r.canonical_mutation != str(r.input_mutation).strip():
        interp = f'Interpreted as <b>{r.gene} {r.canonical_mutation}</b>' + (f" ({r.effect})" if r.effect else "")
    elif r.effect:
        interp = f"Variant class: {r.effect}"
    st.markdown(
        f'<div class="vg-result {cls}"><div class="tag">{tag}</div><div class="big">{big}</div>'
        f'<div class="basis">{sub} · basis: <b>{BASIS_LABEL.get(r.decision_basis, r.decision_basis)}</b></div>'
        + (f'<div class="vg-sub" style="margin-top:8px">{interp}</div>' if interp else "")
        + "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Why")
        for code, why in zip(r.reason_codes, r.reasons):
            st.markdown(f"- `{code}` — {why}")
        for n in r.notes:
            st.caption(f"Note: {n}")
    with c2:
        st.markdown("##### Model prediction (V1, unchanged)")
        m = r.model
        if m is not None and m.computed:
            st.progress(min(max(m.p_resistant, 0.0), 1.0),
                        text=f"V1 score for resistance: {m.p_resistant:.3f}")
            st.caption(f"Conformal set (α = {MODEL_INFO['alpha']}): **{m.prediction_set}** · model decision "
                       f"**{m.conformal_decision}**. A score, not a calibrated probability or clinical certainty.")
        else:
            st.caption("Not computed: the input was rejected, WHO has already graded this variant, or it is "
                       "outside the model's scope. Safety checks only withhold model calls; they never change the model.")

    st.markdown("##### WHO evidence")
    w = r.who_evidence
    if w is None:
        st.markdown("Not listed in the WHO catalogue 2023, and no WHO expert rule applies.")
    elif w["type"] == "catalogue_grade":
        st.markdown(f"WHO catalogue 2023 grade for **{r.drug}**: **{w['grade']}** (variant `{w['variant']}`).")
        st.caption(w["source"])
    else:
        st.markdown(f"WHO expert rule **{w['rule']}** would assign **{w['grade']}**: {w['detail']}")
        st.caption(f"Source: {w['citation']}")

    with st.expander("Mutation validation vs H37Rv (NC_000962.3)"):
        if r.checks:
            st.dataframe(pd.DataFrame([{"check": c["check"], "result": "pass" if c["passed"] else "FAIL",
                                        "detail": c["detail"]} for c in r.checks]), hide_index=True)
        else:
            st.markdown("No checks were run (the mutation string could not be parsed).")

    if r.final_decision in ("R", "abstain"):
        st.warning("Uncertainty: this is a research prediction on a mutation WHO grades as uncertain. It has not "
                   "been confirmed by laboratory drug-susceptibility testing and is not a clinical result.")

    report_md = build_report(r, MODEL_INFO)
    st.session_state["last_report"] = report_md          # exposed for tests / inspection
    st.download_button("⬇ Download research report (Markdown)", data=report_md,
                       file_name=report_filename(r), mime="text/markdown")


def render_analysis():
    st.markdown('<div class="vg-eyebrow">Mutation analysis</div>', unsafe_allow_html=True)
    st.markdown("# Classify a mutation")
    st.markdown('<div class="vg-sub">Enter a drug, gene and mutation. VUS-Guard validates the mutation against the '
                "H37Rv reference, checks the WHO catalogue and expert rules, then reports the model prediction only "
                "where it is valid.</div>", unsafe_allow_html=True)

    # seed sensible demo defaults once; widgets below read these keys (no index/value, to avoid conflicts)
    st.session_state.setdefault("drug", "Rifampicin")
    st.session_state.setdefault("gene", "rpoB")
    st.session_state.setdefault("mutation", "p.Leu430Val")

    st.markdown("**Quick examples**")
    ex_cols = st.columns(len(EXAMPLES))
    for col, (d, g, mut) in zip(ex_cols, EXAMPLES):
        if col.button(f"{g} {mut}", key=f"ex_{g}_{mut}"):
            st.session_state["drug"], st.session_state["gene"], st.session_state["mutation"] = d, g, mut
            st.session_state["run"] = True

    if st.session_state["drug"] not in DRUGS:
        st.session_state["drug"] = DRUGS[0]
    drug = st.selectbox("Drug", DRUGS, key="drug")
    genes = sorted(cat[cat.drug == drug].gene.unique())
    if st.session_state.get("gene") not in genes:      # keep gene valid for the chosen drug
        st.session_state["gene"] = genes[0]
    gene = st.selectbox("Gene", genes, key="gene")
    mutation = st.text_input("Mutation (HGVS-style)", key="mutation")
    with st.expander("Accepted mutation notation"):
        st.markdown(
            "- **Missense:** `p.Ser450Leu` or `p.S450L`\n"
            "- **Frameshift / stop:** `p.Trp191fs`, `p.Gln10*`\n"
            "- **Upstream / promoter:** `c.-15C>T`\n"
            "- **rRNA genes (rrs, rrl):** `n.1401A>G`\n"
            "- **In-frame indels:** `p.Ala285dup`, `p.Leu95del` (protein-level notation)\n\n"
            "Positions and reference residues are checked against H37Rv (NC_000962.3). Invalid residues, "
            "out-of-range positions and unsupported notations are rejected rather than scored.")

    go = st.button("Classify mutation", type="primary")
    if go or st.session_state.pop("run", False):
        st.session_state["result"] = res.resolve(drug, gene, mutation)

    if "result" in st.session_state:
        st.markdown("---")
        render_result(st.session_state["result"])


# ============================================================== RESEARCH INFORMATION
def render_research():
    st.markdown('<div class="vg-eyebrow">Research information</div>', unsafe_allow_html=True)
    st.markdown("# How predictions are made and validated")

    st.markdown("### Decision order (evidence first)")
    st.markdown(
        "VUS-Guard reports the strongest available evidence first and uses the model only as a last step:\n"
        "1. **WHO catalogue grade** — if the variant is graded 1/2 (resistant) or 4/5 (susceptible), that is reported.\n"
        "2. **Reference validation** — the mutation must match H37Rv (position, residue, notation), or it is rejected.\n"
        "3. **WHO expert rules** — documented rules (RRDR region; loss-of-function) for variants not yet catalogued.\n"
        "4. **Safety checks** — truncations without a WHO LoF mechanism, and genes without training data, abstain.\n"
        "5. **Model** — the V1 conformal prediction set gives RESISTANT, SUSCEPTIBLE, or ABSTAIN.")

    st.markdown("### WHO-documented expert rules")
    st.markdown(
        "- **RRDR (rifampicin):** a non-silent *rpoB* change in codons 426–452 is graded resistance-associated "
        "(interim) — WHO rule 22.\n"
        "- **Loss of function:** where WHO grades a gene's pooled loss-of-function variants as resistant, individual "
        "frameshift / premature-stop / start-loss / deletion variants inherit that — WHO rule 23.\n\n"
        "These are reproduced from WHO's own grading code and are shown with their source on each prediction. "
        "VUS-Guard does not invent mechanisms or associations.")

    st.markdown("### Training labels and circularity")
    st.caption("From data/processed/label_provenance.csv (same pinned WHO release).")
    st.markdown(
        "Of the 1,383 resistant training labels, **920 were initially graded 'uncertain' by WHO's statistics** and "
        "were set resistant by expert rules or other evidence. Because those rules depend on gene, effect and "
        "position (which the model also sees), VUS-Guard additionally reports performance on **algorithm-supported "
        "labels only**, where the missense ROC-AUC is still about 0.958 — so the result is not merely re-learning "
        "the rules.")

    st.markdown("### Model comparison (why Logistic Regression V1)")
    st.caption("From reports/v2_experiment/ — internal, leakage-aware cross-validation.")
    st.markdown(
        "Random Forest, gradient boosting and logistic regression with additional biological features were compared "
        "with V1 under identical folds and four pre-registered adoption criteria. **None met the criteria** "
        "(best missense ROC-AUC 0.957 vs V1's 0.962), so **V1 remains the model**.")

    st.markdown("### Limitations")
    st.markdown(
        "- Validation to date is **internal cross-validation only**; no independent external validation (e.g. CRyPTIC).\n"
        "- The model **does not generalise to unseen genes** (leave-gene-out ROC-AUC ≈ 0.54); the system abstains there.\n"
        "- Predictions on WHO 'uncertain' variants are **hypotheses**, not laboratory-confirmed results.\n"
        "- Model scores are **not calibrated probabilities** and must not be read as clinical certainty.\n"
        "- Conformal coverage guarantees need not hold for the uncertain variants.")

    st.markdown("### Data sources")
    st.markdown('<span class="vg-pill">WHO catalogue 2023 (WHO/UCN/TB/2023.7) · ODC-By 1.0</span>'
                '<span class="vg-pill">H37Rv reference genome · NC_000962.3</span>'
                '<span class="vg-pill">Pinned commit · checksum-verified</span>', unsafe_allow_html=True)
    st.caption("Full details: provenance/ and docs/METHODS_AND_LIMITATIONS.md in the repository. "
               "Human variant resources (e.g. ClinVar) and ACMG criteria are not used — this is a bacterial system.")


# -------------------------------------------------------------------------- router
if section == "Dashboard":
    render_dashboard()
elif section == "Mutation Analysis":
    render_analysis()
else:
    render_research()

st.markdown(f'<div class="vg-foot">{DISCLAIMER}<br>Generated {datetime.now(timezone.utc).strftime("%Y-%m-%d")} · '
            "WHO catalogue 2023 (ODC-By 1.0) · H37Rv NC_000962.3 · No patient data is used or stored.</div>",
            unsafe_allow_html=True)
