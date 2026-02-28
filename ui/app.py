"""
Streamlit UI for ActiveRareDx.

Provides an interactive interface for patient analysis with tabs for
next steps, equity dashboard, WWCMM, and model info.
"""

import streamlit as st
import httpx
import json

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="ActiveRareDx",
    page_icon="🧬",
    layout="wide",
)

st.title("ActiveRareDx v2")
st.caption(
    "DeepRare tells you what it could be. ActiveRareDx tells you what to do next."
)

# ---- Sidebar: Patient Input ----
with st.sidebar:
    st.header("Patient Input")

    hpo_input = st.text_area(
        "HPO Terms (one per line or comma-separated)",
        value="HP:0001382\nHP:0000974\nHP:0001519",
        height=150,
    )

    negated_input = st.text_area(
        "Negated HPO Terms (optional)",
        value="",
        height=80,
    )

    patient_id = st.text_input("Patient ID", value="demo_patient")

    col1, col2 = st.columns(2)
    with col1:
        confidence = st.slider("Coverage Level", 0.80, 0.99, 0.90, 0.01)
    with col2:
        cost_sens = st.slider("Cost Sensitivity", 0.0, 1.0, 0.3, 0.1)

    prior_test_date = st.date_input("Prior Genetic Test Date (optional)", value=None)
    prior_test_type = st.selectbox(
        "Prior Test Type", ["None", "WES", "WGS", "Panel", "Karyotype"]
    )

    analyze_button = st.button("Analyze", type="primary", use_container_width=True)


def parse_hpo_list(text: str) -> list:
    terms = []
    for line in text.strip().split("\n"):
        for term in line.split(","):
            term = term.strip()
            if term.startswith("HP:"):
                terms.append(term)
    return terms


if analyze_button:
    observed = parse_hpo_list(hpo_input)
    negated = parse_hpo_list(negated_input)

    if not observed:
        st.error("Please enter at least one HPO term.")
        st.stop()

    request_body = {
        "patient_id": patient_id,
        "observed_phenotypes": observed,
        "negated_phenotypes": negated,
    }

    if prior_test_date and prior_test_type != "None":
        request_body["prior_genetic_test"] = {
            "date": str(prior_test_date),
            "type": prior_test_type,
        }

    with st.spinner("Analyzing patient..."):
        try:
            response = httpx.post(
                f"{API_URL}/api/analyze",
                json=request_body,
                timeout=60.0,
            )
            response.raise_for_status()
            result = response.json()
        except httpx.ConnectError:
            st.error(
                "Cannot connect to API server. "
                "Start it with: `make serve-api`"
            )
            st.stop()
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()

    # ---- Results ----
    tab_steps, tab_equity, tab_wwcmm, tab_model, tab_raw = st.tabs(
        ["Next Steps", "Equity & Coverage", "What Would Change My Mind", "Model Info", "Raw JSON"]
    )

    with tab_steps:
        from ui.components.entropy_gauge import render_entropy_gauge
        from ui.components.step_card import render_step_list

        render_entropy_gauge(result.get("diagnostic_entropy", {}))

        st.subheader("Differential Diagnosis")
        differential = result.get("deeprare_differential", [])
        for i, d in enumerate(differential[:5]):
            st.markdown(
                f"{i+1}. **{d.get('disease_name', d.get('disease_id', ''))}** "
                f"(conf: {d.get('confidence', 0):.3f})"
            )

        st.subheader("Next Best Steps")
        render_step_list(result.get("next_best_steps", []))

    with tab_equity:
        from ui.components.equity_dashboard import (
            render_equity_dashboard,
            render_coverage_comparison,
        )

        render_equity_dashboard(result.get("equity_audit", {}))
        render_coverage_comparison(
            result.get("prediction_set", {}),
            result.get("equity_audit", {}),
        )

    with tab_wwcmm:
        from ui.components.model_info import render_wwcmm

        render_wwcmm(result.get("what_would_change_my_mind", {}))

        reanalysis = result.get("reanalysis", {})
        if reanalysis.get("reanalysis_recommended"):
            st.warning(f"Reanalysis recommended: {reanalysis.get('reason', '')}")

    with tab_model:
        from ui.components.model_info import render_model_info

        render_model_info(result.get("model_metadata", {}))

    with tab_raw:
        st.json(result)

else:
    st.info("Enter HPO terms in the sidebar and click **Analyze** to begin.")

    with st.expander("Example Cases"):
        st.markdown("""
**Marfan Syndrome:**
`HP:0001382, HP:0000974, HP:0001519, HP:0001166, HP:0000098`

**Ehlers-Danlos Syndrome:**
`HP:0001382, HP:0000974, HP:0001030, HP:0000023`

**Down Syndrome:**
`HP:0001249, HP:0000278, HP:0000316, HP:0001631`
        """)
