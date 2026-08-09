"""
Streamlit UI for ActiveRareDx.

Provides an interactive interface for patient analysis with tabs for
next steps, equity dashboard, WWCMM, and model info.
"""

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so "ui.components" resolves
# regardless of where streamlit is launched from.
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import streamlit as st
import httpx
import json
import base64

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

_logo_path = Path(__file__).resolve().parent.parent / "logo.png"

st.set_page_config(
    page_title="CheckMate",
    page_icon=str(_logo_path) if _logo_path.exists() else "♟️",
    layout="wide",
)

if _logo_path.exists():
    _logo_b64 = base64.b64encode(_logo_path.read_bytes()).decode()
    _logo_src = f"data:image/png;base64,{_logo_b64}"
else:
    _logo_src = ""

st.markdown(
    f"""
    <div style="display:flex; align-items:center; gap:16px; margin-bottom:4px;">
        {"" if not _logo_src else f'<img src="{_logo_src}" style="height:56px; width:56px; object-fit:contain; border-radius:8px; flex-shrink:0;">'}
        <div>
            <span style="font-size:2rem; font-weight:700; line-height:1.1;">CheckMate</span><br>
            <span style="font-size:0.9rem; color:#888;">Accuracy in every move</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---- Sidebar ----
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

    st.file_uploader("Upload Genomic Data (VCF)", type=["vcf"], key="vcf_upload")
    st.file_uploader("Patient Notes (TXT)", type=["txt"], key="notes_upload")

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
        "settings": {
            "coverage_level": confidence,
            "cost_sensitivity": cost_sens,
        },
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
                timeout=300.0,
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

    st.session_state["last_result"] = result
    st.session_state["current_observed"] = observed
    st.session_state["current_negated"] = negated
    st.session_state["patient_id"] = patient_id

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
        deeprare_reasoning = result.get("deeprare_reasoning") or {}
        for i, d in enumerate(differential[:5]):
            disease_name = d.get("disease_name", d.get("disease_id", ""))
            conf = d.get("confidence", 0)
            reasoning = d.get("reasoning") or deeprare_reasoning.get(disease_name, "")

            with st.expander(
                f"#{i+1}  {disease_name}  —  {conf:.1%} confidence",
                expanded=(i == 0),
            ):
                col_id, col_conf = st.columns([3, 1])
                with col_id:
                    st.caption(f"ID: `{d.get('disease_id', 'N/A')}`")
                with col_conf:
                    st.metric("Confidence", f"{conf:.1%}")
                if reasoning:
                    st.markdown("**Diagnostic Reasoning**")
                    st.markdown(reasoning)
                else:
                    st.caption("No reasoning available (mock mode)")

        st.subheader("Next Best Steps")
        render_step_list(result.get("next_best_steps", []))

        # Closed-loop acquisition step
        next_steps = result.get("next_best_steps", [])
        if next_steps:
            st.divider()
            st.subheader("Acquire Next Phenotype")
            step_options = [
                f"{s['hpo_id']} — {s.get('hpo_name', '')} (IG: {s['ig_combined']:.4f})"
                for s in next_steps
            ]
            selected_step = st.selectbox(
                "Select phenotype to acquire", step_options, key="step_select"
            )
            selected_hpo = next_steps[step_options.index(selected_step)]["hpo_id"]

            col_present, col_absent = st.columns(2)
            with col_present:
                step_present = st.button(
                    "Present", key="step_present", use_container_width=True
                )
            with col_absent:
                step_absent = st.button(
                    "Absent", key="step_absent", use_container_width=True
                )

            if step_present or step_absent:
                phenotype_present = step_present
                step_body = {
                    "patient_id": st.session_state.get("patient_id", "unknown"),
                    "observed_phenotypes": st.session_state.get("current_observed", []),
                    "negated_phenotypes": st.session_state.get("current_negated", []),
                    "new_phenotype_hpo_id": selected_hpo,
                    "new_phenotype_present": phenotype_present,
                }
                with st.spinner("Re-analyzing with new phenotype..."):
                    try:
                        step_resp = httpx.post(
                            f"{API_URL}/api/step",
                            json=step_body,
                            timeout=300.0,
                        )
                        step_resp.raise_for_status()
                        step_result = step_resp.json()
                        st.session_state["last_result"] = step_result

                        new_obs = list(st.session_state.get("current_observed", []))
                        new_neg = list(st.session_state.get("current_negated", []))
                        if phenotype_present:
                            if selected_hpo not in new_obs:
                                new_obs.append(selected_hpo)
                        else:
                            if selected_hpo not in new_neg:
                                new_neg.append(selected_hpo)
                        st.session_state["current_observed"] = new_obs
                        st.session_state["current_negated"] = new_neg

                        meta = step_result.get("step_metadata", {})
                        st.success(
                            f"Updated: {selected_hpo} "
                            f"({'present' if phenotype_present else 'absent'}). "
                            f"Now {meta.get('total_observed', '?')} observed, "
                            f"{meta.get('total_negated', '?')} negated."
                        )
                        st.rerun()
                    except httpx.ConnectError:
                        st.error("Cannot connect to API server.")
                    except Exception as e:
                        st.error(f"Step failed: {e}")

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
