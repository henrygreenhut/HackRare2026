"""
Equity dashboard component for Streamlit UI.
"""

import streamlit as st
import plotly.graph_objects as go
from .entropy_gauge import render_re_gauge


def render_equity_dashboard(equity_audit: dict):
    """Render the full equity dashboard tab."""
    st.header("Equity & Data Quality Assessment")

    render_re_gauge(equity_audit)

    st.subheader("Body System Coverage")
    n_obs = equity_audit.get("n_categories_observed", 0)
    n_exp = equity_audit.get("n_categories_expected", 0)
    missing = equity_audit.get("missing_categories", [])

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Categories Assessed", f"{n_obs}/{n_exp}")
    with col2:
        st.metric("Categories Missing", str(len(missing)))

    if missing:
        st.warning(f"Unassessed body systems: {', '.join(missing)}")

    # Steering summary
    steering = equity_audit.get("steering_summary", {})
    if steering.get("active"):
        st.subheader("Equity Steering")
        st.info(steering.get("summary", ""))

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Boost Intensity", f"{steering.get('boost_intensity', 0):.0%}")
        with col2:
            st.metric("Free in Top 3", str(steering.get("free_assessments_in_top_3", 0)))
        with col3:
            gaps = steering.get("category_gaps_addressed", [])
            st.metric("Gaps Addressed", str(len(gaps)))
    else:
        st.success("No equity steering needed -- documentation is sufficient.")

    # Coverage report
    coverage_report = equity_audit.get("conformal_coverage_report", {})
    if coverage_report:
        st.subheader("Coverage Guarantees")
        st.caption(coverage_report.get("explanation", ""))

        groups = coverage_report.get("groups", {})
        if groups:
            for group_name, info in groups.items():
                with st.expander(f"{group_name} Quality Group"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        re_range = info.get("re_range", [0, 1])
                        st.metric("RE Range", f"{re_range[0]:.1f} - {re_range[1]:.1f}")
                    with col2:
                        st.metric("Calibration Cases", str(info.get("n_calibration", 0)))
                    with col3:
                        st.metric("Threshold", f"{info.get('threshold', 0):.4f}")


def render_coverage_comparison(prediction_set: dict, equity_audit: dict):
    """Render side-by-side standard vs equitable prediction set comparison."""
    st.subheader("Prediction Set")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Set Size", prediction_set.get("set_size", 0))
    with col2:
        st.metric(
            "Coverage Guarantee",
            f"{prediction_set.get('coverage_guarantee', 0):.0%}",
        )

    st.caption(prediction_set.get("note", ""))
