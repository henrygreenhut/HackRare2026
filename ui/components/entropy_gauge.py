"""
Entropy gauge component for Streamlit UI.
"""

import streamlit as st
import plotly.graph_objects as go


def render_entropy_gauge(diagnostic_entropy: dict):
    """Render the diagnostic entropy gauge."""
    current = diagnostic_entropy.get("current_bits", 0)
    max_bits = diagnostic_entropy.get("max_bits", 1)
    sufficient = diagnostic_entropy.get("confidence_sufficient", False)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=current,
        title={"text": "Diagnostic Entropy (bits)"},
        delta={"reference": 1.0, "decreasing": {"color": "green"}},
        gauge={
            "axis": {"range": [0, max(max_bits, 3)]},
            "bar": {"color": "darkblue"},
            "steps": [
                {"range": [0, 1.0], "color": "#d4edda"},
                {"range": [1.0, 2.0], "color": "#fff3cd"},
                {"range": [2.0, max(max_bits, 3)], "color": "#f8d7da"},
            ],
            "threshold": {
                "line": {"color": "red", "width": 4},
                "thickness": 0.75,
                "value": 1.0,
            },
        },
    ))

    fig.update_layout(height=250, margin=dict(t=50, b=0, l=30, r=30))
    st.plotly_chart(fig, use_container_width=True)

    if sufficient:
        st.success("Entropy below 1.0 bit -- differential is converging")
    else:
        st.warning("Entropy above 1.0 bit -- more information needed")


def render_re_gauge(equity_audit: dict):
    """Render reconstruction entropy gauge with aleatoric/epistemic decomposition."""
    re = equity_audit.get("reconstruction_entropy", 0)
    epistemic = equity_audit.get("epistemic_uncertainty", 0)
    aleatoric = equity_audit.get("aleatoric_uncertainty", 0)
    group = equity_audit.get("data_quality_group", "UNKNOWN")

    color_map = {"HIGH": "#28a745", "MEDIUM": "#ffc107", "LOW": "#dc3545"}
    color = color_map.get(group, "#6c757d")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=re,
        title={"text": f"Reconstruction Entropy -- Data Quality: {group}"},
        gauge={
            "axis": {"range": [0, 1.0]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 0.3], "color": "#d4edda"},
                {"range": [0.3, 0.6], "color": "#fff3cd"},
                {"range": [0.6, 1.0], "color": "#f8d7da"},
            ],
        },
    ))

    fig.update_layout(height=200, margin=dict(t=50, b=0, l=30, r=30))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Epistemic Uncertainty", f"{epistemic:.3f}")
    with col2:
        st.metric("Aleatoric Uncertainty", f"{aleatoric:.3f}")

    st.info(equity_audit.get("interpretation", ""))
