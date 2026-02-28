"""
Model information display component.
"""

import streamlit as st


def render_model_info(metadata: dict):
    """Render model metadata panel."""
    st.header("Model Architecture")

    info_items = [
        ("GNN Encoder", metadata.get("gnn", "N/A")),
        ("Partial VAE", metadata.get("vae", "N/A")),
        ("Conformal", metadata.get("conformal", "N/A")),
        ("IG Blending", metadata.get("ig_blend", "N/A")),
        ("Equity Architecture", metadata.get("equity", "N/A")),
    ]

    for name, value in info_items:
        st.markdown(f"**{name}:** {value}")


def render_wwcmm(wwcmm: dict):
    """Render 'What Would Change My Mind' report."""
    st.header("What Would Change My Mind")

    if not wwcmm:
        st.info("No WWCMM data available.")
        return

    for disease_id, report in wwcmm.items():
        with st.expander(f"{report.get('disease_name', disease_id)}"):
            supporting = report.get("supporting", [])
            if supporting:
                st.markdown("**Supporting Evidence:**")
                for item in supporting[:5]:
                    name = item.get("hpo_name", item.get("hpo_id", ""))
                    freq = item.get("expected_frequency", 0)
                    st.markdown(f"- {name} (freq: {freq:.0%})")

            contradicting = report.get("contradicting", [])
            if contradicting:
                st.markdown("**Contradicting Evidence:**")
                for item in contradicting[:3]:
                    name = item.get("hpo_name", item.get("hpo_id", ""))
                    st.markdown(f"- {name}: {item.get('note', '')}")

            decisive = report.get("decisive_if_found", [])
            if decisive:
                st.markdown("**Decisive if Found:**")
                for item in decisive[:3]:
                    name = item.get("hpo_name", item.get("hpo_id", ""))
                    vae_prob = item.get("vae_predicted_probability", 0)
                    st.markdown(f"- {name} (VAE pred: {vae_prob:.0%})")
