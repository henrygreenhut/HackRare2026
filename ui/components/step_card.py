"""
Next-step recommendation card component for Streamlit UI.
"""

import streamlit as st


COST_TIER_ICONS = {
    0: "Free",
    1: "$",
    2: "$$",
    3: "$$$",
    4: "$$$$",
    5: "$$$$$",
}


def render_step_card(step: dict, index: int):
    """Render a single next-best-step recommendation card."""
    hpo_name = step.get("hpo_name", step.get("hpo_id", ""))
    action_type = step.get("action_type", "Assessment")
    action_detail = step.get("action_detail", "")
    cost_tier = step.get("cost_tier", 0)
    ig_combined = step.get("ig_combined", 0)
    ig_vae = step.get("ig_vae", 0)
    ig_bayesian = step.get("ig_bayesian", 0)
    equity_active = step.get("equity_steering_active", False)
    category_boost = step.get("equity_category_boost", False)

    cost_label = COST_TIER_ICONS.get(cost_tier, "?")

    badges = []
    if equity_active:
        badges.append("Equity-steered")
    if category_boost:
        badges.append("Category gap")

    with st.container():
        col1, col2, col3 = st.columns([0.5, 3, 1.5])

        with col1:
            st.markdown(f"### #{index + 1}")

        with col2:
            st.markdown(f"**{hpo_name}**")
            st.markdown(f"*{action_type}*: {action_detail}")
            if badges:
                badge_text = " | ".join(badges)
                st.caption(f"[{badge_text}]")

        with col3:
            st.metric("IG Score", f"{ig_combined:.3f}")
            st.caption(f"Cost: {cost_label}")

        with st.expander("Details"):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("VAE IG", f"{ig_vae:.4f}")
            with col_b:
                st.metric("Bayesian IG", f"{ig_bayesian:.4f}")
            with col_c:
                st.metric("Cost Tier", f"{cost_tier}/5")

        st.divider()


def render_step_list(steps: list):
    """Render all next-best-step cards."""
    if not steps:
        st.info("No recommendations available.")
        return

    for i, step in enumerate(steps):
        render_step_card(step, i)
