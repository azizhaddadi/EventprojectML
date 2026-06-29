"""
Streamlit frontend for the Freelancer Reward Prediction model.

It collects the 6 raw inputs from the user and calls the FastAPI
backend's /predict endpoint. Set the API_URL env var in production
(Railway) to point at the deployed FastAPI service.
"""

import os

import requests
import streamlit as st

# Backend URL — defaults to local dev, override with API_URL on Railway.
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Freelancer Reward Predictor",
    page_icon="🏆",
    layout="centered",
)

st.title("🏆 Freelancer Reward Predictor")
st.caption(
    "Fill in the freelancer's profile and engagement metrics, "
    "then click **Predict** to see whether the model recommends a reward."
)

with st.form("predict_form"):
    st.subheader("Profile")
    col1, col2 = st.columns(2)
    with col1:
        experience_years = st.number_input(
            "Experience (years)", min_value=0.0, max_value=50.0, value=7.0, step=0.5
        )
        previous_rating = st.number_input(
            "Previous rating (0–5)", min_value=0.0, max_value=5.0, value=3.6, step=0.1
        )
    with col2:
        availability = st.slider(
            "Availability (0–1)", min_value=0.0, max_value=1.0, value=0.57, step=0.01
        )

    st.subheader("Engagement")
    col3, col4 = st.columns(2)
    with col3:
        events_attended = st.number_input(
            "Events attended", min_value=0.0, max_value=200.0, value=15.0, step=1.0
        )
        reward_points = st.number_input(
            "Reward points", min_value=0.0, max_value=100000.0, value=413.0, step=10.0
        )
    with col4:
        event_completion_rate = st.slider(
            "Event completion rate (0–1)",
            min_value=0.0,
            max_value=1.0,
            value=0.68,
            step=0.01,
        )

    submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

if submitted:
    payload = {
        "experience_years": experience_years,
        "availability": availability,
        "previous_rating": previous_rating,
        "events_attended": events_attended,
        "event_completion_rate": event_completion_rate,
        "reward_points": reward_points,
    }

    try:
        with st.spinner("Running the model..."):
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        resp.raise_for_status()
        result = resp.json()

        prob_reward = result["probability_rewarded"]
        if result["prediction"] == 1:
            st.success(f"✅ **{result['label']}**")
        else:
            st.error(f"❌ **{result['label']}**")

        st.metric("Probability of reward", f"{prob_reward * 100:.1f}%")
        st.progress(prob_reward)

        with st.expander("Raw API response"):
            st.json(result)

    except requests.exceptions.RequestException as e:
        st.warning(
            f"Could not reach the prediction API at `{API_URL}`.\n\n"
            f"Error: {e}\n\n"
            "Make sure the FastAPI backend is running and `API_URL` is set correctly."
        )

st.divider()
st.caption(f"Backend: {API_URL}")
