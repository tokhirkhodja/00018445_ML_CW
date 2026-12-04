import streamlit as st

from common import get_data

st.markdown(
    """
    <style>
    [data-testid="stPageLink"] a {
        border: 1px solid rgba(128, 128, 128, 0.45);
        border-radius: 0.6rem;
        padding: 0.9rem 1.1rem;
        width: 100%;
        min-height: 3.4rem;
    }
    [data-testid="stPageLink"] a p { font-size: 1.1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Hotel cancellation forecasting")
st.markdown(
    "Predicts the probability that each future booking will be cancelled and turns those probabilities into "
    "overbooking decisions for two Portuguese hotels (a city hotel in Lisbon and a resort in the Algarve)."
)

raw, _ = get_data()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bookings", f"{len(raw):,}", border=True)
c2.metric("Hotels", "City and resort", border=True)
c3.metric("Arrivals", "Jul 2015 – Aug 2017", border=True)
c4.metric("Cancelled", f"{raw['IsCanceled'].mean():.0%}", border=True)

left, right = st.columns(2, gap="large")
with left.container(border=True):
    st.subheader("Model Building")
    st.caption("The coursework pipeline: what the data shows, how it was prepared, how the four models were "
               "trained and how the final XGBoost model performs on 2017.")
    st.page_link("views/data_exploration.py", label="Data exploration", icon=":material/insights:", width="stretch")
    st.page_link("views/preprocessing.py", label="Preprocessing", icon=":material/tune:", width="stretch")
    st.page_link("views/model_training.py", label="Model training", icon=":material/model_training:", width="stretch")
    st.page_link("views/evaluation.py", label="Evaluation", icon=":material/fact_check:", width="stretch")
with right.container(border=True):
    st.subheader("Hotel Tools Simulation")
    st.caption("The model in use, replayed on 2017: planning a night, the coming weeks, what the advice would have "
               "earned, and scoring a single booking.")
    st.page_link("views/night_planner.py", label="Night planner", icon=":material/bedtime:", width="stretch")
    st.page_link("views/outlook.py", label="Outlook", icon=":material/calendar_month:", width="stretch")
    st.page_link("views/backtest.py", label="Back-test", icon=":material/history:", width="stretch")
    st.page_link("views/score_booking.py", label="Score a booking", icon=":material/calculate:", width="stretch")

st.caption("Data: António, N., de Almeida, A. and Nunes, L. (2019) 'Hotel booking demand datasets', "
           "Data in Brief, 22, pp. 41–49. doi:10.1016/j.dib.2018.11.126 (CC BY 4.0). "
           "Switch between dark and light theme in the ⋮ menu, top right → Settings.")
