import streamlit as st

from common import get_data

st.title("Hotel cancellation forecasting")
st.markdown(
    "Predicts the probability that each future booking will be cancelled and turns those probabilities into "
    "overbooking decisions for two Portuguese hotels (a city hotel in Lisbon and a resort in the Algarve)."
)

raw, _ = get_data()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bookings", f"{len(raw):,}")
c2.metric("Hotels", "City and resort")
c3.metric("Arrivals", "Jul 2015 – Aug 2017")
c4.metric("Cancelled", f"{raw['IsCanceled'].mean():.0%}")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("How the model was built")
    st.caption("The coursework pipeline: what the data shows, how it was prepared, how the models were trained "
               "and how the final model performs on 2017.")
    st.page_link("views/data_exploration.py", label="Data exploration", icon=":material/insights:")
    st.caption("Cancellation patterns by hotel, month, segment, deposit type and lead time.")
    st.page_link("views/preprocessing.py", label="Preprocessing", icon=":material/tune:")
    st.caption("Rows removed, leaking columns dropped, engineered features, time-based split, pipeline.")
    st.page_link("views/model_training.py", label="Model training", icon=":material/model_training:")
    st.caption("Train any of the four models with your own settings and test it on 2017.")
    st.page_link("views/evaluation.py", label="Evaluation", icon=":material/fact_check:")
    st.caption("Final XGBoost model: metrics, cost by cut-off, ROC curve, daily expected vs actual cancellations.")
with right:
    st.subheader("Hotel tools")
    st.caption("The model in use: what a revenue manager or front desk would work with.")
    st.page_link("views/overbooking.py", label="Overbooking dashboard", icon=":material/hotel:")
    st.caption("Bookings on the books for a night, expected cancellations and how many extra bookings to accept.")
    st.page_link("views/score_booking.py", label="Score a booking", icon=":material/calculate:")
    st.caption("Enter a booking and get its probability of cancellation and the recommended action.")

st.divider()
st.caption("Data: António, N., de Almeida, A. and Nunes, L. (2019) 'Hotel booking demand datasets', "
           "Data in Brief, 22, pp. 41–49. doi:10.1016/j.dib.2018.11.126 (CC BY 4.0).")
