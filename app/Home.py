import streamlit as st

st.set_page_config(page_title="Hotel Cancellation Forecasting", page_icon="🏨", layout="wide")

PAGES = {
    "": [st.Page("views/home.py", title="Home", icon=":material/home:", default=True)],
    "How the model was built": [
        st.Page("views/data_exploration.py", title="Data exploration", icon=":material/insights:"),
        st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
        st.Page("views/model_training.py", title="Model training", icon=":material/model_training:"),
        st.Page("views/evaluation.py", title="Evaluation", icon=":material/fact_check:"),
    ],
    "Hotel tools": [
        st.Page("views/overbooking.py", title="Overbooking dashboard", icon=":material/hotel:"),
        st.Page("views/score_booking.py", title="Score a booking", icon=":material/calculate:"),
    ],
}

st.navigation(PAGES).run()
