import streamlit as st

st.set_page_config(page_title="Hotel Cancellation Forecasting", page_icon="🏨", layout="wide")

MODEL_BUILDING = [
    st.Page("views/data_exploration.py", title="Data exploration", icon=":material/insights:"),
    st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
    st.Page("views/model_training.py", title="Model training", icon=":material/model_training:"),
    st.Page("views/evaluation.py", title="Evaluation", icon=":material/fact_check:"),
]
HOTEL_TOOLS = [
    st.Page("views/night_planner.py", title="Night planner", icon=":material/bedtime:"),
    st.Page("views/outlook.py", title="Outlook", icon=":material/calendar_month:"),
    st.Page("views/backtest.py", title="Back-test", icon=":material/history:"),
    st.Page("views/score_booking.py", title="Score a booking", icon=":material/calculate:"),
]

st.navigation({
    "": [st.Page("views/home.py", title="Home", icon=":material/home:", default=True)],
    "Model Building": MODEL_BUILDING,
    "Hotel Tools Simulation": HOTEL_TOOLS,
}).run()
