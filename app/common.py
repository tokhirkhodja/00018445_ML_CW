"""Cached data and model loaders, and chart colours, shared by all pages."""
import streamlit as st

import hotel_lib as hl

BLUE, ORANGE, AQUA, YELLOW = "#3987e5", "#d95926", "#199e70", "#c98500"
NEUTRAL = "#c3c2b7"
HOTEL_DOMAIN, HOTEL_RANGE = ["City", "Resort"], [BLUE, ORANGE]


@st.cache_data(show_spinner="Loading and preparing the booking data…")
def get_data():
    raw = hl.load_raw()
    return raw, hl.prepare(raw)


@st.cache_resource(show_spinner="Training the final XGBoost model on 2015–16…")
def get_final_model():
    _, data = get_data()
    return hl.train_model(data, "XGBoost", hl.FINAL_PARAMS)


@st.cache_data(show_spinner="Scoring bookings…")
def get_scored():
    _, data = get_data()
    model = get_final_model()
    scored = data.copy()
    scored["CancelProb"] = model.predict_proba(scored[hl.FEATURES])[:, 1]
    return scored
