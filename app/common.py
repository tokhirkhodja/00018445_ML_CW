"""Cached data and model loaders, and chart colours, shared by all pages."""
import streamlit as st

import hotel_lib as hl

PALETTES = {
    "dark": {"blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70", "neutral": "#c3c2b7"},
    "light": {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "neutral": "#52514e"},
}
HOTELS = ["City", "Resort"]


def colors() -> dict:
    """Chart colours for the theme the viewer is currently using."""
    theme = getattr(st.context.theme, "type", None) or "dark"
    return PALETTES.get(theme, PALETTES["dark"])


@st.cache_data(show_spinner=False)
def get_timing():
    _, data = get_data()
    return hl.cancel_timing(data)


@st.cache_data(show_spinner=False)
def get_prices():
    _, data = get_data()
    return hl.night_prices(data)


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
