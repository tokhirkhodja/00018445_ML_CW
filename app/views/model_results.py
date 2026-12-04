import altair as alt
import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import colors, get_prices, get_scored, get_timing

st.title("Model results")
st.caption("Every night from January to August 2017, replayed with and without the model's overbooking advice.")

C = colors()
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    hotel = c1.radio("Hotel", ["City", "Resort"], horizontal=True)
    days_ahead = c2.slider("Decide … days before each night", 1, 60, 14)
    capacity = c3.number_input("Rooms in the hotel", 50, 1000, hl.CAPACITY[hotel],
                               help="Not in the data: estimated as the 99th percentile of rooms occupied per night.")
    extras = c4.number_input("Relocation extras (€)", 0, 1000, hl.DEFAULT_EXTRAS, 10, help=hl.EXTRAS_HELP)


@st.cache_data(show_spinner="Replaying Jan–Aug 2017…")
def run(hotel, days_ahead, capacity, extras):
    return hl.backtest(get_scored(), get_prices(), get_timing(), hotel, days_ahead, capacity, extras,
                       pd.Timestamp("2017-01-01"), pd.Timestamp("2017-08-31"))


bt = run(hotel, int(days_ahead), int(capacity), float(extras))
gain = bt["model_net"].sum() - bt["none_net"].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Extra revenue with the model", f"€{gain / 1000:,.0f}k", border=True,
          help="Room revenue minus relocation costs, model policy minus no-overbooking policy.")
k2.metric("Empty room-nights", f"{bt['model_empty'].sum():,.0f}",
          delta=f"{bt['model_empty'].sum() - bt['none_empty'].sum():,.0f} vs no overbooking", delta_color="inverse",
          border=True)
k3.metric("Guests relocated", f"{bt['model_relocated'].sum():,.0f}",
          delta=f"{bt['model_relocated'].sum() - bt['none_relocated'].sum():+,.0f} vs no overbooking",
          delta_color="inverse", border=True)
k4.metric("Nights with relocations", f"{(bt['model_relocated'] >= 1).sum()} of {len(bt)}", border=True)

monthly = bt.assign(month=bt["night"].dt.to_period("M").dt.to_timestamp()).groupby("month").agg(
    gain=("model_net", "sum"), base=("none_net", "sum")).reset_index()
monthly["gain"] = (monthly["gain"] - monthly["base"]) / 1000
st.altair_chart(alt.Chart(monthly, title="Extra revenue per month (€k)").mark_bar(
    color=C["blue"], cornerRadiusEnd=4).encode(
    x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y")), y=alt.Y("gain:Q", title="€k"),
    tooltip=[alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("gain:Q", format=",.1f", title="€k")]),
    width="stretch")

summary = pd.DataFrame({
    "policy": ["No overbooking", "Model advice"],
    "extra bookings sold": [bt["none_extra"].sum(), bt["model_extra"].sum()],
    "empty room-nights": [bt["none_empty"].sum(), bt["model_empty"].sum()],
    "guests relocated": [bt["none_relocated"].sum(), bt["model_relocated"].sum()],
    "net revenue €k": [bt["none_net"].sum() / 1000, bt["model_net"].sum() / 1000],
})
st.dataframe(summary.style.format({"empty room-nights": "{:,.0f}", "guests relocated": "{:,.0f}",
                                   "net revenue €k": "{:,.0f}", "extra bookings sold": "{:,}"}),
             hide_index=True, width="stretch")
st.caption("No overbooking: only the free rooms are sold. Model advice: free rooms plus the extra bookings the "
           "Night planner recommends. Assumes the extra bookings could be sold and show up at the same rate as the "
           "bookings already on the books. Capacity is estimated.")
