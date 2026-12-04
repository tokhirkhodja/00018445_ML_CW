import altair as alt
import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import colors, get_prices, get_scored, get_timing

st.title("Outlook")
st.caption("All upcoming nights as seen on one decision day.")

scored = get_scored()
prices = get_prices()
C = colors()

with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    hotel = c1.radio("Hotel", ["City", "Resort"], horizontal=True)
    today = pd.Timestamp(c2.date_input("Decision day", pd.Timestamp("2017-05-01"),
                                       min_value=pd.Timestamp("2016-12-31"), max_value=pd.Timestamp("2017-08-30")))
    days = c3.select_slider("Nights ahead", [14, 30, 60], value=30)
    capacity = c4.number_input("Rooms in the hotel", 50, 1000, hl.CAPACITY[hotel],
                               help="Not in the data: estimated as the 99th percentile of rooms occupied per night.")
    extras = c5.number_input("Relocation extras (€)", 0, 1000, hl.DEFAULT_EXTRAS, 10, help=hl.EXTRAS_HELP)


@st.cache_data(show_spinner="Planning the coming nights…")
def get_outlook(hotel, today, days, capacity, extras):
    return hl.outlook(get_scored(), get_prices(), get_timing(), hotel, today, days, capacity, extras, pd.Timestamp("2017-08-31"))


plan = get_outlook(hotel, today, int(days), int(capacity), float(extras))
plan["free_rooms"] = capacity - plan["bookings"]
plan["attention"] = (plan["free_rooms"] < 0) | (plan["expected_cancellations"] >= 0.3 * plan["bookings"])

k1, k2, k3 = st.columns(3)
k1.metric("Nights overbooked on paper", int((plan["free_rooms"] < 0).sum()), border=True)
k2.metric("Expected cancellations from now", f"{plan['expected_cancellations'].sum():,.0f}", border=True)
k3.metric("Extra bookings worth accepting", f"{plan['accept_extra'].sum():,}", border=True,
          help="Sum over the nights of free rooms plus extra bookings justified by expected cancellations.")

long = plan.melt("night", ["bookings", "expected_arrivals"], var_name="series", value_name="rooms")
long["series"] = long["series"].map({"bookings": "on the books", "expected_arrivals": "expected guests"})
lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
    x=alt.X("night:T", title=None, axis=alt.Axis(format="%d %b")), y=alt.Y("rooms:Q", title="Rooms"),
    color=alt.Color("series:N", scale=alt.Scale(domain=["on the books", "expected guests"],
                                                range=[C["blue"], C["orange"]]), title=None),
    tooltip=[alt.Tooltip("night:T", format="%a %d %b"), "series", alt.Tooltip("rooms:Q", format=".0f")])
rule = alt.Chart(pd.DataFrame({"capacity": [capacity]})).mark_rule(color=C["neutral"], strokeDash=[4, 4]).encode(
    y="capacity:Q")
st.altair_chart(lines + rule, width="stretch")
st.caption("Dashed line: rooms in the hotel. Bookings made after the decision day are not on the books yet.")

table = plan[["night", "bookings", "expected_cancellations", "expected_arrivals", "free_rooms", "accept_extra",
              "attention"]].rename(columns={"expected_cancellations": "expected cancellations",
                                           "expected_arrivals": "expected guests", "free_rooms": "free rooms",
                                           "accept_extra": "accept up to", "bookings": "on the books"})
st.dataframe(table.style.apply(lambda r: ["background-color: rgba(217, 89, 38, 0.25)" if r["attention"] else ""
                                          for _ in r], axis=1)
             .format({"expected cancellations": "{:.0f}", "expected guests": "{:.0f}"}),
             hide_index=True, width="stretch",
             column_config={"night": st.column_config.DateColumn("night", format="ddd DD MMM"),
                            "attention": st.column_config.CheckboxColumn("needs attention",
                                help="Overbooked on paper, or at least 30% of the bookings expected to cancel.")})
