import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import colors, get_prices, get_scored, get_timing

st.title("Booking planner")
st.caption("Replays 2017 as if it were live: pick the day you are deciding on, see the coming nights, then open one.")

scored = get_scored()
prices = get_prices()
timing = get_timing()
C = colors()
LAST_NIGHT = pd.Timestamp("2017-08-31")

with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    hotel = c1.radio("Hotel", ["City", "Resort"], horizontal=True)
    today = pd.Timestamp(c2.date_input("Decision day", pd.Timestamp("2017-05-01"),
                                       min_value=pd.Timestamp("2016-12-31"), max_value=LAST_NIGHT - pd.Timedelta(days=1)))
    days = c3.select_slider("Nights ahead", [14, 30, 60], value=30)
    capacity = int(c4.number_input("Rooms in the hotel", 50, 1000, hl.CAPACITY[hotel],
                                   help="Not in the data: estimated as the 99th percentile of rooms occupied per night."))
    extras = float(c5.number_input("Relocation extras (€)", 0, 1000, hl.DEFAULT_EXTRAS, 10, help=hl.EXTRAS_HELP))


@st.cache_data(show_spinner="Planning the coming nights…")
def get_outlook(hotel, today, days, capacity, extras):
    return hl.outlook(get_scored(), get_prices(), get_timing(), hotel, today, days, capacity, extras, LAST_NIGHT)


plan = get_outlook(hotel, today, int(days), capacity, extras)
plan["free_rooms"] = capacity - plan["bookings"]
plan["attention"] = (plan["free_rooms"] < 0) | (plan["expected_cancellations"] >= 0.3 * plan["bookings"])

st.header("Coming nights")
k1, k2, k3 = st.columns(3)
k1.metric("Nights overbooked on paper", int((plan["free_rooms"] < 0).sum()), border=True)
k2.metric("Expected cancellations from now", f"{plan['expected_cancellations'].sum():,.0f}", border=True,
          help="Uses each booking's chance of still cancelling, given it has not cancelled by the decision day.")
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
                            "attention": st.column_config.CheckboxColumn(
                                "needs attention",
                                help="Overbooked on paper, or at least 30% of the bookings expected to cancel.")})

st.header("One night in detail")
nights = list(plan["night"])
night = st.selectbox("Night", nights, index=min(14, len(nights) - 1), format_func=lambda d: f"{d:%a %d %b %Y}")
row = plan.set_index("night").loc[night]
books = hl.on_the_books(scored, hotel, night, today)

d1, d2, d3, d4 = st.columns(4)
d1.metric("Bookings on the books", int(row["bookings"]), border=True,
          help="Made by the decision day, not cancelled yet, and staying this night.")
d2.metric("Expected cancellations from now", f"{row['expected_cancellations']:.0f} ± {row['sd']:.0f}", border=True)
d3.metric("Expected guests", f"{row['expected_arrivals']:.0f} of {capacity} rooms", border=True)
d4.metric("Accept up to", f"{int(row['accept_extra'])} more bookings", border=True,
          help="Free rooms plus the extra bookings worth taking because enough cancellations are likely.")

relocation = row["price"] + extras
st.markdown(
    f"Empty room: **€{row['price']:.0f}** (typical price that night). Relocating a guest: €{row['price']:.0f} + "
    f"€{extras:.0f} = **€{relocation:.0f}**. Another booking is worth taking while the chance that a room frees up is "
    f"above {relocation:.0f} / ({relocation:.0f} + {row['price']:.0f}) = **{row['break_even']:.0%}**."
)

if st.toggle("Reveal what happened"):
    r1, r2, r3 = st.columns(3)
    r1.metric("Actually cancelled", int(row["actual_cancellations"]),
              delta=f"{row['actual_cancellations'] - row['expected_cancellations']:+.0f} vs expected", delta_color="off")
    r2.metric("Guests who arrived", int(row["actual_arrivals"]))
    r3.metric("Rooms left free", capacity - int(row["actual_arrivals"]))

if books.empty:
    st.info("No bookings on the books for this night yet.")
else:
    cutoff = st.slider("Flag for action at or above", 0.05, 0.95, hl.FINAL_CUTOFF, 0.01, help=hl.CUTOFF_HELP)
    view = books.assign(risk=books["CancelProb"], from_now=hl.remaining_prob(books, today, timing),
                        action=np.where(books["CancelProb"] >= cutoff, "reconfirm / ask deposit", ""))
    cols = ["risk", "from_now", "action", "ArrivalDate", "TotalNights", "TotalGuests", "MarketSegment", "DepositType",
            "AgentGroup", "BlockSize", "LeadTime", "ADR"]
    st.dataframe(view.sort_values("risk", ascending=False)[cols], hide_index=True, width="stretch",
                 column_config={
                     "risk": st.column_config.ProgressColumn("risk", format="percent", min_value=0, max_value=1,
                                                             help="Model probability that the booking is cancelled."),
                     "from_now": st.column_config.ProgressColumn("cancels from now", format="percent",
                                                                 min_value=0, max_value=1),
                     "ArrivalDate": st.column_config.DateColumn("arrival", format="DD MMM"),
                     "ADR": st.column_config.NumberColumn("ADR", format="€%.0f")})
    st.caption(f"{(view['action'] != '').sum()} of {len(view)} bookings flagged.")
