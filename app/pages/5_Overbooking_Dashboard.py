import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import footer, get_scored

st.set_page_config(page_title="Overbooking dashboard", page_icon="🏨", layout="wide")
st.title("Overbooking dashboard")
st.markdown("Replays 2017 as if it were live: pick a hotel, the night you are selling, and the date you are deciding on.")

scored = get_scored()
test = scored[~scored["IsTrain"]]

with st.sidebar:
    st.header("Settings")
    hotel = st.radio("Hotel", ["City", "Resort"], horizontal=True)
    night = pd.Timestamp(st.date_input("Night being sold", pd.Timestamp("2017-03-15"),
                                       min_value=pd.Timestamp("2017-01-01"), max_value=pd.Timestamp("2017-08-31")))
    days_ahead = st.slider("Deciding … days before that night", 1, 120, 30)
    today = night - pd.Timedelta(days=days_ahead)
    capacity = st.number_input("Rooms in the hotel", 50, 1000, hl.CAPACITY[hotel],
                               help="Not in the data – estimated as the 99th percentile of rooms occupied per night.")
    extras = st.number_input("Relocation extras per guest (€)", 0, 1000, hl.DEFAULT_EXTRAS, 10,
                             help="On top of paying the first night at a comparable hotel: transport, voucher, compensation.")

books = hl.on_the_books(test, hotel, night, today)
if books.empty:
    st.info("No bookings on the books for this night yet.")
    st.stop()

price = float(test.loc[(test["Hotel"] == hotel) & (test["ArrivalDate"] == night), "DayPrice"].median()
              if ((test["Hotel"] == hotel) & (test["ArrivalDate"] == night)).any() else books["DayPrice"].median())
advice = hl.overbooking_advice(books["CancelProb"].values, int(capacity), price, extras)

st.subheader(f"{hotel} hotel · night of {night:%a %d %b %Y} · as of {today:%d %b %Y}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bookings on the books", f"{advice['bookings']}", help="Made by today and not cancelled yet, covering this night")
c2.metric("Expected cancellations", f"{advice['expected_cancellations']:.0f}", help=f"± {advice['sd']:.0f} (one standard deviation)")
c3.metric("Expected guests", f"{advice['expected_arrivals']:.0f}", delta=f"{advice['expected_arrivals'] - capacity:+.0f} vs rooms",
          delta_color="off")
c4.metric("Free rooms on paper", f"{advice['free_rooms']}")

relocation = price + extras
st.markdown(
    f"""
**Recommendation: accept up to {advice['accept_extra']} more booking(s) for this night.**

- Empty room costs the night's typical price: **€{price:.0f}**. Relocating a guest costs €{price:.0f} (first night
  elsewhere) + €{extras} extras = **€{relocation:.0f}**.
- Break-even: take another booking only if the chance that a room frees up is above
  {relocation:.0f} / ({relocation:.0f} + {price:.0f}) = **{advice['break_even']:.0%}**.
"""
)

actual_cancel = int(books["IsCanceled"].sum())
with st.expander("What actually happened (only possible because this is historical data)"):
    st.markdown(f"Of these {advice['bookings']} bookings, **{actual_cancel} cancelled** "
                f"(expected {advice['expected_cancellations']:.0f}), so {advice['bookings'] - actual_cancel} guests "
                f"arrived for {capacity} rooms.")

st.subheader("Next 30 nights from today")
nights = pd.date_range(today + pd.Timedelta(days=1), periods=30)
rows = []
for n in nights:
    if n > pd.Timestamp("2017-08-31"):
        break
    b = hl.on_the_books(test, hotel, n, today)
    exp = b["CancelProb"].sum()
    rows.append({"night": n, "on the books": len(b), "expected guests": len(b) - exp})
cal = pd.DataFrame(rows)
if not cal.empty:
    long = cal.melt("night", var_name="series", value_name="rooms")
    chart = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("night:T", title=None), y=alt.Y("rooms:Q", title="Rooms"),
        color=alt.Color("series:N", scale=alt.Scale(domain=["on the books", "expected guests"], range=["#2a78d6", "#eb6834"])),
        tooltip=["night:T", "series", alt.Tooltip("rooms:Q", format=".0f")])
    rule = alt.Chart(pd.DataFrame({"capacity": [capacity]})).mark_rule(color="#52514e", strokeDash=[4, 4]).encode(y="capacity:Q")
    st.altair_chart(chart + rule, width="stretch")
    st.caption("Dashed line = rooms in the hotel. Bookings made after 'today' are not shown yet.")

st.subheader("Bookings for this night, highest risk first")
cutoff = st.slider("Flag for action above", 0.05, 0.95, hl.FINAL_CUTOFF, 0.01)
view = books.assign(**{"risk": books["CancelProb"], "action": np.where(books["CancelProb"] >= cutoff,
                                                                         "reconfirm / ask deposit", "")})
cols = ["risk", "action", "ArrivalDate", "TotalNights", "TotalGuests", "MarketSegment", "DepositType", "AgentGroup",
        "BlockSize", "LeadTime", "ADR"]
st.dataframe(view.sort_values("risk", ascending=False)[cols].style.format({"risk": "{:.0%}", "ADR": "€{:.0f}"})
             .format({"ArrivalDate": lambda d: f"{d:%d %b}"}), hide_index=True, width="stretch")
footer()
