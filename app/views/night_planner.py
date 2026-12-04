import numpy as np
import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import get_prices, get_scored, get_timing

st.title("Night planner")
st.caption("Replays 2017 as if it were live: choose a night and the day you are deciding on.")

scored = get_scored()
prices = get_prices()
timing = get_timing()
test = scored[~scored["IsTrain"]]

with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    hotel = c1.radio("Hotel", ["City", "Resort"], horizontal=True)
    night = pd.Timestamp(c2.date_input("Night being sold", pd.Timestamp("2017-03-15"),
                                       min_value=pd.Timestamp("2017-01-01"), max_value=pd.Timestamp("2017-08-31")))
    days_ahead = c3.number_input("Deciding … days before", 1, 120, 30)
    capacity = c4.number_input("Rooms in the hotel", 50, 1000, hl.CAPACITY[hotel],
                               help="Not in the data: estimated as the 99th percentile of rooms occupied per night.")
    extras = c5.number_input("Relocation extras (€)", 0, 1000, hl.DEFAULT_EXTRAS, 10, help=hl.EXTRAS_HELP)

today = night - pd.Timedelta(days=int(days_ahead))
books = hl.on_the_books(scored, hotel, night, today)
if books.empty:
    st.info("No bookings on the books for this night yet.")
    st.stop()
plan = hl.plan_night(scored, prices, timing, hotel, night, today, int(capacity), extras)

st.subheader(f"{hotel} hotel, night of {night:%a %d %b %Y}, deciding on {today:%d %b %Y}")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Bookings on the books", plan["bookings"], border=True,
          help="Made by the decision date, not cancelled yet, and staying this night.")
k2.metric("Expected cancellations from now", f"{plan['expected_cancellations']:.0f} ± {plan['sd']:.0f}", border=True,
          help="Uses each booking's chance of still cancelling, given it has not cancelled by the decision date.")
k3.metric("Expected guests", f"{plan['expected_arrivals']:.0f} of {capacity} rooms", border=True)
k4.metric("Accept up to", f"{plan['accept_extra']} more bookings", border=True,
          help="Free rooms plus the extra bookings worth taking because enough cancellations are likely.")

relocation = plan["price"] + extras
st.markdown(
    f"Empty room: **€{plan['price']:.0f}** (typical price that night). Relocating a guest: €{plan['price']:.0f} + "
    f"€{extras} = **€{relocation:.0f}**. Another booking is worth taking while the chance that a room frees up is "
    f"above {relocation:.0f} / ({relocation:.0f} + {plan['price']:.0f}) = **{plan['break_even']:.0%}**."
)

if st.toggle("Reveal what happened"):
    r1, r2, r3 = st.columns(3)
    r1.metric("Actually cancelled", plan["actual_cancellations"],
              delta=f"{plan['actual_cancellations'] - plan['expected_cancellations']:+.0f} vs expected", delta_color="off")
    r2.metric("Guests who arrived", plan["actual_arrivals"])
    r3.metric("Rooms left free", capacity - plan["actual_arrivals"])

st.subheader("Bookings for this night")
cutoff = st.slider("Flag for action at or above", 0.05, 0.95, hl.FINAL_CUTOFF, 0.01, help=hl.CUTOFF_HELP)
view = books.assign(risk=books["CancelProb"], from_now=hl.remaining_prob(books, today, timing),
                    action=np.where(books["CancelProb"] >= cutoff, "reconfirm / ask deposit", ""))
cols = ["risk", "from_now", "action", "ArrivalDate", "TotalNights", "TotalGuests", "MarketSegment", "DepositType", "AgentGroup",
        "BlockSize", "LeadTime", "ADR"]
st.dataframe(view.sort_values("risk", ascending=False)[cols], hide_index=True, width="stretch",
             column_config={"risk": st.column_config.ProgressColumn("risk", format="percent", min_value=0, max_value=1,
                                                                   help="Model probability that the booking is cancelled."),
                            "from_now": st.column_config.ProgressColumn("cancels from now", format="percent",
                                                                       min_value=0, max_value=1),
                            "ArrivalDate": st.column_config.DateColumn("arrival", format="DD MMM"),
                            "ADR": st.column_config.NumberColumn("ADR", format="€%.0f")})
st.caption(f"{(view['action'] != '').sum()} of {len(view)} bookings flagged.")
