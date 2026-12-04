import altair as alt
import pandas as pd
import streamlit as st

from common import HOTELS, colors, get_data

st.title("Data exploration")

raw, _ = get_data()
df = raw.copy()
df["Meal"] = df["Meal"].replace("Undefined", "SC")
df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]

hotels = st.multiselect("Hotel", ["City", "Resort"], default=["City", "Resort"])
df = df[df["Hotel"].isin(hotels)]
if df.empty:
    st.warning("Select at least one hotel.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Bookings", f"{len(df):,}")
c2.metric("Cancellation rate", f"{df['IsCanceled'].mean():.1%}")
c3.metric("Median price per night (ADR)", f"€{df['ADR'].median():.0f}")

C = colors()
BLUE = C["blue"]
HOTEL_COLORS = alt.Scale(domain=HOTELS, range=[C["blue"], C["orange"]])

st.subheader("Over time: arrivals Jul 2015 – Aug 2017")
monthly = (df.groupby(["Hotel", df["ArrivalDate"].dt.to_period("M").dt.to_timestamp()])["IsCanceled"]
             .agg(bookings="count", rate="mean").reset_index())
left, right = st.columns(2)
left.altair_chart(alt.Chart(monthly, title="Bookings per arrival month").mark_line(strokeWidth=2).encode(
    x=alt.X("yearmonth(ArrivalDate):T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=-45)), y=alt.Y("bookings:Q", title="Bookings"),
    color=alt.Color("Hotel:N", scale=HOTEL_COLORS), tooltip=["Hotel", alt.Tooltip("yearmonth(ArrivalDate):T", title="month", format="%b %Y"), "bookings"]),
    width="stretch")
right.altair_chart(alt.Chart(monthly, title="Cancellation rate per arrival month").mark_line(strokeWidth=2).encode(
    x=alt.X("yearmonth(ArrivalDate):T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=-45)), y=alt.Y("rate:Q", title="Cancelled", axis=alt.Axis(format="%")),
    color=alt.Color("Hotel:N", scale=HOTEL_COLORS), tooltip=["Hotel", alt.Tooltip("yearmonth(ArrivalDate):T", title="month", format="%b %Y"), alt.Tooltip("rate:Q", format=".1%")]),
    width="stretch")

st.subheader("Cancellation rate by category")
col = st.selectbox("Column", ["DepositType", "MarketSegment", "CustomerType", "DistributionChannel", "Meal",
                              "ReservedRoomType", "TotalOfSpecialRequests", "ArrivalDateMonth"])
g = df.groupby(col)["IsCanceled"].agg(bookings="count", rate="mean").reset_index()
g = g[g["bookings"] >= 50]
g[col] = g[col].astype(str)
st.altair_chart(alt.Chart(g).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
    y=alt.Y(f"{col}:N", sort="-x", title=None), x=alt.X("rate:Q", title="Cancelled", axis=alt.Axis(format="%")),
    tooltip=[col, "bookings", alt.Tooltip("rate:Q", format=".1%")]), width="stretch")

st.subheader("Lead time")
bands = pd.cut(df["LeadTime"], [-1, 7, 30, 90, 180, 365, 800], labels=["0–7", "8–30", "31–90", "91–180", "181–365", "366+"])
lt = df.groupby(bands, observed=True)["IsCanceled"].agg(bookings="count", rate="mean").reset_index()
lt["LeadTime"] = lt["LeadTime"].astype(str)
st.altair_chart(alt.Chart(lt).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
    x=alt.X("LeadTime:N", sort=None, title="Days between booking and arrival"),
    y=alt.Y("rate:Q", title="Cancelled", axis=alt.Axis(format="%")),
    tooltip=["LeadTime", "bookings", alt.Tooltip("rate:Q", format=".1%")]), width="stretch")

st.subheader("Key findings")
st.markdown(
    """
- **Non Refund deposits cancel 99%**: they are mostly tour-operator room blocks (Groups / Offline TA/TO, booked ~6
  months ahead, released all at once), not guests who paid in full.
- **Lead time** is the strongest numeric driver: 10% cancel when booked within a week, 68% when booked over a year ahead.
- **Country is unreliable**: for agent and group bookings a default (Portugal) is stored until check-in, so cancelled
  bookings keep it – the field partly records the outcome and is only used for online bookings.
- **Drift**: the resort cancels more in 2017 than in 2015–16.
"""
)
