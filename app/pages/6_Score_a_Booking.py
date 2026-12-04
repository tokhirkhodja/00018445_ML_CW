import numpy as np
import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import footer, get_data, get_final_model

st.set_page_config(page_title="Score a booking", page_icon="🏨", layout="wide")
st.title("Score a booking")
st.markdown("Enter a booking's details to get its probability of cancellation from the final model.")

_, data = get_data()
model = get_final_model()
train = data[data["IsTrain"]]
agents = sorted(train["AgentGroup"].unique(), key=lambda a: (a not in ("None", "Other"), str(a)))
companies = sorted(train["CompanyGroup"].unique(), key=lambda a: (a not in ("None", "Other"), str(a)))

c1, c2, c3 = st.columns(3)
with c1:
    hotel = st.selectbox("Hotel", ["City", "Resort"])
    arrival = pd.Timestamp(st.date_input("Arrival date", pd.Timestamp("2017-08-15")))
    lead = st.number_input("Days between booking and arrival", 0, 750, 60)
    weekend = st.number_input("Weekend nights", 0, 20, 1)
    week = st.number_input("Week nights", 0, 50, 2)
with c2:
    adults = st.number_input("Adults", 1, 10, 2)
    children = st.number_input("Children", 0, 5, 0)
    babies = st.number_input("Babies", 0, 3, 0)
    adr = st.number_input("Price per night (ADR, €)", 0.0, 1000.0, 100.0, 5.0)
    requests = st.number_input("Special requests", 0, 5, 0)
with c3:
    segment = st.selectbox("Market segment", sorted(train["MarketSegment"].unique()), index=sorted(train["MarketSegment"].unique()).index("Online TA"))
    channel = st.selectbox("Distribution channel", sorted(train["DistributionChannel"].unique()), index=sorted(train["DistributionChannel"].unique()).index("TA/TO"))
    deposit = st.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
    customer = st.selectbox("Customer type", ["Transient", "Transient-Party", "Contract", "Group"])
    meal = st.selectbox("Meal", ["BB", "HB", "FB", "SC"])

c4, c5, c6 = st.columns(3)
room = c4.selectbox("Reserved room type", sorted(train["ReservedRoomType"].unique()))
agent = c5.selectbox("Agent (ID or None / Other)", agents)
company = c6.selectbox("Company (ID or None / Other)", companies)
c7, c8, c9 = st.columns(3)
country = c7.selectbox("Guest country (online bookings only)", ["Portugal", "Europe", "Rest of world", "Unknown"])
block = c8.number_input("Rooms booked together (block size)", 1, 300, 1)
repeat = c9.checkbox("Repeat guest")
waited = c9.checkbox("Was on the waiting list")
previous_ok = c9.number_input("Previous stays not cancelled", 0, 80, 0)

booking = pd.DataFrame([{
    "LeadTime": lead, "ArrivalDateWeekNumber": int(arrival.isocalendar().week), "StaysInWeekendNights": weekend,
    "StaysInWeekNights": week, "TotalNights": weekend + week, "Adults": adults, "Children": children, "Babies": babies,
    "TotalGuests": adults + children + babies, "PreviousBookingsNotCanceled": previous_ok, "ADR": adr,
    "TotalOfSpecialRequests": requests, "BlockSize": block, "IsRepeatedGuest": int(repeat),
    "HasChildren": int(children > 0), "HasBabies": int(babies > 0), "Waited": int(waited),
    "HasAgent": int(agent != "None"), "HasCompany": int(company != "None"), "Hotel": hotel,
    "ArrivalDateMonth": arrival.strftime("%B"), "ArrivalWeekday": arrival.strftime("%A"), "Meal": meal,
    "MarketSegment": segment, "DistributionChannel": channel, "ReservedRoomType": room, "DepositType": deposit,
    "CustomerType": customer, "CountryGroup": country if segment == "Online TA" else "Not recorded",
    "AgentGroup": agent, "CompanyGroup": company,
}])[hl.FEATURES]

prob = float(model.predict_proba(booking)[:, 1][0])
st.divider()
m1, m2 = st.columns([1, 2])
m1.metric("Probability of cancellation", f"{prob:.0%}")
if prob >= hl.FINAL_CUTOFF:
    m2.warning(f"Above the action cut-off ({hl.FINAL_CUTOFF:.0%}): reconfirm the booking or ask for a deposit.")
else:
    m2.success(f"Below the action cut-off ({hl.FINAL_CUTOFF:.0%}): no action needed.")
st.caption("Country is only used for online (Online TA) bookings; for other segments the system stores a default "
           "until check-in, so it is set to 'Not recorded'.")
footer()
