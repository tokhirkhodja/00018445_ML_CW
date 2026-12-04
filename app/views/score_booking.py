import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import get_data, get_final_model

st.title("Score a booking")

_, data = get_data()
model = get_final_model()
train = data[data["IsTrain"]]
agents = sorted(train["AgentGroup"].unique(), key=lambda a: (a not in ("None", "Other"), str(a)))
companies = sorted(train["CompanyGroup"].unique(), key=lambda a: (a not in ("None", "Other"), str(a)))
rooms = sorted(train["ReservedRoomType"].unique())

CHANNELS = {
    "Directly with the hotel": ("Direct", "Direct", "None", "None"),
    "Online booking site": ("Online TA", "TA/TO", "Other", "None"),
    "Tour operator / travel agent": ("Offline TA/TO", "TA/TO", "Other", "None"),
    "Company / corporate account": ("Corporate", "Corporate", "None", "Other"),
    "Group booking": ("Groups", "TA/TO", "Other", "None"),
}
PAYMENTS = {"Nothing paid in advance": "No Deposit", "Paid in full, non-refundable": "Non Refund",
            "Partial deposit, refundable": "Refundable"}
MEALS = {"Room only": "SC", "Breakfast": "BB", "Half board (breakfast + dinner)": "HB",
         "Full board (all meals)": "FB"}


def weekend_week_nights(check_in: pd.Timestamp, check_out: pd.Timestamp) -> tuple[int, int]:
    nights = pd.date_range(check_in, check_out - pd.Timedelta(days=1)) if check_out > check_in else []
    weekend = sum(1 for d in nights if d.day_of_week >= 5)
    return weekend, len(nights) - weekend


def build_row(hotel, arrival, lead, weekend, week, adults, children, babies, adr, requests, segment, channel,
              deposit, customer, meal, room, agent, company, country, block, repeat, waited, previous_ok) -> pd.DataFrame:
    return pd.DataFrame([{
        "LeadTime": lead, "ArrivalDateWeekNumber": int(arrival.isocalendar().week),
        "StaysInWeekendNights": weekend, "StaysInWeekNights": week, "TotalNights": weekend + week,
        "Adults": adults, "Children": children, "Babies": babies, "TotalGuests": adults + children + babies,
        "PreviousBookingsNotCanceled": previous_ok, "ADR": adr, "TotalOfSpecialRequests": requests,
        "BlockSize": block, "IsRepeatedGuest": int(repeat), "HasChildren": int(children > 0),
        "HasBabies": int(babies > 0), "Waited": int(waited), "HasAgent": int(agent != "None"),
        "HasCompany": int(company != "None"), "Hotel": hotel, "ArrivalDateMonth": arrival.strftime("%B"),
        "ArrivalWeekday": arrival.strftime("%A"), "Meal": meal, "MarketSegment": segment,
        "DistributionChannel": channel, "ReservedRoomType": room, "DepositType": deposit, "CustomerType": customer,
        "CountryGroup": country if segment == "Online TA" else "Not recorded", "AgentGroup": agent,
        "CompanyGroup": company,
    }])[hl.FEATURES]


def show_result(row: pd.DataFrame, show_mapping: bool):
    prob = float(model.predict_proba(row)[:, 1][0])
    st.divider()
    m1, m2 = st.columns([1, 2])
    m1.metric("Probability of cancellation", f"{prob:.0%}")
    if prob >= hl.FINAL_CUTOFF:
        m2.warning(f"Above the {hl.FINAL_CUTOFF:.0%} cut-off: reconfirm the booking or ask for a deposit.")
    else:
        m2.success(f"Below the {hl.FINAL_CUTOFF:.0%} cut-off: no action needed.")
    if show_mapping:
        st.markdown("**Model inputs built from your answers**")
        mapping = row.T.reset_index()
        mapping.columns = ["model column", "value"]
        mapping["value"] = mapping["value"].astype(str)
        st.dataframe(mapping, hide_index=True, width="stretch", height=420)


simple, advanced = st.tabs(["Simple", "Advanced"])

with simple:
    c1, c2, c3 = st.columns(3)
    with c1:
        hotel = st.radio("Hotel", ["City", "Resort"], horizontal=True, key="s_hotel")
        booked_on = pd.Timestamp(st.date_input("Booking made on", pd.Timestamp("2017-06-01"), key="s_booked"))
        check_in = pd.Timestamp(st.date_input("Check-in", pd.Timestamp("2017-08-15"), key="s_in"))
        check_out = pd.Timestamp(st.date_input("Check-out", pd.Timestamp("2017-08-18"), key="s_out"))
    with c2:
        adults = st.number_input("Adults", 1, 10, 2, key="s_adults")
        children = st.number_input("Children (2–12)", 0, 5, 0, key="s_children")
        babies = st.number_input("Babies (0–2)", 0, 3, 0, key="s_babies")
        price = st.number_input("Price per night (€)", 0.0, 1000.0, 120.0, 5.0, key="s_price")
        requests = st.number_input("Special requests (twin beds, high floor, …)", 0, 5, 0, key="s_req")
    with c3:
        how = st.selectbox("How was it booked?", list(CHANNELS), index=1, key="s_how")
        paid = st.selectbox("Payment", list(PAYMENTS), key="s_paid")
        meal_name = st.selectbox("Meal plan", list(MEALS), index=1, key="s_meal")
        room = st.selectbox("Room type (anonymised code)", rooms, key="s_room")
        country = st.selectbox("Guest from", ["Portugal", "Europe", "Rest of world", "Unknown"], index=1,
                               key="s_country", disabled=how != "Online booking site",
                               help="Only used for online bookings: for other channels the country is a default "
                                    "until check-in and is not trusted.")
    c4, c5, c6 = st.columns(3)
    block = c4.number_input("Rooms booked together", 1, 300, 1, key="s_block")
    repeat = c5.checkbox("Has stayed with us before", key="s_repeat")
    waited = c6.checkbox("Was on the waiting list", key="s_wait")

    if check_out <= check_in:
        st.error("Check-out must be after check-in.")
    elif booked_on > check_in:
        st.error("The booking date must be on or before check-in.")
    else:
        segment, channel, agent, company = CHANNELS[how]
        weekend, week = weekend_week_nights(check_in, check_out)
        customer = "Transient-Party" if block > 1 else "Transient"
        row = build_row(hotel, check_in, (check_in - booked_on).days, weekend, week, adults, children, babies,
                        price, requests, segment, channel, PAYMENTS[paid], customer, MEALS[meal_name], room,
                        agent, company, country, block, repeat, waited, int(repeat))
        show_result(row, show_mapping=True)

with advanced:
    c1, c2, c3 = st.columns(3)
    with c1:
        a_hotel = st.selectbox("Hotel", ["City", "Resort"], key="a_hotel")
        a_arrival = pd.Timestamp(st.date_input("ArrivalDate", pd.Timestamp("2017-08-15"), key="a_arrival"))
        a_lead = st.number_input("LeadTime (days)", 0, 750, 60, key="a_lead")
        a_weekend = st.number_input("StaysInWeekendNights", 0, 20, 1, key="a_weekend")
        a_week = st.number_input("StaysInWeekNights", 0, 50, 2, key="a_week")
    with c2:
        a_adults = st.number_input("Adults", 1, 10, 2, key="a_adults")
        a_children = st.number_input("Children", 0, 5, 0, key="a_children")
        a_babies = st.number_input("Babies", 0, 3, 0, key="a_babies")
        a_adr = st.number_input("ADR (€)", 0.0, 1000.0, 100.0, 5.0, key="a_adr")
        a_requests = st.number_input("TotalOfSpecialRequests", 0, 5, 0, key="a_req")
    with c3:
        segments = sorted(train["MarketSegment"].unique())
        a_segment = st.selectbox("MarketSegment", segments, index=segments.index("Online TA"), key="a_segment")
        channels = sorted(train["DistributionChannel"].unique())
        a_channel = st.selectbox("DistributionChannel", channels, index=channels.index("TA/TO"), key="a_channel")
        a_deposit = st.selectbox("DepositType", ["No Deposit", "Non Refund", "Refundable"], key="a_deposit")
        a_customer = st.selectbox("CustomerType", ["Transient", "Transient-Party", "Contract", "Group"], key="a_cust")
        a_meal = st.selectbox("Meal", ["BB", "HB", "FB", "SC"], key="a_meal")
    c4, c5, c6 = st.columns(3)
    a_room = c4.selectbox("ReservedRoomType", rooms, key="a_room")
    a_agent = c5.selectbox("AgentGroup", agents, key="a_agent")
    a_company = c6.selectbox("CompanyGroup", companies, key="a_company")
    c7, c8, c9 = st.columns(3)
    a_country = c7.selectbox("CountryGroup (Online TA only)", ["Portugal", "Europe", "Rest of world", "Unknown"],
                             key="a_country")
    a_block = c8.number_input("BlockSize", 1, 300, 1, key="a_block")
    a_previous = c9.number_input("PreviousBookingsNotCanceled", 0, 80, 0, key="a_prev")
    a_repeat = c9.checkbox("IsRepeatedGuest", key="a_repeat")
    a_waited = c9.checkbox("Waited", key="a_waited")
    row = build_row(a_hotel, a_arrival, a_lead, a_weekend, a_week, a_adults, a_children, a_babies, a_adr, a_requests,
                    a_segment, a_channel, a_deposit, a_customer, a_meal, a_room, a_agent, a_company, a_country,
                    a_block, a_repeat, a_waited, a_previous)
    show_result(row, show_mapping=False)
