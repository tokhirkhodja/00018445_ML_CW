import streamlit as st

from common import footer, get_data

st.set_page_config(page_title="Hotel Cancellation Forecasting", page_icon="🏨", layout="wide")

st.title("Hotel cancellation forecasting")
st.markdown(
    """
Hotel rooms are perishable stock: a room left empty tonight is revenue lost for good. Cancellations make booked
occupancy differ from real occupancy. This app predicts, for every active future booking, the probability that it will
be cancelled, and turns those probabilities into an **overbooking recommendation** per night.

**Use case.** Every night the hotel scores all active future bookings. Summing the probabilities per arrival night gives
the expected number of cancellations; together with the cost of an empty room and the cost of relocating a guest, this
tells the revenue manager how many extra bookings to accept. Individual high-risk bookings can be reconfirmed or asked
for a deposit.
"""
)

raw, data = get_data()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bookings", f"{len(raw):,}")
c2.metric("Hotels", "2 (city, resort)")
c3.metric("Arrivals", "Jul 2015 – Aug 2017")
c4.metric("Cancelled", f"{raw['IsCanceled'].mean():.0%}")

st.subheader("Pages")
st.markdown(
    """
1. **Data exploration** – what drives cancellations (segment, deposit, lead time, season).
2. **Preprocessing** – leakage removed, features engineered, time-based split.
3. **Model training** – train any of the four models with your own settings and compare on 2017.
4. **Evaluation** – final model (XGBoost) metrics, cost-based cut-off, calibration.
5. **Overbooking dashboard** – pick a hotel, a night and "today": bookings on the books, expected cancellations,
   how many extra bookings to accept.
6. **Score a booking** – enter a booking and get its cancellation probability.
"""
)

st.subheader("Data source")
st.markdown(
    """
António, N., de Almeida, A. and Nunes, L. (2019) 'Hotel booking demand datasets', *Data in Brief*, 22, pp. 41–49.
doi:10.1016/j.dib.2018.11.126 – open access, CC BY 4.0. Two Portuguese hotels (resort in the Algarve, city hotel in
Lisbon), 119,390 bookings, values captured as of the day before arrival. Hotel and customer identifiers were removed
by the authors.
"""
)
footer()
