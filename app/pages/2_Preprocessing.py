import pandas as pd
import streamlit as st

import hotel_lib as hl
from common import footer, get_data

st.set_page_config(page_title="Preprocessing", page_icon="🏨", layout="wide")
st.title("Preprocessing choices")

raw, data = get_data()

st.subheader("1. Cleaning")
c1, c2 = st.columns(2)
c1.metric("Rows loaded", f"{len(raw):,}")
c2.metric("Rows after removing impossible bookings", f"{len(data):,}", delta=f"{len(data) - len(raw):,}")
st.markdown(
    """
- Export repairs: text padded with spaces stripped; the text `NULL` turned into a missing value.
- Removed: zero-guest bookings (180), block placeholders with 20–55 adults (12), 9–10 babies (2), 10 children (1),
  ADR 5,400 typo and negative ADR.
- Meal `Undefined` merged into `SC` (both mean no meal package). Country `CN` merged into `CHN`.
- Agent / Company missing = **not applicable** (no agent / no company), kept as the category `None`.
"""
)

st.subheader("2. Leakage removed")
st.markdown("Columns that are only known after the outcome, or finalised at check-in, are not model inputs:")
st.table(pd.DataFrame({"column": list(hl.LEAKAGE_COLUMNS), "reason": list(hl.LEAKAGE_COLUMNS.values())}))
st.markdown("Also removed: ArrivalDateYear (test year never seen in training), day of month (no signal).")

st.subheader("3. Engineered features")
st.table(pd.DataFrame([
    ("ArrivalWeekday", "Thursday/Friday arrivals cancel 41% vs Sunday 32%"),
    ("TotalNights, TotalGuests", "Stay length and party size"),
    ("HasChildren, HasBabies", "Families with babies cancel 18% vs 37%"),
    ("Waited", "Was on the waiting list (64% vs 36%)"),
    ("HasAgent, HasCompany", "Booked through an agent / a company"),
    ("AgentGroup, CompanyGroup", "ID kept if ≥30 bookings in 2015–16, else Other; None if not applicable"),
    ("CountryGroup", "Portugal / Europe / Rest of world – online bookings only, 'Not recorded' otherwise"),
    ("BlockSize", "Bookings entered the same day for the same hotel, agent, company and arrival date"),
], columns=["feature", "why"]))

st.subheader("4. Time-based split")
split = data.assign(period=data["ArrivalDate"].map(
    lambda d: "Tuning (Jul 2015–Jun 2016)" if d < pd.Timestamp("2016-07-01")
    else "Validation (Jul–Dec 2016)" if d.year == 2016 else "Test (Jan–Aug 2017)"))
st.dataframe(split.groupby("period", sort=False)["IsCanceled"].agg(bookings="count", cancelled="mean")
             .style.format({"bookings": "{:,}", "cancelled": "{:.1%}"}), width="stretch")
st.markdown(
    """
The model learns from the past and is judged on a future it has never seen. Random cross-validation was rejected: a
third of the rows are identical rooms of group blocks, so random folds leak blocks between training and validation and
scored 0.88–0.94 ROC-AUC while the real future scored 0.79–0.84.
"""
)

st.subheader("5. Pipeline")
st.markdown(
    f"""
`ColumnTransformer` inside a scikit-learn `Pipeline`, fitted on the training years only:
- **{len(hl.NUMERIC)} numeric** → StandardScaler
- **{len(hl.CATEGORICAL)} categorical** → OneHotEncoder (unknown categories ignored)
- **{len(hl.BINARY)} binary** → passed through
"""
)
footer()
