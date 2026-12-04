import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

import hotel_lib as hl
from common import footer, get_scored

st.set_page_config(page_title="Evaluation", page_icon="🏨", layout="wide")
st.title("Evaluation of the final model (XGBoost) on 2017")

scored = get_scored()
test = scored[~scored["IsTrain"]]
y, p = test[hl.TARGET].values, test["CancelProb"].values

extras = st.number_input("Relocation extras per guest (€) – transport, voucher, compensation", 0, 1000, hl.DEFAULT_EXTRAS, 10)
fn, fp = hl.booking_costs(test, extras)
grid = np.arange(0.05, 0.96, 0.01)
costs = np.array([hl.total_cost(y, p >= c, fn, fp) for c in grid])
cutoff = st.slider("Cut-off", 0.05, 0.95, hl.FINAL_CUTOFF, 0.01,
                   help=f"Chosen on the validation period (Jul–Dec 2016) with €50 extras: {hl.FINAL_CUTOFF}")
flagged = p >= cutoff

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("ROC-AUC", f"{roc_auc_score(y, p):.3f}")
c2.metric("Precision", f"{precision_score(y, flagged):.2f}")
c3.metric("Recall", f"{recall_score(y, flagged):.2f}")
c4.metric("F1", f"{f1_score(y, flagged):.3f}")
no_model = hl.total_cost(y, np.zeros(len(y), bool), fn, fp)
c5.metric("Cost Jan–Aug 2017", f"€{hl.total_cost(y, flagged, fn, fp) / 1e6:.2f}M",
          delta=f"{hl.total_cost(y, flagged, fn, fp) / no_model - 1:.0%} vs no model", delta_color="inverse")

left, right = st.columns(2)
cost_df = pd.DataFrame({"cut-off": grid, "cost €M": costs / 1e6})
left.altair_chart(
    alt.Chart(cost_df, title="Total cost by cut-off (2017)").mark_line(color="#2a78d6", strokeWidth=2).encode(
        x="cut-off:Q", y=alt.Y("cost €M:Q", scale=alt.Scale(zero=False)), tooltip=["cut-off", alt.Tooltip("cost €M", format=".2f")])
    + alt.Chart(pd.DataFrame({"x": [cutoff]})).mark_rule(color="#52514e", strokeDash=[4, 4]).encode(x="x:Q"),
    width="stretch")
fpr, tpr, _ = roc_curve(y, p)
step = max(1, len(fpr) // 500)
right.altair_chart(alt.Chart(pd.DataFrame({"false positive rate": fpr[::step], "recall": tpr[::step]}),
                             title="ROC curve").mark_line(color="#2a78d6", strokeWidth=2).encode(
    x="false positive rate:Q", y="recall:Q"), width="stretch")

cm = confusion_matrix(y, flagged)
st.subheader("Confusion matrix")
st.dataframe(pd.DataFrame(cm, index=["Actual kept", "Actual cancelled"], columns=["Predicted kept", "Predicted cancel"])
             .style.format("{:,}"), width="stretch")

st.subheader("Calibration: expected vs actual cancellations per night of arrival")
daily = test.groupby(["Hotel", "ArrivalDate"]).agg(expected=("CancelProb", "sum"), actual=(hl.TARGET, "sum")).reset_index()
hotel = st.radio("Hotel", ["City", "Resort"], horizontal=True)
d = daily[daily["Hotel"] == hotel].melt(id_vars=["Hotel", "ArrivalDate"], var_name="series", value_name="cancellations")
st.altair_chart(alt.Chart(d).mark_line(strokeWidth=1.5).encode(
    x=alt.X("ArrivalDate:T", title=None), y="cancellations:Q",
    color=alt.Color("series:N", scale=alt.Scale(domain=["actual", "expected"], range=["#52514e", "#eb6834"])),
    tooltip=["ArrivalDate:T", "series", alt.Tooltip("cancellations:Q", format=".1f")]), width="stretch")
err = daily["expected"] - daily["actual"]
st.caption(f"Mean absolute error {err.abs().mean():.1f} cancellations per hotel-night; mean bias {err.mean():+.1f} "
           "(2017 cancelled more than 2015–16, so the model under-predicts slightly).")
footer()
