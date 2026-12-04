import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

import hotel_lib as hl
from common import footer, get_data

st.set_page_config(page_title="Model training", page_icon="🏨", layout="wide")
st.title("Model training")
st.markdown("Train one of the four models on **2015–16** with your own settings and see how it does on **2017**.")

_, data = get_data()
train, test = data[data["IsTrain"]], data[~data["IsTrain"]]

name = st.selectbox("Model", list(hl.MODEL_CHOICES), index=3)
params = {}
if name == "Logistic Regression":
    params["C"] = st.select_slider("C (larger = less restricted weights)", [0.01, 0.1, 1, 10, 100], value=10)
elif name == "Decision Tree":
    params["max_depth"] = st.slider("Max depth", 2, 20, 8)
    params["min_samples_leaf"] = st.select_slider("Min bookings per leaf", [1, 5, 20, 100, 300, 1000], value=300)
elif name == "Random Forest":
    params["n_estimators"] = st.select_slider("Number of trees", [50, 100, 200], value=100)
    params["max_depth"] = st.slider("Max depth", 4, 20, 12)
    params["min_samples_leaf"] = st.select_slider("Min bookings per leaf", [1, 5, 20, 100], value=5)
else:
    params["n_estimators"] = st.select_slider("Number of trees", [100, 200, 400, 800], value=400)
    params["max_depth"] = st.slider("Tree depth", 2, 8, 3)
    params["learning_rate"] = st.select_slider("Learning rate", [0.01, 0.05, 0.1, 0.3], value=0.05)
cutoff = st.slider("Cut-off (flag as 'will cancel' above)", 0.05, 0.95, hl.FINAL_CUTOFF, 0.01)

if st.button("Train and evaluate", type="primary"):
    start = time.time()
    with st.spinner("Training…"):
        model = hl.train_model(data, name, params)
    p_train = model.predict_proba(train[hl.FEATURES])[:, 1]
    p_test = model.predict_proba(test[hl.FEATURES])[:, 1]
    flagged = p_test >= cutoff
    fn, fp = hl.booking_costs(test, hl.DEFAULT_EXTRAS)

    st.success(f"Trained in {time.time() - start:.1f}s")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ROC-AUC 2015–16 (seen)", f"{roc_auc_score(train[hl.TARGET], p_train):.3f}")
    c2.metric("ROC-AUC 2017 (unseen)", f"{roc_auc_score(test[hl.TARGET], p_test):.3f}")
    c3.metric("Precision / recall", f"{precision_score(test[hl.TARGET], flagged):.2f} / {recall_score(test[hl.TARGET], flagged):.2f}")
    c4.metric("F1", f"{f1_score(test[hl.TARGET], flagged):.3f}")
    c5.metric("Cost Jan–Aug 2017", f"€{hl.total_cost(test[hl.TARGET], flagged, fn, fp) / 1e6:.2f}M",
              help=f"No model: €{hl.total_cost(test[hl.TARGET], np.zeros(len(test), bool), fn, fp) / 1e6:.2f}M")
    st.caption("A large gap between the seen (2015–16) and unseen (2017) ROC-AUC means the model memorised the "
               "training years (overfitting). Try a deep tree with small leaves to see it.")

st.subheader("Results from the notebook (tuned on Jul–Dec 2016, tested on 2017)")
st.dataframe(pd.DataFrame({
    "model": ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost (final)"],
    "ROC-AUC": [0.823, 0.823, 0.836, 0.839], "precision": [0.61, 0.52, 0.53, 0.57],
    "recall": [0.78, 0.88, 0.92, 0.86], "F1": [0.687, 0.652, 0.670, 0.689], "cost €M": [2.61, 3.08, 2.60, 2.51],
}), hide_index=True, width="stretch")
footer()
