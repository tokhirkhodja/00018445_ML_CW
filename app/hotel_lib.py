"""Shared data preparation, model and decision logic for the Streamlit app.

Mirrors sections C and D of notebooks/hotel_cancellation.ipynb so the app reproduces the same data and the same final model
directly from the raw files.
"""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "mmc2"

# Final model settings chosen in notebooks/hotel_cancellation.ipynb (time-based validation, decision: XGBoost, unweighted)
FINAL_PARAMS = {"n_estimators": 400, "max_depth": 3, "learning_rate": 0.05}
FINAL_CUTOFF = 0.20
DEFAULT_EXTRAS = 50
EXTRAS_HELP = ("Cost of relocating a guest who arrives when the hotel is overbooked = the night's typical price "
               "(the hotel pays their first night at a comparable hotel) + these extras: taxi to the other hotel, "
               "voucher or compensation. Base case €50 (Lisbon taxi ≈ €10–30 plus a small voucher).")
CUTOFF_HELP = ("Bookings whose cancellation probability is at or above this value are flagged as 'will cancel' "
               "(room can be resold, guest reconfirmed or asked for a deposit). 0.20 was the cheapest cut-off on "
               "Jul–Dec 2016 with €50 extras: a missed cancellation costs about twice a false alarm, so flagging early pays.")
# Estimated room capacity: 99th percentile of rooms occupied per night by guests who stayed (2015-2017)
CAPACITY = {"City": 225, "Resort": 185}
MIN_BOOKINGS = 30
RANDOM_STATE = 42

NUMERIC = ["LeadTime", "ArrivalDateWeekNumber", "StaysInWeekendNights", "StaysInWeekNights", "TotalNights",
           "Adults", "Children", "Babies", "TotalGuests", "PreviousBookingsNotCanceled",
           "ADR", "TotalOfSpecialRequests", "BlockSize"]
BINARY = ["IsRepeatedGuest", "HasChildren", "HasBabies", "Waited", "HasAgent", "HasCompany"]
CATEGORICAL = ["Hotel", "ArrivalDateMonth", "ArrivalWeekday", "Meal", "MarketSegment", "DistributionChannel",
               "ReservedRoomType", "DepositType", "CustomerType", "CountryGroup", "AgentGroup", "CompanyGroup"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
TARGET = "IsCanceled"

LEAKAGE_COLUMNS = {
    "ReservationStatus": "Is the outcome itself (Canceled / No-Show / Check-Out).",
    "ReservationStatusDate": "Date of the cancellation or check-out – only known after the outcome.",
    "AssignedRoomType": "Room assigned at or just before check-in; 'room changed' ≈ 'guest arrived'.",
    "RequiredCarParkingSpaces": "0% of 7,416 bookings with parking cancelled – recorded on arrival.",
    "BookingChanges": "Counted until check-in or cancellation; pre-arrival changes cannot be isolated.",
    "PreviousCancellations": "Partly counts block siblings cancelled in the same release; made 2017 predictions worse.",
}

EUROPE = {"ALB", "AND", "AUT", "BLR", "BEL", "BIH", "BGR", "HRV", "CZE", "DNK", "EST", "FRO", "FIN", "FRA", "DEU",
          "GIB", "GRC", "GGY", "HUN", "ISL", "IRL", "IMN", "ITA", "JEY", "LVA", "LIE", "LTU", "LUX", "MLT", "MCO",
          "MNE", "NLD", "MKD", "NOR", "POL", "ROU", "RUS", "SMR", "SRB", "SVK", "SVN", "ESP", "SWE", "CHE", "UKR",
          "GBR", "MDA", "XKX", "VAT"}


def load_raw() -> pd.DataFrame:
    """Load both hotel files, label them and repair the export format."""
    h1 = pd.read_csv(RAW_DIR / "H1.csv")
    h2 = pd.read_csv(RAW_DIR / "H2.csv")
    h1["Hotel"], h2["Hotel"] = "Resort", "City"
    df = pd.concat([h1, h2], ignore_index=True)
    text_cols = df.select_dtypes(exclude="number").columns
    df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())
    df = df.replace("NULL", np.nan)
    df["ArrivalDate"] = pd.to_datetime(
        df["ArrivalDateYear"].astype(str) + "-" + df["ArrivalDateMonth"] + "-" + df["ArrivalDateDayOfMonth"].astype(str),
        format="%Y-%B-%d")
    return df


def _country_group(code):
    if pd.isna(code):
        return "Unknown"
    if code == "PRT":
        return "Portugal"
    return "Europe" if code in EUROPE else "Rest of world"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning and feature engineering exactly as in section C of the notebook. Returns all rows with an IsTrain flag."""
    df = df.copy()
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    bad = ((df["ADR"] > 5000) | (df["ADR"] < 0) | (guests == 0) | (df["Children"] >= 10)
           | (df["Babies"] >= 9) | (df["Adults"] >= 20))
    df = df[~bad].reset_index(drop=True)

    df["IsTrain"] = df["ArrivalDateYear"] <= 2016
    df["Meal"] = df["Meal"].replace("Undefined", "SC")
    df["Children"] = df["Children"].fillna(df.loc[df["IsTrain"], "Children"].mode()[0]).astype(int)
    df["ArrivalWeekday"] = df["ArrivalDate"].dt.day_name()
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["HasChildren"] = (df["Children"] > 0).astype(int)
    df["HasBabies"] = (df["Babies"] > 0).astype(int)
    df["Waited"] = (df["DaysInWaitingList"] > 0).astype(int)
    df["HasAgent"] = df["Agent"].notna().astype(int)
    df["HasCompany"] = df["Company"].notna().astype(int)

    df["Country"] = df["Country"].replace("CN", "CHN")
    df["CountryGroup"] = np.where(df["MarketSegment"] == "Online TA", df["Country"].map(_country_group), "Not recorded")

    df["EntryDate"] = df["ArrivalDate"] - pd.to_timedelta(df["LeadTime"], unit="D")
    df["BlockSize"] = df.groupby(["Hotel", "Agent", "Company", "ArrivalDate", "EntryDate"],
                                 dropna=False)["IsCanceled"].transform("size")

    for col in ["Agent", "Company"]:
        counts = df.loc[df["IsTrain"], col].value_counts()
        keep = set(counts[counts >= MIN_BOOKINGS].index)
        df[f"{col}Group"] = np.where(df[col].isna(), "None", np.where(df[col].isin(keep), df[col], "Other"))

    df["StatusDate"] = pd.to_datetime(df["ReservationStatusDate"])
    df["DayPrice"] = day_price(df)
    return df


def day_price(frame: pd.DataFrame) -> pd.Series:
    """Typical price of a night = median ADR of paid bookings arriving that date at that hotel."""
    paid = frame[frame["ADR"] > 0]
    median = paid.groupby(["Hotel", "ArrivalDate"])["ADR"].median().rename("DayPrice")
    return frame.join(median, on=["Hotel", "ArrivalDate"])["DayPrice"].fillna(paid["ADR"].median())


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])


MODEL_CHOICES = {
    "Logistic Regression": lambda p: LogisticRegression(max_iter=3000, C=p.get("C", 10)),
    "Decision Tree": lambda p: DecisionTreeClassifier(max_depth=p.get("max_depth", 8),
                                                      min_samples_leaf=p.get("min_samples_leaf", 300),
                                                      random_state=RANDOM_STATE),
    "Random Forest": lambda p: RandomForestClassifier(n_estimators=p.get("n_estimators", 200),
                                                      max_depth=p.get("max_depth", 12),
                                                      min_samples_leaf=p.get("min_samples_leaf", 5),
                                                      n_jobs=-1, random_state=RANDOM_STATE),
    "XGBoost": lambda p: XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE,
                                       n_estimators=p.get("n_estimators", 400), max_depth=p.get("max_depth", 3),
                                       learning_rate=p.get("learning_rate", 0.05)),
}


def train_model(data: pd.DataFrame, name: str = "XGBoost", params: dict | None = None) -> Pipeline:
    """Fit preprocessing + model on the training years (2015-16)."""
    params = params or (FINAL_PARAMS if name == "XGBoost" else {})
    pipe = Pipeline([("prep", make_preprocessor()), ("model", MODEL_CHOICES[name](params))])
    train = data[data["IsTrain"]]
    return pipe.fit(train[FEATURES], train[TARGET])


def booking_costs(frame: pd.DataFrame, extras: float):
    """Per booking: missed cancellation = day price x nights; false alarm = day price + extras."""
    fn_cost = frame["DayPrice"].values * frame["TotalNights"].clip(lower=1).values
    fp_cost = frame["DayPrice"].values + extras
    return fn_cost, fp_cost


def total_cost(y_true, flagged, fn_cost, fp_cost) -> float:
    y_true = np.asarray(y_true)
    return float((fn_cost * ((y_true == 1) & ~flagged)).sum() + (fp_cost * ((y_true == 0) & flagged)).sum())


def on_the_books(data: pd.DataFrame, hotel: str, night: pd.Timestamp, today: pd.Timestamp) -> pd.DataFrame:
    """Bookings that occupy `night` and, as of `today`, had been made and not yet cancelled.

    Reconstructed from entry date (arrival - lead time) and the cancellation date; the cancellation date is used only
    for this simulation, never as a model input.
    """
    stay_end = data["ArrivalDate"] + pd.to_timedelta(data["TotalNights"].clip(lower=1), unit="D")
    covers_night = (data["ArrivalDate"] <= night) & (stay_end > night)
    made = data["EntryDate"] <= today
    cancelled_before = (data["ReservationStatus"] == "Canceled") & (data["StatusDate"] <= today)
    return data[(data["Hotel"] == hotel) & covers_night & made & ~cancelled_before]


def overbooking_advice(proba: np.ndarray, capacity: int, price: float, extras: float, max_extra: int = 200) -> dict:
    """How many extra bookings to accept for one night.

    Cancellations among the active bookings are approximated by a normal distribution with mean sum(p) and variance
    sum(p(1-p)). The k-th extra booking is worth taking if P(at least enough cancellations to make room for it) is above
    the break-even ratio relocation / (relocation + empty room).
    """
    n = len(proba)
    mean = float(proba.sum())
    sd = float(np.sqrt((proba * (1 - proba)).sum())) or 1e-6
    relocation, empty_room = price + extras, price
    ratio = relocation / (relocation + empty_room)
    free = capacity - n
    dist = NormalDist(mean, sd)
    extra = 0
    for k in range(1, max_extra + 1):
        needed = k - free
        p_room = 1.0 if needed <= 0 else 1 - dist.cdf(needed - 0.5)
        if p_room >= ratio:
            extra = k
        else:
            break
    return {"bookings": n, "expected_cancellations": mean, "sd": sd, "expected_arrivals": n - mean,
            "free_rooms": free, "break_even": ratio, "accept_extra": extra}


def cancel_timing(data: pd.DataFrame) -> np.ndarray:
    """Days between cancellation and arrival for every cancelled booking in the training years (no-shows = 0), sorted."""
    c = data[data["IsTrain"] & (data["IsCanceled"] == 1)]
    days = np.where(c["ReservationStatus"] == "No-Show", 0, (c["ArrivalDate"] - c["StatusDate"]).dt.days)
    return np.sort(np.clip(days, 0, None))


def remaining_prob(books: pd.DataFrame, today: pd.Timestamp, timing: np.ndarray) -> np.ndarray:
    """Probability that a booking still on the books on `today` cancels from now on.

    The model gives P(cancel at any time). A booking that has not cancelled by `today` has survived the share of
    cancellations that happen earlier, so P(cancel later | not cancelled yet) = p*s / (1 - p*(1 - s)), where s is the
    share of training-year cancellations made less than `days_left` days before arrival. Guests already checked in
    cannot cancel any more.
    """
    p = books["CancelProb"].values
    days_left = (books["ArrivalDate"] - today).dt.days.values
    s = np.searchsorted(timing, days_left, side="left") / len(timing)
    out = p * s / (1 - p * (1 - s))
    return np.where(days_left <= 0, 0.0, out)


def night_prices(data: pd.DataFrame) -> pd.Series:
    """Typical price per (hotel, night): the day price of bookings arriving that night."""
    return data.groupby(["Hotel", "ArrivalDate"])["DayPrice"].first()


def plan_night(data: pd.DataFrame, prices: pd.Series, timing: np.ndarray, hotel: str, night: pd.Timestamp,
               today: pd.Timestamp, capacity: int, extras: float) -> dict:
    """Decision for one night as of `today`, plus what actually happened to the bookings on the books."""
    books = on_the_books(data, hotel, night, today)
    price = float(prices.get((hotel, night), data.loc[data["Hotel"] == hotel, "DayPrice"].median()))
    advice = overbooking_advice(remaining_prob(books, today, timing), capacity, price, extras, max_extra=400)
    advice.update({"night": night, "price": price, "actual_cancellations": int(books["IsCanceled"].sum()),
                   "actual_arrivals": int((books["IsCanceled"] == 0).sum())})
    return advice


def outlook(data: pd.DataFrame, prices: pd.Series, timing: np.ndarray, hotel: str, today: pd.Timestamp, days: int,
            capacity: int, extras: float, last_night: pd.Timestamp) -> pd.DataFrame:
    nights = [n for n in pd.date_range(today + pd.Timedelta(days=1), periods=days) if n <= last_night]
    return pd.DataFrame([plan_night(data, prices, timing, hotel, n, today, capacity, extras) for n in nights])


def backtest(data: pd.DataFrame, prices: pd.Series, timing: np.ndarray, hotel: str, days_ahead: int, capacity: int,
             extras: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Replay every night: decide `days_ahead` days before, compare two policies.

    no overbooking: fill free rooms only; model: accept the recommended number of extra bookings.
    Assumption: extra bookings are available to sell and show up at the same rate as the bookings already on the books
    (1 - mean remaining cancellation probability).
    """
    rows = []
    for night in pd.date_range(start, end):
        today = night - pd.Timedelta(days=days_ahead)
        books = on_the_books(data, hotel, night, today)
        p = remaining_prob(books, today, timing)
        price = float(prices.get((hotel, night), data.loc[data["Hotel"] == hotel, "DayPrice"].median()))
        advice = overbooking_advice(p, capacity, price, extras, max_extra=400)
        show_rate = 1 - p.mean() if len(p) else 0.6
        arrived = int((books["IsCanceled"] == 0).sum())
        row = {"night": night, "on_books": len(books), "price": price, "arrived": arrived}
        for policy, extra in [("none", max(0, capacity - len(books))), ("model", advice["accept_extra"])]:
            guests = arrived + extra * show_rate
            relocated = max(0.0, guests - capacity)
            row[f"{policy}_extra"] = extra
            row[f"{policy}_relocated"] = relocated
            row[f"{policy}_empty"] = max(0.0, capacity - guests)
            row[f"{policy}_net"] = price * min(guests, capacity) - relocated * (price + extras)
        rows.append(row)
    return pd.DataFrame(rows)
