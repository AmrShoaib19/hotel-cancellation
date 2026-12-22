# Hotel booking cancellation risk: Streamlit app for reservation staff.
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import features  # noqa: F401  (needed so joblib can rebuild the saved pipeline)

st.set_page_config(page_title="Booking Cancellation Risk", page_icon="🏨", layout="centered")
st.title("🏨 Booking Cancellation Risk")
st.caption("Enter a new booking's details to see how likely it is to be cancelled, and why.")

# 1. Load the trained pipeline and metadata (no training happens in the app).
path = Path(__file__).parent / "models" / "cancellation_model.joblib"
try:
    bundle = joblib.load(path)
except Exception:
    st.error("Cannot load the model. Install requirements.txt and run the notebook first.")
    st.stop()
model, meta = bundle["model"], bundle["metadata"]
opt, bounds = meta["options"], meta["bounds"]

# Plain-language names shown to staff instead of column names.
labels = {"lead_time": "Days between booking and arrival", "stays_in_weekend_nights": "Weekend nights",
          "stays_in_week_nights": "Week nights", "adults": "Adults", "children": "Children", "babies": "Babies",
          "previous_cancellations": "Guest's previous cancellations", "previous_bookings_not_canceled": "Guest's previous completed stays",
          "adr": "Price per night (€)", "total_of_special_requests": "Special requests", "days_in_waiting_list": "Days on waiting list",
          "is_repeated_guest": "Returning guest", "has_agent": "Booked through a travel agent", "has_company": "Paid by a company",
          "hotel": "Hotel", "arrival_date_month": "Arrival month", "meal": "Meal plan", "market_segment": "Market segment",
          "distribution_channel": "Booking channel", "reserved_room_type": "Room type", "deposit_type": "Deposit",
          "customer_type": "Customer type"}

# 2. Booking form.
with st.form("booking"):
    st.subheader("Booking")
    c1, c2 = st.columns(2)
    hotel = c1.selectbox(labels["hotel"], opt["hotel"])
    month = c2.selectbox(labels["arrival_date_month"], ["January", "February", "March", "April", "May", "June", "July",
                                                         "August", "September", "October", "November", "December"])
    lead = c1.number_input(labels["lead_time"], value=60, step=1)
    adr = c2.number_input(labels["adr"], value=100.0, step=5.0)
    weekend = c1.number_input(labels["stays_in_weekend_nights"], value=1, step=1)
    week = c2.number_input(labels["stays_in_week_nights"], value=2, step=1)
    st.subheader("Guests")
    c1, c2, c3 = st.columns(3)
    adults = c1.number_input(labels["adults"], value=2, step=1)
    children = c2.number_input(labels["children"], value=0, step=1)
    babies = c3.number_input(labels["babies"], value=0, step=1)
    c1, c2 = st.columns(2)
    repeated = c1.checkbox(labels["is_repeated_guest"])
    prev_cancel = c1.number_input(labels["previous_cancellations"], value=0, step=1)
    prev_ok = c2.number_input(labels["previous_bookings_not_canceled"], value=0, step=1)
    requests = c2.number_input(labels["total_of_special_requests"], value=0, step=1)
    st.subheader("Sales details")
    c1, c2 = st.columns(2)
    segment = c1.selectbox(labels["market_segment"], opt["market_segment"], index=opt["market_segment"].index("Online TA"))
    channel = c2.selectbox(labels["distribution_channel"], opt["distribution_channel"], index=opt["distribution_channel"].index("TA/TO"))
    deposit = c1.selectbox(labels["deposit_type"], opt["deposit_type"])
    customer = c2.selectbox(labels["customer_type"], opt["customer_type"], index=opt["customer_type"].index("Transient"))
    room = c1.selectbox(labels["reserved_room_type"], opt["reserved_room_type"])
    meal = c2.selectbox(labels["meal"], opt["meal"])
    agent = c1.checkbox(labels["has_agent"], value=True)
    company = c2.checkbox(labels["has_company"])
    waiting = c1.number_input(labels["days_in_waiting_list"], value=0, step=1)
    run = st.form_submit_button("Check cancellation risk", type="primary")

# 3. Validate inputs and predict.
if run:
    values = {"lead_time": lead, "stays_in_weekend_nights": weekend, "stays_in_week_nights": week, "adults": adults,
              "children": children, "babies": babies, "previous_cancellations": prev_cancel,
              "previous_bookings_not_canceled": prev_ok, "adr": adr, "total_of_special_requests": requests,
              "days_in_waiting_list": waiting, "is_repeated_guest": int(repeated), "has_agent": int(agent),
              "has_company": int(company), "hotel": hotel, "arrival_date_month": month, "meal": meal,
              "market_segment": segment, "distribution_channel": channel, "reserved_room_type": room,
              "deposit_type": deposit, "customer_type": customer}
    problems = []
    for f in meta["numeric"]:
        low, high = bounds[f]
        if values[f] is None or not np.isfinite(values[f]) or not low <= values[f] <= high:
            problems.append(f"**{labels[f]}** must be between {low:g} and {high:g} (the range seen in past bookings).")
    if adults + children + babies == 0:
        problems.append("A booking needs at least one guest.")
    for c in meta["categorical"]:
        if c != "arrival_date_month" and values[c] not in opt[c]:
            problems.append(f"**{labels[c]}**: unknown option.")
    if problems:
        for p in problems:
            st.error(p)
        st.stop()

    X = pd.DataFrame([values], columns=meta["inputs"])
    try:
        risk = model.predict_proba(X)[0, 1]
    except Exception:
        st.error("The risk could not be calculated. Check the inputs and that the model file matches this app.")
        st.stop()

    # 4. Show the result in terms staff can act on.
    st.divider()
    level, colour, advice = (("High", "red", "Consider asking for a deposit, sending a reminder, or confirming with the guest closer to arrival.")
                             if risk >= 0.5 else
                             ("Medium", "orange", "Worth a reminder email before arrival.") if risk >= 0.3 else
                             ("Low", "green", "No action needed."))
    c1, c2 = st.columns(2)
    c1.metric("Cancellation risk score", f"{risk * 100:.0f} / 100")
    c2.markdown(f"### Risk level: :{colour}[{level}]")
    st.progress(float(risk))
    st.info(f"**Suggested action:** {advice}")
    st.caption("The score ranks bookings by risk. It is not an exact percentage chance.")

    # 5. Local explanation: set one input at a time to a typical booking's value.
    changes = {}
    for f in meta["inputs"]:
        changed = X.copy()
        changed[f] = meta["reference"][f]
        changes[labels[f]] = (risk - model.predict_proba(changed)[0, 1]) * 100
    changes = pd.Series(changes)
    changes = changes[changes.abs() >= 1].sort_values(ascending=False)
    st.subheader("Why this score?")
    typical = model.predict_proba(pd.DataFrame([meta["reference"]], columns=meta["inputs"]))[0, 1]
    st.write(f"A typical booking (most common hotel, channel and deposit; median numbers) scores **{typical * 100:.0f} / 100**. "
             "These details move this booking away from that:")
    if changes.empty:
        st.write("This booking looks like a typical booking; no single detail changes the risk much.")
    else:
        up, down = changes[changes > 0].head(3), changes[changes < 0].tail(3)
        if len(up):
            st.markdown("**Raising the risk:** " + ", ".join(f"{k} (+{v:.0f})" for k, v in up.items()))
        if len(down):
            st.markdown("**Lowering the risk:** " + ", ".join(f"{k} ({v:.0f})" for k, v in down.items()))
        st.bar_chart(changes.rename("Points added to the risk score"), horizontal=True)
        st.caption("Each bar: how much the score changes because this detail differs from a typical booking. Not cause and effect.")

# 6. Global explanation, available any time.
with st.expander("What does the model look at in general?"):
    top = meta["importance"].head(10)
    st.bar_chart(top.rename(index=labels).rename("Importance"), horizontal=True)
    st.caption("Longer bar = the model relies more on that detail across all bookings.")
st.caption("Decision support only: trained on two Portuguese hotels' bookings from 2015–2017. Do not treat guests differently based on this score alone.")
