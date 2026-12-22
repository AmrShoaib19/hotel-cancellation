"""Shared feature definitions for the notebook and the Streamlit app.

The engineered features live in this small file (not in the notebook) so the
saved pipeline can be reloaded by app.py: joblib can only reload a function
that is importable from a real module.
"""

# Raw booking-time inputs the model receives (same order in notebook and app).
NUMERIC = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
           "children", "babies", "previous_cancellations", "previous_bookings_not_canceled",
           "adr", "total_of_special_requests", "days_in_waiting_list"]
BINARY = ["is_repeated_guest", "has_agent", "has_company"]
CATEGORICAL = ["hotel", "arrival_date_month", "meal", "market_segment",
               "distribution_channel", "reserved_room_type", "deposit_type", "customer_type"]
INPUTS = NUMERIC + BINARY + CATEGORICAL

# Columns created by add_features.
NEW_NUMERIC = ["total_nights", "total_guests", "adr_per_person"]
NEW_BINARY = ["has_kids"]


def add_features(frame):
    """Add four row-wise features; uses only that booking's own values."""
    result = frame.copy()
    kids = result["children"].fillna(0) + result["babies"]
    result["total_nights"] = result["stays_in_weekend_nights"] + result["stays_in_week_nights"]
    result["total_guests"] = result["adults"] + kids
    result["adr_per_person"] = result["adr"] / result["total_guests"].where(result["total_guests"] > 0)
    result["has_kids"] = (kids > 0).astype(int)
    return result
