import base64
import io
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image

HERE = Path(__file__).parent

st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- FORM OPTIONS ----------
# Rating names must match the column names the model was trained on.
RATING_GROUPS = {
    "Booking and airport": {
        "Ease of Online Booking": 3,
        "Departure and Arrival Time Convenience": 3,
        "Check-in Service": 3,
        "Online Boarding": 3,
        "Gate Location": 3,
        "Baggage Handling": 4,
    },
    "On board": {
        "Seat Comfort": 4,
        "Leg Room Service": 4,
        "Cleanliness": 3,
        "Food and Drink": 3,
        "On-board Service": 4,
        "In-flight Service": 4,
        "In-flight Wifi Service": 3,
        "In-flight Entertainment": 4,
    },
}


# ---------- LOAD MODEL AND IMAGE ----------
@st.cache_resource
def load_artifacts():
    return joblib.load(HERE / "airline_satisfaction_model.pkl")


@st.cache_data
def load_passengers():
    """Past passengers, used only for the "Similar passengers" comparison."""
    path = HERE / "airline_passenger_satisfaction.csv"
    if not path.exists():
        return None
    columns = ["Customer Type", "Type of Travel", "Class", "Satisfaction"]
    return pd.read_csv(path, usecols=columns, dtype="category")


@st.cache_data
def load_background():
    """Return the airport picture as a small JPEG so the page loads quickly."""
    path = HERE / "airport_background.png"
    if not path.exists():
        return "none"
    image = Image.open(path).convert("RGB")
    image.thumbnail((1920, 1920))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=84)
    data = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f'url("data:image/jpeg;base64,{data}")'


try:
    artifacts = load_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_columns = artifacts["feature_columns"]
    accuracy = artifacts["accuracy"]  # share of test passengers predicted correctly
except Exception as exc:
    st.error(
        "The trained model could not be loaded. Check that "
        "airline_satisfaction_model.pkl is in the same folder as app.py."
    )
    st.exception(exc)
    st.stop()


# ---------- PREDICTION ----------
def satisfied_probability(passengers):
    """Chance of being satisfied (0 to 1) for each passenger in the list."""
    frame = pd.DataFrame(passengers)
    # Do not use drop_first here: with one passenger it would delete their choices.
    # reindex() lines the columns up with the ones used in training.
    encoded = pd.get_dummies(frame).reindex(columns=feature_columns, fill_value=0)
    return model.predict_proba(scaler.transform(encoded))[:, 1]


def similar_passengers(passenger, smallest_group=100):
    """Return (description, number, share satisfied) for comparable past passengers."""
    past = load_passengers()
    if past is None:
        return None
    match = (past["Class"] == passenger["Class"]) & (
        past["Type of Travel"] == passenger["Type of Travel"]
    )
    who = f'{passenger["Class"]} class, {passenger["Type of Travel"].lower()} travel'
    same_customer = match & (past["Customer Type"] == passenger["Customer Type"])
    # A few combinations have under 20 passengers, too few for a fair comparison,
    # so those use everyone with the same class and type of travel.
    if same_customer.sum() >= smallest_group:
        match = same_customer
        who = f'{passenger["Customer Type"]} customers, {who}'
    group = past.loc[match, "Satisfaction"]
    if group.empty:
        return None
    return who, len(group), float((group == "Satisfied").mean())


# ---------- STYLING ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Marcellus&display=swap');

:root {
    --navy: #0d2844;
    --slate: #4a6178;
    --sky: #1f74c4;
    --haze: #e9f2fa;
    --line: #d3e0ec;
    --good: #17704a;
    --poor: #a8480f;
}
.stApp { background: var(--haze); color: var(--navy); }
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2,
.pass :is(div, span, strong, b, small, dl, dt, dd), .phone-result, .phone-result :is(b, span) {
    font-family: 'Instrument Sans', sans-serif;
}
/* Marcellus has one weight, so headings stay at 400 */
.stApp .intro h1, .stApp .st-key-sheet h2, .stApp .pass .block-title, .stApp .pass .verdict {
    font-family: 'Marcellus', serif;
    font-weight: 400;
}
.stApp::before {
    content: "";
    position: absolute;
    inset: 0 0 auto 0;
    height: 540px;
    background: linear-gradient(rgba(233,242,250,0) 60%, var(--haze) 100%), __BACKGROUND__;
    background-size: cover;
    background-position: center 8%;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.stMainBlockContainer, .block-container { max-width: 1160px; padding-top: 5.5rem; padding-bottom: 4rem; }

.intro { padding-bottom: 2.6rem; }
.intro h1 {
    color: var(--navy);
    font-size: clamp(2.4rem, 5.2vw, 4.1rem);
    line-height: 1.08;
    letter-spacing: -.005em;
    margin: 0 0 1rem;
    padding: 0;
}
.intro p { color: var(--navy); font-size: 1.15rem; font-weight: 500; line-height: 1.45; margin: 0; max-width: 34em; }

/* Form */
.st-key-sheet { background: #fff; border-radius: 6px; padding: 2rem 2.1rem 2.2rem; }
.st-key-sheet h2 {
    color: var(--navy);
    font-size: 1.6rem;
    margin: 0;
    padding: 0 0 .5rem;
}
.st-key-sheet h2.next { border-top: 1px solid var(--line); margin-top: 1rem; padding-top: 1.7rem; }
.stApp .hint { color: var(--slate); font-size: 1rem; margin: 0 0 .5rem; }
.st-key-sheet [data-testid="stWidgetLabel"] p { color: var(--navy); font-size: .95rem; font-weight: 500; }
.st-key-sheet [data-testid="stButtonGroup"] button p { font-size: .95rem; font-weight: 500; }

.st-key-sheet button[data-testid*="segmented_controlActive"],
.st-key-sheet button[aria-checked="true"] {
    background: var(--sky) !important;
    border-color: var(--sky) !important;
    color: #fff !important;
}
.st-key-sheet button[data-testid*="segmented_controlActive"] p,
.st-key-sheet button[aria-checked="true"] p { color: #fff !important; }

/* Ratings: name on the left, score on the right */
[class*="st-key-ratings"] { gap: .55rem; }
[class*="st-key-ratings"] > div { width: 100% !important; }
[class*="st-key-ratings"] [data-testid="stButtonGroup"] {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: .2rem .5rem;
    width: 100%;
}
[class*="st-key-ratings"] [data-testid="stWidgetLabel"] { margin: 0; width: auto; }
[class*="st-key-ratings"] [data-testid="stButtonGroup"] button { min-width: 2.4rem; padding-left: .65rem; padding-right: .65rem; }

/* Boarding pass */
[data-testid="stColumn"]:has(.pass) { position: sticky; top: 4.5rem; align-self: flex-start; }
.pass { color: var(--navy); filter: drop-shadow(0 14px 26px rgba(13,40,68,.17)); }
.pass-main { padding: 1.9rem 1.8rem 2rem; }
.pass-stub { padding: 1.8rem 1.8rem 1.9rem; }
.pass-main {
    --cut: 11px;
    --paper: var(--navy);
    color: #fff;
    background:
        radial-gradient(circle at 0 100%, transparent var(--cut), var(--paper) calc(var(--cut) + .5px)) left / 51% 100% no-repeat,
        radial-gradient(circle at 100% 100%, transparent var(--cut), var(--paper) calc(var(--cut) + .5px)) right / 51% 100% no-repeat;
    border-radius: 14px 14px 0 0;
}
.pass-stub {
    --cut: 11px;
    --paper: #fff;
    background:
        radial-gradient(circle at 0 0, transparent var(--cut), var(--paper) calc(var(--cut) + .5px)) left / 51% 100% no-repeat,
        radial-gradient(circle at 100% 0, transparent var(--cut), var(--paper) calc(var(--cut) + .5px)) right / 51% 100% no-repeat;
    border-radius: 0 0 14px 14px;
    position: relative;
}
.stApp .pass p { margin: 0; }
.stApp .pass .lead { color: #c3d3e3; font-size: 1rem; }
.stApp .pass .verdict { font-size: 2.6rem; line-height: 1.05; color: var(--signal); margin: .35rem 0 .2rem; }
.good { --signal: #74d6a8; }
.poor { --signal: #f5ad6e; }
.stApp .pass .block-title { font-size: 1.35rem; line-height: 1.2; }
.stApp .pass .small { color: var(--slate); font-size: .92rem; line-height: 1.45; }
.seats { display: grid; grid-template-columns: repeat(10, 1fr); gap: 5px; margin: 1.1rem 0 .8rem; }
.seat { position: relative; height: 25px; border-radius: 6px 6px 3px 3px; background: #d9e4ee; overflow: hidden; }
.seat i { position: absolute; inset: 0 auto 0 0; background: var(--sky); }
.stApp .pass .share { font-size: 1rem; line-height: 1.4; margin-bottom: .3rem; }
.share b { font-weight: 600; }
.stApp .pass .accuracy { border-top: 1px solid var(--line); margin-top: 1.4rem; padding-top: 1.1rem; }
.phone-result { display: none; }

@media (max-width: 640px) {
    .stMainBlockContainer, .block-container { padding-top: 4.5rem; }
    .st-key-sheet { padding: 1.4rem 1.1rem 1.6rem; }
    [data-testid="stColumn"]:has(.pass) { position: static; }
    .pass-main, .pass-stub { padding: 1.4rem 1.3rem; }
    .st-key-sheet [data-testid="stButtonGroup"] button { padding-left: .6rem; padding-right: .6rem; }
    /* Keep the result in view while filling in the form */
    .phone-result {
        display: flex;
        flex-direction: column;
        position: fixed;
        inset: auto 0 0 0;
        z-index: 100;
        padding: .7rem 1.2rem .8rem;
        color: #fff;
        font-size: 1rem;
        line-height: 1.35;
    }
    .phone-result b { font-size: 1.15rem; font-weight: 700; }
    .phone-result.good { background: var(--good); }
    .phone-result.poor { background: var(--poor); }
    .stMainBlockContainer, .block-container { padding-bottom: 6rem; }
}
</style>
"""
st.markdown(CSS.replace("__BACKGROUND__", load_background()), unsafe_allow_html=True)


# ---------- PAGE ----------
def choice(label, options, default, **kwargs):
    """A row of buttons where one option is always selected."""
    return st.segmented_control(label, options, default=default, required=True, **kwargs)


st.markdown(
    '<div class="intro"><h1>Airline Passenger Satisfaction</h1>'
    "<p>See whether a passenger is likely to leave satisfied, based on who they are, "
    "how they flew and how they rated the service.</p></div>",
    unsafe_allow_html=True,
)

form_col, pass_col = st.columns([1.75, 1], gap="large")

with form_col, st.container(key="sheet"):
    st.markdown("<h2>Passenger</h2>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        gender = choice("Gender", ["Female", "Male"], "Female")
        age = st.number_input("Age", min_value=7, max_value=100, value=35)
    with right:
        customer_type = choice("Customer Type", ["First-time", "Returning"], "First-time")
        travel_type = choice("Type of Travel", ["Business", "Personal"], "Business")

    st.markdown('<h2 class="next">Flight</h2>', unsafe_allow_html=True)
    travel_class = choice("Class", ["Economy", "Economy Plus", "Business"], "Business")
    c1, c2, c3 = st.columns(3)
    with c1:
        flight_distance = st.number_input("Flight Distance (miles)", min_value=1, max_value=10000, value=850, step=50)
    with c2:
        departure_delay = st.number_input("Departure Delay (min)", min_value=0, max_value=3000, value=0, step=5)
    with c3:
        arrival_delay = st.number_input("Arrival Delay (min)", min_value=0, max_value=3000, value=0, step=5)

    ratings = {}
    for number, (group, fields) in enumerate(RATING_GROUPS.items()):
        hint = (
            '<p class="hint">Rate from 1 (lowest) to 5 (highest). '
            "Choose N/A if the service was not used.</p>" if number == 0 else ""
        )
        st.markdown(f'<h2 class="next">{group}</h2>{hint}', unsafe_allow_html=True)
        with st.container(key=f"ratings_{number}"):
            for field, default in fields.items():
                ratings[field] = choice(
                    field, [0, 1, 2, 3, 4, 5], default,
                    format_func=lambda score: "N/A" if score == 0 else str(score),
                )

passenger = {
    "Gender": gender,
    "Age": age,
    "Customer Type": customer_type,
    "Type of Travel": travel_type,
    "Class": travel_class,
    "Flight Distance": flight_distance,
    "Departure Delay": departure_delay,
    "Arrival Delay": arrival_delay,
    **ratings,
}

chance = float(satisfied_probability([passenger])[0])
satisfied = chance > 0.5
outcome = "Satisfied" if satisfied else "Neutral or dissatisfied"
mood = "good" if satisfied else "poor"
similar_html = ""
similar = similar_passengers(passenger)
if similar:
    who, count, share = similar
    # Ten seats, coloured in from the left to match the share who were satisfied
    seats = "".join(
        f'<span class="seat"><i style="width:{min(max(share * 10 - seat, 0), 1) * 100:.0f}%"></i></span>'
        for seat in range(10)
    )
    similar_html = (
        '<p class="block-title">Similar passengers</p>'
        f'<div class="seats" aria-hidden="true">{seats}</div>'
        f'<p class="share"><b>{share * 100:.0f}% were satisfied</b>, out of {count:,} in the dataset</p>'
        f'<p class="small">{who}</p>'
    )

with pass_col:
    st.markdown(
        f'<div class="pass {mood}" role="status">'
        '<div class="pass-main"><p class="lead">This passenger is likely to be</p>'
        f'<p class="verdict">{outcome}</p></div>'
        f'<div class="pass-stub">{similar_html}'
        f'<p class="small accuracy">Predicted by an XGBoost model with {accuracy:.1%} accuracy on test data.</p>'
        "</div></div>"
        f'<div class="phone-result {mood}" aria-hidden="true"><b>{outcome}</b></div>',
        unsafe_allow_html=True,
    )
