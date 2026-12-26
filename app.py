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
RATING_FIELDS = [name for group in RATING_GROUPS.values() for name in group]


# ---------- LOAD MODEL AND IMAGE ----------
@st.cache_resource
def load_artifacts():
    return joblib.load(HERE / "airline_satisfaction_model.pkl")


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


def biggest_lifts(passenger, current, limit=3):
    """Ratings that would raise the chance most if changed to 5, one at a time."""
    fields = [f for f in RATING_FIELDS if passenger[f] < 5]
    if not fields:
        return []
    chances = satisfied_probability([{**passenger, f: 5} for f in fields])
    lifts = sorted(zip(fields, chances), key=lambda item: item[1], reverse=True)
    return [(f, p) for f, p in lifts if p - current >= 0.01][:limit]


def percent(value):
    if value < 0.01:
        return "under 1%"
    if value > 0.99:
        return "over 99%"
    return f"{value * 100:.0f}%"


# ---------- STYLING ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600;700&family=Barlow+Condensed:wght@500;600;700&display=swap');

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
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2 {
    font-family: 'Barlow', sans-serif;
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

.intro { max-width: 620px; padding-bottom: 2.2rem; }
.intro h1 {
    color: var(--navy);
    font-size: clamp(2.3rem, 5vw, 3.7rem);
    font-weight: 700;
    line-height: 1.02;
    letter-spacing: -.02em;
    margin: 0 0 1rem;
    padding: 0;
}
.intro p { color: var(--navy); font-size: 1.15rem; font-weight: 500; line-height: 1.45; margin: 0; max-width: 30em; }

/* Form */
.st-key-sheet { background: #fff; border-radius: 6px; padding: 2rem 2.1rem 2.2rem; }
.st-key-sheet h2 {
    color: var(--navy);
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -.01em;
    margin: 0;
    padding: 0 0 .5rem;
}
.st-key-sheet h2.next { border-top: 1px solid var(--line); margin-top: 1rem; padding-top: 1.7rem; }
.stApp .hint { color: var(--slate); font-size: 1rem; margin: 0 0 .5rem; }
.st-key-sheet [data-testid="stWidgetLabel"] p { color: var(--navy); font-size: 1rem; font-weight: 500; }
.st-key-sheet [data-testid="stButtonGroup"] button p { font-size: 1rem; font-weight: 500; }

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
.pass-main, .pass-stub { padding: 1.7rem 1.8rem; }
.pass-main {
    --cut: 11px;
    background:
        radial-gradient(circle at 0 100%, transparent var(--cut), #fff calc(var(--cut) + .5px)) left / 51% 100% no-repeat,
        radial-gradient(circle at 100% 100%, transparent var(--cut), #fff calc(var(--cut) + .5px)) right / 51% 100% no-repeat;
    border-radius: 14px 14px 0 0;
}
.pass-stub {
    --cut: 11px;
    background:
        radial-gradient(circle at 0 0, transparent var(--cut), #fff calc(var(--cut) + .5px)) left / 51% 100% no-repeat,
        radial-gradient(circle at 100% 0, transparent var(--cut), #fff calc(var(--cut) + .5px)) right / 51% 100% no-repeat;
    border-radius: 0 0 14px 14px;
    position: relative;
}
.pass-stub::before {
    content: "";
    position: absolute;
    top: -1px;
    left: 20px;
    right: 20px;
    border-top: 2px dashed #b9cbdc;
}
.stApp .pass p { margin: 0; }
.stApp .pass .verdict {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 2.9rem;
    font-weight: 700;
    line-height: .98;
    margin: .3rem 0 1.3rem;
}
.good .verdict { color: var(--good); }
.poor .verdict { color: var(--poor); }
.chance { display: flex; justify-content: space-between; align-items: baseline; font-size: 1rem; }
.chance strong { font-family: 'Barlow Condensed', sans-serif; font-size: 1.6rem; font-weight: 700; }
.track { height: 10px; background: #dfe9f2; border-radius: 5px; margin: .35rem 0 .4rem; position: relative; }
.fill { height: 10px; border-radius: 5px; min-width: 6px; transition: width .35s ease; }
.good .fill { background: var(--good); }
.poor .fill { background: var(--poor); }
.track::after { content: ""; position: absolute; left: 50%; top: -4px; height: 18px; width: 2px; background: var(--navy); }
.stApp .pass .note { color: var(--slate); font-size: .92rem; line-height: 1.4; }
.trip { display: grid; grid-template-columns: 1fr 1fr; gap: .9rem 1rem; margin: 1.4rem 0 0; }
.trip dt { color: var(--slate); font-size: .9rem; font-weight: 400; }
.trip dd { font-family: 'Barlow Condensed', sans-serif; font-size: 1.3rem; font-weight: 600; line-height: 1.15; margin: 0; }
.stApp .pass .stub-title { font-size: 1.08rem; font-weight: 700; }
.lifts { margin: .7rem 0 .8rem; }
.lift { display: flex; justify-content: space-between; gap: 1rem; padding: .4rem 0; font-size: 1rem; }
.lift b { font-weight: 600; white-space: nowrap; }
.phone-result { display: none; }
.about { color: var(--slate); font-size: .95rem; line-height: 1.5; margin-top: 2rem; max-width: 44em; }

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
@media (prefers-reduced-motion: reduce) { .fill { transition: none; } }
</style>
"""
st.markdown(CSS.replace("__BACKGROUND__", load_background()), unsafe_allow_html=True)


# ---------- PAGE ----------
def choice(label, options, default, **kwargs):
    """A row of buttons where one option is always selected."""
    return st.segmented_control(label, options, default=default, required=True, **kwargs)


st.markdown(
    '<div class="intro"><h1>Will this passenger be satisfied?</h1>'
    "<p>Describe the passenger, the flight and how they rated each service. "
    "The prediction updates as you go.</p></div>",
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
lifts = biggest_lifts(passenger, chance)

if lifts:
    rows = "".join(
        f'<div class="lift"><span>{field}</span><b>{percent(p)}</b></div>' for field, p in lifts
    )
    stub = (
        '<p class="stub-title">What would help most</p>'
        f'<div class="lifts">{rows}</div>'
        '<p class="note">Chance of being satisfied if only that rating became 5. '
        "These are model estimates, not proof of cause.</p>"
    )
else:
    stub = (
        '<p class="stub-title">No single rating would help much</p>'
        '<p class="note">Raising any one rating to 5 adds less than one percentage point.</p>'
    )

with pass_col:
    st.markdown(
        f'<div class="pass {"good" if satisfied else "poor"}" role="status">'
        '<div class="pass-main"><p>This passenger is likely to be</p>'
        f'<p class="verdict">{"Satisfied" if satisfied else "Neutral or dissatisfied"}</p>'
        f'<div class="chance"><span>Chance of being satisfied</span><strong>{percent(chance)}</strong></div>'
        f'<div class="track"><div class="fill" style="width:{chance * 100:.2f}%"></div></div>'
        '<p class="note">Above the halfway mark counts as satisfied.</p>'
        '<dl class="trip">'
        f"<div><dt>Passenger</dt><dd>{gender}, {age}</dd></div>"
        f"<div><dt>Customer</dt><dd>{customer_type}</dd></div>"
        f"<div><dt>Class</dt><dd>{travel_class}</dd></div>"
        f"<div><dt>Travelling for</dt><dd>{travel_type}</dd></div>"
        f"<div><dt>Distance</dt><dd>{flight_distance:,} miles</dd></div>"
        f"<div><dt>Arrival delay</dt><dd>{arrival_delay:,} min</dd></div>"
        f'</dl></div><div class="pass-stub">{stub}</div></div>'
        f'<div class="phone-result {"good" if satisfied else "poor"}" aria-hidden="true">'
        f'<b>{"Satisfied" if satisfied else "Neutral or dissatisfied"}</b>'
        f"<span>Chance of being satisfied: {percent(chance)}</span></div>",
        unsafe_allow_html=True,
    )

st.markdown(
    '<p class="about">Predictions come from an XGBoost model trained on airline passenger survey data. '
    "It was right for about 96.3% of the passengers held back for testing, so treat each result "
    "as an estimate.</p>",
    unsafe_allow_html=True,
)
