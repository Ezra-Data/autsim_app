import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ASD Screening Predictor", page_icon="🧩")


@st.cache_resource
def load_artifacts():
    with open("best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, encoders


model, encoders = load_artifacts()

# Same column order as X in the notebook (after dropping ID, age_desc, Class/ASD)
FEATURE_ORDER = [
    "A1_Score", "A2_Score", "A3_Score", "A4_Score", "A5_Score",
    "A6_Score", "A7_Score", "A8_Score", "A9_Score", "A10_Score",
    "age", "gender", "ethnicity", "jaundice", "austim",
    "contry_of_res", "used_app_before", "result", "relation",
]

st.title("🧩 Autism Spectrum Disorder Screening")
st.caption("Demo of a machine learning model. Not a medical diagnosis.")

with st.form("input_form"):
    st.subheader("Screening questions (A1 – A10)")
    st.write("0 = No, 1 = Yes")
    cols = st.columns(5)
    scores = {}
    for i in range(10):
        key = f"A{i + 1}_Score"
        scores[key] = cols[i % 5].selectbox(key, [0, 1], key=key)

    st.subheader("Personal details")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", min_value=1, max_value=100, value=25)
    result = c2.number_input("Result (screening score)", value=6.0, step=0.1)

    # Dropdown options come straight from the saved encoders
    gender = c1.selectbox("Gender", encoders["gender"].classes_)
    ethnicity = c2.selectbox("Ethnicity", encoders["ethnicity"].classes_)
    jaundice = c1.selectbox("Jaundice at birth", encoders["jaundice"].classes_)
    austim = c2.selectbox("Family member with autism", encoders["austim"].classes_)
    country = c1.selectbox("Country of residence", encoders["contry_of_res"].classes_)
    used_app = c2.selectbox("Used screening app before", encoders["used_app_before"].classes_)
    relation = st.selectbox("Who is completing the test", encoders["relation"].classes_)

    submitted = st.form_submit_button("Predict")

if submitted:
    row = {
        **scores,
        "age": age,
        "gender": gender,
        "ethnicity": ethnicity,
        "jaundice": jaundice,
        "austim": austim,
        "contry_of_res": country,
        "used_app_before": used_app,
        "result": result,
        "relation": relation,
    }
    df = pd.DataFrame([row])[FEATURE_ORDER]

    # Encode text columns; skip the target encoder (Class/ASD) which isn't an input
    for col, enc in encoders.items():
        if col in df.columns:
            df[col] = enc.transform(df[col])

    pred = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0][1])

    st.divider()
    if pred == 1:
        st.error("Result: likely ASD traits detected")
    else:
        st.success("Result: no ASD traits detected")
    st.metric("Probability of ASD", f"{proba:.1%}")
    st.caption("This is a screening aid only. Please consult a qualified professional.")
