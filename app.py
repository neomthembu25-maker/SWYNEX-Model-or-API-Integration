from pathlib import Path

import joblib
import streamlit as st

st.set_page_config(
    page_title="SMS Message Triage",
    page_icon="🛡️",
    layout="centered"
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "sms_classifier.joblib"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model not found. Run python src/train.py first.")
    st.stop()

model = load_model()

st.title("🛡️ SMS Message Triage System")

st.caption(
    "SWYNEX Technologies | Artificial Intelligence Internship"
)

st.write(
    "Analyse SMS messages using a trained machine-learning "
    "model to identify potentially unwanted messages."
)

examples = {
    "Custom message": "",
    "Legitimate message": (
        "Hi, can we reschedule our meeting to tomorrow?"
    ),
    "Potential spam": (
        "Congratulations! You have won a free cash prize. "
        "Call now to claim your reward!"
    )
}

selected = st.selectbox(
    "Choose an example",
    list(examples.keys())
)

message = st.text_area(
    "Enter an SMS message",
    value=examples[selected],
    height=150,
    key=selected
)

if st.button("Analyse Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a message.")

    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]

        scores = dict(zip(model.classes_, probabilities))
        confidence = scores[prediction]

        st.divider()
        st.subheader("Classification Results")

        if prediction == "spam":
            st.error("Potential Spam — Review Recommended")
        else:
            st.success("Likely Legitimate Message")

        col1, col2 = st.columns(2)

        col1.metric("Prediction", prediction.upper())
        col2.metric("Model Confidence", f"{confidence:.1%}")

        st.write("Spam probability")
        st.progress(float(scores["spam"]))
        st.caption(f"{scores['spam']:.1%}")

        st.write("Legitimate message probability")
        st.progress(float(scores["ham"]))
        st.caption(f"{scores['ham']:.1%}")

        st.info(
            "This prediction supports human review. "
            "Messages are not automatically deleted or blocked."
        )

with st.sidebar:
    st.header("About the Model")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Text processing:** TF-IDF")
    st.write("**Dataset:** UCI SMS Spam Collection")
    st.write("**Language:** English")

    st.divider()

    st.write(
        "Model probabilities are estimates and do not "
        "guarantee that a message is safe or fraudulent."
    )

    st.caption("Developed by Neo Mthembu")
