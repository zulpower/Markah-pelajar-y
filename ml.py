import streamlit as st
import numpy as np
import pickle
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Student Mark Predictor", page_icon="⚖️", layout="centered")

st.title("Student Marks Predictor")
st.subheader("Enter the number of hours studied (1–10) and click Predict")

# Load the Model
def load_model(model):
    with open(model, "rb") as f:
        return pickle.load(f)

try:
    model = load_model("slr.pkl")
except Exception as e:
    st.error("Your Pickle File Not Found")
    st.error("Failed To Load The Model")
    st.exception(e)
    st.stop()

hours = st.number_input(
    "Hours Studied",
    min_value=1.0,
    max_value=10.0,
    value=4.0,
    step=0.1,
    format="%.1f"
)

if st.button("Predict"):
    try:
        X = np.array([[hours]])
        predictions = model.predict(X)
        predicted_value = float(predictions[0])

        st.success(f"The predicted mark is: **{predicted_value:.2f}**")

        progress_value = max(0.0, min(predicted_value / 100, 1.0))
        st.progress(progress_value)

    except Exception as e:
        st.error(f"Prediction error: {e}")