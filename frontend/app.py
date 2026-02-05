
import streamlit as st
import requests

# -----------------------------------
# App Title
# -----------------------------------
st.set_page_config(page_title="Online Food Order Prediction", layout="centered")

st.title("🍔 Online Food Order Prediction")
st.write("Enter customer details to predict whether the customer will order again.")

# -----------------------------------
# Input Fields
# -----------------------------------

age = st.number_input("Age", min_value=10, max_value=100, value=22)

gender = st.selectbox(
    "Gender",
    options=[1, 0],
    format_func=lambda x: "Male" if x == 1 else "Female"
)

marital_status = st.selectbox(
    "Marital Status",
    options=[1, 2, 3],
    format_func=lambda x: {
        1: "Single",
        2: "Married",
        3: "Not Revealed"
    }[x]
)

occupation = st.selectbox(
    "Occupation",
    options=[1, 2, 3, 4],
    format_func=lambda x: {
        1: "Student",
        2: "Employee",
        3: "Self Employed",
        4: "House Wife"
    }[x]
)

monthly_income = st.selectbox(
    "Monthly Income",
    options=[1, 2, 3, 4, 5],
    format_func=lambda x: {
        1: "No Income",
        2: "Below Rs.10,000",
        3: "10,000 - 25,000",
        4: "25,000 - 50,000",
        5: "Above 50,000"
    }[x]
)

education = st.selectbox(
    "Educational Qualification",
    options=[1, 2, 3, 4, 5],
    format_func=lambda x: {
        1: "Graduate",
        2: "Post Graduate",
        3: "Ph.D",
        4: "School",
        5: "Uneducated"
    }[x]
)

family_size = st.number_input("Family Size", min_value=1, max_value=20, value=4)

pin_code = st.number_input("Pin Code", min_value=100000, max_value=999999, value=560001)

feedback = st.selectbox(
    "Last Order Feedback",
    options=[1, 0],
    format_func=lambda x: "Positive" if x == 1 else "Negative"
)

# -----------------------------------
# Predict Button
# -----------------------------------

if st.button("🔍 Predict"):

    payload = {
        "age": age,
        "gender": gender,
        "marital_status": marital_status,
        "occupation": occupation,
        "monthly_income": monthly_income,
        "education": education,
        "family_size": family_size,
        "pin_code": pin_code,
        "feedback": feedback
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload
        )

        if response.status_code == 200:
            result = response.json()["prediction"]

            if result == "Yes":
                st.success("✅ Customer WILL order again")
            else:
                st.error("❌ Customer will NOT order again")

        else:
            st.error("⚠️ Server error. Please try again.")

    except Exception as e:
        st.error("❌ Backend is not running. Start FastAPI first.")
