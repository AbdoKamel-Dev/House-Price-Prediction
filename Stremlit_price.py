import streamlit as st
import pandas as pd
import joblib


# -----------------------------
# Load Model
# -----------------------------

model = joblib.load("house_price_model.pkl")
model_columns = joblib.load("model_columns.pkl")


# -----------------------------
# Page Settings
# -----------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠"
)

st.title("🏠 House Price Prediction")

st.write(
    "Enter the house information below to predict the estimated price."
)


# -----------------------------
# Model Information
# -----------------------------

results = pd.read_csv("model_results.csv")

best_result = results.sort_values(
    "R2 Score",
    ascending=False
).iloc[0]

best_model_name = best_result["Model"]
r2_score = best_result["R2 Score"]
mae = best_result["MAE"]
rmse = best_result["RMSE"]

r2_percent = r2_score * 100


st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "R² Score",
        f"{r2_percent:.2f}%"
    )

with col2:
    st.metric(
        "MAE",
        f"${mae:,.0f}"
    )

with col3:
    st.metric(
        "RMSE",
        f"${rmse:,.0f}"
    )

st.write(f"**Best Model:** {best_model_name}")

st.write("---")

# -----------------------------
# House Features
# -----------------------------

st.subheader("🏡 House Information")


col1, col2 = st.columns(2)


with col1:

    overall_qual = st.slider(
        "Overall Quality",
        1,
        10,
        5
    )

    gr_liv_area = st.number_input(
        "Living Area (sqft)",
        300,
        5000,
        1500
    )

    year_built = st.number_input(
        "Year Built",
        1800,
        2026,
        2000
    )

    year_remod = st.number_input(
        "Year Remodeled",
        1800,
        2026,
        2000
    )

    lot_area = st.number_input(
        "Lot Area (sqft)",
        500,
        50000,
        8000
    )

    total_rooms = st.number_input(
        "Total Rooms",
        1,
        20,
        6
    )

    bedrooms = st.number_input(
        "Bedrooms",
        0,
        10,
        3
    )


with col2:

    total_bsmt_sf = st.number_input(
        "Total Basement Area (sqft)",
        0,
        5000,
        1000
    )

    first_flr_sf = st.number_input(
        "First Floor Area (sqft)",
        300,
        5000,
        1000
    )

    second_flr_sf = st.number_input(
        "Second Floor Area (sqft)",
        0,
        5000,
        500
    )

    garage_cars = st.number_input(
        "Garage Cars",
        0,
        5,
        2
    )

    garage_area = st.number_input(
        "Garage Area (sqft)",
        0,
        1500,
        400
    )

    full_bath = st.number_input(
        "Full Bathrooms",
        0,
        5,
        2
    )

    half_bath = st.number_input(
        "Half Bathrooms",
        0,
        5,
        1
    )


fireplaces = st.number_input(
    "Fireplaces",
    0,
    5,
    1
)


# -----------------------------
# Prediction
# -----------------------------

if st.button("🔮 Predict House Price"):

    # Create dataframe with all model columns
    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=model_columns
    )


    # Add user values

    input_data["OverallQual"] = overall_qual

    input_data["GrLivArea"] = gr_liv_area

    input_data["YearBuilt"] = year_built

    input_data["YearRemodAdd"] = year_remod

    input_data["LotArea"] = lot_area

    input_data["TotRmsAbvGrd"] = total_rooms

    input_data["BedroomAbvGr"] = bedrooms

    input_data["TotalBsmtSF"] = total_bsmt_sf

    input_data["1stFlrSF"] = first_flr_sf

    input_data["2ndFlrSF"] = second_flr_sf

    input_data["GarageCars"] = garage_cars

    input_data["GarageArea"] = garage_area

    input_data["FullBath"] = full_bath

    input_data["HalfBath"] = half_bath

    input_data["Fireplaces"] = fireplaces


    # Prediction

    prediction = model.predict(input_data)[0]


    # Result

    st.success(
        f"🏠 Estimated House Price: ${prediction:,.2f}"
    )