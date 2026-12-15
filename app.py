
# import streamlit as st
# import pandas as pd
# import joblib
# from datetime import datetime

# # Load trained model
# model_artifact = joblib.load("bike_rental_best_model.pkl")

# model = model_artifact["model"]
# features = model_artifact["features"]

# # App settings
# st.set_page_config(
#     page_title="Bike Sharing Demand Prediction",
#     page_icon="🚲",
#     layout="centered"
# )

# st.title("🚲 Bike Sharing Demand Prediction")
# st.write("Predict the number of bikes required based on weather and time.")

# # User inputs
# st.subheader("Enter Prediction Details")

# col1, col2 = st.columns(2)

# with col1:
#     date = st.date_input("Date", value=datetime.today())

#     hour = st.slider("Hour of Day", 0, 23, 8)

#     season = st.selectbox(
#         "Season",
#         ["springer", "summer", "fall", "winter"],
#         format_func=lambda x: {
#             "springer": "Spring",
#             "summer": "Summer",
#             "fall": "Autumn",
#             "winter": "Winter"
#         }[x]
#     )

#     weather = st.selectbox(
#         "Weather",
#         ["Clear", "Mist", "Light Snow", "Heavy Rain"]
#     )

# with col2:
#     temperature = st.slider(
#         "Temperature (normalized)", 0.0, 1.0, 0.5
#     )

#     feels_like = st.slider(
#         "Feels Like Temperature (normalized)", 0.0, 1.0, 0.5
#     )

#     humidity = st.slider(
#         "Humidity (normalized)", 0.0, 1.0, 0.5
#     )

#     windspeed = st.slider(
#         "Windspeed (normalized)", 0.0, 1.0, 0.2
#     )

# # Other inputs
# holiday = st.selectbox("Is it a holiday?", ["No", "Yes"])

# workingday = st.selectbox(
#     "Is it a working day?",
#     ["No Work", "Working Day"]
# )

# # Date details
# year = date.year
# month = date.month
# day = date.day
# weekday = date.weekday()

# is_weekend = int(weekday >= 5)

# # Prepare input data
# input_data = pd.DataFrame([{
#     "season": season,
#     "yr": year,
#     "mnth": month,
#     "hr": hour,
#     "holiday": holiday,
#     "weekday": weekday,
#     "workingday": workingday,
#     "weathersit": weather,
#     "temp": temperature,
#     "atemp": feels_like,
#     "hum": humidity,
#     "windspeed": windspeed,
#     "day": day,
#     "is_weekend": is_weekend
# }])

# # Convert categorical columns into dummy columns
# input_data = pd.get_dummies(input_data)

# # Match the model's training columns
# input_data = input_data.reindex(
#     columns=features,
#     fill_value=0
# )

# # Prediction
# if st.button("Predict Bike Demand", type="primary"):
#     try:
#         prediction = model.predict(input_data)[0]

#         prediction = max(0, int(round(prediction)))

#         st.success(
#             f"🚲 Predicted Bike Demand: {prediction} bikes"
#         )

#         st.metric(
#             "Estimated Bikes Required",
#             f"{prediction:,}"
#         )

#     except Exception as e:
#         st.error(f"Prediction failed: {e}")



















import streamlit as st
import pandas as pd
import joblib
import requests
import os
import json
import base64
from datetime import datetime, date
from pathlib import Path

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SmartBike AI",
    page_icon="🚲",
    layout="wide"
)

MODEL_PATH = "bike_rental_best_model.pkl"
HISTORY_PATH = "prediction_history.csv"

# Configure API keys using environment variables or Streamlit secrets
WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

if not WEATHER_API_KEY:
    try:
        WEATHER_API_KEY = st.secrets.get("OPENWEATHER_API_KEY", "")
    except Exception:
        pass

if not OPENAI_API_KEY:
    try:
        OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        pass

# Business settings
DEFAULT_RENTAL_PRICE = 50


# ============================================================
# 2. LOAD TRAINED ML MODEL
# ============================================================

@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    features = artifact["features"]

    return model, features


try:
    model, features = load_model()
    model_loaded = True

except Exception as e:
    model_loaded = False
    model = None
    features = None
    model_error = str(e)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "weather_data" not in st.session_state:
    st.session_state.weather_data = None

if "hourly_data" not in st.session_state:
    st.session_state.hourly_data = None


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def load_history():

    if os.path.exists(HISTORY_PATH):
        try:
            return pd.read_csv(HISTORY_PATH)
        except Exception:
            pass

    return pd.DataFrame(columns=[
        "timestamp",
        "date",
        "hour",
        "predicted_demand",
        "actual_demand",
        "weather",
        "temperature",
        "humidity"
    ])


def save_history(record):

    history = load_history()

    new_record = pd.DataFrame([record])

    history = pd.concat(
        [history, new_record],
        ignore_index=True
    )

    history.to_csv(HISTORY_PATH, index=False)


def prepare_input(
    prediction_date,
    hour,
    season,
    weather,
    temperature,
    feels_like,
    humidity,
    windspeed,
    holiday,
    workingday
):

    weekday = prediction_date.weekday()

    is_weekend = int(weekday >= 5)

    input_data = pd.DataFrame([{
        "season": season,
        "yr": prediction_date.year,
        "mnth": prediction_date.month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weather,
        "temp": temperature,
        "atemp": feels_like,
        "hum": humidity,
        "windspeed": windspeed,
        "day": prediction_date.day,
        "is_weekend": is_weekend
    }])

    # Same categorical encoding approach as the previous app
    input_data = pd.get_dummies(input_data)

    # Match the exact training feature columns
    input_data = input_data.reindex(
        columns=features,
        fill_value=0
    )

    return input_data


def predict_demand(
    prediction_date,
    hour,
    season,
    weather,
    temperature,
    feels_like,
    humidity,
    windspeed,
    holiday,
    workingday
):

    input_data = prepare_input(
        prediction_date,
        hour,
        season,
        weather,
        temperature,
        feels_like,
        humidity,
        windspeed,
        holiday,
        workingday
    )

    prediction = model.predict(input_data)[0]

    return max(0, int(round(prediction)))


def get_season(month):

    if month in [12, 1, 2]:
        return "winter"

    elif month in [3, 4, 5]:
        return "springer"

    elif month in [6, 7, 8]:
        return "summer"

    return "fall"


# ============================================================
# 5. WEATHER API INTEGRATION
# ============================================================

def get_weather(city):

    if not WEATHER_API_KEY:
        return None, "Weather API key is missing."

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": city,
        "appid": WEATHER_API_KEY,
        "units": "metric"
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        temperature = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        windspeed = data["wind"]["speed"]

        condition = data["weather"][0]["main"].lower()

        if condition in ["clear"]:
            weather = "Clear"

        elif condition in ["clouds", "mist", "fog", "haze", "smoke"]:
            weather = "Mist"

        elif condition in ["snow"]:
            weather = "Light Snow"

        elif condition in ["rain", "drizzle", "thunderstorm"]:
            weather = "Heavy Rain"

        else:
            weather = "Mist"

        # Approximate normalization using common
        # Bike Sharing dataset conventions.
        return {
            "temperature": max(0, min(1, temperature / 41)),
            "feels_like": max(0, min(1, feels_like / 50)),
            "humidity": max(0, min(1, humidity / 100)),
            "windspeed": max(0, min(1, windspeed / 67)),
            "weather": weather,
            "actual_temperature": temperature,
            "condition": condition,
            "city": data["name"]
        }, None

    except Exception as e:

        return None, str(e)


# ============================================================
# 6. HOURLY DEMAND FORECASTING
# ============================================================

def generate_hourly_forecast(
    prediction_date,
    season,
    weather,
    temperature,
    feels_like,
    humidity,
    windspeed,
    holiday,
    workingday
):

    results = []

    for hour in range(24):

        prediction = predict_demand(
            prediction_date,
            hour,
            season,
            weather,
            temperature,
            feels_like,
            humidity,
            windspeed,
            holiday,
            workingday
        )

        results.append({
            "Hour": f"{hour:02d}:00",
            "Hour_Number": hour,
            "Predicted Bikes": prediction
        })

    return pd.DataFrame(results)


# ============================================================
# 7. GENERATIVE AI FUNCTIONS
# ============================================================

def ask_openai(prompt, system_message="You are a bike rental business analyst."):

    if not OPENAI_API_KEY:
        return None

    try:

        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": system_message
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.4
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"AI service error: {e}"


def generate_business_summary(hourly_df, revenue):

    if hourly_df is None or hourly_df.empty:
        return "Generate an hourly forecast first."

    peak = hourly_df.loc[
        hourly_df["Predicted Bikes"].idxmax()
    ]

    lowest = hourly_df.loc[
        hourly_df["Predicted Bikes"].idxmin()
    ]

    average = hourly_df["Predicted Bikes"].mean()

    prompt = f"""
    Analyse this bike rental prediction data.

    Peak demand hour: {peak['Hour']}
    Peak demand: {peak['Predicted Bikes']} bikes

    Lowest demand hour: {lowest['Hour']}
    Lowest demand: {lowest['Predicted Bikes']} bikes

    Average hourly demand: {average:.2f}

    Estimated daily revenue: Rs. {revenue}

    Provide:
    1. Business summary
    2. Peak demand analysis
    3. Resource management suggestions
    4. Revenue insights
    5. Practical recommendations

    Do not invent actual demand or actual revenue.
    Clearly identify estimates.
    """

    return ask_openai(prompt)


# ============================================================
# 8. LOCAL AI CHATBOT FALLBACK
# ============================================================

def chatbot_response(question, hourly_df):

    if hourly_df is None or hourly_df.empty:

        return "Please generate an hourly demand forecast first."

    question_lower = question.lower()

    peak = hourly_df.loc[
        hourly_df["Predicted Bikes"].idxmax()
    ]

    lowest = hourly_df.loc[
        hourly_df["Predicted Bikes"].idxmin()
    ]

    average = hourly_df["Predicted Bikes"].mean()

    total = hourly_df["Predicted Bikes"].sum()

    context = f"""
    SmartBike AI prediction information:

    Hourly forecast:
    {hourly_df.to_string(index=False)}

    Peak hour: {peak['Hour']}
    Peak demand: {peak['Predicted Bikes']} bikes

    Lowest hour: {lowest['Hour']}
    Lowest demand: {lowest['Predicted Bikes']} bikes

    Average hourly demand: {average:.2f}

    Sum of hourly predictions: {total}
    """

    if OPENAI_API_KEY:

        result = ask_openai(
            f"""
            Answer the user's question using only this
            prediction information.

            {context}

            User question: {question}

            Do not claim that predictions are actual rentals.
            """
        )

        if result:
            return result

    if "peak" in question_lower or "highest" in question_lower:

        return (
            f"Peak demand is expected at {peak['Hour']} "
            f"with approximately {peak['Predicted Bikes']} bikes."
        )

    elif "lowest" in question_lower or "minimum" in question_lower:

        return (
            f"Lowest demand is expected at {lowest['Hour']} "
            f"with approximately {lowest['Predicted Bikes']} bikes."
        )

    elif "average" in question_lower:

        return f"Average hourly demand is {average:.2f} bikes."

    elif "total" in question_lower:

        return (
            f"The sum of the 24 hourly predictions is {total}."
            " This is a sum of hourly demand estimates, not necessarily"
            " the number of unique bikes required."
        )

    elif "suggest" in question_lower or "recommend" in question_lower:

        return (
            f"Prepare more bikes around {peak['Hour']}. "
            f"Demand is expected to be lower around {lowest['Hour']}. "
            "Use these estimates to plan staffing and bike availability."
        )

    return (
        f"Peak demand: {peak['Hour']} "
        f"({peak['Predicted Bikes']} bikes).\n\n"
        f"Lowest demand: {lowest['Hour']} "
        f"({lowest['Predicted Bikes']} bikes).\n\n"
        f"Average hourly demand: {average:.2f} bikes.\n\n"
        "Configure the OpenAI API key for more detailed AI answers."
    )


# ============================================================
# 9. APPLICATION HEADER
# ============================================================

st.title("🚲 SmartBike AI")

st.markdown(
    """
    ### Bike Rental Demand Prediction & Management System

    An intelligent application combining Machine Learning,
    Weather Integration, Business Intelligence and Generative AI.
    """
)

st.divider()

if not model_loaded:

    st.error(
        f"Model could not be loaded: {model_error}"
    )

    st.info(
        "Place bike_rental_best_model.pkl in the same "
        "folder as app.py."
    )

    st.stop()


# ============================================================
# 10. SIDEBAR CONFIGURATION
# ============================================================

st.sidebar.title("⚙️ SmartBike Settings")

st.sidebar.subheader("Business Configuration")

rental_price = st.sidebar.number_input(
    "Rental price per bike (₹)",
    min_value=1,
    max_value=10000,
    value=DEFAULT_RENTAL_PRICE
)

high_threshold = st.sidebar.number_input(
    "High-demand alert threshold",
    min_value=1,
    value=100
)

low_threshold = st.sidebar.number_input(
    "Low-demand alert threshold",
    min_value=0,
    value=10
)

st.sidebar.divider()

st.sidebar.subheader("System Status")

st.sidebar.success("ML Model Loaded")

st.sidebar.success("Streamlit Dashboard Active")

st.sidebar.write(
    "Weather API:",
    "Connected" if WEATHER_API_KEY else "Not configured"
)

st.sidebar.write(
    "Generative AI:",
    "Configured" if OPENAI_API_KEY else "Not configured"
)


# ============================================================
# 11. MAIN APPLICATION TABS
# ============================================================

tabs = st.tabs([
    "🏠 Overview",
    "🔮 Demand Prediction",
    "📊 Hourly Forecast",
    "📈 Business Insights",
    "🌦️ Weather",
    "🔔 History & Alerts",
    "🤖 AI Assistant",
    "📄 Reports"
])


# ============================================================
# TAB 1: OVERVIEW
# ============================================================

with tabs[0]:

    st.header("SmartBike Dashboard")

    history = load_history()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        len(history)
    )

    if not history.empty:

        avg_demand = history["predicted_demand"].mean()

        col2.metric(
            "Average Predicted Demand",
            f"{avg_demand:.1f}"
        )

        col3.metric(
            "Highest Predicted Demand",
            int(history["predicted_demand"].max())
        )

        col4.metric(
            "Latest Prediction",
            int(history["predicted_demand"].iloc[-1])
        )

    else:

        col2.metric("Average Demand", "N/A")
        col3.metric("Highest Demand", "N/A")
        col4.metric("Latest Prediction", "N/A")

    st.divider()

    st.subheader("Project Capabilities")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.info("🚲 Machine Learning\n\nBike demand prediction")

    with c2:
        st.info("🌦️ Weather API\n\nWeather information integration")

    with c3:
        st.info("📊 Business Intelligence\n\nDemand and revenue analysis")

    c4, c5, c6 = st.columns(3)

    with c4:
        st.info("🔔 Smart Alerts\n\nHigh and low demand alerts")

    with c5:
        st.info("🤖 Generative AI\n\nBusiness summaries and chatbot")

    with c6:
        st.info("📄 Reports\n\nDownloadable business reports")

    st.caption(
        "Predictions depend on the trained model and the "
        "features available in its training dataset."
    )


# ============================================================
# TAB 2: DEMAND PREDICTION
# ============================================================

with tabs[1]:

    st.header("🔮 Bike Rental Demand Prediction")

    st.write(
        "Enter the date, time and weather conditions "
        "to estimate bike rental demand."
    )

    col1, col2 = st.columns(2)

    with col1:

        prediction_date = st.date_input(
            "Select Date",
            value=date.today(),
            key="prediction_date"
        )

        hour = st.slider(
            "Hour of Day",
            0, 23, 8
        )

        season = st.selectbox(
            "Season",
            ["springer", "summer", "fall", "winter"],
            format_func=lambda x: {
                "springer": "Spring",
                "summer": "Summer",
                "fall": "Autumn",
                "winter": "Winter"
            }[x]
        )

        weather = st.selectbox(
            "Weather",
            ["Clear", "Mist", "Light Snow", "Heavy Rain"]
        )

    with col2:

        temperature = st.slider(
            "Temperature (normalized)",
            0.0, 1.0, 0.5
        )

        feels_like = st.slider(
            "Feels Like Temperature",
            0.0, 1.0, 0.5
        )

        humidity = st.slider(
            "Humidity (normalized)",
            0.0, 1.0, 0.5
        )

        windspeed = st.slider(
            "Windspeed (normalized)",
            0.0, 1.0, 0.2
        )

    holiday = st.selectbox(
        "Is it a holiday?",
        ["No", "Yes"]
    )

    workingday = st.selectbox(
        "Is it a working day?",
        ["No Work", "Working Day"]
    )

    if st.button(
        "🚲 Predict Bike Demand",
        type="primary",
        use_container_width=True
    ):

        try:

            prediction = predict_demand(
                prediction_date,
                hour,
                season,
                weather,
                temperature,
                feels_like,
                humidity,
                windspeed,
                holiday,
                workingday
            )

            st.session_state.last_prediction = prediction

            save_history({
                "timestamp": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "date": str(prediction_date),
                "hour": hour,
                "predicted_demand": prediction,
                "actual_demand": None,
                "weather": weather,
                "temperature": temperature,
                "humidity": humidity
            })

            st.success("Prediction completed successfully!")

            st.metric(
                "🚲 Estimated Bike Demand",
                f"{prediction:,} bikes"
            )

            if prediction >= high_threshold:

                st.warning(
                    "⚠️ High-demand alert! "
                    "Prepare additional bikes."
                )

            elif prediction <= low_threshold:

                st.info(
                    "Low-demand alert. "
                    "Consider reducing bike availability."
                )

            else:

                st.success("Normal demand level.")

        except Exception as e:

            st.error(f"Prediction failed: {e}")

    if st.session_state.last_prediction is not None:

        st.write(
            "Latest prediction:",
            st.session_state.last_prediction,
            "bikes"
        )


# ============================================================
# TAB 3: HOURLY FORECAST
# ============================================================

with tabs[2]:

    st.header("📊 Hourly Demand Forecast")

    st.write(
        "Generate predictions for all 24 hours of a selected day."
    )

    forecast_date = st.date_input(
        "Forecast Date",
        value=date.today(),
        key="forecast_date"
    )

    forecast_season = get_season(forecast_date.month)

    c1, c2 = st.columns(2)

    with c1:

        forecast_weather = st.selectbox(
            "Forecast Weather",
            ["Clear", "Mist", "Light Snow", "Heavy Rain"],
            key="forecast_weather"
        )

        forecast_temperature = st.slider(
            "Forecast Temperature",
            0.0, 1.0, 0.5,
            key="forecast_temp"
        )

        forecast_feels = st.slider(
            "Forecast Feels Like Temperature",
            0.0, 1.0, 0.5,
            key="forecast_feels"
        )

    with c2:

        forecast_humidity = st.slider(
            "Forecast Humidity",
            0.0, 1.0, 0.5,
            key="forecast_humidity"
        )

        forecast_wind = st.slider(
            "Forecast Windspeed",
            0.0, 1.0, 0.2,
            key="forecast_wind"
        )

        forecast_working = st.selectbox(
            "Day Type",
            ["Working Day", "No Work"],
            key="forecast_working"
        )

    forecast_holiday = st.selectbox(
        "Holiday?",
        ["No", "Yes"],
        key="forecast_holiday"
    )

    if st.button(
        "Generate 24-Hour Forecast",
        type="primary"
    ):

        try:

            forecast_df = generate_hourly_forecast(
                forecast_date,
                forecast_season,
                forecast_weather,
                forecast_temperature,
                forecast_feels,
                forecast_humidity,
                forecast_wind,
                forecast_holiday,
                forecast_working
            )

            st.session_state.hourly_data = forecast_df

            st.success("Hourly forecast generated!")

        except Exception as e:

            st.error(str(e))

    hourly_df = st.session_state.hourly_data

    if hourly_df is not None:

        st.subheader("Hourly Demand Chart")

        chart_data = hourly_df.set_index("Hour")[
            ["Predicted Bikes"]
        ]

        st.bar_chart(chart_data)

        st.subheader("Hourly Prediction Table")

        st.dataframe(
            hourly_df.drop(columns=["Hour_Number"]),
            use_container_width=True,
            hide_index=True
        )

        peak = hourly_df.loc[
            hourly_df["Predicted Bikes"].idxmax()
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Peak Hour",
            peak["Hour"]
        )

        col2.metric(
            "Peak Demand",
            int(peak["Predicted Bikes"])
        )

        col3.metric(
            "Average Hourly Demand",
            f"{hourly_df['Predicted Bikes'].mean():.1f}"
        )

        st.download_button(
            "Download Hourly Forecast CSV",
            hourly_df.to_csv(index=False),
            file_name="smartbike_hourly_forecast.csv",
            mime="text/csv"
        )


# ============================================================
# TAB 4: BUSINESS INTELLIGENCE
# ============================================================

with tabs[3]:

    st.header("📈 Business Intelligence & Insights")

    hourly_df = st.session_state.hourly_data

    if hourly_df is None:

        st.info(
            "Generate an hourly forecast to view business insights."
        )

    else:

        peak = hourly_df.loc[
            hourly_df["Predicted Bikes"].idxmax()
        ]

        lowest = hourly_df.loc[
            hourly_df["Predicted Bikes"].idxmin()
        ]

        average = hourly_df["Predicted Bikes"].mean()

        # Sum of hourly predictions is an estimate of hourly
        # rental events, not unique bikes or daily fleet size.
        estimated_rentals = hourly_df[
            "Predicted Bikes"
        ].sum()

        estimated_revenue = estimated_rentals * rental_price

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Peak Demand",
            f"{int(peak['Predicted Bikes'])} bikes"
        )

        c2.metric(
            "Average Hourly Demand",
            f"{average:.1f} bikes"
        )

        c3.metric(
            "Estimated Daily Revenue",
            f"₹{estimated_revenue:,.0f}"
        )

        st.divider()

        st.subheader("Peak Demand Analysis")

        st.write(
            f"Highest demand is predicted at **{peak['Hour']}**."
        )

        st.write(
            f"Lowest demand is predicted at **{lowest['Hour']}**."
        )

        st.subheader("Revenue Estimation")

        st.write(
            f"Estimated hourly rental events: {estimated_rentals:,}"
        )

        st.write(
            f"Assumed rental price: ₹{rental_price}"
        )

        st.write(
            f"Estimated revenue: ₹{estimated_revenue:,.0f}"
        )

        st.caption(
            "Revenue is an illustrative estimate assuming every "
            "predicted hourly rental event earns the configured price. "
            "It is not actual revenue."
        )

        st.divider()

        st.subheader("Business Suggestions")

        st.write(
            f"""
            - Prepare bike availability around **{peak['Hour']}**.
            - Review staffing for peak-demand periods.
            - Consider maintenance during lower-demand periods.
            - Monitor weather conditions before allocating resources.
            - Compare predictions with actual rental data.
            """
        )

        st.subheader("Generative AI Business Summary")

        if st.button("Generate AI Business Summary"):

            with st.spinner("Generating business summary..."):

                summary = generate_business_summary(
                    hourly_df,
                    estimated_revenue
                )

                if summary:

                    st.markdown(summary)

                else:

                    st.warning(
                        "OpenAI API key is not configured. "
                        "Use the business insights above or configure "
                        "the API key for AI-generated summaries."
                    )


# ============================================================
# TAB 5: WEATHER
# ============================================================

with tabs[4]:

    st.header("🌦️ Weather Integration")

    st.write(
        "Fetch current weather conditions from OpenWeatherMap."
    )

    city = st.text_input(
        "Enter City",
        value="Bengaluru"
    )

    if st.button("Fetch Live Weather"):

        with st.spinner("Fetching weather information..."):

            weather_result, error = get_weather(city)

            if error:

                st.error(error)

            else:

                st.session_state.weather_data = weather_result

    weather_data = st.session_state.weather_data

    if weather_data:

        st.success(
            f"Weather retrieved for {weather_data['city']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Temperature",
            f"{weather_data['actual_temperature']:.1f} °C"
        )

        c2.metric(
            "Humidity",
            f"{weather_data['humidity'] * 100:.0f}%"
        )

        c3.metric(
            "Weather",
            weather_data["weather"]
        )

        st.write(
            "Weather condition:",
            weather_data["condition"]
        )

        st.write(
            "Normalized temperature:",
            round(weather_data["temperature"], 3)
        )

        st.write(
            "Normalized feels-like temperature:",
            round(weather_data["feels_like"], 3)
        )

        st.write(
            "Normalized humidity:",
            round(weather_data["humidity"], 3)
        )

        st.write(
            "Normalized windspeed:",
            round(weather_data["windspeed"], 3)
        )

        st.caption(
            "This integration fetches current weather, not a "
            "future forecast. Values are approximated to the "
            "model's normalized input scale."
        )

        st.info(
            "Use these weather values in the Demand Prediction "
            "or Hourly Forecast tabs."
        )

    else:

        st.info(
            "Configure OPENWEATHER_API_KEY to enable live weather."
        )


# ============================================================
# TAB 6: PREDICTION HISTORY & ALERTS
# ============================================================

with tabs[5]:

    st.header("🔔 Prediction History & Alerts")

    history = load_history()

    if history.empty:

        st.info("No prediction history available yet.")

    else:

        st.subheader("Prediction History")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Demand History Chart")

        st.line_chart(
            history.set_index("timestamp")[
                ["predicted_demand"]
            ]
        )

        st.subheader("High and Low Demand Alerts")

        high_records = history[
            history["predicted_demand"] >= high_threshold
        ]

        low_records = history[
            history["predicted_demand"] <= low_threshold
        ]

        c1, c2 = st.columns(2)

        c1.metric(
            "High Demand Records",
            len(high_records)
        )

        c2.metric(
            "Low Demand Records",
            len(low_records)
        )

        if not high_records.empty:

            st.warning(
                "High-demand predictions detected."
            )

            st.dataframe(
                high_records,
                use_container_width=True
            )

        if not low_records.empty:

            st.info(
                "Low-demand predictions detected."
            )

            st.dataframe(
                low_records,
                use_container_width=True
            )

        st.divider()

        st.subheader("Compare Actual vs Predicted Demand")

        st.write(
            "Enter the actual rental demand when real data becomes available."
        )

        prediction_records = history.reset_index(drop=True)

        selected_index = st.selectbox(
            "Select Prediction Record",
            prediction_records.index.tolist(),
            format_func=lambda x: (
                f"Record {x + 1} | "
                f"{prediction_records.loc[x, 'date']} | "
                f"{prediction_records.loc[x, 'hour']}:00"
            )
        )

        actual_value = st.number_input(
            "Actual Number of Rentals",
            min_value=0,
            value=0
        )

        if st.button("Save Actual Demand"):

            history.loc[selected_index, "actual_demand"] = actual_value

            history.to_csv(
                HISTORY_PATH,
                index=False
            )

            st.success("Actual demand saved.")

            st.rerun()

        # Show comparison only when actual values exist
        history = load_history()

        comparison = history.dropna(
            subset=["actual_demand"]
        ).copy()

        if not comparison.empty:

            comparison["error"] = (
                comparison["actual_demand"]
                - comparison["predicted_demand"]
            )

            comparison["absolute_error"] = (
                comparison["error"].abs()
            )

            st.subheader("Actual vs Predicted")

            st.line_chart(
                comparison.set_index("timestamp")[
                    ["predicted_demand", "actual_demand"]
                ]
            )

            st.metric(
                "Mean Absolute Error (MAE)",
                f"{comparison['absolute_error'].mean():.2f}"
            )

            st.dataframe(
                comparison,
                use_container_width=True
            )

        st.download_button(
            "Download Prediction History",
            history.to_csv(index=False),
            file_name="smartbike_prediction_history.csv",
            mime="text/csv"
        )


# ============================================================
# TAB 7: AI ASSISTANT / CHATBOT
# ============================================================

with tabs[6]:

    st.header("🤖 SmartBike AI Assistant")

    st.write(
        "Ask questions about predicted bike rental demand."
    )

    st.caption(
        "Examples: Which hour has the highest demand? "
        "What is the lowest-demand hour? "
        "Give me business suggestions."
    )

    question = st.text_input(
        "Ask SmartBike AI",
        placeholder="Which hours have the highest predicted demand?"
    )

    if st.button("Ask AI Assistant", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            hourly_df = st.session_state.hourly_data

            with st.spinner("Analysing your question..."):

                answer = chatbot_response(
                    question,
                    hourly_df
                )

            st.subheader("SmartBike AI Response")

            st.write(answer)

    st.divider()

    st.subheader("Quick Questions")

    hourly_df = st.session_state.hourly_data

    if hourly_df is not None:

        questions = [
            "Which hour has the highest demand?",
            "Which hour has the lowest demand?",
            "What is the average demand?",
            "Give me business suggestions."
        ]

        for q in questions:

            if st.button(q, key=f"chat_{q}"):

                answer = chatbot_response(
                    q,
                    hourly_df
                )

                st.info(answer)


# ============================================================
# TAB 8: REPORTS & DOWNLOADS
# ============================================================

with tabs[7]:

    st.header("📄 SmartBike Reports")

    history = load_history()

    hourly_df = st.session_state.hourly_data

    if not history.empty:

        st.subheader("Prediction History Report")

        st.download_button(
            "Download Complete History CSV",
            history.to_csv(index=False),
            file_name="smartbike_full_history.csv",
            mime="text/csv"
        )

    else:

        st.info("No prediction history to export.")

    if hourly_df is not None:

        st.subheader("Hourly Forecast Report")

        st.download_button(
            "Download Hourly Forecast",
            hourly_df.to_csv(index=False),
            file_name="smartbike_hourly_report.csv",
            mime="text/csv"
        )

        peak = hourly_df.loc[
            hourly_df["Predicted Bikes"].idxmax()
        ]

        lowest = hourly_df.loc[
            hourly_df["Predicted Bikes"].idxmin()
        ]

        total = hourly_df["Predicted Bikes"].sum()

        revenue = total * rental_price

        report = f"""
SMARTBIKE AI
BIKE RENTAL DEMAND PREDICTION REPORT
=====================================

Report generated:
{datetime.now()}

Peak demand hour:
{peak['Hour']}

Peak predicted demand:
{peak['Predicted Bikes']} bikes

Lowest demand hour:
{lowest['Hour']}

Lowest predicted demand:
{lowest['Predicted Bikes']} bikes

Average hourly demand:
{hourly_df['Predicted Bikes'].mean():.2f}

Sum of hourly rental predictions:
{total}

Assumed rental price:
Rs. {rental_price}

Estimated revenue:
Rs. {revenue}

BUSINESS RECOMMENDATIONS
------------------------

1. Prepare resources for peak demand.
2. Monitor weather impact.
3. Plan maintenance during lower demand.
4. Compare actual and predicted demand.
5. Monitor model performance.

IMPORTANT:
All demand values are model predictions.
Revenue is an illustrative estimate.
They are not verified actual business results.
"""

        st.download_button(
            "Download Business Report TXT",
            report,
            file_name="smartbike_business_report.txt",
            mime="text/plain"
        )

    # Optional uploaded image analysis
    st.divider()

    st.subheader("Optional Image Analysis")

    uploaded_image = st.file_uploader(
        "Upload a chart or business image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_image:

        st.image(
            uploaded_image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("Analyse Image Using AI"):

            if not OPENAI_API_KEY:

                st.warning(
                    "Configure OPENAI_API_KEY to enable image analysis."
                )

            else:

                try:

                    from openai import OpenAI

                    client = OpenAI(api_key=OPENAI_API_KEY)

                    encoded_image = base64.b64encode(
                        uploaded_image.getvalue()
                    ).decode("utf-8")

                    mime_type = uploaded_image.type

                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": (
                                            "Analyse this business chart or image. "
                                            "Describe visible information, trends, "
                                            "and possible business insights. "
                                            "Do not invent numerical values."
                                        )
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": (
                                                f"data:{mime_type};base64,"
                                                f"{encoded_image}"
                                            )
                                        }
                                    }
                                ]
                            }
                        ]
                    )

                    st.write(
                        response.choices[0].message.content
                    )

                except Exception as e:

                    st.error(
                        f"Image analysis failed: {e}"
                    )


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">

    🚲 <b>SmartBike AI</b>

    <p>
    Machine Learning | Weather API | Business Intelligence |
    Generative AI
    </p>

    <small>
    Project developed as a Bike Rental Demand Prediction
    and Management System.
    </small>

    </div>
    """,
    unsafe_allow_html=True
)
