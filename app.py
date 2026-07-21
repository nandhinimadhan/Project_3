import streamlit as st
import pandas as pd
import joblib

df = pd.read_csv("dataset/youtube_ad_revenue_dataset.csv")

model = joblib.load("model/youtube_revenue_model.pkl")
feature_names = joblib.load("model/feature_names.pkl")

st.title("📺 YouTube Ad Revenue Prediction")

views = st.number_input("Views", min_value=0)
likes = st.number_input("Likes", min_value=0)
comments = st.number_input("Comments", min_value=0)
watch_time = st.number_input("Watch Time (minutes)", min_value=0)
video_length = st.number_input("Video Length (minutes)", min_value=0.0)
subscribers = st.number_input("Subscribers", min_value=0)

category = st.selectbox("Category", sorted(df["category"].unique()))
device = st.selectbox("Device", sorted(df["device"].unique()))
country = st.selectbox("Country", sorted(df["country"].unique()))

date = st.date_input("Upload Date")

if st.button("Predict Revenue"):

    input_df = pd.DataFrame({
        "views":[views],
        "likes":[likes],
        "comments":[comments],
        "watch_time_minutes":[watch_time],
        "video_length_minutes":[video_length],
        "subscribers":[subscribers],
        "category":[category],
        "device":[device],
        "country":[country],
        "year":[date.year],
        "month":[date.month],
        "day":[date.day]
    })

    input_df = pd.get_dummies(
        input_df,
        columns=["category","device","country"]
    )

    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    prediction = model.predict(input_df)

    st.success(f"Estimated Ad Revenue: ${prediction[0]:.2f}")
