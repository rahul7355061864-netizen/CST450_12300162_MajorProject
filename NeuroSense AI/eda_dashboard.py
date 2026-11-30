
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="NeuroSense AI - EDA",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 NeuroSense AI")
st.subheader("Exploratory Data Analysis Dashboard")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_student_data.csv")

df = load_data()

# Sidebar filters
st.sidebar.header("EDA Filters")

filtered_df = df.copy()

if "Stress_Level" in df.columns:
    stress_options = df["Stress_Level"].dropna().unique()
    selected_stress = st.sidebar.multiselect(
        "Select Stress Level",
        stress_options,
        default=list(stress_options)
    )
    filtered_df = filtered_df[
        filtered_df["Stress_Level"].isin(selected_stress)
    ]

if "Sleep_Quality" in df.columns:
    sleep_options = filtered_df["Sleep_Quality"].dropna().unique()
    selected_sleep = st.sidebar.multiselect(
        "Select Sleep Quality",
        sleep_options,
        default=list(sleep_options)
    )
    filtered_df = filtered_df[
        filtered_df["Sleep_Quality"].isin(selected_sleep)
    ]

# KPI metrics
st.markdown("### 📊 Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Students", len(filtered_df))
c2.metric("Total Features", len(df.columns))
c3.metric("Missing Values", int(filtered_df.isnull().sum().sum()))
c4.metric("Duplicate Rows", int(filtered_df.duplicated().sum()))

st.divider()

# Dataset preview
st.markdown("### 1. Dataset Preview")
st.dataframe(filtered_df, use_container_width=True)

# Descriptive statistics
st.markdown("### 2. Statistical Summary")
st.dataframe(filtered_df.describe(include="all"),
             use_container_width=True)

# Correlation pie chart
st.markdown("### 3. Correlation Summary")

numeric_df = filtered_df.select_dtypes(include=np.number)

if numeric_df.shape[1] >= 2:
    correlation_matrix = numeric_df.corr()
    correlation_values = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    ).stack()

    correlation_counts = pd.Series({
        "Positive": (correlation_values > 0.1).sum(),
        "Negative": (correlation_values < -0.1).sum(),
        "Weak": (correlation_values.abs().fillna(0) <= 0.1).sum()
    })

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(
        correlation_counts,
        labels=correlation_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#4CAF50", "#EF5350", "#BDBDBD"]
    )
    ax.set_title("Correlation Summary")
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Not enough numeric columns for correlation analysis.")

# Stress distribution
st.markdown("### 4. Stress Level Distribution")

if "Stress_Level" in filtered_df.columns:
    fig, ax = plt.subplots()
    sns.countplot(
        data=filtered_df,
        x="Stress_Level",
        ax=ax
    )
    ax.set_title("Distribution of Student Stress Levels")
    st.pyplot(fig)
    plt.close(fig)

# Sleep quality
st.markdown("### 5. Sleep Quality Analysis")

if "Sleep_Quality" in filtered_df.columns:
    fig, ax = plt.subplots()
    sns.countplot(
        data=filtered_df,
        x="Sleep_Quality",
        ax=ax
    )
    ax.set_title("Sleep Quality Distribution")
    st.pyplot(fig)
    plt.close(fig)

# Sleep vs stress
st.markdown("### 6. Sleep Hours vs Stress")

if {"Sleep_Hours", "Stress_Level"}.issubset(filtered_df.columns):
    fig, ax = plt.subplots()
    sns.boxplot(
        data=filtered_df,
        x="Stress_Level",
        y="Sleep_Hours",
        ax=ax
    )
    ax.set_title("Sleep Hours Across Stress Levels")
    st.pyplot(fig)
    plt.close(fig)

# Study hours vs performance
st.markdown("### 7. Study Hours vs Academic Performance")

if {"Study_Hours", "Current_Percentage"}.issubset(filtered_df.columns):
    fig, ax = plt.subplots()
    sns.scatterplot(
        data=filtered_df,
        x="Study_Hours",
        y="Current_Percentage",
        hue="Stress_Level" if "Stress_Level" in filtered_df.columns else None,
        ax=ax
    )
    ax.set_title("Study Hours and Academic Performance")
    st.pyplot(fig)
    plt.close(fig)

# Download filtered data
st.divider()
st.download_button(
    "⬇ Download Filtered CSV",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="neurosense_filtered_data.csv",
    mime="text/csv"
)

st.success("EDA Dashboard Loaded Successfully!")
