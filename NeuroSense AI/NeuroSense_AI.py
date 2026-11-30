import base64
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from backend import load_dataset as read_dataset
from backend import load_models, predict_outcomes


st.set_page_config(
    page_title="NeuroSense AI",
    page_icon="🧠",
    layout="wide",
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "cleaned_student_data.csv"
BANNER_PATH = BASE_DIR / "neurosense_banner.png"


@st.cache_data
def load_dataset(path):
    return read_dataset(path)


@st.cache_resource
def load_available_models():
    return load_models(MODEL_DIR)


def image_to_base64(path):
    with open(path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()


st.markdown(
    """
    <style>
    :root {
        --bg: #080b16;
        --panel: rgba(16, 22, 40, 0.92);
        --panel-2: rgba(20, 28, 51, 0.82);
        --line: rgba(148, 163, 184, 0.14);
        --text: #f8fafc;
        --muted: #9da8bd;
        --cyan: #22d3ee;
        --violet: #8b5cf6;
        --green: #34d399;
    }
    html, body, [class*="css"] { font-family: Inter, "Segoe UI", sans-serif; }
    .stApp {
        background:
            radial-gradient(circle at 82% -10%, rgba(139, 92, 246, 0.18), transparent 30rem),
            radial-gradient(circle at 8% 40%, rgba(34, 211, 238, 0.08), transparent 28rem),
            var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stSidebar"] {
        background: rgba(9, 13, 27, 0.96);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding: 1.25rem 1rem 1.5rem; }
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1480px;
        padding: 1.7rem 2.2rem 3.5rem;
    }
    h1, h2, h3, h4, p, label, small { color: var(--text); }
    [data-testid="stMarkdownContainer"] p { color: var(--muted); }
    [data-testid="stMetric"] {
        min-height: 112px;
        padding: 16px 18px;
        border-radius: 16px;
        background: linear-gradient(145deg, rgba(22, 30, 54, 0.96), rgba(13, 18, 35, 0.96));
        border: 1px solid var(--line);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.16);
    }
    [data-testid="stMetricLabel"] p { color: var(--muted); font-size: 0.82rem; }
    [data-testid="stMetricValue"] { color: var(--text); font-size: 1.55rem; }
    [data-testid="stMetricDelta"] { color: var(--cyan); }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        overflow: hidden;
    }
    [data-testid="stForm"] {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: var(--panel);
        padding: 20px;
    }
    [data-baseweb="radio"] { gap: 8px; }
    [data-testid="stSidebar"] [role="radiogroup"] {
        background: rgba(255,255,255,0.025);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 7px;
    }
    [data-testid="stSidebar"] [role="radio"] {
        border-radius: 9px;
        padding: 9px 10px;
    }
    [data-testid="stSidebar"] [role="radio"][aria-checked="true"] {
        background: linear-gradient(90deg, rgba(34, 211, 238, 0.16), rgba(139, 92, 246, 0.16));
        border: 1px solid rgba(34, 211, 238, 0.18);
    }
    [data-testid="stSidebar"] [role="radio"] > div:first-child { display: none; }
    [data-testid="stSidebar"] [role="radio"] label,
    [data-testid="stSidebar"] [role="radio"] p { color: #ccd5e5; font-size: 0.9rem; }
    .brand {
        display: flex; align-items: center; gap: 11px;
        padding: 12px 10px 18px; margin-bottom: 10px;
    }
    .brand-icon {
        width: 42px; height: 42px; border-radius: 12px;
        display: grid; place-items: center; font-size: 21px;
        background: linear-gradient(135deg, var(--cyan), var(--violet));
        box-shadow: 0 8px 24px rgba(34, 211, 238, 0.16);
    }
    .brand-name { font-weight: 800; font-size: 1.05rem; color: var(--text); }
    .brand-sub { color: #7f8ba3; font-size: 0.67rem; letter-spacing: 0.13em; margin-top: 2px; }
    .topbar {
        display: flex; align-items: flex-end; justify-content: space-between;
        margin: 4px 0 20px;
    }
    .page-title { font-size: 1.72rem; font-weight: 780; letter-spacing: -0.025em; margin: 0; }
    .page-subtitle { color: var(--muted); margin: 5px 0 0; font-size: 0.92rem; }
    .live-status {
        display: inline-flex; align-items: center; gap: 8px;
        color: #a7f3d0; border: 1px solid rgba(52, 211, 153, 0.16);
        background: rgba(52, 211, 153, 0.07); border-radius: 999px;
        padding: 7px 11px; font-size: 0.75rem; font-weight: 700;
    }
    .live-dot {
        width: 7px; height: 7px; border-radius: 50%; background: var(--green);
        box-shadow: 0 0 12px var(--green);
    }
    .section-title {
        display: flex; align-items: center; gap: 9px;
        font-size: 1rem; font-weight: 750; color: var(--text); margin: 18px 0 10px;
    }
    .section-title:before {
        content: ""; width: 3px; height: 17px; border-radius: 99px;
        background: linear-gradient(var(--cyan), var(--violet));
    }
    .result-card {
        border: 1px solid var(--line); border-radius: 16px;
        background: linear-gradient(145deg, rgba(22, 30, 54, 0.96), rgba(12, 18, 34, 0.96));
        padding: 18px; min-height: 130px;
    }
    .result-label { color: var(--muted); font-size: 0.78rem; }
    .result-value { color: var(--text); font-size: 1.55rem; font-weight: 800; margin-top: 8px; }
    .result-note { color: #7f8ba3; font-size: 0.72rem; margin-top: 7px; }
    div.stButton > button, div[data-testid="stDownloadButton"] > button {
        width: 100%; min-height: 48px; border: 0; border-radius: 11px;
        color: white; font-weight: 750;
        background: linear-gradient(90deg, #0891b2, #7c3aed);
        box-shadow: 0 10px 24px rgba(124, 58, 237, 0.16);
        transition: 0.18s ease;
    }
    div.stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover {
        filter: brightness(1.12); transform: translateY(-1px); color: white;
    }
    .stSlider [data-baseweb="slider"] { padding-top: 4px; }
    .stCaptionContainer { color: #7f8ba3; }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="brand">
        <div class="brand-icon">NS</div>
        <div>
            <div class="brand-name">NeuroSense AI</div>
            <div class="brand-sub">STUDENT WELLNESS</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


if BANNER_PATH.exists():
    banner = image_to_base64(BANNER_PATH)
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image:
                linear-gradient(rgba(8, 11, 22, 0.88), rgba(8, 11, 22, 0.96)),
                url("data:image/png;base64,{banner}");
            background-size: cover;
            background-position: right 8%;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title, subtitle):
    st.markdown(
        f"""
        <div class="topbar">
            <div>
                <h1 class="page-title">{title}</h1>
                <p class="page-subtitle">{subtitle}</p>
            </div>
            <div class="live-status"><span class="live-dot"></span> SYSTEM READY</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_prediction(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.1f}"
    return str(value)


NAV_ITEMS = ["Live Prediction", "Model Insights", "Student Comparison", "Data Explorer"]
page = st.sidebar.radio("Navigation", NAV_ITEMS, label_visibility="collapsed")

st.sidebar.markdown(
    """
    <div style="margin-top:24px;padding:12px;border-radius:12px;border:1px solid rgba(148,163,184,.12);background:rgba(255,255,255,.025)">
        <div style="color:#7f8ba3;font-size:.68rem;letter-spacing:.08em">DATA SOURCE</div>
        <div style="color:#cbd5e1;font-size:.78rem;margin-top:5px">cleaned_student_data.csv</div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    models = load_available_models()
except Exception as exc:
    st.error(f"Unable to load saved models: {exc}")
    st.stop()

if not {"stress", "sleep"}.issubset(models):
    st.error("Prediction models are missing. Run `python train_models.py` first.")
    st.stop()


df = load_dataset(DATA_PATH)


if page == "Live Prediction":
    render_header("Student Wellness Console", "Analyze lifestyle inputs and estimate academic and wellbeing outcomes.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Student Records", f"{len(df):,}")
    k2.metric("Average Sleep", f"{df['Sleep_Hours'].mean():.1f} hrs")
    k3.metric("Average Study", f"{df['Study_Hours'].mean():.1f} hrs")
    k4.metric("Average Attendance", f"{df['Attendance'].mean():.1f}%")

    st.markdown('<div class="section-title">Student profile</div>', unsafe_allow_html=True)
    with st.form("student_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", 16, 60, int(df["Age"].median()))
            gender = st.selectbox("Gender", sorted(df["Gender"].dropna().unique()))
            sleep_hours = st.slider("Sleep hours", 0.0, 24.0, float(df["Sleep_Hours"].median()), 0.5)
        with col2:
            study_hours = st.slider("Study hours", 0.0, 24.0, float(df["Study_Hours"].median()), 0.5)
            screen_time = st.slider("Screen time", 0.0, 24.0, float(df["Screen_Time"].median()), 0.5)
            physical_activity = st.slider("Physical activity", 0.0, 24.0, float(df["Physical_Activity"].median()), 0.5)
        with col3:
            attendance = st.slider("Attendance", 0.0, 100.0, float(df["Attendance"].median()), 1.0)
            previous_percentage = st.slider("Previous score", 0.0, 100.0, float(df["Previous_Percentage"].median()), 1.0)
            caffeine_intake = st.slider("Caffeine cups", 0.0, 20.0, float(df["Caffeine_Intake"].median()), 0.5)

        submitted = st.form_submit_button("Run AI Prediction")

    input_values = {
        "Age": age,
        "Gender": gender,
        "Sleep_Hours": sleep_hours,
        "Study_Hours": study_hours,
        "Screen_Time": screen_time,
        "Physical_Activity": physical_activity,
        "Attendance": attendance,
        "Previous_Percentage": previous_percentage,
        "Caffeine_Intake": caffeine_intake,
    }

    if submitted:
        predictions = predict_outcomes(models, input_values)
        st.markdown('<div class="section-title">Prediction results</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        cards = [
            (r1, "Predicted stress", format_prediction(predictions.get("stress", "Not available")), "Stress classification"),
            (r2, "Predicted sleep quality", format_prediction(predictions.get("sleep", "Not available")), "Sleep classification"),
            (r3, "Academic outcome", f"{np.clip(float(predictions['academic']), 0, 100):.1f}%" if "academic" in predictions else "Not trained", "Estimated current score"),
        ]
        for column, label, value, note in cards:
            column.markdown(
                f'<div class="result-card"><div class="result-label">{label}</div>'
                f'<div class="result-value">{value}</div><div class="result-note">{note}</div></div>',
                unsafe_allow_html=True,
            )
        st.caption("Results are data-driven estimates and are not clinical or medical assessments.")


elif page == "Model Insights":
    render_header("Model Intelligence", "Evaluate model performance and identify patterns across the student dataset.")

    insight_items = [
        ("stress", "Stress model"),
        ("sleep", "Sleep model"),
        ("academic", "Academic model (Linear Regression)"),
    ]
    available = [(name, title) for name, title in insight_items if name in models]
    model_columns = st.columns(len(available))
    for index, (name, title) in enumerate(available):
        accuracy = models[name].get("accuracy")
        if name == "academic":
            value = f"{float(accuracy) * 100:.2f}% R²" if accuracy is not None else "Regression"
        elif accuracy is not None:
            value = f"{float(accuracy) * 100:.2f}%"
        else:
            value = "Ready"
        model_columns[index].metric(title, value)

    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown('<div class="section-title">Stress distribution</div>', unsafe_allow_html=True)
        counts = df["Stress_Level"].value_counts()
        fig, ax = plt.subplots(figsize=(7, 4), facecolor="#101628")
        ax.set_facecolor("#101628")
        bars = ax.bar(counts.index, counts.values, color=["#22d3ee", "#8b5cf6", "#f472b6"][:len(counts)])
        ax.tick_params(colors="#a7b0c2")
        ax.set_ylabel("Students", color="#a7b0c2")
        ax.grid(axis="y", color="#ffffff", alpha=0.08)
        for spine in ax.spines.values():
            spine.set_visible(False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart2:
        st.markdown('<div class="section-title">Sleep quality</div>', unsafe_allow_html=True)
        counts = df["Sleep_Quality"].value_counts()
        fig, ax = plt.subplots(figsize=(7, 4), facecolor="#101628")
        ax.set_facecolor("#101628")
        ax.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#22d3ee", "#8b5cf6", "#34d399", "#f472b6"],
            textprops={"color": "#dbe3ef"},
            wedgeprops={"edgecolor": "#101628", "linewidth": 2},
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown('<div class="section-title">Correlation overview</div>', unsafe_allow_html=True)
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr()
        correlation_values = corr.where(
            np.triu(np.ones(corr.shape), k=1).astype(bool)
        ).stack()
        correlation_counts = pd.Series({
            "Positive": (correlation_values > 0.1).sum(),
            "Negative": (correlation_values < -0.1).sum(),
            "Weak": (correlation_values.abs() <= 0.1).sum(),
        })

        fig, ax = plt.subplots(figsize=(8, 5), facecolor="#101628")
        ax.set_facecolor("#101628")
        ax.pie(
            correlation_counts.values,
            labels=correlation_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#22d3ee", "#f472b6", "#8b5cf6"],
            textprops={"color": "#dbe3ef"},
            wedgeprops={"edgecolor": "#101628", "linewidth": 2},
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


elif page == "Student Comparison":
    render_header("Student Comparison", "Compare behavioral and academic indicators across two student profiles.")
    df = load_dataset(DATA_PATH)

    student_ids = df["Student_ID"].dropna().unique()
    c1, c2 = st.columns(2)
    student_a = c1.selectbox("Student A", student_ids, index=0)
    student_b = c2.selectbox("Student B", student_ids, index=1 if len(student_ids) > 1 else 0)

    if student_a == student_b:
        st.warning("Choose two different students for a meaningful comparison.")
    else:
        row_a = df[df["Student_ID"] == student_a].iloc[0]
        row_b = df[df["Student_ID"] == student_b].iloc[0]
        metrics = [
            "Sleep_Hours", "Study_Hours", "Screen_Time",
            "Physical_Activity", "Attendance",
            "Previous_Percentage", "Current_Percentage",
        ]
        comparison = pd.DataFrame({
            "Metric": metrics,
            student_a: [row_a[m] for m in metrics],
            student_b: [row_b[m] for m in metrics],
        })
        st.markdown('<div class="section-title">Profile metrics</div>', unsafe_allow_html=True)
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        chart_data = comparison.set_index("Metric")
        fig, ax = plt.subplots(figsize=(11, 5), facecolor="#101628")
        ax.set_facecolor("#101628")
        chart_data.plot(kind="bar", ax=ax, color=["#22d3ee", "#8b5cf6"], width=0.72)
        ax.tick_params(colors="#a7b0c2")
        ax.set_ylabel("Value", color="#a7b0c2")
        ax.grid(axis="y", color="#ffffff", alpha=0.08)
        for spine in ax.spines.values():
            spine.set_visible(False)
        legend = ax.legend(frameon=False)
        for text in legend.get_texts():
            text.set_color("#dbe3ef")
        plt.xticks(rotation=30, ha="right")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


else:
    render_header("Data Explorer", "Discover relationships, inspect records, and export the student dataset.")
    df = load_dataset(DATA_PATH)

    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown('<div class="section-title">Study vs academic performance</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7, 5), facecolor="#101628")
        ax.set_facecolor("#101628")
        sns.scatterplot(
            data=df, x="Study_Hours", y="Current_Percentage",
            hue="Stress_Level", palette="cool", ax=ax,
        )
        ax.tick_params(colors="#a7b0c2")
        ax.set_xlabel("Study hours", color="#a7b0c2")
        ax.set_ylabel("Current score", color="#a7b0c2")
        legend = ax.legend(frameon=False)
        for text in legend.get_texts():
            text.set_color("#dbe3ef")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart2:
        st.markdown('<div class="section-title">Sleep hours distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7, 5), facecolor="#101628")
        ax.set_facecolor("#101628")
        sns.histplot(df["Sleep_Hours"].dropna(), bins=15, kde=True, color="#8b5cf6", ax=ax)
        ax.tick_params(colors="#a7b0c2")
        ax.set_xlabel("Sleep hours", color="#a7b0c2")
        ax.set_ylabel("Students", color="#a7b0c2")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown('<div class="section-title">Dataset records</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned dataset",
        csv,
        "neurosense_student_data.csv",
        "text/csv",
    )
