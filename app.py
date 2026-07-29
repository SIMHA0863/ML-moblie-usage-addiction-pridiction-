import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import csv
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="📱 Mobile Addiction Predictor",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
ALL_COLS = [
    "Age", "Daily_Usage_Hours", "Sleep_Hours", "Intellectual_Performance",
    "Social_Interactions", "Exercise_Hours", "Anxiety_Level", "Depression_Level",
    "Self_Esteem", "Screen_Time_Before_Bed", "Phone_Checks_Per_Day",
    "Apps_Used_Daily", "Time_on_Social_Media", "Time_on_Gaming",
    "Time_on_Education", "Family_Communication", "Weekend_Usage_Hours",
    "Gender_enc", "Phone_Usage_Purpose_enc",
]

LEVEL_CONFIG = {
    "Low":      {"emoji": "🟢", "color": "#28a745", "bg": "#d4edda", "range": "0 – 3"},
    "Moderate": {"emoji": "🟡", "color": "#ffc107", "bg": "#fff3cd", "range": "3 – 5"},
    "High":     {"emoji": "🟠", "color": "#fd7e14", "bg": "#fde8d8", "range": "5 – 7"},
    "Severe":   {"emoji": "🔴", "color": "#dc3545", "bg": "#f8d7da", "range": "7 – 10"},
}

TIPS = {
    "Low": [
        "✅ Great job! Your phone usage is well within healthy limits.",
        "📚 Keep using your phone for productive purposes like learning.",
        "🏃 Your active lifestyle is helping — keep it up!",
        "😴 Your sleep schedule looks healthy — protect it.",
    ],
    "Moderate": [
        "⏰ Consider setting daily screen time limits on your device.",
        "📵 Try phone-free meals and 30 minutes before bed.",
        "🧘 Add short mindfulness breaks between phone sessions.",
        "👥 Prioritise face-to-face interactions over social media.",
    ],
    "High": [
        "🚨 Your usage is significantly impacting your wellbeing.",
        "📅 Schedule specific phone-free hours every day.",
        "😴 Prioritise sleep — put your phone away 1 hour before bed.",
        "🏋️ Increase physical activity to replace screen time.",
        "👥 Replace some screen time with in-person social activities.",
    ],
    "Severe": [
        "⚠️ Critical addiction level detected — immediate action recommended.",
        "🏥 Consider speaking with a digital wellness counsellor.",
        "📵 Enable app timers and switch to grayscale mode right now.",
        "🤝 Share your goal to reduce usage with a trusted friend or family member.",
        "🔕 Delete or temporarily disable your most-used social apps.",
        "🌿 Start a 7-day digital detox challenge.",
    ],
}

# ─────────────────────────────────────────────
#  LOAD ARTIFACTS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    model    = joblib.load("models/final_rf_model.pkl")
    scaler   = joblib.load("models/scaler.pkl")
    le_g     = joblib.load("models/le_gender.pkl")
    le_p     = joblib.load("models/le_purpose.pkl")
    features = joblib.load("models/selected_features.pkl")
    with open("models/model_metadata.json") as f:
        meta = json.load(f)
    return model, scaler, le_g, le_p, features, meta

model, scaler, le_gender, le_purpose, final_features, meta = load_artifacts()

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def preprocess(inp: dict) -> pd.DataFrame:
    
    df = pd.DataFrame([inp])

    # Encode
    df["Gender_enc"] = le_gender.transform(df["Gender"])
    df["Phone_Usage_Purpose_enc"] = le_purpose.transform(
        df["Phone_Usage_Purpose"]
    )

    df.drop(
        columns=["Gender", "Phone_Usage_Purpose"],
        inplace=True
    )

    # -----------------------------
    # Feature Engineering
    # -----------------------------

    df["Total_Entertainment_Hours"] = (
        df["Time_on_Social_Media"]
        + df["Time_on_Gaming"]
    )

    df["Social_Media_Ratio"] = (
        df["Time_on_Social_Media"]
        /
        (df["Daily_Usage_Hours"] + 1e-6)
    )

    df["Weekend_Weekday_Ratio"] = (
        df["Weekend_Usage_Hours"]
        /
        (df["Daily_Usage_Hours"] + 1e-6)
    )

    df["Checks_Per_Usage_Hour"] = (
        df["Phone_Checks_Per_Day"]
        /
        (df["Daily_Usage_Hours"] + 1e-6)
    )

    df["Mental_Health_Index"] = (
        df["Anxiety_Level"]
        + df["Depression_Level"]
        - df["Self_Esteem"]
    )

    df["Lifestyle_Score"] = (
        df["Sleep_Hours"]
        + df["Exercise_Hours"]
        + df["Social_Interactions"]
    )

    df["Productive_Usage_Ratio"] = (
        df["Time_on_Education"]
        /
        (df["Daily_Usage_Hours"] + 1e-6)
    )

    # -----------------------------
    # Match scaler feature order
    # -----------------------------

    full = pd.DataFrame(
        columns=scaler.feature_names_in_
    )

    for col in scaler.feature_names_in_:

        if col in df.columns:
            full.loc[0, col] = df.loc[0, col]
        else:
            full.loc[0, col] = 0

    full = full.astype(float)

    scaled = pd.DataFrame(
        scaler.transform(full),
        columns=scaler.feature_names_in_
    )

    # NOTE: meta["features"] is alphabetically sorted and does NOT match the
    # order the model was actually trained on. Use final_features
    # (selected_features.pkl) instead, which matches model.feature_names_in_.
    return scaled[final_features]


def get_label(score: float) -> str:
    if score <= 3:   return "Low"
    elif score <= 5: return "Moderate"
    elif score <= 7: return "High"
    else:            return "Severe"


def log_prediction(inp: dict, score: float, label: str):
    os.makedirs("logs", exist_ok=True)
    log_file = "logs/predictions.csv"
    row = {
        **inp,
        "prediction_score": round(score, 2),
        "prediction_label": label,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_header = not os.path.exists(log_file)
    with open(log_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def gauge_chart(score: float, label: str) -> plt.Figure:
    cfg   = LEVEL_CONFIG[label]
    fig, ax = plt.subplots(figsize=(5, 2.8), facecolor="none")
    ax.set_facecolor("none")

    # Background arc segments
    segments = [
        (0,  3,  "#d4edda"),
        (3,  5,  "#fff3cd"),
        (5,  7,  "#fde8d8"),
        (7,  10, "#f8d7da"),
    ]
    for lo, hi, col in segments:
        theta1 = 180 - (lo / 10) * 180
        theta2 = 180 - (hi / 10) * 180
        wedge  = mpatches.Wedge(
            (0.5, 0.1), 0.38, theta2, theta1,
            width=0.12, transform=ax.transAxes,
            facecolor=col, edgecolor="white", linewidth=2,
        )
        ax.add_patch(wedge)

    # Needle
    angle_rad = np.radians(180 - (score / 10) * 180)
    needle_x  = 0.5 + 0.30 * np.cos(angle_rad)
    needle_y  = 0.10 + 0.30 * np.sin(angle_rad)
    ax.annotate(
        "", xy=(needle_x, needle_y), xytext=(0.5, 0.10),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color=cfg["color"],
                        lw=2.5, mutation_scale=15),
    )
    ax.plot(0.5, 0.10, "o", color=cfg["color"],
            markersize=8, transform=ax.transAxes, zorder=5)

    # Score text
    ax.text(0.5, 0.52, f"{score:.1f}/10", ha="center", va="center",
            fontsize=22, fontweight="bold", color=cfg["color"],
            transform=ax.transAxes)
    ax.text(0.5, 0.35, label, ha="center", va="center",
            fontsize=13, color=cfg["color"], transform=ax.transAxes)

    # Labels
    for val, lbl in [(0, "0"), (3, "3"), (5, "5"), (7, "7"), (10, "10")]:
        angle = np.radians(180 - (val / 10) * 180)
        x = 0.5 + 0.44 * np.cos(angle)
        y = 0.10 + 0.44 * np.sin(angle)
        ax.text(x, y, lbl, ha="center", va="center",
                fontsize=8, color="#555", transform=ax.transAxes)

    ax.axis("off")
    return fig


def monitoring_charts(pred_log: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), facecolor="white")

    axes[0].hist(pred_log["prediction_score"], bins=10,
                 color="#4C72B0", edgecolor="white", alpha=0.9)
    axes[0].set_title("Score Distribution", fontweight="bold")
    axes[0].set_xlabel("Addiction Score")
    axes[0].set_ylabel("Count")

    counts = pred_log["prediction_label"].value_counts()
    bar_colors = [LEVEL_CONFIG.get(l, {}).get("color", "#999") for l in counts.index]
    axes[1].bar(counts.index, counts.values, color=bar_colors, edgecolor="white", alpha=0.9)
    axes[1].set_title("Label Counts", fontweight="bold")
    axes[1].set_ylabel("Count")

    scores = pred_log["prediction_score"].reset_index(drop=True)
    axes[2].plot(scores, marker="o", color="#4C72B0", linewidth=2, markersize=5)
    axes[2].axhline(scores.mean(), color="crimson", linestyle="--",
                    linewidth=1.5, label=f"Mean = {scores.mean():.2f}")
    axes[2].set_title("Score Trend", fontweight="bold")
    axes[2].set_xlabel("Prediction #")
    axes[2].set_ylabel("Score")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/smartphone.png", width=64)
    st.title("📱 Addiction Predictor")
    st.divider()

    st.header("🤖 Model Performance")
    c1, c2 = st.columns(2)
    c1.metric("Test R²",  meta["test_r2"])
    c2.metric("Test MAE", meta["test_mae"])
    st.metric("Test RMSE", meta["test_rmse"])

    st.caption(f"🧠 Model : {meta['model']}")
    st.caption(f"📊 Features : {meta['n_features']}")
    st.caption(f"🕐 Trained : {meta['trained_on']}")
    st.divider()

    st.header("📖 How It Works")
    st.markdown("""
1. Fill in your phone usage details across the 3 columns  
2. Click **Predict My Addiction Level**  
3. See your score on a gauge with a colour-coded level  
4. Read personalised recommendations  
5. Every prediction is auto-logged for monitoring  
    """)
    st.divider()

    page = st.radio("🗂️ Navigate", ["🔮 Predict", "📊 Monitoring Dashboard"], label_visibility="collapsed")

# ─────────────────────────────────────────────
#  PAGE 1 — PREDICT
# ─────────────────────────────────────────────
if page == "🔮 Predict":
    st.title("📱 Mobile Usage Addiction Predictor")
    st.markdown("*Fill in your usage patterns below and click **Predict** to see your addiction score (0–10).*")
    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📊 Usage Patterns")
        daily_usage   = st.slider("Daily Usage Hours",          0.0, 16.0, 5.0, 0.5,
                                  help="Total hours you use your phone per day")
        weekend_usage = st.slider("Weekend Usage Hours",        0.0, 20.0, 6.0, 0.5,
                                  help="Hours of phone use on weekend days")
        phone_checks  = st.slider("Phone Checks Per Day",       0,   300,  80,
                                  help="How many times you pick up/check your phone")
        apps_used     = st.slider("Apps Used Daily",            1,   50,   12,
                                  help="Distinct apps opened in a day")
        screen_bed    = st.slider("Screen Time Before Bed (h)", 0.0, 5.0,  1.5, 0.5,
                                  help="Hours on phone within 1 hour of sleeping")

    with col2:
        st.subheader("📱 App Time Breakdown")
        social_media  = st.slider("Time on Social Media (h)",   0.0, 10.0, 2.0, 0.5)
        gaming        = st.slider("Time on Gaming (h)",         0.0, 10.0, 1.0, 0.5)
        education     = st.slider("Time on Education (h)",      0.0, 10.0, 0.5, 0.5)
        purpose       = st.selectbox("Primary Phone Purpose",
                                     ["Browsing", "Education", "Gaming", "Other", "Social Media"])
        gender        = st.selectbox("Gender", ["Female", "Male", "Other"])

    with col3:
        st.subheader("🧠 Lifestyle & Wellbeing")
        age         = st.slider("Age",                           10, 65,  22)
        sleep_hours = st.slider("Sleep Hours Per Night",         2.0, 12.0, 7.0, 0.5)
        exercise    = st.slider("Exercise Hours Per Day",        0.0, 5.0,  0.5, 0.5)
        anxiety     = st.slider("Anxiety Level (1–10)",          1,  10,   5)
        depression  = st.slider("Depression Level (1–10)",       1,  10,   4)
        self_esteem = st.slider("Self Esteem (1–10)",            1,  10,   6)
        social_int  = st.slider("Social Interactions Per Day",   0,  20,   5)
        family_comm = st.slider("Family Communication (h/day)",  0,  10,   2)
        intel_perf  = st.slider("Intellectual Performance (0–100)", 0, 100, 70)

    st.divider()
    predict_btn = st.button("🔮 Predict My Addiction Level",
                            type="primary", use_container_width=True)

    if predict_btn:
        user_input = {
            "Age": age,
            "Daily_Usage_Hours": daily_usage,
            "Sleep_Hours": sleep_hours,
            "Intellectual_Performance": intel_perf,
            "Social_Interactions": social_int,
            "Exercise_Hours": exercise,
            "Anxiety_Level": anxiety,
            "Depression_Level": depression,
            "Self_Esteem": self_esteem,
            "Screen_Time_Before_Bed": screen_bed,
            "Phone_Checks_Per_Day": phone_checks,
            "Apps_Used_Daily": apps_used,
            "Time_on_Social_Media": social_media,
            "Time_on_Gaming": gaming,
            "Time_on_Education": education,
            "Family_Communication": family_comm,
            "Weekend_Usage_Hours": weekend_usage,
            "Gender": gender,
            "Phone_Usage_Purpose": purpose,
        }

        with st.spinner("Running prediction…"):
            X_ready = preprocess(user_input)
            score   = float(np.clip(model.predict(X_ready)[0], 0, 10))
            label   = get_label(score)
            cfg     = LEVEL_CONFIG[label]

        log_prediction(user_input, score, label)

        st.divider()

        # ── Result ──
        left, mid, right = st.columns([1, 2, 1])
        with mid:
            st.markdown(
                f"<div style='text-align:center; background:{cfg['bg']}; "
                f"border-radius:16px; padding:24px; border:2px solid {cfg['color']};'>"
                f"<h1 style='color:{cfg['color']}; margin:0;'>{cfg['emoji']} {score:.1f} / 10</h1>"
                f"<h3 style='color:{cfg['color']}; margin:8px 0 0 0;'>Addiction Level: {label}</h3>"
                f"<p style='color:#555; margin:4px 0 0 0;'>Range: {cfg['range']}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown("")
            fig_gauge = gauge_chart(score, label)
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close()

        st.divider()

        # ── Recommendations ──
        st.subheader("💡 Personalised Recommendations")
        tip_cols = st.columns(2)
        for i, tip in enumerate(TIPS[label]):
            tip_cols[i % 2].info(tip)

        st.divider()

        # ── Engineered feature breakdown ──
        with st.expander("🔍 Engineered Features Used for Prediction"):
            eng_feats = {
                "Total Entertainment Hours": round(social_media + gaming, 2),
                "Social Media Ratio":        round(social_media / (daily_usage + 1e-6), 3),
                "Weekend/Weekday Ratio":     round(weekend_usage / (daily_usage + 1e-6), 3),
                "Checks Per Usage Hour":     round(phone_checks / (daily_usage + 1e-6), 2),
                "Mental Health Index":       round(anxiety + depression - self_esteem, 2),
                "Lifestyle Score":           round(sleep_hours + exercise + social_int, 2),
                "Productive Usage Ratio":    round(education / (daily_usage + 1e-6), 3),
            }
            eng_df = pd.DataFrame(eng_feats.items(), columns=["Feature", "Value"])
            st.dataframe(eng_df, use_container_width=True, hide_index=True)

        with st.expander("📋 Raw Scaled Feature Values Sent to Model"):
            feat_df = X_ready.T.reset_index()
            feat_df.columns = ["Feature", "Scaled Value"]
            feat_df["Scaled Value"] = feat_df["Scaled Value"].round(4)
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
#  PAGE 2 — MONITORING DASHBOARD
# ─────────────────────────────────────────────
else:
    st.title("📊 Prediction Monitoring Dashboard")
    st.markdown("*Live view of all predictions logged by the app.*")
    st.divider()

    log_file = "logs/predictions.csv"

    if not os.path.exists(log_file):
        st.info("No predictions logged yet. Go to **🔮 Predict** and make your first prediction!")
    else:
        pred_log = pd.read_csv(log_file)

        # ── KPI row ──
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Predictions",  len(pred_log))
        k2.metric("Average Score",      round(pred_log["prediction_score"].mean(), 2))
        k3.metric("Max Score",          pred_log["prediction_score"].max())
        k4.metric("Most Common Level",  pred_log["prediction_label"].mode()[0])

        st.divider()

        # ── Charts ──
        st.subheader("📈 Charts")
        fig_mon = monitoring_charts(pred_log)
        st.pyplot(fig_mon, use_container_width=True)
        plt.close()

        st.divider()

        # ── Label breakdown ──
        st.subheader("🏷️ Addiction Level Breakdown")
        lbl_counts = pred_log["prediction_label"].value_counts().reset_index()
        lbl_counts.columns = ["Level", "Count"]
        lbl_counts["Percentage"] = (lbl_counts["Count"] / len(pred_log) * 100).round(1)
        lbl_counts["Colour"] = lbl_counts["Level"].map(
            {k: v["emoji"] for k, v in LEVEL_CONFIG.items()}
        )
        st.dataframe(lbl_counts, use_container_width=True, hide_index=True)

        st.divider()

        # ── Raw log ──
        st.subheader("📋 Full Prediction Log")
        display_cols = ["timestamp", "prediction_score", "prediction_label",
                        "Daily_Usage_Hours", "Anxiety_Level", "Sleep_Hours", "Gender"]
        display_cols = [c for c in display_cols if c in pred_log.columns]
        st.dataframe(pred_log[display_cols].sort_values("timestamp", ascending=False),
                     use_container_width=True, hide_index=True)

        # ── Download ──
        csv_data = pred_log.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Full Log as CSV",
            data=csv_data,
            file_name=f"addiction_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )