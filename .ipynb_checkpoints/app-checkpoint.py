import streamlit as st
import joblib
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime
import time
import base64

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="📰 Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Background Image
# -----------------------------
def get_base64(file):
    with open(file, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg = get_base64("images/background.jpg")

# -----------------------------
# CSS
# -----------------------------
st.markdown(f"""
<style>

/* Background */
/* ===========================
   Background
=========================== */

.stApp {{
    background-image: url("data:image/jpg;base64,{bg}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}

/* Dark Overlay */
.stApp::before {{
    content:"";
    position:fixed;
    inset:0;
    background:rgba(0,0,0,.35);
    z-index:-2;
}}

/* AI Floating Network */
.stApp::after {{
    content:"";
    position:fixed;
    inset:0;
    pointer-events:none;
    z-index:-1;

    background-image:
        radial-gradient(circle, rgba(0,229,255,.9) 2px, transparent 3px),
        radial-gradient(circle, rgba(255,255,255,.7) 2px, transparent 3px),
        linear-gradient(rgba(0,229,255,.12) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,229,255,.12) 1px, transparent 1px);

    background-size:
        140px 140px,
        180px 180px,
        60px 60px,
        60px 60px;

    animation:networkMove 18s linear infinite;
}}

@keyframes networkMove {{

0% {{
background-position:
0 0,
0 0,
0 0,
0 0;
}}

50% {{
background-position:
80px -100px,
-60px -120px,
0 -40px,
-40px 0;
}}

100% {{
background-position:
160px -220px,
-120px -240px,
0 -80px,
-80px 0;
}}

}}

/* Title */

h1 {{
color:white;
text-align:center;
font-size:55px;
font-weight:800;
text-shadow:
0 0 10px #00E5FF,
0 0 25px #00E5FF,
0 0 45px #2979FF;
}}

h2,h3 {{
color:#FFD54F;
}}


/* Metrics */
div[data-testid="stMetric"] {{
    background:rgba(255,255,255,.08);
    backdrop-filter:blur(14px);
    padding:18px;
    border-radius:18px;
    border:1px solid rgba(255,255,255,.12);
}}

/* Text Area */
textarea {{
    background:rgba(255,255,255,.08)!important;
    color:white!important;
    border-radius:16px!important;
    border:1px solid rgba(255,255,255,.15)!important;
}}

/* Button */
.stButton>button {{
background:linear-gradient(90deg,#00E5FF,#2979FF);
border:none;
border-radius:40px;
height:58px;
font-size:20px;
font-weight:bold;
color:white;
transition:0.4s;
}}

.stButton>button:hover {{
transform:scale(1.05);
box-shadow:
0 0 15px #00E5FF,
0 0 35px #00E5FF,
0 0 60px #2979FF;
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background:rgba(15,23,42,.95);
}}

footer {{
    visibility:hidden;
}}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load ML Model
# -----------------------------
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")
# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.markdown(
    "<h2 style='text-align:center;color:#00E5FF;'>📰 Fake News AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.write("### 🤖 AI + NLP + Machine Learning")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "📂 Navigation",
    ["🏠 Home", "📊 Dashboard", "ℹ️ About"]
)

st.sidebar.markdown("---")
st.sidebar.success("✅ Model Loaded Successfully")

# -----------------------------
# Session State
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "🏠 Home":
    st.markdown("""
<h1 style="
    text-align:center;
    color:white;
    font-size:52px;
    font-weight:700;
    text-shadow:0 0 12px rgba(255,0,0,0.8);
">
📰 Fake News Detection System
</h1>
""", unsafe_allow_html=True)
   

    st.markdown("""
    <h4 style='text-align:center;color:#FFD54F;'>
    Detect whether a news article is
    <span style='color:#00E676;'><b>REAL</b></span>
    or
    <span style='color:#FF4B4B;'><b>FAKE</b></span>
    using Artificial Intelligence, NLP & Machine Learning.
    </h4>
    """, unsafe_allow_html=True)

    news = st.text_area(
        "📝 Enter News Article",
        height=250,
        placeholder="Paste your news article here..."
    )

    if st.button("🔍 Analyze News"):

        if news.strip() == "":
            st.warning("⚠ Please enter some news text.")

        else:

            with st.spinner("Analyzing Article..."):
                time.sleep(2)

            vector = vectorizer.transform([news])

            prediction = model.predict(vector)[0]

            probability = model.predict_proba(vector)[0]

            confidence = max(probability) * 100

            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 1:
                    st.success("✅ REAL NEWS")
                else:
                    st.error("❌ FAKE NEWS")

                st.metric("🎯 Confidence", f"{confidence:.2f}%")

                st.progress(int(confidence))

            with col2:

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=confidence,
                    title={"text": "Confidence Score"},
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "cyan"},
                        "steps": [
                            {"range": [0, 40], "color": "red"},
                            {"range": [40, 70], "color": "orange"},
                            {"range": [70, 100], "color": "green"},
                        ],
                    },
                ))

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="white"),
                    height=350,
                )

                st.plotly_chart(fig, use_container_width=True)

            st.subheader("📊 Prediction Probability")

            pie = go.Figure(
                data=[
                    go.Pie(
                        labels=["Fake News", "Real News"],
                        values=[
                            probability[0] * 100,
                            probability[1] * 100,
                        ],
                        hole=0.60,
                        marker=dict(
                            colors=["#FF4B4B", "#00E676"]
                        ),
                        textinfo="label+percent",
                    )
                ]
            )

            pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
            )

            st.plotly_chart(pie, use_container_width=True)

            words = len(news.split())
            chars = len(news)
            lines = len(news.splitlines())
            read = max(1, round(words / 200))

            st.subheader("📈 Article Statistics")

            a, b, c, d = st.columns(4)

            a.metric("📝 Words", words)
            b.metric("🔤 Characters", chars)
            c.metric("📄 Lines", lines)
            d.metric("⏱ Reading Time", f"{read} min")

            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Prediction": "Real" if prediction == 1 else "Fake",
                "Confidence": round(confidence, 2),
            })

            st.balloons()
            # ======================================================
# DASHBOARD
# ======================================================

elif page == "📊 Dashboard":

    st.title("📊 Analytics Dashboard")

    total = len(st.session_state.history)

    real = sum(
        1 for x in st.session_state.history
        if x["Prediction"] == "Real"
    )

    fake = sum(
        1 for x in st.session_state.history
        if x["Prediction"] == "Fake"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("📑 Total Predictions", total)
    c2.metric("✅ Real News", real)
    c3.metric("❌ Fake News", fake)

    st.markdown("---")

    if total > 0:

        history = pd.DataFrame(st.session_state.history)

        # Bar Chart
        chart = history["Prediction"].value_counts()

        fig = go.Figure()

        fig.add_bar(
            x=chart.index,
            y=chart.values,
            text=chart.values,
            textposition="outside",
            marker_color=["#00E676", "#FF4B4B"]
        )

        fig.update_layout(
            title="Prediction Distribution",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("🕒 Prediction History")

        st.dataframe(
            history,
            use_container_width=True
        )

        csv = history.to_csv(index=False).encode()

        st.download_button(
            "📥 Download History",
            csv,
            "prediction_history.csv",
            "text/csv"
        )

    else:
        st.info("No predictions made yet.")

# ======================================================
# ABOUT
# ======================================================

elif page == "ℹ️ About":

    st.title("👨‍💻 About This Project")

    st.markdown("""
## 📰 Fake News Detection System

This application detects whether a news article is **REAL** or **FAKE** using **Natural Language Processing (NLP)** and **Machine Learning**.

---

### 🧠 Machine Learning Model
- Passive Aggressive Classifier

### 📖 NLP Technique
- TF-IDF Vectorizer

### ⚙️ Technologies Used
- Python
- Streamlit
- Scikit-learn
- Plotly
- Pandas
- Joblib

---

### 🚀 Features

✅ Real-time Prediction

✅ Confidence Score

✅ Interactive Gauge Chart

✅ Probability Pie Chart

✅ Analytics Dashboard

✅ Prediction History

✅ Download CSV Report

---

### 👨‍💻 Developer

**Ajay Yadav**

B.Tech Computer Science Engineering

AI • Machine Learning • NLP • Python
""")

# ======================================================
# FOOTER
# ======================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:20px;">

<h4 style="color:#00E5FF;">
📰 Fake News Detection System
</h4>

<p style="color:white;">
Built with ❤️ using Python • Streamlit • NLP • Machine Learning
</p>

<p style="color:gray;">
© 2026 Ajay Yadav
</p>

</div>
""", unsafe_allow_html=True)