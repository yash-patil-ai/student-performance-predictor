# ============================================================
#   AI Student Performance Predictor — Neural Network
#   Developed by: Yash Patil
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor | ANN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@400;500;600;700&family=Fira+Code:wght@400;500&display=swap');

html, body, [class*="css"], [class*="st-"] {
    font-family: 'Rajdhani', sans-serif !important;
}

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

.stApp {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 25%, #1a0a2e 50%, #0d1b2a 75%, #0a0a1a 100%);
    background-size: 400% 400%;
    animation: gradShift 12s ease infinite;
    min-height: 100vh;
}

@keyframes gradShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        linear-gradient(rgba(120,0,255,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(120,0,255,0.04) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

.block-container {
    padding: 2rem 2.5rem !important;
    position: relative;
    z-index: 1;
}

[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(120,0,255,0.1) 0%, rgba(0,200,255,0.08) 100%);
    border: 1px solid rgba(120,0,255,0.3);
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 0 20px rgba(120,0,255,0.15), inset 0 1px 0 rgba(255,255,255,0.05);
    position: relative;
    overflow: hidden;
}

[data-testid="metric-container"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #7800ff, #00c8ff, transparent);
}

[data-testid="metric-container"] label {
    font-family: 'Fira Code', monospace !important;
    font-size: 10px !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: rgba(120,0,255,0.8) !important;
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Orbitron', monospace !important;
    font-size: 26px !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    text-shadow: 0 0 20px rgba(120,0,255,0.6);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080818 0%, #0d0d2b 50%, #080818 100%) !important;
    border-right: 1px solid rgba(120,0,255,0.25);
    box-shadow: 4px 0 30px rgba(0,0,0,0.5);
}

[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] label {
    font-family: 'Fira Code', monospace !important;
    font-size: 12px !important;
    color: rgba(120,0,255,0.9) !important;
    letter-spacing: 0.5px;
}

.stButton > button {
    background: linear-gradient(135deg, #7800ff 0%, #00c8ff 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 1px;
    padding: 12px 28px !important;
    width: 100% !important;
    text-transform: uppercase;
    box-shadow: 0 0 25px rgba(120,0,255,0.5), 0 0 50px rgba(0,200,255,0.2);
    transition: all 0.3s ease !important;
}

.stButton > button:hover {
    box-shadow: 0 0 45px rgba(120,0,255,0.8), 0 0 80px rgba(0,200,255,0.4) !important;
    transform: translateY(-2px);
}

.result-pass {
    background: linear-gradient(135deg, rgba(0,255,120,0.1) 0%, rgba(0,200,80,0.05) 100%);
    border: 1px solid rgba(0,255,120,0.4);
    border-radius: 16px;
    padding: 24px 28px;
    margin-top: 16px;
    box-shadow: 0 0 35px rgba(0,255,120,0.2);
    position: relative;
    overflow: hidden;
}

.result-pass::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00ff78, transparent);
}

.result-fail {
    background: linear-gradient(135deg, rgba(255,60,60,0.1) 0%, rgba(200,0,50,0.05) 100%);
    border: 1px solid rgba(255,60,60,0.4);
    border-radius: 16px;
    padding: 24px 28px;
    margin-top: 16px;
    box-shadow: 0 0 35px rgba(255,60,60,0.2);
    position: relative;
    overflow: hidden;
}

.result-fail::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #ff3c3c, transparent);
}

.result-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 6px;
    letter-spacing: 1px;
}

.result-desc {
    font-family: 'Fira Code', monospace;
    font-size: 13px;
    margin-top: 4px;
    opacity: 0.85;
}

.section-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 11px;
    font-weight: 700;
    color: rgba(120,0,255,0.9);
    text-transform: uppercase;
    letter-spacing: 3px;
    margin-bottom: 14px;
    margin-top: 8px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(120,0,255,0.2);
    position: relative;
}

.section-title::after {
    content: '';
    position: absolute;
    bottom: -1px; left: 0;
    width: 60px; height: 1px;
    background: linear-gradient(90deg, #7800ff, transparent);
}

.page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 28px;
    padding-bottom: 24px;
    border-bottom: 1px solid rgba(120,0,255,0.2);
    position: relative;
}

.page-header::after {
    content: '';
    position: absolute;
    bottom: -1px; left: 0;
    width: 220px; height: 1px;
    background: linear-gradient(90deg, #7800ff, #00c8ff, transparent);
}

.page-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 25px;
    font-weight: 900;
    color: #ffffff;
    line-height: 1.35;
    text-shadow: 0 0 30px rgba(120,0,255,0.6), 0 0 60px rgba(0,200,255,0.3);
    letter-spacing: 1px;
}

.page-subtitle {
    font-family: 'Fira Code', monospace;
    font-size: 12px;
    color: rgba(120,0,255,0.7);
    margin-top: 6px;
    letter-spacing: 1px;
}

.status-badge {
    background: linear-gradient(135deg, rgba(120,0,255,0.2), rgba(0,200,255,0.08));
    color: #00c8ff;
    border: 1px solid rgba(120,0,255,0.5);
    border-radius: 20px;
    font-family: 'Fira Code', monospace;
    font-size: 11px;
    font-weight: 500;
    padding: 6px 14px;
    display: inline-block;
    box-shadow: 0 0 20px rgba(120,0,255,0.3);
    letter-spacing: 1px;
    animation: pulse-badge 2s ease-in-out infinite;
}

@keyframes pulse-badge {
    0%, 100% { box-shadow: 0 0 20px rgba(120,0,255,0.3); }
    50%       { box-shadow: 0 0 35px rgba(120,0,255,0.65); }
}

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(120,0,255,0.05);
    border: 1px solid rgba(120,0,255,0.15);
    padding: 6px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 14px;
    font-weight: 600;
    padding: 8px 20px;
    color: rgba(120,0,255,0.7);
    letter-spacing: 0.5px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(120,0,255,0.25), rgba(0,200,255,0.15)) !important;
    color: #ffffff !important;
    border: 1px solid rgba(120,0,255,0.4) !important;
    box-shadow: 0 0 18px rgba(120,0,255,0.3) !important;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    border: 1px solid rgba(120,0,255,0.2) !important;
    overflow: hidden;
    box-shadow: 0 0 20px rgba(0,0,0,0.4);
}

::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.2); }
::-webkit-scrollbar-thumb {
    background: linear-gradient(#7800ff, #00c8ff);
    border-radius: 2px;
}

.footer {
    margin-top: 50px;
    padding-top: 20px;
    border-top: 1px solid rgba(120,0,255,0.2);
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: relative;
}

.footer::before {
    content: '';
    position: absolute;
    top: -1px; left: 0;
    width: 160px; height: 1px;
    background: linear-gradient(90deg, #7800ff, #00c8ff, transparent);
}

.footer-note {
    font-family: 'Fira Code', monospace;
    font-size: 11px;
    color: rgba(120,0,255,0.4);
    letter-spacing: 0.5px;
}

.footer-author {
    font-family: 'Orbitron', monospace;
    font-size: 13px;
    font-weight: 700;
    background: linear-gradient(90deg, #7800ff, #00c8ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: 3px;
    filter: drop-shadow(0 0 10px rgba(120,0,255,0.6));
}

p, span, div, label { color: rgba(255,255,255,0.85); }
.stMarkdown p       { color: rgba(255,255,255,0.75); }
</style>
""", unsafe_allow_html=True)


# ── Chart defaults ───────────────────────────────────────────
PAPER_BG     = "rgba(0,0,0,0)"
GRID_COLOR   = "rgba(120,0,255,0.1)"
TICK_COLOR   = "rgba(120,0,255,0.6)"
FONT_FAM     = "Rajdhani"
CHART_COLORS = ["#7800ff","#00c8ff","#00ff78","#ff6b35","#ff3c8e","#ffd700"]

def base_layout(height=300, **kw):
    return dict(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PAPER_BG,
        margin=dict(t=20, b=20, l=10, r=10),
        height=height,
        font=dict(family=FONT_FAM, color=TICK_COLOR),
        **kw
    )


# ── Dataset ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.DataFrame({
        "name": [
            "Aditya R.","Sneha M.","Rahul P.","Pooja K.","Arjun D.",
            "Riya S.","Kiran T.","Manu V.","Divya N.","Saurab G.",
            "Neha B.","Vikas J.","Ananya C.","Rohit M.","Priya L.",
            "Sameer K.","Tanya S.","Dev P.","Meera R.","Suresh N."
        ],
        "attendance":      [88,55,91,42,78,62,95,48,83,70,86,50,93,60,80,45,88,58,76,65],
        "internal_marks":  [72,40,85,33,68,55,90,38,76,62,78,44,88,52,74,36,80,48,70,58],
        "assignment_score":[80,45,88,39,72,50,92,42,79,65,74,48,90,55,70,40,83,52,68,60],
        "quiz_score":      [75,38,82,30,65,48,88,35,70,58,71,40,85,50,68,32,77,45,63,55],
        "final_result": [
            "Pass","Fail","Pass","Fail","Pass","Fail","Pass","Fail","Pass","Pass",
            "Pass","Fail","Pass","Fail","Pass","Fail","Pass","Fail","Pass","Pass"
        ]
    })


# ── Train ANN ────────────────────────────────────────────────
@st.cache_resource
def train_ann(df):
    dm = df.copy()
    dm["label"] = dm["final_result"].map({"Pass":1,"Fail":0})
    X = dm[["attendance","internal_marks","assignment_score","quiz_score"]]
    y = dm["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    Xtr_s  = scaler.fit_transform(Xtr)
    Xte_s  = scaler.transform(Xte)

    ann = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        max_iter=1000,
        random_state=42,
        learning_rate_init=0.01,
    )
    ann.fit(Xtr_s, ytr)
    acc = accuracy_score(yte, ann.predict(Xte_s))
    return ann, scaler, acc, Xte_s, yte


df         = load_data()
ann_model, scaler, ann_accuracy, X_test_s, y_test = train_ann(df)
pass_count = (df["final_result"] == "Pass").sum()
fail_count = (df["final_result"] == "Fail").sum()
pass_rate  = round(pass_count / len(df) * 100)


# ── Page Header ──────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <div>
    <div class="page-title">🧠 Student Performance<br>&nbsp;&nbsp;&nbsp;&nbsp;Predictor</div>
    <div class="page-subtitle">// Powered by Artificial Neural Network (ANN)</div>
  </div>
  <span class="status-badge">● ANN ONLINE</span>
</div>
""", unsafe_allow_html=True)


# ── Metric Cards ─────────────────────────────────────────────
c1,c2,c3,c4 = st.columns(4)
with c1: st.metric("ANN Accuracy",   f"{round(ann_accuracy*100,1)}%")
with c2: st.metric("Total Students", len(df))
with c3: st.metric("Pass Rate",      f"{pass_rate}%")
with c4: st.metric("ANN Layers",     "2 Hidden")

st.markdown("<br>", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 10px;">
      <div style="font-family:'Orbitron',monospace;font-size:15px;font-weight:900;
        color:#7800ff;text-shadow:0 0 20px rgba(120,0,255,0.7);letter-spacing:2px;">
        🧠 ANN INPUT
      </div>
      <div style="font-family:'Fira Code',monospace;font-size:10px;
        color:rgba(120,0,255,0.6);margin-top:4px;letter-spacing:1px;">
        // feed the neural network
      </div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(120,0,255,0.2);margin:8px 0 20px;">
    """, unsafe_allow_html=True)

    attendance = st.slider("📅  ATTENDANCE (%)",   0, 100, 75)
    internal   = st.slider("📝  INTERNAL MARKS",   0, 100, 65)
    assignment = st.slider("📋  ASSIGNMENT SCORE", 0, 100, 70)
    quiz       = st.slider("⚡  QUIZ SCORE",       0, 100, 60)

    avg_score = round((internal + assignment + quiz) / 3)
    overall   = round((attendance + internal + assignment + quiz) / 4)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(120,0,255,0.08),rgba(0,200,255,0.05));
      border:1px solid rgba(120,0,255,0.25);border-radius:12px;padding:16px 18px;">
      <div style="font-family:'Orbitron',monospace;font-size:9px;font-weight:700;
        color:rgba(120,0,255,0.7);text-transform:uppercase;letter-spacing:2px;
        margin-bottom:12px;">// Input Summary</div>
      <div style="display:flex;justify-content:space-between;
        font-family:'Fira Code',monospace;font-size:13px;margin-bottom:8px;">
        <span style="color:rgba(255,255,255,0.5);">Academic Avg</span>
        <span style="color:#7800ff;font-weight:700;
          text-shadow:0 0 10px rgba(120,0,255,0.5);">{avg_score}</span>
      </div>
      <div style="display:flex;justify-content:space-between;
        font-family:'Fira Code',monospace;font-size:13px;">
        <span style="color:rgba(255,255,255,0.5);">Overall Score</span>
        <span style="color:#00c8ff;font-weight:700;
          text-shadow:0 0 10px rgba(0,200,255,0.5);">{overall}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🧠 RUN ANN PREDICTION")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Fira Code',monospace;font-size:10px;
      color:rgba(120,0,255,0.35);line-height:1.8;text-align:center;letter-spacing:0.5px;">
      // ANN supports faculty judgment<br>// not a replacement
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;">
      <div style="font-family:'Orbitron',monospace;font-size:11px;font-weight:700;
        background:linear-gradient(90deg,#7800ff,#00c8ff);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
        background-clip:text;letter-spacing:3px;
        filter:drop-shadow(0 0 8px rgba(120,0,255,0.5));">
        YASH PATIL
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── ANN Prediction ───────────────────────────────────────────
input_arr   = np.array([[attendance, internal, assignment, quiz]])
input_scaled = scaler.transform(input_arr)
ann_prob     = ann_model.predict_proba(input_scaled)[0][1]
ann_pred     = ann_model.predict(input_scaled)[0]
ann_conf     = round(ann_prob * 100)

if predict_clicked:
    if ann_pred == 1:
        bar_pct = ann_conf
        st.markdown(f"""
        <div class="result-pass">
          <div style="font-family:'Fira Code',monospace;font-size:10px;
            color:rgba(0,255,120,0.5);letter-spacing:2px;margin-bottom:6px;">
            // NEURAL NETWORK OUTPUT</div>
          <div class="result-title" style="color:#00ff78;">🎉 LIKELY TO PASS</div>
          <div class="result-desc" style="color:rgba(0,255,120,0.85);">
            ANN Confidence: <strong>{ann_conf}%</strong> — Strong performance indicators detected.
            <br>Input vector: [{attendance}, {internal}, {assignment}, {quiz}]
          </div>
          <div style="margin-top:14px;height:8px;background:rgba(0,255,120,0.1);
            border-radius:4px;overflow:hidden;">
            <div style="width:{bar_pct}%;height:100%;
              background:linear-gradient(90deg,#00ff78,#00c8ff);
              border-radius:4px;box-shadow:0 0 12px rgba(0,255,120,0.6);"></div>
          </div>
          <div style="font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(0,255,120,0.5);margin-top:6px;text-align:right;">
            {bar_pct}% pass probability</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        risk_pct = 100 - ann_conf
        st.markdown(f"""
        <div class="result-fail">
          <div style="font-family:'Fira Code',monospace;font-size:10px;
            color:rgba(255,60,60,0.5);letter-spacing:2px;margin-bottom:6px;">
            // NEURAL NETWORK OUTPUT</div>
          <div class="result-title" style="color:#ff3c3c;">⚠️ AT RISK — INTERVENE</div>
          <div class="result-desc" style="color:rgba(255,60,60,0.85);">
            Risk Level: <strong>{risk_pct}%</strong> — Early faculty intervention required.
            <br>Input vector: [{attendance}, {internal}, {assignment}, {quiz}]
          </div>
          <div style="margin-top:14px;height:8px;background:rgba(255,60,60,0.1);
            border-radius:4px;overflow:hidden;">
            <div style="width:{risk_pct}%;height:100%;
              background:linear-gradient(90deg,#ff3c3c,#ff6b35);
              border-radius:4px;box-shadow:0 0 12px rgba(255,60,60,0.6);"></div>
          </div>
          <div style="font-family:'Fira Code',monospace;font-size:11px;
            color:rgba(255,60,60,0.5);margin-top:6px;text-align:right;">
            {risk_pct}% risk level</div>
        </div>
        """, unsafe_allow_html=True)


# ── Tabs ─────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Performance Charts",
    "📋  Student Records",
    "📈  Analytics",
    "🧠  Neural Network"
])


# ── Tab 1: Charts ─────────────────────────────────────────────
with tab1:
    cl, cr = st.columns(2)

    with cl:
        st.markdown('<div class="section-title">Input Score Analysis</div>', unsafe_allow_html=True)
        bf = go.Figure(go.Bar(
            x=["Attendance","Internal","Assignment","Quiz"],
            y=[attendance, internal, assignment, quiz],
            marker=dict(color=["#7800ff","#00c8ff","#00ff78","#ff6b35"],
                        line=dict(color="rgba(0,0,0,0)", width=0)),
            text=[attendance, internal, assignment, quiz],
            textposition="outside",
            textfont=dict(family="Fira Code", size=13, color="#ffffff"),
        ))
        bf.update_layout(
            **base_layout(290), showlegend=False,
            yaxis=dict(range=[0,120], showgrid=True, gridcolor=GRID_COLOR,
                       tickfont=dict(size=11, color=TICK_COLOR), zeroline=False),
            xaxis=dict(tickfont=dict(size=12, color="#ffffff"), showgrid=False),
        )
        st.plotly_chart(bf, use_container_width=True)

    with cr:
        st.markdown('<div class="section-title">Radar vs Class Average</div>', unsafe_allow_html=True)
        cats = ["Attendance","Internal","Assignment","Quiz","Avg Score"]
        sv   = [attendance, internal, assignment, quiz, avg_score]
        ca   = [73, 62, 67, 60, 66]
        rf   = go.Figure()
        rf.add_trace(go.Scatterpolar(
            r=sv+[sv[0]], theta=cats+[cats[0]], fill="toself", name="Student",
            line=dict(color="#7800ff", width=2), fillcolor="rgba(120,0,255,0.12)"
        ))
        rf.add_trace(go.Scatterpolar(
            r=ca+[ca[0]], theta=cats+[cats[0]], fill="toself", name="Class Avg",
            line=dict(color="#00c8ff", width=2, dash="dot"),
            fillcolor="rgba(0,200,255,0.08)"
        ))
        rf.update_layout(
            **base_layout(290),
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,100],
                                tickfont=dict(size=9, color=TICK_COLOR),
                                gridcolor=GRID_COLOR, linecolor=GRID_COLOR),
                angularaxis=dict(tickfont=dict(size=11, color="#ffffff"),
                                 linecolor=GRID_COLOR, gridcolor=GRID_COLOR)
            ),
            legend=dict(font=dict(size=12, color="#ffffff"),
                        orientation="h", yanchor="bottom", y=-0.18,
                        bgcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(rf, use_container_width=True)

    st.markdown('<div class="section-title">Attendance vs Academic Score</div>', unsafe_allow_html=True)
    sdf = df.copy()
    sdf["acad_avg"] = ((sdf["internal_marks"]+sdf["assignment_score"]+sdf["quiz_score"])/3).round(1)
    scf = go.Figure()
    for res, col in [("Pass","#00ff78"),("Fail","#ff3c3c")]:
        sub = sdf[sdf["final_result"]==res]
        scf.add_trace(go.Scatter(
            x=sub["attendance"], y=sub["acad_avg"], mode="markers", name=res,
            marker=dict(color=col, size=11, opacity=0.85,
                        line=dict(color="rgba(255,255,255,0.2)", width=1)),
            text=sub["name"],
            hovertemplate="<b>%{text}</b><br>Attend: %{x}%<br>Score: %{y}<extra></extra>"
        ))
    scf.add_trace(go.Scatter(
        x=[attendance], y=[avg_score], mode="markers", name="Your Input",
        marker=dict(color="#ffd700", size=16, symbol="star",
                    line=dict(color="white", width=1.5)),
        hovertemplate=f"<b>Input</b><br>Attend:{attendance}%<br>Score:{avg_score}<extra></extra>"
    ))
    scf.update_layout(
        **base_layout(280),
        xaxis=dict(title="Attendance (%)", range=[30,105],
                   tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR,
                   title_font=dict(color=TICK_COLOR)),
        yaxis=dict(title="Academic Score", range=[20,105],
                   tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR,
                   title_font=dict(color=TICK_COLOR)),
        legend=dict(font=dict(size=12, color="#ffffff"),
                    orientation="h", yanchor="bottom", y=-0.2,
                    bgcolor="rgba(0,0,0,0)")
    )
    st.plotly_chart(scf, use_container_width=True)


# ── Tab 2: Student Records ────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">Full Student Dataset</div>', unsafe_allow_html=True)
    ddf = df.copy()
    ddf["avg_score"] = ((ddf["internal_marks"]+ddf["assignment_score"]+ddf["quiz_score"])/3).round(1)
    ddf["overall"]   = ((ddf["attendance"]+ddf["internal_marks"]+
                         ddf["assignment_score"]+ddf["quiz_score"])/4).round(1)
    ddf["risk"] = ddf.apply(
        lambda r: "🔴 High" if r["overall"]<55 else ("🟡 Medium" if r["overall"]<70 else "🟢 Low"),
        axis=1
    )

    cf1, cf2 = st.columns([1,3])
    with cf1: fr    = st.selectbox("Filter Result", ["All","Pass","Fail"])
    with cf2: frisk = st.multiselect("Filter Risk", ["🔴 High","🟡 Medium","🟢 Low"],
                                     default=["🔴 High","🟡 Medium","🟢 Low"])

    filt = ddf.copy()
    if fr != "All": filt = filt[filt["final_result"]==fr]
    if frisk:       filt = filt[filt["risk"].isin(frisk)]

    sc  = ["name","attendance","internal_marks","assignment_score",
           "quiz_score","avg_score","overall","final_result","risk"]
    lbl = {"name":"Student","attendance":"Attend.","internal_marks":"Internal",
           "assignment_score":"Assign.","quiz_score":"Quiz","avg_score":"Acad.Avg",
           "overall":"Overall","final_result":"Result","risk":"Risk"}
    st.dataframe(filt[sc].rename(columns=lbl).reset_index(drop=True),
                 use_container_width=True, height=420)
    st.caption(f"Showing {len(filt)} of {len(df)} students")


# ── Tab 3: Analytics ──────────────────────────────────────────
with tab3:
    ca2, cb2 = st.columns(2)

    with ca2:
        st.markdown('<div class="section-title">Pass vs Fail Distribution</div>', unsafe_allow_html=True)
        pf = go.Figure(go.Pie(
            labels=["Pass","Fail"], values=[pass_count, fail_count],
            marker=dict(colors=["#00ff78","#ff3c3c"],
                        line=dict(color=["rgba(0,255,120,0.3)","rgba(255,60,60,0.3)"], width=2)),
            hole=0.6,
            textfont=dict(size=14, family=FONT_FAM, color="#ffffff"),
            hovertemplate="%{label}: %{value} students (%{percent})<extra></extra>"
        ))
        pf.update_layout(
            **base_layout(270),
            legend=dict(font=dict(size=13, color="#ffffff"),
                        orientation="h", yanchor="bottom", y=-0.1,
                        bgcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(pf, use_container_width=True)

    with cb2:
        st.markdown('<div class="section-title">Score Distribution by Result</div>', unsafe_allow_html=True)
        bxf = go.Figure()
        for res, lc, fc in [("Pass","#00ff78","rgba(0,255,120,0.15)"),
                             ("Fail","#ff3c3c","rgba(255,60,60,0.15)")]:
            sub  = df[df["final_result"]==res]
            sc_  = (sub["internal_marks"]+sub["assignment_score"]+sub["quiz_score"])/3
            bxf.add_trace(go.Box(y=sc_, name=res, marker_color=lc,
                                 line_color=lc, fillcolor=fc, boxmean=True))
        bxf.update_layout(
            **base_layout(270), showlegend=False,
            yaxis=dict(title="Academic Score", tickfont=dict(size=11, color=TICK_COLOR),
                       showgrid=True, gridcolor=GRID_COLOR,
                       title_font=dict(color=TICK_COLOR)),
            xaxis=dict(tickfont=dict(size=13, color="#ffffff"), showgrid=False)
        )
        st.plotly_chart(bxf, use_container_width=True)

    st.markdown('<div class="section-title">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
    cc  = ["attendance","internal_marks","assignment_score","quiz_score"]
    cl_ = ["Attendance","Internal","Assignment","Quiz"]
    cm  = df[cc].corr().round(2)
    hf  = go.Figure(go.Heatmap(
        z=cm.values, x=cl_, y=cl_,
        colorscale=[[0,"#ff3c3c"],[0.5,"#0d1b2a"],[1,"#7800ff"]],
        text=cm.values, texttemplate="%{text}",
        textfont=dict(size=14, family="Fira Code", color="#ffffff"),
        showscale=True, zmin=-1, zmax=1
    ))
    hf.update_layout(
        **base_layout(290),
        xaxis=dict(tickfont=dict(size=13, color="#ffffff")),
        yaxis=dict(tickfont=dict(size=13, color="#ffffff"))
    )
    st.plotly_chart(hf, use_container_width=True)


# ── Tab 4: Neural Network ─────────────────────────────────────
with tab4:

    # Architecture banner
    st.markdown("""
    <div style="background:linear-gradient(135deg,rgba(120,0,255,0.14),rgba(0,200,255,0.07));
      border:1px solid rgba(120,0,255,0.35);border-radius:16px;padding:22px 28px;
      margin-bottom:22px;position:relative;overflow:hidden;">
      <div style="position:absolute;top:0;left:0;right:0;height:2px;
        background:linear-gradient(90deg,transparent,#7800ff,#00c8ff,transparent);"></div>
      <div style="font-family:'Orbitron',monospace;font-size:14px;font-weight:700;
        color:#7800ff;letter-spacing:2px;margin-bottom:8px;">🧠 ARTIFICIAL NEURAL NETWORK</div>
      <div style="font-family:'Fira Code',monospace;font-size:12px;
        color:rgba(255,255,255,0.55);line-height:1.9;">
        Architecture &nbsp;: Input(4) → Dense(32, ReLU) → Dense(16, ReLU) → Output(Sigmoid)<br>
        Optimizer &nbsp;&nbsp;&nbsp;: Adam &nbsp;|&nbsp; Max Epochs: 1000 &nbsp;|&nbsp; Features: StandardScaled<br>
        Task &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: Binary Classification — Pass / Fail
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ANN metrics
    st.markdown('<div class="section-title">ANN Performance Metrics</div>', unsafe_allow_html=True)
    a1, a2, a3, a4 = st.columns(4)
    with a1: st.metric("Test Accuracy",  f"{round(ann_accuracy*100,1)}%")
    with a2: st.metric("Hidden Layers",  "2")
    with a3: st.metric("Neurons",        "32 + 16")
    with a4: st.metric("Activation",     "ReLU")

    st.markdown("<br>", unsafe_allow_html=True)

    # Architecture diagram
    st.markdown('<div class="section-title">Network Architecture Diagram</div>', unsafe_allow_html=True)
    layers = [
        {"label":"INPUT",    "nodes":4, "names":["Attend.","Internal","Assign.","Quiz"],  "color":"#00c8ff","x":0.06},
        {"label":"HIDDEN 1", "nodes":4, "names":["N1","N2","N3","N4"],                    "color":"#7800ff","x":0.36},
        {"label":"HIDDEN 2", "nodes":3, "names":["N1","N2","N3"],                         "color":"#ff6b35","x":0.64},
        {"label":"OUTPUT",   "nodes":2, "names":["Pass","Fail"],                          "color":"#00ff78","x":0.92},
    ]
    conn_colors = ["rgba(0,200,255,0.12)","rgba(120,0,255,0.12)","rgba(255,107,53,0.12)"]
    arch = go.Figure()

    for li in range(len(layers)-1):
        src = layers[li]; dst = layers[li+1]
        sy = [0.5+(i-(src["nodes"]-1)/2)*0.2 for i in range(src["nodes"])]
        dy = [0.5+(i-(dst["nodes"]-1)/2)*0.2 for i in range(dst["nodes"])]
        for sy_ in sy:
            for dy_ in dy:
                arch.add_shape(type="line",
                    x0=src["x"]+0.04, y0=sy_, x1=dst["x"]-0.04, y1=dy_,
                    line=dict(color=conn_colors[li], width=1.2))

    for lyr in layers:
        n   = lyr["nodes"]
        ys  = [0.5+(i-(n-1)/2)*0.2 for i in range(n)]
        col = lyr["color"]
        for i, y in enumerate(ys):
            arch.add_shape(type="circle",
                x0=lyr["x"]-0.038, y0=y-0.05,
                x1=lyr["x"]+0.038, y1=y+0.05,
                fillcolor="rgba(0,0,0,0)",
                line=dict(color=col, width=2.5))
            arch.add_annotation(x=lyr["x"], y=y,
                text=lyr["names"][i],
                font=dict(size=10, color="#ffffff", family="Fira Code"),
                showarrow=False)
        arch.add_annotation(x=lyr["x"], y=0.04,
            text=lyr["label"],
            font=dict(size=10, color=col, family="Orbitron"),
            showarrow=False)

    arch.update_layout(
        **base_layout(270),
        xaxis=dict(visible=False, range=[0,1]),
        yaxis=dict(visible=False, range=[0,1]),
        showlegend=False,
    )
    st.plotly_chart(arch, use_container_width=True)

    # ANN Classification Report
    st.markdown('<div class="section-title">ANN Classification Report</div>', unsafe_allow_html=True)
    ann_pred_all = ann_model.predict(X_test_s)
    ann_rpt = classification_report(y_test, ann_pred_all,
                                    target_names=["Fail","Pass"], output_dict=True)
    st.dataframe(pd.DataFrame(ann_rpt).transpose().round(2), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ANN metrics bar chart
    st.markdown('<div class="section-title">ANN Precision / Recall / F1</div>', unsafe_allow_html=True)
    metrics   = ["Precision","Recall","F1-Score"]
    fail_vals = [round(ann_rpt["Fail"][k]*100,1) for k in ["precision","recall","f1-score"]]
    pass_vals = [round(ann_rpt["Pass"][k]*100,1) for k in ["precision","recall","f1-score"]]

    mf = go.Figure()
    mf.add_trace(go.Bar(
        name="Pass", x=metrics, y=pass_vals,
        marker=dict(color="#00ff78", line=dict(color="rgba(0,0,0,0)", width=0)),
        text=pass_vals, textposition="outside",
        textfont=dict(family="Fira Code", size=12, color="#ffffff")
    ))
    mf.add_trace(go.Bar(
        name="Fail", x=metrics, y=fail_vals,
        marker=dict(color="#ff3c3c", line=dict(color="rgba(0,0,0,0)", width=0)),
        text=fail_vals, textposition="outside",
        textfont=dict(family="Fira Code", size=12, color="#ffffff")
    ))
    mf.update_layout(
        **base_layout(290), barmode="group",
        yaxis=dict(range=[0,125], showgrid=True, gridcolor=GRID_COLOR,
                   tickfont=dict(size=11, color=TICK_COLOR)),
        xaxis=dict(tickfont=dict(size=13, color="#ffffff"), showgrid=False),
        legend=dict(font=dict(size=12, color="#ffffff"),
                    orientation="h", yanchor="bottom", y=-0.2,
                    bgcolor="rgba(0,0,0,0)")
    )
    st.plotly_chart(mf, use_container_width=True)

    # Training Loss Curve
    st.markdown('<div class="section-title">ANN Training Loss Curve</div>', unsafe_allow_html=True)
    loss_vals = ann_model.loss_curve_
    lf = go.Figure(go.Scatter(
        x=list(range(1, len(loss_vals)+1)),
        y=loss_vals,
        mode="lines",
        line=dict(color="#7800ff", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(120,0,255,0.08)"
    ))
    lf.update_layout(
        **base_layout(250),
        xaxis=dict(title="Epoch", tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR,
                   title_font=dict(color=TICK_COLOR)),
        yaxis=dict(title="Loss", tickfont=dict(size=11, color=TICK_COLOR),
                   showgrid=True, gridcolor=GRID_COLOR,
                   title_font=dict(color=TICK_COLOR)),
        showlegend=False,
    )
    st.plotly_chart(lf, use_container_width=True)

    # Live ANN result
    st.markdown('<div class="section-title">Live ANN Prediction Output</div>', unsafe_allow_html=True)
    ann_label = "🎉 PASS" if ann_pred == 1 else "⚠️ AT RISK"
    ac        = "#00ff78" if ann_pred == 1 else "#ff3c3c"
    ab        = "rgba(0,255,120,0.08)" if ann_pred == 1 else "rgba(255,60,60,0.08)"
    ab2       = "rgba(0,255,120,0.3)"  if ann_pred == 1 else "rgba(255,60,60,0.3)"
    bar_w     = ann_conf if ann_pred == 1 else (100 - ann_conf)
    bar_g     = "linear-gradient(90deg,#00ff78,#00c8ff)" if ann_pred == 1 else "linear-gradient(90deg,#ff3c3c,#ff6b35)"

    st.markdown(f"""
    <div style="background:{ab};border:1px solid {ab2};
      border-radius:16px;padding:24px 28px;position:relative;overflow:hidden;">
      <div style="position:absolute;top:0;left:0;right:0;height:2px;
        background:linear-gradient(90deg,transparent,{ac},transparent);"></div>
      <div style="font-family:'Fira Code',monospace;font-size:10px;
        color:{ac};opacity:0.6;letter-spacing:2px;margin-bottom:6px;">
        // ANN OUTPUT — REAL-TIME</div>
      <div style="font-family:'Orbitron',monospace;font-size:21px;font-weight:700;
        color:{ac};letter-spacing:1px;margin-bottom:8px;">{ann_label}</div>
      <div style="font-family:'Fira Code',monospace;font-size:13px;
        color:rgba(255,255,255,0.65);line-height:1.8;">
        Confidence &nbsp;: <strong style="color:{ac};">{ann_conf}%</strong><br>
        Input Vector : [{attendance}, {internal}, {assignment}, {quiz}]<br>
        Scaled Input : {[round(v,3) for v in input_scaled[0].tolist()]}
      </div>
      <div style="margin-top:16px;height:8px;background:rgba(255,255,255,0.05);
        border-radius:4px;overflow:hidden;">
        <div style="width:{bar_w}%;height:100%;background:{bar_g};
          border-radius:4px;box-shadow:0 0 12px {ac}80;"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── Footer ───────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <div class="footer-note">
    // ANN-powered system supports faculty decision-making — does not replace academic judgment
  </div>
  <div class="footer-author">YASH PATIL</div>
</div>
""", unsafe_allow_html=True)