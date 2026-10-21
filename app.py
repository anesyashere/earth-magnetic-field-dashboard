# ================================
# 🌍 DATA-DRIVEN MODELLING OF EARTH MAGNETIC FIELD PREDICTION
# Streamlit Dashboard with XGBoost + Enhanced Sidebar Admin Panel
# ================================

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


# ================================
# PAGE CONFIG
# ================================
st.set_page_config(
    page_title="Earth Magnetic Field Prediction",
    page_icon="🌍",
    layout="wide"
)


# ================================
# INITIALIZE SESSION STATE (ADMIN CONTROLS & ALERTS)
# ================================
if "hero_badge" not in st.session_state:
    st.session_state.hero_badge = "FINAL YEAR PROJECT • MODELLING / SIMULATION • SUPERMAG DATA"

if "hero_title" not in st.session_state:
    st.session_state.hero_title = "🌍 Data-Driven Modelling of Earth Magnetic Field Prediction"

if "hero_subtitle" not in st.session_state:
    st.session_state.hero_subtitle = "XGBoost-enhanced machine learning dashboard for magnetic field prediction, validation, and visualization."

if "system_announcement" not in st.session_state:
    st.session_state.system_announcement = "Welcome to the SuperMAG Magnetic Field Prediction Dashboard!"

if "demo_video_url" not in st.session_state:
    st.session_state.demo_video_url = ""

if "gic_threshold" not in st.session_state:
    st.session_state.gic_threshold = 1.5  # Threshold in nT/s for dB/dt geomagnetic storm alert

if "author_name" not in st.session_state:
    st.session_state.author_name = "FYP Student"

if "supervisor_name" not in st.session_state:
    st.session_state.supervisor_name = "Project Supervisor"

if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False


# ================================
# CSS THEME
# ================================
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #1f2937 0%, #111827 40%, #0f0f0f 100%);
    color: #f9fafb;
}
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b0f14 0%, #111111 100%);
    border-right: 1px solid #374151;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #f9fafb !important;
}
[data-testid="stSidebar"] div[data-baseweb="select"] > div,
[data-testid="stSidebar"] div[data-baseweb="select"] span,
[data-testid="stSidebar"] div[data-baseweb="select"] input {
    background-color: #f8fafc !important;
    color: #111827 !important;
    font-weight: 700 !important;
}
div[data-baseweb="popover"] div[role="listbox"],
div[data-baseweb="popover"] div[role="option"] {
    background-color: #f8fafc !important;
    color: #111827 !important;
    font-weight: 600 !important;
}
.hero {
    background: linear-gradient(120deg, rgba(6,78,59,0.96), rgba(120,53,15,0.90));
    padding: 34px 38px;
    border-radius: 22px;
    border: 1px solid rgba(255,255,255,0.18);
    box-shadow: 0 12px 35px rgba(0,0,0,0.45);
    margin-bottom: 24px;
}
.hero h1 { color: #ffffff !important; font-size: 36px; font-weight: 900; margin-bottom: 10px; }
.hero p { color: #fef3c7 !important; font-size: 17px; margin-bottom: 0; }
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    color: #fef9c3;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 800;
    margin-bottom: 12px;
}
h1, h2, h3, h4, p, label { color: #f9fafb !important; }
.card {
    background: linear-gradient(180deg, #1f2937 0%, #151515 100%);
    padding: 21px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.14);
    box-shadow: 0 8px 24px rgba(0,0,0,0.32);
    min-height: 128px;
}
.card-blue { border-left: 6px solid #38bdf8; }
.card-green { border-left: 6px solid #22c55e; }
.card-gold { border-left: 6px solid #f59e0b; }
.card-red { border-left: 6px solid #f43f5e; }
.card-label { font-size: 14px; color: #d1d5db !important; font-weight: 800; }
.card-value { font-size: 25px; color: #ffffff !important; font-weight: 900; margin-top: 8px; word-break: break-word; }
.card-subtitle { font-size: 13px; color: #fef3c7 !important; margin-top: 5px; }
.info-box, .success-box, .warning-box, .download-box {
    border-radius: 15px;
    padding: 18px;
    margin-top: 12px;
    margin-bottom: 12px;
    line-height: 1.65;
}
.info-box { background: #1f2937; border: 1px solid rgba(255,255,255,0.18); border-left: 5px solid #38bdf8; color: #f9fafb !important; }
.success-box { background: #123524; border: 1px solid rgba(74,222,128,0.50); border-left: 5px solid #22c55e; color: #ecfdf5 !important; }
.warning-box { background: #3b250b; border: 1px solid rgba(251,191,36,0.55); border-left: 5px solid #f59e0b; color: #fef3c7 !important; }
button[data-baseweb="tab"] { color: #f9fafb !important; font-weight: 800; font-size: 16px !important; }
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: rgba(34,197,94,0.20);
    color: #86efac !important;
    border-bottom: 3px solid #22c55e;
}
[data-testid="stMetricValue"] { color: #ffffff !important; font-size: 28px !important; }
[data-testid="stMetricLabel"] { color: #e5e7eb !important; font-weight: 700 !important; }
[data-testid="stDataFrame"] * { font-size: 15px !important; }
thead tr th { background-color: #14532d !important; color: white !important; font-weight: 900 !important; }
tbody tr td { color: #111827 !important; font-weight: 650 !important; }
.stDownloadButton button {
    background: linear-gradient(90deg, #047857, #b45309);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)


# ================================
# HEADER
# ================================
st.markdown(f"""
<div class="hero">
    <div class="hero-badge">{st.session_state.hero_badge}</div>
    <h1>{st.session_state.hero_title}</h1>
    <p>{st.session_state.hero_subtitle}</p>
</div>
""", unsafe_allow_html=True)

if st.session_state.system_announcement:
    st.info(f"📢 **System Notice:** {st.session_state.system_announcement}")


# ================================
# SIDEBAR CONFIG & ADMIN PANEL
# ================================
folder_path = Path(r"C:\Users\HP\SEM 6\FYP")

# Auto-detect existing Excel station files or fallback to default dict
excel_files = list(folder_path.glob("*.xlsx")) if folder_path.exists() else []
if excel_files:
    files = {f.stem: f.name for f in excel_files}
else:
    files = {
        "ABG": "ABG.xlsx",
        "GAN": "GAN.xlsx",
        "GUA": "GUA.xlsx",
        "HYB": "HYB.xlsx",
        "PHU": "PHU.xlsx"
    }

with st.sidebar:
    st.header("⚙️ Control Panel")
    station = st.selectbox("Select SuperMAG Station", list(files.keys()))
    window = st.slider("Rolling Window Size", 3, 30, 5)
    test_size = st.slider("Testing Data Percentage (%)", 10, 40, 20)
    alpha_value = st.slider("Ridge Regularization Alpha", 0.1, 10.0, 2.0, step=0.1)
    xgb_estimators = st.slider("XGBoost Number of Trees", 100, 500, 300, step=50)
    xgb_depth = st.slider("XGBoost Max Depth", 2, 8, 4)
    future_steps = st.slider("Future Forecast Steps", 5, 50, 20)
    
    st.markdown("---")
    st.caption(f"Author: **{st.session_state.author_name}**")
    st.caption(f"Supervisor: **{st.session_state.supervisor_name}**")
    st.caption("Data Source: SuperMAG")
    st.caption("Advanced Model: XGBoost Regressor")
    st.markdown("---")

    # ================================
    # 🔐 SIDEBAR ADMIN DASHBOARD
    # ================================
    with st.expander("🔐 Admin Dashboard", expanded=st.session_state.admin_authenticated):
        if not st.session_state.admin_authenticated:
            st.markdown("#### Admin Login")
            admin_pass = st.text_input("Password", type="password", key="sidebar_pass")
            if st.button("🔑 Login", key="btn_login"):
                if admin_pass == "admin123":  # Default Admin Password
                    st.session_state.admin_authenticated = True
                    st.success("Welcome Admin!")
                    st.rerun()
                else:
                    st.error("Invalid password")
        else:
            st.success("✅ Logged in as Admin")
            if st.button("🚪 Logout", key="btn_logout"):
                st.session_state.admin_authenticated = False
                st.rerun()

            st.markdown("---")
            st.markdown("##### 🚨 Geomagnetic Storm Alert Threshold")
            new_thresh = st.number_input("Max dB/dt Threshold (nT/s)", min_value=0.1, max_value=50.0, value=float(st.session_state.gic_threshold), step=0.1)
            if st.button("💾 Save Alert Threshold", key="btn_save_thresh"):
                st.session_state.gic_threshold = new_thresh
                st.success("GIC Alert Threshold updated!")
                st.rerun()

            st.markdown("---")
            st.markdown("##### 📁 Upload New Station Dataset")
            uploaded_file = st.file_uploader("Upload Station .xlsx File", type=["xlsx"], key="admin_uploader")
            if uploaded_file is not None:
                if st.button(f"📥 Save {uploaded_file.name} to FYP Folder", key="btn_upload"):
                    save_path = folder_path / uploaded_file.name
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    st.success(f"Uploaded '{uploaded_file.name}' successfully!")
                    st.rerun()

            st.markdown("---")
            st.markdown("##### 👤 Edit Project Info")
            author_in = st.text_input("Author Name", st.session_state.author_name)
            superv_in = st.text_input("Supervisor Name", st.session_state.supervisor_name)
            if st.button("💾 Save Info", key="btn_save_info"):
                st.session_state.author_name = author_in
                st.session_state.supervisor_name = superv_in
                st.success("Project info updated!")
                st.rerun()

            st.markdown("---")
            st.markdown("##### ✏️ Edit Header & Title")
            new_badge = st.text_input("Badge", st.session_state.hero_badge)
            new_title = st.text_input("Title", st.session_state.hero_title)
            new_subtitle = st.text_area("Subtitle", st.session_state.hero_subtitle)
            if st.button("💾 Save Header", key="btn_save_header"):
                st.session_state.hero_badge = new_badge
                st.session_state.hero_title = new_title
                st.session_state.hero_subtitle = new_subtitle
                st.success("Header updated!")
                st.rerun()

            st.markdown("---")
            st.markdown("##### 📢 Edit Notice Banner")
            new_notice = st.text_input("Notice Text", st.session_state.system_announcement)
            if st.button("📢 Update Notice", key="btn_save_notice"):
                st.session_state.system_announcement = new_notice
                st.success("Notice updated!")
                st.rerun()

            st.markdown("---")
            st.markdown("##### 🎥 Project Video Link")
            video_url = st.text_input("YouTube / MP4 URL", st.session_state.demo_video_url)
            if st.button("💾 Save Video Link", key="btn_save_video"):
                st.session_state.demo_video_url = video_url
                st.success("Video link updated!")
                st.rerun()


# ================================
# FUNCTIONS
# ================================
@st.cache_data(show_spinner=False)
def load_excel(file_path):
    df = pd.read_excel(file_path)
    df.columns = df.columns.astype(str).str.strip()
    return df


def find_time_column(df):
    keywords = ["date", "time", "datetime", "timestamp", "utc"]
    for c in df.columns:
        if any(k in str(c).lower() for k in keywords):
            return c
    return None


def get_numeric_candidates(df):
    candidates = []
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        valid_ratio = converted.notna().sum() / len(df)
        if valid_ratio > 0.5:
            candidates.append(col)
    return candidates


def mape_safe(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    epsilon = 1e-5
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100


def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = mape_safe(y_true, y_pred)
    return mae, rmse, r2, mape


def convert_df_to_csv(df):
    return df.to_csv(index=False).encode("utf-8")


def convert_text_to_file(text):
    return text.encode("utf-8")


# ================================
# DATA LOADING
# ================================
file_path = folder_path / files[station]
if not file_path.exists():
    st.error(f"File not found: {file_path}")
    st.info("Please make sure the Excel files are inside C:\\Users\\HP\\SEM 6\\FYP")
    st.stop()

df = load_excel(file_path)
numeric_candidates = get_numeric_candidates(df)
if len(numeric_candidates) == 0:
    st.error("No numeric column found. Please check your Excel file.")
    st.stop()

# ================================
# FIXED PREDICTION TARGET
# ================================
target_matches = []
for col in df.columns:
    clean_col = str(col).lower().replace(" ", "")
    if "db/dt" in clean_col or "dbdt" in clean_col or "db_dt" in clean_col:
        target_matches.append(col)

if len(target_matches) == 0:
    st.error("Target column db/dt(nT/s) was not found in this station file.")
    st.info("Please make sure the Excel file contains the db/dt(nT/s) column.")
    st.write("Available columns:", list(df.columns))
    st.stop()

target_col = target_matches[0]

with st.sidebar:
    st.markdown("### 🎯 Prediction Target")
    st.info(f"target: {target_col}")

time_col = find_time_column(df)


# ================================
# DATA CLEANING
# ================================
data = pd.DataFrame()
if time_col is not None:
    parsed_time = pd.to_datetime(df[time_col], errors="coerce")
    if parsed_time.notna().sum() > len(df) * 0.5:
        data["time"] = parsed_time
    else:
        time_col = None

data["target"] = pd.to_numeric(df[target_col], errors="coerce")
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=["target"])

if "time" in data.columns:
    data = data.sort_values("time")

data = data.reset_index(drop=True)


# ================================
# FEATURE ENGINEERING
# ================================
model_data = data.copy()
model_data["lag_1"] = model_data["target"].shift(1)
model_data["lag_2"] = model_data["target"].shift(2)
model_data["lag_3"] = model_data["target"].shift(3)

past_target = model_data["target"].shift(1)
model_data["roll_mean"] = past_target.rolling(window=window).mean()
model_data["roll_std"] = past_target.rolling(window=window).std()
model_data["roll_min"] = past_target.rolling(window=window).min()
model_data["roll_max"] = past_target.rolling(window=window).max()
model_data["diff_1"] = model_data["lag_1"] - model_data["lag_2"]

model_data = model_data.dropna().reset_index(drop=True)
if len(model_data) < 30:
    st.error("Not enough clean data after feature engineering. Please check your dataset.")
    st.stop()


# ================================
# TRAIN TEST SPLIT
# ================================
split = int(len(model_data) * (1 - test_size / 100))
train = model_data.iloc[:split]
test = model_data.iloc[split:]

if len(train) < 10 or len(test) < 5:
    st.error("Train or test data is too small. Please reduce testing percentage or check your data.")
    st.stop()

features = ["lag_1", "lag_2", "lag_3", "roll_mean", "roll_std", "roll_min", "roll_max", "diff_1"]
X_train = train[features]
X_test = test[features]
y_train = train["target"]
y_test = test["target"]


# ================================
# MODEL TRAINING
# ================================
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge_model = Ridge(alpha=alpha_value)
ridge_model.fit(X_train_scaled, y_train)
ridge_pred = pd.Series(ridge_model.predict(X_test_scaled), index=test.index)

xgb_model = XGBRegressor(
    n_estimators=xgb_estimators,
    learning_rate=0.03,
    max_depth=xgb_depth,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)
xgb_model.fit(X_train, y_train)
xgb_pred = pd.Series(xgb_model.predict(X_test), index=test.index)

ma_pred = pd.Series(test["roll_mean"].values, index=test.index)

try:
    es_train = y_train.reset_index(drop=True)
    es_model = ExponentialSmoothing(
        es_train,
        trend="add",
        seasonal=None,
        initialization_method="estimated"
    ).fit()
    es_pred = pd.Series(es_model.forecast(len(y_test)).values, index=test.index)
except Exception:
    es_pred = pd.Series(np.repeat(y_train.iloc[-1], len(y_test)), index=test.index)


# ================================
# MODEL RESULTS
# ================================
mae_r, rmse_r, r2_r, mape_r = calculate_metrics(y_test, ridge_pred)
mae_xgb, rmse_xgb, r2_xgb, mape_xgb = calculate_metrics(y_test, xgb_pred)
mae_ma, rmse_ma, r2_ma, mape_ma = calculate_metrics(y_test, ma_pred)
mae_es, rmse_es, r2_es, mape_es = calculate_metrics(y_test, es_pred)

results = pd.DataFrame({
    "Model": ["Ridge Regression", "XGBoost Regressor", "Moving Average", "Exponential Smoothing"],
    "MAE": [mae_r, mae_xgb, mae_ma, mae_es],
    "RMSE": [rmse_r, rmse_xgb, rmse_ma, rmse_es],
    "R2 Score": [r2_r, r2_xgb, r2_ma, r2_es],
    "MAPE (%)": [mape_r, mape_xgb, mape_ma, mape_es]
})

best_index = results["RMSE"].idxmin()
best_model = results.loc[best_index, "Model"]
best_rmse = results.loc[best_index, "RMSE"]
best_mae = results.loc[best_index, "MAE"]
best_r2 = results.loc[best_index, "R2 Score"]


# ================================
# X AXIS
# ================================
if "time" in test.columns:
    x_axis = test["time"]
    x_label = "Time"
else:
    x_axis = test.index
    x_label = "Data Index"


# ================================
# FUTURE FORECAST USING XGBOOST
# ================================
history_values = model_data["target"].tolist()
future_values = []

for step in range(future_steps):
    hist_series = pd.Series(history_values)
    future_features = pd.DataFrame([{
        "lag_1": hist_series.iloc[-1],
        "lag_2": hist_series.iloc[-2],
        "lag_3": hist_series.iloc[-3],
        "roll_mean": hist_series.shift(1).rolling(window=window).mean().iloc[-1] if len(hist_series) > window else hist_series.mean(),
        "roll_std": hist_series.shift(1).rolling(window=window).std().iloc[-1] if len(hist_series) > window else hist_series.std(),
        "roll_min": hist_series.shift(1).rolling(window=window).min().iloc[-1] if len(hist_series) > window else hist_series.min(),
        "roll_max": hist_series.shift(1).rolling(window=window).max().iloc[-1] if len(hist_series) > window else hist_series.max(),
        "diff_1": hist_series.iloc[-1] - hist_series.iloc[-2],
    }]).fillna(0)

    next_value = xgb_model.predict(future_features[features])[0]
    future_values.append(next_value)
    history_values.append(next_value)

future_index = np.arange(1, future_steps + 1)
forecast_table = pd.DataFrame({"Forecast Step": future_index, "Forecasted Magnetic Field Value": future_values})

prediction_table = pd.DataFrame({
    x_label: x_axis.values if hasattr(x_axis, "values") else x_axis,
    "Actual Magnetic Field Value": y_test.values,
    "Ridge Prediction": ridge_pred.values,
    "XGBoost Prediction": xgb_pred.values,
    "Moving Average Prediction": ma_pred.values,
    "Exponential Smoothing Prediction": es_pred.values,
    "XGBoost Residual": (y_test - xgb_pred).values
})

importance = pd.DataFrame({
    "Feature": features,
    "Importance": xgb_model.feature_importances_
}).sort_values(by="Importance", ascending=False)


# ================================
# TABS (5 PUBLIC TABS)
# ================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 System Overview",
    "📊 Model Validation",
    "📈 Prediction Analysis",
    "🔮 Future Forecast",
    "🧾 Dataset"
])


# ================================
# TAB 1: SYSTEM OVERVIEW
# ================================
with tab1:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="card card-blue">
            <div class="card-label">Selected Station</div>
            <div class="card-value">{station}</div>
            <div class="card-subtitle">SuperMAG station file</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="card card-green">
            <div class="card-label">Target Variable</div>
            <div class="card-value">{target_col}</div>
            <div class="card-subtitle">Fixed project target</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="card card-gold">
            <div class="card-label">Clean Records</div>
            <div class="card-value">{len(data):,}</div>
            <div class="card-subtitle">After preprocessing</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="card card-green">
            <div class="card-label">Best Model</div>
            <div class="card-value">{best_model}</div>
            <div class="card-subtitle">Selected using lowest RMSE</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### System Description")
    st.markdown(f"""
    <div class="info-box">
    This dashboard is developed for the project titled <b>Data-Driven Modelling of Earth Magnetic Field Prediction</b>.
    It uses historical SuperMAG station data to predict <b>db/dt(nT/s)</b>, which represents the rate of change of the magnetic field over time.
    The selected station is <b>{station}</b>, and the prediction target is fixed as <b>{target_col}</b>.
    <br><br>
    XGBoost is included as an advanced non-linear model because magnetic field data may contain sudden spike behaviour and complex time-series patterns.
    </div>
    """, unsafe_allow_html=True)

    # GEOMAGNETIC STORM / GIC RISK STATUS
    max_forecast_val = max([abs(v) for v in future_values])
    if max_forecast_val >= st.session_state.gic_threshold:
        st.markdown(f"""
        <div class="warning-box" style="background:#450a0a; border-left: 5px solid #f43f5e; color:#fecdd3;">
        🔴 <b>GEOMAGNETIC STORM / GIC RISK WARNING</b>: Peak forecasted |db/dt| reaches <b>{max_forecast_val:.4f} nT/s</b>, 
        which exceeds the Admin safety alert threshold ({st.session_state.gic_threshold:.2f} nT/s). Rapid magnetic fluctuations may induce Geomagnetically Induced Currents (GIC).
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="success-box">
        🟢 <b>NORMAL SPACE WEATHER CONDITIONS</b>: All forecasted |db/dt| values remain within the safe threshold limit (< {st.session_state.gic_threshold:.2f} nT/s).
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.demo_video_url:
        st.markdown("### 📽️ Project Demonstration Video")
        st.video(st.session_state.demo_video_url)

    st.markdown("### System Validation Summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Training Samples", f"{len(train):,}")
    with c2:
        st.metric("Testing Samples", f"{len(test):,}")
    with c3:
        st.metric("Best RMSE", f"{best_rmse:.6f}")
    with c4:
        st.metric("Best MAE", f"{best_mae:.6f}")

    overview_text = f"""
FINAL YEAR PROJECT DASHBOARD SUMMARY

Project Title:
Data-Driven Modelling of Earth Magnetic Field Prediction

Author: {st.session_state.author_name}
Supervisor: {st.session_state.supervisor_name}

Data Source:
SuperMAG historical magnetic field data

Selected Station: {station}
Fixed Prediction Target: {target_col}
GIC Alert Threshold: {st.session_state.gic_threshold} nT/s

Clean Records: {len(data)}
Training Samples: {len(train)}
Testing Samples: {len(test)}

Best Model: {best_model}
Best RMSE: {best_rmse:.6f}
Best MAE: {best_mae:.6f}
Best R2: {best_r2:.6f}
"""

    st.download_button(
        label="📥 Download System Summary",
        data=convert_text_to_file(overview_text),
        file_name=f"{station}_system_summary.txt",
        mime="text/plain"
    )


# ================================
# TAB 2: MODEL VALIDATION
# ================================
with tab2:
    st.subheader("📊 Model Validation Result")

    st.markdown("""
    <div class="info-box">
    <b>MAE</b> and <b>RMSE</b> are treated as the main metrics because they directly measure prediction error.
    RMSE is useful for spiky magnetic field data because it gives higher penalty to large errors.
    MAPE is shown in the table, but it is not used as the main metric because dB/dt values can be close to zero.
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        results.style.format({"MAE": "{:.6f}", "RMSE": "{:.6f}", "R2 Score": "{:.6f}", "MAPE (%)": "{:.2f}"}),
        use_container_width=True,
        hide_index=True
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Selected Best Model", best_model)
    with col2:
        st.metric("Lowest RMSE", f"{best_rmse:.6f}")
    with col3:
        st.metric("Lowest MAE", f"{best_mae:.6f}")
    with col4:
        st.metric("R² Score", f"{best_r2:.6f}")

    st.markdown("### Error Comparison Graph")
    metric_graph = results.melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Error Value")
    fig_metric = go.Figure()
    for metric_name in metric_graph["Metric"].unique():
        temp = metric_graph[metric_graph["Metric"] == metric_name]
        fig_metric.add_trace(go.Bar(x=temp["Model"], y=temp["Error Value"], name=metric_name))
    fig_metric.update_layout(
        title=dict(text="Model Error Comparison Based on MAE and RMSE", font=dict(size=28, color="#ffffff")),
        xaxis=dict(title=dict(text="Prediction Model", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        yaxis=dict(title=dict(text="Error Value", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        template="plotly_dark",
        barmode="group",
        height=560,
        paper_bgcolor="#111827",
        plot_bgcolor="#1f2937",
        font=dict(color="#ffffff", size=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=16, color="#ffffff"))
    )
    st.plotly_chart(fig_metric, use_container_width=True)

    st.markdown("### R² Score Comparison")
    fig_r2 = go.Figure()
    fig_r2.add_trace(go.Bar(x=results["Model"], y=results["R2 Score"], name="R² Score"))
    fig_r2.add_hline(y=0, line_dash="dash", line_color="#fef3c7")
    fig_r2.update_layout(
        title=dict(text="R² Score Comparison Between Models", font=dict(size=28, color="#ffffff")),
        xaxis=dict(title=dict(text="Prediction Model", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        yaxis=dict(title=dict(text="R² Score", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        template="plotly_dark",
        height=570,
        paper_bgcolor="#111827",
        plot_bgcolor="#1f2937",
        font=dict(color="#ffffff", size=16)
    )
    st.plotly_chart(fig_r2, use_container_width=True)

    st.markdown("### XGBoost Feature Importance")
    st.dataframe(importance, use_container_width=True, hide_index=True)
    fig_importance = go.Figure()
    fig_importance.add_trace(go.Bar(x=importance["Importance"], y=importance["Feature"], orientation="h", name="Feature Importance"))
    fig_importance.update_layout(
        title=dict(text="XGBoost Feature Importance", font=dict(size=28, color="#ffffff")),
        xaxis=dict(title=dict(text="Importance", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        yaxis=dict(title=dict(text="Feature", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff"), autorange="reversed"),
        template="plotly_dark",
        height=560,
        paper_bgcolor="#111827",
        plot_bgcolor="#1f2937",
        font=dict(color="#ffffff", size=16)
    )
    st.plotly_chart(fig_importance, use_container_width=True)

    st.markdown("""
    <div class="warning-box">
    Low or moderate R² can occur because magnetic field data contains sudden fluctuation and spike events. Therefore, RMSE and MAE are more reliable for this project.
    </div>
    """, unsafe_allow_html=True)

    st.download_button("📥 Download Validation CSV", data=convert_df_to_csv(results), file_name=f"{station}_model_validation.csv", mime="text/csv")


# ================================
# TAB 3: PREDICTION ANALYSIS
# ================================
with tab3:
    st.subheader("📈 Actual vs Predicted Magnetic Field Values")

    prediction_options = {
        "Ridge Regression": ridge_pred,
        "XGBoost Regressor": xgb_pred,
        "Moving Average": ma_pred,
        "Exponential Smoothing": es_pred
    }

    selected_plot = st.selectbox("Select Model to Visualize", list(prediction_options.keys()), index=1)
    selected_pred = prediction_options[selected_plot]
    zoom_view = st.checkbox("Show zoomed view without extreme outliers", value=False)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_axis, y=y_test, mode="lines", name="Actual Magnetic Field Value", line=dict(width=3, color="#fef3c7")))
    fig.add_trace(go.Scatter(x=x_axis, y=selected_pred, mode="lines", name=f"Predicted Value - {selected_plot}", line=dict(width=3, color="#22c55e")))
    fig.update_layout(
        title=dict(text=f"{selected_plot}: Actual vs Predicted Magnetic Field Values", font=dict(size=28, color="#ffffff")),
        xaxis=dict(title=dict(text=x_label, font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        yaxis=dict(title=dict(text=target_col, font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        template="plotly_dark",
        height=590,
        paper_bgcolor="#111827",
        plot_bgcolor="#1f2937",
        font=dict(color="#ffffff", size=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=16, color="#ffffff"))
    )
    if zoom_view:
        fig.update_yaxes(range=[y_test.quantile(0.01), y_test.quantile(0.99)])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📉 Residual Error Analysis")
    residuals = y_test - selected_pred
    residual_fig = go.Figure()
    residual_fig.add_trace(go.Scatter(x=x_axis, y=residuals, mode="lines", name=f"Residual Error - {selected_plot}", line=dict(width=2, color="#f59e0b")))
    residual_fig.add_hline(y=0, line_dash="dash", line_color="#fef3c7", annotation_text="Zero Error Line")
    residual_fig.update_layout(
        title=dict(text=f"Residual Error: Actual Value - {selected_plot} Prediction", font=dict(size=28, color="#ffffff")),
        xaxis=dict(title=dict(text=x_label, font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        yaxis=dict(title=dict(text="Residual Error", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        template="plotly_dark",
        height=570,
        paper_bgcolor="#111827",
        plot_bgcolor="#1f2937",
        font=dict(color="#ffffff", size=16)
    )
    if zoom_view:
        residual_fig.update_yaxes(range=[residuals.quantile(0.01), residuals.quantile(0.99)])
    st.plotly_chart(residual_fig, use_container_width=True)

    st.download_button("📥 Download Prediction Data CSV", data=convert_df_to_csv(prediction_table), file_name=f"{station}_prediction_data.csv", mime="text/csv")


# ================================
# TAB 4: FUTURE FORECAST
# ================================
with tab4:
    st.subheader("🔮 Future Earth Magnetic Field Forecast")

    st.markdown(f"""
    <div class="info-box">
    This section generates the next <b>{future_steps}</b> forecasted magnetic field values using <b>XGBoost Regressor</b>.
    The forecast is generated recursively, where each predicted value is used to estimate the next step.
    </div>
    """, unsafe_allow_html=True)

    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        st.metric("Forecast Steps", future_steps)
    with fcol2:
        st.metric("Forecast Model", "XGBoost Regressor")
    with fcol3:
        st.metric("Last Forecast Value", f"{future_values[-1]:.6f}")

    fig_future = go.Figure()
    last_actual = model_data["target"].tail(100).reset_index(drop=True)
    fig_future.add_trace(go.Scatter(x=np.arange(1, len(last_actual) + 1), y=last_actual, mode="lines", name="Recent Historical Values", line=dict(width=3, color="#fef3c7")))
    fig_future.add_trace(go.Scatter(x=np.arange(len(last_actual) + 1, len(last_actual) + future_steps + 1), y=future_values, mode="lines+markers", name="Future Forecast", line=dict(width=3, color="#22c55e")))

    # Add Admin GIC Storm Risk Threshold lines on plot
    fig_future.add_hline(y=st.session_state.gic_threshold, line_dash="dash", line_color="#ef4444", annotation_text="GIC Alert Threshold (+)", annotation_position="top right")
    fig_future.add_hline(y=-st.session_state.gic_threshold, line_dash="dash", line_color="#ef4444", annotation_text="GIC Alert Threshold (-)", annotation_position="bottom right")

    fig_future.update_layout(
        title=dict(text="Future Forecast with Admin GIC Alert Thresholds", font=dict(size=28, color="#ffffff")),
        xaxis=dict(title=dict(text="Forecast Timeline", font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        yaxis=dict(title=dict(text=target_col, font=dict(size=20, color="#ffffff")), tickfont=dict(size=16, color="#ffffff")),
        template="plotly_dark",
        height=570,
        paper_bgcolor="#111827",
        plot_bgcolor="#1f2937",
        font=dict(color="#ffffff", size=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=16, color="#ffffff"))
    )
    st.plotly_chart(fig_future, use_container_width=True)

    st.markdown("### Forecasted Values")
    st.dataframe(forecast_table, use_container_width=True, hide_index=True)

    st.download_button("📥 Download Forecast CSV", data=convert_df_to_csv(forecast_table), file_name=f"{station}_future_forecast.csv", mime="text/csv")


# ================================
# TAB 5: DATASET
# ================================
with tab5:
    st.subheader("🧾 Dataset Information")

    col1, col2 = st.columns(2)
    with col1:
        st.write("Original Dataset Shape:", df.shape)
        st.write("Clean Dataset Shape:", data.shape)
        st.write("Model Dataset Shape:", model_data.shape)
    with col2:
        st.write("Data Source:", "SuperMAG Database")
        st.write("Selected Station:", station)
        st.write("Fixed Prediction Target:", target_col)
        st.write("Detected Time Column:", time_col if time_col else "Not detected")
        st.write("Rolling Window:", window)

    st.markdown("### Preview of Cleaned SuperMAG Data")
    st.dataframe(data.head(10), use_container_width=True)

    st.markdown("### Preview of Model Features")
    st.dataframe(model_data[features + ["target"]].head(10), use_container_width=True)

    data1, data2 = st.columns(2)
    with data1:
        st.download_button("📥 Download Cleaned Dataset CSV", data=convert_df_to_csv(data), file_name=f"{station}_cleaned_supermag_dataset.csv", mime="text/csv")
    with data2:
        st.download_button("📥 Download Model Features CSV", data=convert_df_to_csv(model_data), file_name=f"{station}_model_features.csv", mime="text/csv")


# ================================
# FOOTER
# ================================
st.markdown("---")
st.caption(f"Final Year Project: Data-Driven Modelling of Earth Magnetic Field Prediction | Author: {st.session_state.author_name} | Supervisor: {st.session_state.supervisor_name}")
st.caption("System functions: SuperMAG Data Processing → Model Validation → Prediction Visualization → XGBoost Future Forecasting")